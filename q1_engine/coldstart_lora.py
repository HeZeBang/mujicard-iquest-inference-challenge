#!/usr/bin/env python3
from __future__ import annotations
import argparse,bz2,gc,gzip,json,lzma,math,os,random,sys,tempfile,time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any
ENGINE_DIR=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','engine'))
if ENGINE_DIR not in sys.path:
 sys.path.insert(0,ENGINE_DIR)
def pack_batch(batch):
 inp,lbl,pos,slens,nval,tw=([],[],[],[],0,[])
 for ex in batch:
  ids,flbl,ew=(ex[0],ex[1],float(ex[2])if len(ex)>2 else 1.0)
  im,lm=(ids[:-1],flbl[1:])
  inp.extend(im)
  lbl.extend(lm)
  pos.extend(range(len(im)))
  slens.append(len(im))
  for y in lm:
   if y!=-100:
    nval+=1
    tw.append(ew)
 return(inp,lbl,pos,slens,nval,tw)
def ffd_pack_bins(exs,indices,max_toks,rng):
 if max_toks<=0:
  return[[i]for i in indices]
 bins,blens=([],[])
 for i in sorted(indices,key=lambda k:len(exs[k][0])-1,reverse=True):
  L=len(exs[i][0])-1
  for bi,cur in enumerate(blens):
   if L<max_toks and cur+L<=max_toks:
    bins[bi].append(i)
    blens[bi]=cur+L
    break
  else:
   bins.append([i])
   blens.append(L)
 rng.shuffle(bins)
 return bins
def cosine_mult(step,warmup,total,min_ratio=0.1):
 if total<=1:
  return 1.0
 if warmup>0 and step<warmup:
  return float(step+1)/float(warmup)
 p=min(1.0,max(0.0,float(step-warmup)/float(max(1,total-warmup))))
 return min_ratio+(1.0-min_ratio)*0.5*(1.0+math.cos(math.pi*p))
try:
 import torch as T,torch.distributed as dist,torch.nn as nn,torch.nn.functional as F
 from safetensors import safe_open
 from safetensors.torch import save_file
 from torch.utils.checkpoint import checkpoint as grad_ckpt
except ModuleNotFoundError:
 T=None
if T is not None:
 BF16,F32,_SUM=(T.bfloat16,T.float32,dist.ReduceOp.SUM)
 def _ar(x,tp,op=_SUM):
  if tp>1:
   dist.all_reduce(x,op=op)
  return x
 class _CopyMP(T.autograd.Function):
  @staticmethod
  def forward(ctx,x,tp):
   ctx.tp=tp
   return x
  @staticmethod
  def backward(ctx,g):
   return(_ar(g.contiguous(),ctx.tp)if ctx.tp>1 else g,None)
 class _RedMP(T.autograd.Function):
  @staticmethod
  def forward(ctx,x,tp):
   return _ar(x.contiguous().clone(),tp)if tp>1 else x
  @staticmethod
  def backward(ctx,g):
   return(g,None)
 def rms_norm(x,w,eps=1e-06):
  xf=x.float()
  return(xf*T.rsqrt(xf.pow(2).mean(-1,keepdim=True)+eps)*w.float()).to(x.dtype)
 def rope_cache(n,rd,th,dev):
  fr=T.outer(T.arange(n,device=dev,dtype=F32),1.0/th**(T.arange(0,rd,2,device=dev,dtype=F32)/rd))
  return(T.cos(fr).contiguous(),T.sin(fr).contiguous())
 def apply_rope(x,c,s,rd=32):
  h=rd//2
  x1,x2=(x[...,:h].float(),x[...,h:rd].float())
  return T.cat([(x1*c-x2*s).to(x.dtype),(x2*c+x1*s).to(x.dtype),x[...,rd:]],-1)
 def sink_masks(slens,swa,dev):
  mf_d,ms_d=({},{})
  for L in set(slens):
   q,k=(T.arange(L,device=dev)[:,None],T.arange(L+1,device=dev)[None,:])
   mf=(k<=q+1).view(1,1,L,L+1).contiguous()
   ms=mf if L<=swa else((k==0)|(k<=q+1)&(k>=q+2-swa)).view(1,1,L,L+1).contiguous()
   mf_d[L],ms_d[L]=(mf,ms)
  return(mf_d,ms_d)
 def sink_sdpa(q,k,v,sink_k,masks,slens):
  S,nq,D=q.shape
  gqa,ks,sc=(nq//k.shape[1],sink_k.to(k.dtype).unsqueeze(0),1.0/math.sqrt(D))
  zks,outs,off=(T.zeros_like(ks),[],0)
  for L in slens:
   ka=T.cat([ks,k[off:off+L]],0).transpose(0,1).unsqueeze(0)
   va=T.cat([zks,v[off:off+L]],0).transpose(0,1).unsqueeze(0)
   if gqa>1:
    ka,va=(ka.repeat_interleave(gqa,1),va.repeat_interleave(gqa,1))
   outs.append(F.scaled_dot_product_attention(q[off:off+L].transpose(0,1).unsqueeze(0),ka,va,attn_mask=masks[L],is_causal=False,scale=sc).squeeze(0).transpose(0,1))
   off+=L
  return(outs[0]if len(outs)==1 else T.cat(outs,0)).contiguous().view(S,nq*D)
 def _disp(tids,tw,eloc,epr,eps):
  N,K,dev=(tids.shape[0],tids.shape[1],tids.device)
  fi,fw=(tids.reshape(-1),tw.reshape(-1))
  ft,fk=(T.arange(N,device=dev).repeat_interleave(K),T.arange(K,device=dev).repeat(N))
  if eps==1:
   le,ts,ks,ws=(fi,ft,fk,fw)
  else:
   m=fi%eps==epr
   le,ts,ks,ws=(fi[m]//eps,ft[m],fk[m],fw[m])
  if not le.numel():
   ei=T.empty((0,),device=dev,dtype=T.int64)
   return(ei,ei,T.empty((0,),device=dev),ei,T.zeros((eloc,),device=dev,dtype=T.int64))
  o=T.argsort(le)
  sle=le[o]
  return(ts[o],ks[o],ws[o],sle,T.bincount(sle,minlength=eloc))
 def _gmm_bf16(a,wb,offs,cnts,tb=True):
  if a.is_cuda and hasattr(F,'grouped_mm')and(a.shape[-1]%16==0)and(wb.shape[1]%16==0)and(wb.shape[2]%16==0):
   return F.grouped_mm(a,wb.transpose(-1,-2)if tb else wb,offs=offs)
  ch,off=([],0)
  for le,c in enumerate(cnts.tolist()):
   if c:
    ch.append(F.linear(a[off:off+c],wb[le])if tb else a[off:off+c]@wb[le])
    off+=c
  return T.cat(ch,0)if ch else a.new_empty((0,wb.shape[1]if tb else wb.shape[2]))
 def _gmm(a,bq,offs,cnts,tb=True):
  wb=bq.to(BF16)
  out=_gmm_bf16(a,wb,offs,cnts,tb)
  del wb
  return out
 class FrozenFP8MoEEP(T.autograd.Function):
  @staticmethod
  def forward(ctx,x,rw,w13q,w13s,w2q,w2s,top_k,epr,eps):
   tp,tids=T.topk(T.softmax(F.linear(x.float(),rw.float()),-1),k=top_k,dim=-1)
   tw=tp/tp.sum(-1,keepdim=True)
   st,_,sw,sle,cnts=_disp(tids,tw,w13q.shape[0],epr,eps)
   out=T.zeros(x.shape,device=x.device,dtype=F32)
   if st.numel():
    offs=cnts.cumsum(0,dtype=T.int32)
    g,u=(_gmm(x.index_select(0,st),w13q,offs,cnts,True).float()*w13s.index_select(0,sle).unsqueeze(-1)).chunk(2,-1)
    ys=_gmm((F.silu(g)*u).to(BF16),w2q,offs,cnts,True).float()*w2s.index_select(0,sle).unsqueeze(-1)
    out.index_add_(0,st,ys*sw.unsqueeze(-1))
   _ar(out,eps)
   ctx.save_for_backward(x,rw,w13q,w13s,w2q,w2s,tw,tids)
   ctx.meta=(top_k,epr,eps)
   return out.to(x.dtype)
  @staticmethod
  def backward(ctx,go):
   x,rw,w13q,w13s,w2q,w2s,tw,tids=ctx.saved_tensors
   top_k,epr,eps=ctx.meta
   st,sk,sw,sle,cnts=_disp(tids,tw,w13q.shape[0],epr,eps)
   gxl,gtwl=(T.zeros(x.shape,device=x.device,dtype=F32),T.zeros((x.shape[0],top_k),device=x.device,dtype=F32))
   if st.numel():
    offs=cnts.cumsum(0,dtype=T.int32)
    gos,s13,s2=(go.index_select(0,st).float(),w13s.index_select(0,sle).unsqueeze(-1),w2s.index_select(0,sle).unsqueeze(-1))
    wb13=w13q.to(BF16)
    g,u=(_gmm_bf16(x.index_select(0,st),wb13,offs,cnts,True).float()*s13).chunk(2,-1)
    sig=T.sigmoid(g)
    sg=g*sig
    wb2=w2q.to(BF16)
    ys=_gmm_bf16((sg*u).to(BF16),wb2,offs,cnts,True).float()*s2
    gtwl[st,sk]=(gos*ys).sum(-1)
    ga=_gmm_bf16((gos*sw.unsqueeze(-1)*s2).to(BF16),wb2,offs,cnts,False).float()
    del wb2,ys
    ggu=(T.cat([ga*u*sig*(1.0+g*(1.0-sig)),ga*sg],-1)*s13).clamp(-60000.0,60000.0).to(BF16)
    gxl.index_add_(0,st,_gmm_bf16(ggu,wb13,offs,cnts,False).float())
    del wb13
   _ar(gxl,eps)
   _ar(gtwl,eps)
   pr=T.softmax(F.linear(x.float(),rw.float()),-1)
   gp=T.zeros_like(pr).scatter_(1,tids,(gtwl-(tw*gtwl).sum(-1,keepdim=True))/pr.gather(1,tids).sum(-1,keepdim=True).clamp(min=1e-06))
   dl=pr*(gp-(pr*gp).sum(-1,keepdim=True))
   return((gxl+dl@rw.float()).to(x.dtype),(dl.T@x.float()).to(rw.dtype)if ctx.needs_input_grad[1]else None,None,None,None,None,None,None,None)
 def _dlse(lg,tp):
  mg=_ar(lg.max(-1).values,tp,dist.ReduceOp.MAX)
  el=T.exp(lg-mg[:,None])
  sg=_ar(el.sum(-1),tp)
  return(mg+T.log(sg),el/sg[:,None])
 class ChunkedVocabCE(T.autograd.Function):
  @staticmethod
  def forward(ctx,h,lmw,tgts,vs,tp,csz,rh,klc,tw=None):
   N,vl=(h.shape[0],lmw.shape[0])
   twf=tw.float()if tw is not None else None
   inv_w=1.0/twf.sum().clamp(min=1e-12)if twf is not None else 1.0/max(1,N)
   tce,tkl,gh,wf,ukl=(T.zeros((),device=h.device),T.zeros((),device=h.device),T.empty_like(h),lmw.float(),rh is not None and klc>0)
   for st in range(0,N,csz):
    ed=min(N,st+csz)
    lg=F.linear(h[st:ed].float(),wf)
    lz,pr=_dlse(lg,tp)
    tc=tgts[st:ed]
    inr=(tc>=vs)&(tc<vs+vl)
    lt=(tc-vs).clamp(0,vl-1)
    tl=_ar(T.where(inr,lg.gather(1,lt[:,None]).squeeze(1),T.zeros_like(lz)),tp)
    wc=twf[st:ed]if twf is not None else None
    tce+=((lz-tl)*wc).sum()if wc is not None else(lz-tl).sum()
    if ukl:
     rlg=F.linear(rh[st:ed].float(),wf)
     rlz,rpr=_dlse(rlg,tp)
     klt=(rpr*(rlg-rlz[:,None]-(lg-lz[:,None]))).sum(-1)
     tkl+=_ar((klt*wc).sum()if wc is not None else klt.sum(),tp)
     dlg=(1.0+klc)*pr-klc*rpr
    else:
     dlg=pr
    if inr.any():
     rs=T.nonzero(inr,as_tuple=True)[0]
     dlg[rs,lt[rs]]-=1.0
    gh[st:ed]=_ar(dlg*(wc*inv_w)[:,None]@wf if wc is not None else dlg*inv_w@wf,tp).to(h.dtype)
   cem,klm=(tce*inv_w,tkl*inv_w)
   ctx.save_for_backward(gh)
   return(cem+(klc*klm if ukl else 0.0),cem.detach(),klm.detach())
  @staticmethod
  def backward(ctx,gl,_,__):
   gh,=ctx.saved_tensors
   return((gh.float()*gl.float()).to(gh.dtype),None,None,None,None,None,None,None,None)
 @dataclass
 class FrozenLayer:
  idx:int
  is_swa:bool
  is_moe:bool
  attn_scale:float
  ffn_scale:float
  an:Any
  aon:Any
  fn:Any
  fon:Any
  qkv:Any
  o:Any
  qn:Any
  kn:Any
  sk:Any
  dgu:Any=None
  ddn:Any=None
  rw:Any=None
  w13q:Any=None
  w13s:Any=None
  w2q:Any=None
  w2s:Any=None
 class AttnLoRA(nn.Module):
  def __init__(self,H,qf,ql,kvl,qs,r,alpha,idx,seed,dev,ne=0):
   super().__init__()
   self.scale=float(alpha)/float(r)
   a1,a2=(T.empty((r,H)),T.empty((r,qf)))
   nn.init.kaiming_uniform_(a1,a=math.sqrt(5),generator=T.Generator('cpu').manual_seed(seed+idx*2+17))
   nn.init.kaiming_uniform_(a2,a=math.sqrt(5),generator=T.Generator('cpu').manual_seed(seed+idx*2+18))
   self.qkv_A,self.qkv_B=(nn.Parameter(a1.to(dev)),nn.Parameter(T.zeros((ql+2*kvl,r),device=dev)))
   self.o_A,self.o_B=(nn.Parameter(a2[:,qs:qs+ql].contiguous().to(dev)),nn.Parameter(T.zeros((H,r),device=dev)))
   self.router_delta=nn.Parameter(T.zeros((ne,H),device=dev,dtype=F32))if ne>0 else None
 class Q1FastLoRAModel(nn.Module):
  def __init__(self,cfg,emb,fnm,lmw,fls,tpr,tps,mlen,r,alpha,seed,dev,skip_layers=None,train_router=False):
   super().__init__()
   self.cfg,self.emb,self.fnm,self.lmw,self.fls=(cfg,emb,fnm,lmw,fls)
   self.skip_layers,self.train_router=(set(skip_layers or()),bool(train_router))
   self.tpr,self.tps,self.r,self.alpha=(tpr,tps,r,float(alpha))
   self.nq,self.nkv=(cfg.num_attention_heads//tps,cfg.num_key_value_heads//tps)
   self.ql,self.kvl=(self.nq*cfg.head_dim,self.nkv*cfg.head_dim)
   self.qf,self.kvf,self.vs=(cfg.num_attention_heads*cfg.head_dim,cfg.num_key_value_heads*cfg.head_dim,tpr*(cfg.vocab_size//tps))
   self.cf,self.sf=rope_cache(mlen,cfg.rotary_dim,cfg.rope_theta,dev)
   self.cs,self.ss=rope_cache(mlen,cfg.rotary_dim,cfg.swa_rope_theta,dev)
   self.loras=nn.ModuleList([AttnLoRA(cfg.hidden_size,self.qf,self.ql,self.kvl,tpr*self.ql,r,alpha,fl.idx,seed,dev,cfg.num_experts if self.train_router and fl.is_moe and(fl.idx not in self.skip_layers)else 0)for fl in fls])
  def _lfwd(self,i,x,cf,sf,cs,ss,mf,ms,slens,ul):
   fl,lo,eps,D,S=(self.fls[i],self.loras[i],self.cfg.rms_norm_eps,self.cfg.head_dim,x.shape[0])
   xn=rms_norm(x,fl.an,eps)
   xm=_CopyMP.apply(xn,self.tps)
   qkv=F.linear(xm,fl.qkv)+(F.linear(F.linear(xm,lo.qkv_A.to(xm.dtype)),lo.qkv_B.to(xm.dtype))*lo.scale if ul else 0)
   q=rms_norm(qkv[:,:self.ql].view(S,self.nq,D),fl.qn,eps)
   k=rms_norm(qkv[:,self.ql:self.ql+self.kvl].view(S,self.nkv,D),fl.kn,eps)
   v=qkv[:,self.ql+self.kvl:].view(S,self.nkv,D)
   cl,sl=(cs,ss)if fl.is_swa else(cf,sf)
   ctx=sink_sdpa(apply_rope(q,cl,sl,self.cfg.rotary_dim),apply_rope(k,cl,sl,self.cfg.rotary_dim),v,fl.sk,ms if fl.is_swa else mf,slens)
   ol=F.linear(ctx,fl.o)+(F.linear(F.linear(ctx,lo.o_A.to(ctx.dtype)),lo.o_B.to(ctx.dtype))*lo.scale if ul else 0)
   h=((x if fl.idx==0 else xn).float()+rms_norm(_RedMP.apply(ol,self.tps),fl.aon,eps).float()*fl.attn_scale).to(BF16)
   fi=rms_norm(h,fl.fn,eps)
   if not fl.is_moe:
    gu=F.linear(_CopyMP.apply(fi,self.tps),fl.dgu)
    half=gu.shape[-1]//2
    fo=_RedMP.apply(F.linear((F.silu(gu[:,:half].float())*gu[:,half:].float()).to(BF16),fl.ddn),self.tps)
    return(h.float()+rms_norm(fo,fl.fon,eps).float()*fl.ffn_scale).to(BF16)
   rw=fl.rw.float()+lo.router_delta if ul and self.train_router and(lo.router_delta is not None)else fl.rw
   fo=FrozenFP8MoEEP.apply(fi,rw,fl.w13q,fl.w13s,fl.w2q,fl.w2s,self.cfg.num_experts_per_tok,self.tpr,self.tps)
   return(h.float()+fo.float()*fl.ffn_scale).to(BF16)
  def forward_hidden(self,ids,ul=True,ckpt_every=2,pos=None,slens=None):
   S,x=(ids.shape[0],F.embedding(ids,self.emb))
   slens=slens or[S]
   cf,sf,cs,ss=[(t[:S]if pos is None else t.index_select(0,pos)).unsqueeze(1)for t in(self.cf,self.sf,self.cs,self.ss)]
   mf,ms=sink_masks(slens,self.cfg.sliding_window,x.device)
   ce=int(ckpt_every)
   for i in range(len(self.fls)):
    if ul and self.fls[i].idx in self.skip_layers:
     continue
    if not(ul and T.is_grad_enabled()):
     with T.no_grad():
      x=self._lfwd(i,x,cf,sf,cs,ss,mf,ms,slens,False)
    elif ce>0 and i%ce==0:
     x=grad_ckpt(lambda xi,li=i:self._lfwd(li,xi,cf,sf,cs,ss,mf,ms,slens,True),x,use_reentrant=False)
    else:
     x=self._lfwd(i,x,cf,sf,cs,ss,mf,ms,slens,True)
   return rms_norm(x,self.fnm,self.cfg.rms_norm_eps)
  @T.no_grad()
  def precompute_ref_hidden(self,exs,indices,ref_pack,dev):
   bins,cache,nbytes=(ffd_pack_bins(exs,list(indices),ref_pack,random.Random(0)),{},0)
   for b in bins:
    pi,pl,pp,sl,nv,_=pack_batch([exs[i]for i in b])
    if not nv:
     continue
    inp,slbl=(T.tensor(pi,device=dev),T.tensor(pl,device=dev))
    pids=T.tensor(pp,device=dev)if len(sl)>1 else None
    h_all=self.forward_hidden(inp,ul=False,ckpt_every=0,pos=pids,slens=sl)
    off=0
    for idx,seg_len in zip(b,sl):
     seg_vp=T.nonzero(slbl[off:off+seg_len]!=-100,as_tuple=True)[0]
     seg_h=h_all[off:off+seg_len].index_select(0,seg_vp).detach().contiguous()
     cache[idx]=seg_h
     nbytes+=seg_h.numel()*seg_h.element_size()
     off+=seg_len
    del inp,slbl,pids,h_all
   return(cache,len(bins),nbytes)
  def save_lora_adapter(self,out_dir,meta=None):
   sd={}if self.tpr==0 else None
   for i,lo in enumerate(self.loras):
    pf=f'model.layers.{i}.self_attn'
    qa,qb,oa,ob=(t.detach().to(BF16).contiguous()for t in(lo.qkv_A,lo.qkv_B,lo.o_A,lo.o_B))
    if self.tps>1:
     gb,goa=([T.empty_like(qb)for _ in range(self.tps)],[T.empty_like(oa)for _ in range(self.tps)])
     dist.all_gather(gb,qb)
     dist.all_gather(goa,oa)
    else:
     gb,goa=([qb],[oa])
    if sd is not None:
     sd[f'{pf}.qkv_proj.lora_A'],sd[f'{pf}.o_proj.lora_B']=(qa.cpu(),ob.cpu())
     sd[f'{pf}.qkv_proj.lora_B']=T.cat([g[:self.ql]for g in gb]+[g[self.ql:self.ql+self.kvl]for g in gb]+[g[self.ql+self.kvl:]for g in gb],0).contiguous().cpu()
     sd[f'{pf}.o_proj.lora_A']=T.cat(goa,1).contiguous().cpu()
     if lo.router_delta is not None:
      sd[f'model.layers.{i}.mlp.router.weight_delta']=lo.router_delta.detach().to(BF16).contiguous().cpu()
   if sd is not None:
    os.makedirs(out_dir,exist_ok=True)
    ap,cp=(os.path.join(out_dir,'lora_adapter.safetensors'),os.path.join(out_dir,'lora_config.json'))
    at,ct=(f'{ap}.tmp.{os.getpid()}',f'{cp}.tmp.{os.getpid()}')
    lcfg={'r':int(self.r),'alpha':float(self.alpha),'target_modules':['qkv_proj','o_proj']+(['router']if self.train_router else[]),'train_router':bool(self.train_router),'num_lora_layers':len(self.loras),'q_dim':self.qf,'kv_dim':self.kvf,'hidden_size':self.cfg.hidden_size,'num_hidden_layers':len(self.fls),'qkv_layout':'q_k_v',**(meta or{})}
    try:
     save_file(sd,at)
     os.replace(at,ap)
     with open(ct,'w',encoding='utf-8')as f:
      json.dump(lcfg,f,indent=2)
      f.flush()
     os.replace(ct,cp)
    except BaseException:
     for p in(at,ct):
      try:
       os.unlink(p)
      except OSError:
       pass
     raise
    print(f'[LORA SAVE] {ap} ({os.path.getsize(ap)/1048576:.1f} MB)',flush=True)
   if self.tps>1:
    dist.barrier()
 def load_frozen_base(mdir,tpr,tps,dev,mlen):
  from q1_engine.weights import load_iquest_q1_fp8
  t0=time.perf_counter()
  with T.no_grad():
   inf=load_iquest_q1_fp8(mdir,tp_rank=tpr,tp_size=tps,device=dev,max_seq_len=mlen,moe_ep=tps==8,moe_w4=False,moe_w4_hybrid=False,lora_dir='')
   cfg=inf.cfg
   for lw in inf.layers:
    lw.qkv_proj=lw.o_proj=lw.dense_gate_up=lw.dense_down=None
   inf.comm=None
   T.cuda.empty_cache()
   wmap=json.load(open(os.path.join(mdir,'model.safetensors.index.json')))['weight_map']
   qp,kvp,dip=(cfg.num_attention_heads//tps*cfg.head_dim,cfg.num_key_value_heads//tps*cfg.head_dim,cfg.dense_intermediate_size//tps)
   qs,qe,kvs,kve,dis,die=(tpr*qp,(tpr+1)*qp,tpr*kvp,(tpr+1)*kvp,tpr*dip,(tpr+1)*dip)
   sl_spec={'self_attn.q_proj.weight':(0,qs,qe),'self_attn.k_proj.weight':(0,kvs,kve),'self_attn.v_proj.weight':(0,kvs,kve),'self_attn.o_proj.weight':(1,qs,qe),'mlp.gate_proj.weight':(0,dis,die),'mlp.up_proj.weight':(0,dis,die),'mlp.down_proj.weight':(1,dis,die)}
   s2k=defaultdict(list)
   for k,fn in wmap.items():
    if k.startswith('model.layers.')and'.'.join(k.split('.')[3:])in sl_spec:
     s2k[fn].append(k)
   def _rd(it):
    fn,ks=it
    out=[]
    with safe_open(os.path.join(mdir,fn),framework='pt',device='cpu')as f:
     for k in ks:
      ps=k.split('.')
      li,sub,sl=(int(ps[2]),'.'.join(ps[3:]),f.get_slice(k))
      ax,s0,s1=sl_spec[sub]
      out.append((li,sub,sl[s0:s1,:]if ax==0 else sl[:,s0:s1]))
    return out
   bf16=defaultdict(dict)
   items=sorted(s2k.items())
   with ThreadPoolExecutor(max_workers=min(4,max(1,len(items))))as ex:
    for b in ex.map(_rd,items):
     for li,sub,t in b:
      bf16[li][sub]=t.to(dev,dtype=BF16).contiguous()
   fls=[]
   for lw in inf.layers:
    d,mo=(bf16[lw.layer_idx],lw.moe)
    fls.append(FrozenLayer(lw.layer_idx,lw.is_swa,lw.is_moe,lw.attn_scale,lw.ffn_scale,lw.attention_norm,lw.attn_out_norm,lw.feed_forward_norm,lw.ffn_out_norm,T.cat([d.pop(f'self_attn.{p}_proj.weight')for p in('q','k','v')],0).contiguous(),d.pop('self_attn.o_proj.weight').contiguous(),lw.q_norm,lw.k_norm,lw.sink_k,T.cat([d.pop('mlp.gate_proj.weight'),d.pop('mlp.up_proj.weight')],0).contiguous()if'mlp.gate_proj.weight'in d else None,d.pop('mlp.down_proj.weight').contiguous()if'mlp.down_proj.weight'in d else None,*((mo.router_w,mo.w13_fp8,mo.w13_scale,mo.w2_fp8,mo.w2_scale)if mo else(None,)*5)))
   emb,fnm,lmw=(inf.embed_tokens,inf.final_norm,inf.lm_head_w)
   del inf,bf16
   gc.collect()
   T.cuda.empty_cache()
  if tpr==0:
   print(f'[TRAIN-H200 LOAD] {time.perf_counter()-t0:.1f}s VRAM={T.cuda.memory_allocated(dev)/1073741824:.1f}GiB',flush=True)
  return(cfg,emb,fnm,lmw,fls)
 def sync_and_clip(rep,sh,mnorm,tps,dev,fully_rep=None):
  frep=fully_rep or[]
  for p in rep:
   if p.grad is not None:
    _ar(p.grad,tps)
  for p in frep:
   if p.grad is not None and tps>1:
    _ar(p.grad,tps).div_(float(tps))
  sh_sq=_ar(sum((p.grad.float().pow(2).sum()for p in sh if p.grad is not None),T.zeros((),device=dev)),tps)
  rep_sq=sum((p.grad.float().pow(2).sum()for p in rep+frep if p.grad is not None),T.zeros((),device=dev))
  norm=float(T.sqrt(sh_sq+rep_sq).item())
  if mnorm>0 and norm>mnorm:
   c=mnorm/(norm+1e-06)
   for p in rep+frep+sh:
    if p.grad is not None:
     p.grad.mul_(c)
  return norm
def _open_jsonl(path):
 if path.endswith('.xz'):
  return lzma.open(path,'rt',encoding='utf-8')
 if path.endswith('.bz2'):
  return bz2.open(path,'rt',encoding='utf-8')
 if path.endswith('.gz'):
  return gzip.open(path,'rt',encoding='utf-8')
 return open(path,'r',encoding='utf-8')
def _parse_skip_layers(spec):
 out=set()
 for tok in(spec or'').split(','):
  tok=tok.strip()
  if tok:
   if'-'in tok:
    a,b=tok.split('-',1)
    out.update(range(int(a),int(b)+1))
   else:
    out.add(int(tok))
 if 0 in out:
  raise ValueError('--skip-layers cannot include layer 0')
 return sorted(out)
def load_examples(data_path,model_dir,max_seq_len,tp_rank):
 from q1_engine.tokenizer import IQuestTokenizer
 tok=IQuestTokenizer(model_dir)
 eos=tok.EOS_TOKEN_ID
 with _open_jsonl(data_path)as f:
  rows=[json.loads(ln)for ln in f if ln.strip()]
 exs,skip=([],0)
 for r in rows:
  pstr=str(r['prompt'])if'prompt'in r else f'<|iquest_user|>{r.get('p',r.get('problem',''))}\n\nPut your final answer as a single integer in \\boxed{{}}.<|iquest_end|><|iquest_assistant|><think>'
  pids=tok.encode(pstr)
  cids=[int(t)for t in r['completion_ids']]if r.get('completion_ids')else tok.encode(str(r.get('c',r.get('completion',''))))
  if not cids:
   continue
  if cids[-1]!=eos:
   cids.append(eos)
  ew=float(r.get('w',r.get('weight',1.0)))
  ids,lbl=(pids+cids,[-100]*len(pids)+cids)
  if ew<=0.0 or len(ids)>max_seq_len:
   skip+=1
   continue
  if len(ids)>=2 and any((y!=-100 for y in lbl[1:])):
   exs.append((ids,lbl,ew))
 if tp_rank==0:
  ws=[e[2]for e in exs]
  print(f'[DATA] {len(exs)}/{len(rows)} seqs (skipped={skip})'+(f' w=[{min(ws):.2g},{max(ws):.2g}]'if any((abs(w-1.0)>1e-09 for w in ws))else''),flush=True)
 if not exs:
  raise ValueError(f'No valid training examples in {data_path}')
 return exs
def main():
 ap=argparse.ArgumentParser()
 a=ap.add_argument
 a('--self-test',action='store_true')
 a('--r','--lora-rank',dest='r',type=int,default=16)
 a('--cache-ref-hidden',dest='cache_ref_hidden',action='store_true',default=True)
 a('--no-cache-ref-hidden',dest='cache_ref_hidden',action='store_false')
 for k in('--no-checkpoint','--train-router'):
  a(k,action='store_true')
 for k,v in(('--model','/root/IQuest-Q1'),('--data','/tmp/coldstart_lora/curated_concise.jsonl'),('--out-dir','/tmp/coldstart_lora'),('--skip-layers','')):
  a(k,default=v)
 for k,v in(('--epochs',2),('--max-steps',80),('--grad-accum',1),('--pack-max-tokens',6144),('--ref-pack-tokens',0),('--max-seq-len',8192),('--ce-chunk-size',512),('--ckpt-every',2),('--seed',42),('--log-every',5)):
  a(k,type=int,default=v)
 for k,v in(('--alpha',32.0),('--lr',2.5e-05),('--min-lr-ratio',0.1),('--weight-decay',0.01),('--warmup-ratio',0.1),('--kl-coef',0.05),('--max-grad-norm',1.0),('--router-lr',0.0),('--loraplus-ratio',1.0),('--time-budget',280.0)):
  a(k,type=float,default=v)
 args=ap.parse_args()
 if args.self_test:
  run_self_test()
  return
 if T is None:
  raise RuntimeError('PyTorch required for GPU training')
 t0=time.perf_counter()
 dist.init_process_group(backend=os.environ.get('Q1_TRAIN_DIST_BACKEND','nccl'))
 rank,world=(dist.get_rank(),dist.get_world_size())
 dev=T.device(f'cuda:{rank}')
 T.cuda.set_device(dev)
 T.manual_seed(args.seed)
 skip_layers=_parse_skip_layers(args.skip_layers)
 ckpt_every=0 if args.no_checkpoint else max(0,int(args.ckpt_every))
 cfg,emb,fnm,lmw,fls=load_frozen_base(args.model,rank,world,dev,args.max_seq_len)
 model=Q1FastLoRAModel(cfg,emb,fnm,lmw,fls,rank,world,args.max_seq_len,args.r,args.alpha,args.seed,dev,skip_layers=skip_layers,train_router=args.train_router)
 exs=load_examples(args.data,args.model,args.max_seq_len,rank)
 has_w=any((abs(e[2]-1.0)>1e-09 for e in exs))
 rep=[p for m in model.loras for p in(m.qkv_A,m.o_B)]
 sh=[p for m in model.loras for p in(m.qkv_B,m.o_A)]
 rtr=[m.router_delta for m in model.loras if m.router_delta is not None]
 eff_rlr=args.router_lr if args.router_lr>0.0 else args.lr
 lpa=[p for m in model.loras for p in(m.qkv_A,m.o_A)]
 lpb=[p for m in model.loras for p in(m.qkv_B,m.o_B)]
 blr=args.lr*max(1.0,float(args.loraplus_ratio))
 pgroups=[{'params':lpa,'lr':args.lr,'base_lr':args.lr},{'params':lpb,'lr':blr,'base_lr':blr}]+([{'params':rtr,'lr':eff_rlr,'base_lr':eff_rlr}]if rtr else[])
 opt=T.optim.AdamW(pgroups,betas=(0.9,0.95),weight_decay=args.weight_decay)
 ep_wins=[]
 for ep in range(args.epochs):
  rng,idxs=(random.Random(args.seed+ep),list(range(len(exs))))
  rng.shuffle(idxs)
  bins,ga=(ffd_pack_bins(exs,idxs,args.pack_max_tokens,rng),max(1,args.grad_accum))
  ep_wins.append([bins[i:i+ga]for i in range(0,len(bins),ga)])
 total_steps=min(sum((len(w)for w in ep_wins)),args.max_steps)if args.max_steps>0 else sum((len(w)for w in ep_wins))
 warmup=max(1,int(round(total_steps*args.warmup_ratio)))if total_steps>2 else 0
 ref_cache,rc_s=(None,0.0)
 if args.kl_coef>0 and args.cache_ref_hidden:
  tr0=time.perf_counter()
  used=sorted({i for wb in[w for ws in ep_wins for w in ws][:total_steps]for b in wb for i in b})
  rp=args.ref_pack_tokens or max(args.pack_max_tokens,12288)
  ref_cache,rbins,rbytes=model.precompute_ref_hidden(exs,used,rp,dev)
  T.cuda.empty_cache()
  rc_s=time.perf_counter()-tr0
  if rank==0:
   print(f'[REF-CACHE] {len(ref_cache)} seqs/{rbins} bins (pack={rp}) {rc_s:.1f}s cache={rbytes/1073741824:.2f}GiB vram={T.cuda.memory_allocated(dev)/1073741824:.1f}GiB',flush=True)
 if rank==0:
  rs=f' rlr={eff_rlr:.2e}'if rtr else''
  print(f'[TRAIN-V2] r={args.r} a={args.alpha:g} lr={args.lr:.2e}{rs} kl={args.kl_coef} rc={ref_cache is not None} ckpt={ckpt_every} pack={args.pack_max_tokens} steps={total_steps} skip={skip_layers} budget={args.time_budget:.0f}s',flush=True)
 step,bstop=(0,False)
 for ep,wins in enumerate(ep_wins):
  for wbins in wins:
   if args.max_steps>0 and step>=args.max_steps:
    break
   if args.time_budget>0:
    st_t=T.tensor([1 if time.perf_counter()-t0>=max(10.0,args.time_budget-15.0)else 0],device=dev,dtype=T.int32)
    if world>1:
     dist.broadcast(st_t,src=0)
    if int(st_t.item()):
     bstop=True
     break
   ts0=time.perf_counter()
   mbs=[(b,*pack_batch([exs[i]for i in b]))for b in wbins]
   tot_w=sum((sum(mb[6])for mb in mbs))if has_w else float(sum((mb[5]for mb in mbs)))
   if tot_w<=0.0:
    continue
   opt.zero_grad(set_to_none=True)
   al=ac=ak=0.0
   tseq=0
   for b,pi,pl,pp,sl,nv,tw in mbs:
    if not nv:
     continue
    inp,slbl=(T.tensor(pi,device=dev),T.tensor(pl,device=dev))
    pids=T.tensor(pp,device=dev)if len(sl)>1 else None
    vp=T.nonzero(slbl!=-100,as_tuple=True)[0]
    tseq+=inp.numel()
    ref_h=None
    if args.kl_coef>0:
     if ref_cache is not None:
      ref_h=ref_cache[b[0]]if len(b)==1 else T.cat([ref_cache[i]for i in b],0)
     else:
      with T.no_grad():
       ref_h=model.forward_hidden(inp,False,0,pids,sl)[vp].detach()
    hv=model.forward_hidden(inp,True,ckpt_every,pids,sl)[vp]
    tw_t=T.tensor(tw,device=dev,dtype=F32)if has_w else None
    loss,ce_v,kl_v=ChunkedVocabCE.apply(hv,model.lmw,slbl[vp],model.vs,world,args.ce_chunk_size,ref_h,args.kl_coef,tw_t)
    w=(sum(tw)if has_w else float(nv))/tot_w
    (loss*w).backward()
    al+=float(loss.detach())*w
    ac+=float(ce_v)*w
    ak+=float(kl_v)*w
    del hv,ref_h,tw_t,loss
   gn=sync_and_clip(rep,sh,args.max_grad_norm,world,dev,fully_rep=rtr)
   ok_t=T.tensor(1 if math.isfinite(gn)and math.isfinite(al)else 0,device=dev,dtype=T.int32)
   if world>1:
    dist.all_reduce(ok_t,op=dist.ReduceOp.MIN)
   mult=cosine_mult(step,warmup,total_steps,args.min_lr_ratio)
   clr=args.lr*mult
   if int(ok_t.item()):
    for pg in opt.param_groups:
     pg['lr']=pg['base_lr']*mult
    opt.step()
   else:
    opt.zero_grad(set_to_none=True)
   step+=1
   if rank==0 and(step%args.log_every==0 or step==1 or step==total_steps):
    print(f'[STEP {step:3d}/{total_steps:3d} ep={ep+1}] loss={al:.4f} ce={ac:.4f} kl={ak:.4f} gn={gn:.2f} lr={clr:.2e} | {tseq}t {time.perf_counter()-ts0:.2f}s vram={T.cuda.max_memory_allocated(dev)/1073741824:.1f}GiB',flush=True)
  if bstop or(args.max_steps>0 and step>=args.max_steps):
   break
 ref_cache=None
 wall=time.perf_counter()-t0
 model.save_lora_adapter(args.out_dir,{'num_examples':len(exs),'steps':step,'lr':args.lr,'router_lr':eff_rlr if rtr else 0.0,'kl_coef':args.kl_coef,'cache_ref_hidden':bool(args.kl_coef>0 and args.cache_ref_hidden),'ref_cache_s':round(rc_s,2),'ckpt_every':ckpt_every,'skip_layers':skip_layers,'stopped_by_budget':bstop,'wall_s':round(wall,2)})
 if rank==0:
  print(f'[TRAIN-V2 DONE] steps={step}/{total_steps} wall={wall:.1f}s ref_cache={rc_s:.1f}s budget_stop={bstop} -> {args.out_dir}',flush=True)
 dist.barrier()
 sys.stdout.flush()
 os._exit(0)
if __name__=='__main__':
 main()
