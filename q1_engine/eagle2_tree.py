from __future__ import annotations
import gc,os,queue,time
from typing import Any,Callable,Dict,List,Optional,Tuple
import torch,torch.distributed as dist
from.ext_loader import load_q1_ext
from.kernels.fp8_ops import fp8_linear_prequant
from.kernels.fused_cuda_ops import fused_mtp_prep_all_k,fused_qkv_norm_rope_store_kv
from.kv_cache import HybridFP8KVCache
from.tree_topologies import build_eagle2_topology
def load_tree_spec_ops(tp_rank:Optional[int]=None):
 return load_q1_ext(name="q1_tree_spec_ops_tp4",src_filename="tree_spec_ops_tp4.cu",extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a"],extra_ldflags=None,tp_rank=tp_rank)
class Eagle2TreeEngineB1:
 def __init__(self,model,mtp,tok,Q:int=7,n_draft_steps:int=5,include_r2_d3:bool=False,max_seq_len:int=65536,kv_pool_gib:float=4.0,async_pipeline:bool=True,tree_ops_mod:Any=None):
  self.model,self.mtp,self.tok=model,mtp,tok
  self.ops=tree_ops_mod if tree_ops_mod is not None else load_tree_spec_ops(tp_rank=getattr(model,"tp_rank",None))
  d=self.device=model.device
  self.Q,self.nd,self.max_seq_len=int(Q),int(n_draft_steps),int(max_seq_len)
  self.max_pos_limit=self.max_seq_len-self.Q-2
  self.async_pipeline=self.async_step=bool(async_pipeline)
  self.tree_preset,self.aux_overlap=None,False
  self.n_kv,self.H=model.n_kv_local,model.cfg.hidden_size
  tp=self.topo=build_eagle2_topology(self.nd,include_r2_d3=include_r2_d3);tp.validate(self.Q)
  self.smax,self.nc,self.MO,self.bb=tp.spine_max,tp.n_cand,tp.max_out,tp.branch_base
  kv=self.kv_cache=HybridFP8KVCache(model.cfg,n_kv_local=self.n_kv,max_num_seqs=3,max_seq_len=self.max_seq_len,device=d,include_mtp=True,mtp_window=mtp.cfg.sliding_window,kv_pool_gib=kv_pool_gib)
  self.hpool=torch.zeros((4,self.H),device=d,dtype=torch.bfloat16)
  self.kp=torch.tensor([l.k_cache.data_ptr()for l in kv.layers],device=d,dtype=torch.int64)
  self.vp=torch.tensor([l.v_cache.data_ptr()for l in kv.layers],device=d,dtype=torch.int64)
  self.ksp=torch.tensor([l.k_scale.data_ptr()for l in kv.layers],device=d,dtype=torch.int64)
  self.vsp=torch.tensor([l.v_scale.data_ptr()for l in kv.layers],device=d,dtype=torch.int64)
  self.swa=torch.tensor([1 if l.is_swa else 0 for l in kv.layers],device=d,dtype=torch.int32)
  self.cp=torch.tensor(tp.parents,device=d,dtype=torch.int32)
  self.cd=torch.tensor(tp.depths,device=d,dtype=torch.int32)
  self.d2hs=torch.cuda.Stream(device=d)
  self.sevs=[torch.cuda.Event(enable_timing=False)for _ in range(2)]
  self.devs=[torch.cuda.Event(enable_timing=False)for _ in range(2)]
  self.last_prefill_s=self.last_decode_s=0.0
  self.last_decode_tokens=self.last_branch_steps=0
  self._capture()
 def _z0(self)->None:
  lk=self.kv_cache.mtp_kv
  if lk is not None:
   lk.k_cache[0,0].zero_();lk.v_cache[0,0].zero_();lk.k_scale[0,0].fill_(1.0);lk.v_scale[0,0].fill_(1.0)
 def _capture(self)->None:
  d,Q,H,MO,MD,bb,kv=self.device,self.Q,self.H,self.MO,self.nd,self.bb,self.kv_cache
  mbps=kv.mtp_blocks_per_seq;ms=mbps*kv.block_size;bs=kv.block_size
  self.anc=torch.zeros((1,),device=d,dtype=torch.int64)
  self.bp=torch.zeros((1,),device=d,dtype=torch.int32)
  self.sids=torch.zeros((1,),device=d,dtype=torch.int32)
  self.pids=torch.zeros((1,),device=d,dtype=torch.int64)
  self.vm=torch.ones((1,),device=d,dtype=torch.bool)
  self.h_anc=torch.zeros((1,),dtype=torch.int64,pin_memory=True)
  self.h_bp=torch.zeros((1,),dtype=torch.int32,pin_memory=True)
  self.ops_buf=[torch.zeros((1,MO+2),device=d,dtype=torch.int32)for _ in range(2)]
  self.h_pk=[torch.zeros((1,MO+2),dtype=torch.int32,pin_memory=True)for _ in range(2)]
  self.np_pk=[p.numpy()for p in self.h_pk]
  ct=torch.zeros((1,self.nc),device=d,dtype=torch.int32);cs=torch.ones((1,self.nc),device=d,dtype=torch.float32)
  t64=torch.zeros((1,Q),device=d,dtype=torch.int64);t32=torch.zeros((1,Q),device=d,dtype=torch.int32)
  tpar=torch.zeros((1,Q),device=d,dtype=torch.int32);tdep=torch.zeros((1,Q),device=d,dtype=torch.int32);tmsk=torch.zeros((1,Q),device=d,dtype=torch.int32)
  vi=torch.empty((Q,),device=d,dtype=torch.int64);vp=torch.empty((Q,),device=d,dtype=torch.int32);vs=torch.empty((Q,),device=d,dtype=torch.int32)
  sf=torch.empty((Q,),device=d,dtype=torch.int32);ss=torch.empty((Q,),device=d,dtype=torch.int32);vbp=torch.empty((1,),device=d,dtype=torch.int32)
  an=torch.zeros((1,MO),device=d,dtype=torch.int32)
  rt=torch.empty((MD,),device=d,dtype=torch.int64);rh=torch.empty((MD,H),device=d,dtype=torch.bfloat16)
  rp=torch.empty((MD,),device=d,dtype=torch.int32);rs=torch.empty((MD,),device=d,dtype=torch.int32)
  arb=torch.zeros((1,3072),device=d,dtype=torch.bfloat16)
  s0=torch.tensor([0],device=d,dtype=torch.int32);s1=torch.tensor([1],device=d,dtype=torch.int32);s2=torch.tensor([2],device=d,dtype=torch.int32)
  s01=torch.tensor([0,1],device=d,dtype=torch.int32);s012=torch.tensor([0,1,2],device=d,dtype=torch.int32)
  o2=torch.tensor([0,ms],device=d,dtype=torch.int32);o3=torch.tensor([0,ms,2*ms],device=d,dtype=torch.int32)
  lk=kv.mtp_kv;km,vm_t=lk.k_cache.permute(0,2,1,3),lk.v_cache.permute(0,2,3,1);ksm,vsm=lk.k_scale.permute(0,2,1),lk.v_scale.permute(0,2,1)
  ops,mtp=self.ops,self.mtp
  def _mk(ob):
   def _fn():
    pa,la,sa,h0=fused_mtp_prep_all_k(self.bp,self.sids,self.pids,self.vm,self.hpool,MD,kv.mtp_ring_size,bs,mbps)
    ct[:,0]=self.anc.to(torch.int32);cs[:,0]=1.0
    h_0,i0,p0=mtp.forward_eagle2_top3_conf(self.anc,h0,pa[0],kv,sa[0],la[0],s0,ops,arb)
    ct[:,1]=i0[:,0];cs[:,1]=p0[:,0];ct[:,bb]=i0[:,1];cs[:,bb]=p0[:,1];ct[:,bb+1]=i0[:,2];cs[:,bb+1]=p0[:,2]
    ops.fused_mtp_tree_kv_fork(km,vm_t,ksm,vsm,s0,s1,mbps,self.n_kv)
    h_1,i1,p1=mtp.forward_eagle2_top3_conf(i0[0,:2].to(torch.int64),torch.cat([h_0,h_0],0),pa[1].expand(2).contiguous(),kv,sa[1].expand(2)+o2,la[1].expand(2).contiguous(),s01,ops,arb)
    u1,u2=p0[0,0],p0[0,1]
    ct[0,2]=i1[0,0];cs[0,2]=u1*p1[0,0];ct[0,bb+2]=i1[0,1];cs[0,bb+2]=u1*p1[0,1];ct[0,bb+3]=i1[0,2];cs[0,bb+3]=u1*p1[0,2]
    ct[0,bb+4]=i1[1,0];cs[0,bb+4]=u2*p1[1,0];ct[0,bb+5]=i1[1,1];cs[0,bb+5]=u2*p1[1,1]
    ops.fused_mtp_tree_kv_fork(km,vm_t,ksm,vsm,s0,s2,mbps,self.n_kv)
    h_2,i2,p2=mtp.forward_eagle2_top3_conf(torch.stack([i1[0,0],i1[1,0],i1[0,1]]).to(torch.int64),torch.cat([h_1[0:1],h_1[1:2],h_1[0:1]],0),pa[2].expand(3).contiguous(),kv,sa[2].expand(3)+o3,la[2].expand(3).contiguous(),s012,ops,arb)
    u3=cs[0,2]
    ct[0,3]=i2[0,0];cs[0,3]=u3*p2[0,0];ct[0,bb+6]=i2[0,1];cs[0,bb+6]=u3*p2[0,1]
    ct[0,bb+7]=i2[1,0];cs[0,bb+7]=cs[0,bb+4]*p2[1,0];ct[0,bb+8]=i2[2,0];cs[0,bb+8]=cs[0,bb+2]*p2[2,0]
    tk,hd=i2[0:1,0].to(torch.int64),h_2[0:1]
    for si in range(3,MD):
     hd,is_,ps_=mtp.forward_eagle2_top3_conf(tk,hd,pa[si],kv,sa[si],la[si],s0,ops,arb)
     ct[0,si+1]=is_[0,0];cs[0,si+1]=cs[0,si]*ps_[0,0]
     if si==3 and self.topo.include_r2_d3:ct[0,bb+9]=is_[0,1];cs[0,bb+9]=cs[0,si]*ps_[0,1]
     tk=is_[0:1,0].to(torch.int64)
    ops.fused_eagle2_select_tree(ct,cs,self.cp,self.cd,t64,t32,tpar,tdep,tmsk,self.smax)
    ops.fused_tree_verify_prep(t64,tdep,self.bp,self.sids,self.vm,kv.full_block_table,kv.swa_block_table,vi,vp,vs,sf,ss,vbp,bs,kv.swa_ring_size)
    vh=self.model.forward_hidden(vi,vp,kv,sf,ss,is_decode=False,q_seq_ids=vs,fixed_q_len=Q,seq_ids_b=self.sids,base_pos_b=vbp,return_normed=True,tree_mask=tmsk,tree_depth=tdep)
    pr=self.model.greedy_sample_from_normed(vh).view(1,Q);oh=vh.view(1,Q,H)
    ops.fused_tree_accept_pack(t32,tpar,pr,oh,self.pids,self.hpool,an,ob)
    ops.fused_tree_kv_compact_88L(self.kp,self.vp,self.ksp,self.vsp,self.swa,kv.full_block_table,kv.swa_block_table,self.bp,self.sids,self.vm,an,ob,self.n_kv,bs,kv.swa_ring_size)
    ops.fused_tree_mtp_refresh_gather(an,ob,oh,self.bp,self.sids,self.vm,rt,rh,rp,rs,kv.mtp_ring_size,bs,mbps)
    if not mtp.use_bf16 and mtp.kv_proj is not None:
     _,xf,xs=mtp._eh_norm_proj(rt,rh)
     kv_o=fp8_linear_prequant(xf,xs,mtp.kv_proj.weight,mtp.kv_proj.scale)
     _=fused_qkv_norm_rope_store_kv(kv_o,mtp.q_norm,mtp.k_norm,rp,mtp.cos_swa,mtp.sin_swa,lk.k_cache,lk.v_cache,lk.k_scale,lk.v_scale,rs,0,mtp.n_kv_local,mtp.cfg.rms_norm_eps)
    elif hasattr(mtp,"refresh_kv_only"):mtp.refresh_kv_only(rt,rh,rp,kv,rs)
    if self.async_pipeline:ops.fused_tree_advance_state(ob,self.anc,self.bp,MO,self.max_pos_limit,self.vm)
   return _fn
  self._keep=(ct,cs,t64,t32,tpar,tdep,tmsk,vi,vp,vs,sf,ss,vbp,an,rt,rh,rp,rs,arb,s0,s1,s2,s01,s012,o2,o3,km,vm_t,ksm,vsm)
  kv.ensure_full_blocks(0,256)
  try:
   fns=[_mk(self.ops_buf[0]),_mk(self.ops_buf[1])]
   s=torch.cuda.Stream(device=d);s.wait_stream(torch.cuda.current_stream(d))
   with torch.cuda.stream(s):
    for _ in range(2):self.bp.zero_();fns[0]()
   torch.cuda.current_stream(d).wait_stream(s);torch.cuda.synchronize(d)
   self.graphs=[]
   for gi in range(2 if self.async_pipeline else 1):
    self.bp.zero_();g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):fns[gi]()
    self.graphs.append(g)
   torch.cuda.synchronize(d)
  finally:
   kv.free_seq(0);self._z0()
 def _enq(self,slot:int)->None:
  self.graphs[slot].replay();self.sevs[slot].record();self.d2hs.wait_event(self.sevs[slot])
  with torch.cuda.stream(self.d2hs):
   self.h_pk[slot].copy_(self.ops_buf[slot],non_blocking=True);self.devs[slot].record()
 @torch.inference_mode()
 def generate_one(self,prompt_ids:List[int],max_new_tokens:int,stop_checker:Optional[Callable[[List[int]],Optional[str]]]=None)->Tuple[List[int],str,int,bool]:
  d,L,MO,eos,kv=self.device,len(prompt_ids),self.MO,self.tok.EOS_TOKEN_ID,self.kv_cache
  kv.free_seq(0);self._z0()
  cap=min(self.max_seq_len,L+min(max_new_tokens,512)+2*self.Q+32);kv.ensure_full_blocks(0,cap)
  t0=time.perf_counter()
  inp=torch.tensor(prompt_ids,device=d,dtype=torch.int64);pos=torch.arange(L,device=d,dtype=torch.int32);qs=torch.zeros((L,),device=d,dtype=torch.int32)
  ah=self.model.forward_hidden(inp,pos,kv,kv.compute_slot_mapping(qs,pos,is_swa=False),kv.compute_slot_mapping(qs,pos,is_swa=True),is_decode=False,q_seq_ids=qs,return_normed=True)
  lh=ah[-1:];ft=int(self.model.greedy_sample_from_normed(lh)[0].item());self.hpool[0].copy_(lh[0])
  si=max(1,L-self.mtp.cfg.sliding_window)
  if si<L:
   mi=torch.tensor(prompt_ids[si:L],device=d,dtype=torch.int64);mp=torch.arange(si,L,device=d,dtype=torch.int32);ms=torch.zeros((L-si,),device=d,dtype=torch.int32)
   _=self.mtp.forward_hidden(mi,ah[si-1:L-1],mp,kv,kv.compute_slot_mapping(ms,mp,is_swa=True,is_mtp=True),is_decode=False,q_seq_ids=ms)
  self.last_prefill_s=time.perf_counter()-t0
  out:List[int]=[];fr,ds,dt,bs,sl,hes="stop",0,0,0,L,False
  td0=time.perf_counter()
  def _eat(row)->bool:
   nonlocal fr,ds,dt,bs,sl,hes
   na=int(row[MO])
   if int(row[MO+1])>na:bs+=1
   al=na+1;ds+=1;dt+=al;sl+=al
   for j in range(al):
    w=int(row[j])
    if w==eos:fr="stop";return True
    out.append(w)
    if len(out)>=max_new_tokens or sl+self.Q+2>=self.max_seq_len:fr="length";return True
   if stop_checker is not None:
    st=stop_checker(out)
    if st:fr=st if isinstance(st,str)else"stop";hes=(fr=="stop");return True
   return False
  try:
   if ft!=eos:
    out.append(ft)
    if len(out)>=max_new_tokens or sl+self.Q+2>=self.max_seq_len:fr="length"
    elif stop_checker is not None and(s0:=stop_checker(out)):fr=s0 if isinstance(s0,str)else"stop";hes=(fr=="stop")
    elif self.async_pipeline:
     self.h_anc[0]=out[-1];self.h_bp[0]=sl
     self.anc.copy_(self.h_anc,non_blocking=True);self.bp.copy_(self.h_bp,non_blocking=True)
     c=0;self._enq(c)
     while True:
      if kv.dynamic_full_pool and sl+2*self.Q+32>cap:cap=min(self.max_seq_len,sl+1024);kv.ensure_full_blocks(0,cap)
      n=c^1;self._enq(n);self.devs[c].synchronize()
      if _eat(self.np_pk[c][0]):self.devs[n].synchronize();break
      c=n
    else:
     while len(out)<max_new_tokens:
      if kv.dynamic_full_pool and sl+self.Q+32>cap:cap=min(self.max_seq_len,sl+1024);kv.ensure_full_blocks(0,cap)
      self.h_anc[0]=out[-1];self.h_bp[0]=sl
      self.anc.copy_(self.h_anc,non_blocking=True);self.bp.copy_(self.h_bp,non_blocking=True)
      self.graphs[0].replay();self.h_pk[0].copy_(self.ops_buf[0])
      if _eat(self.np_pk[0][0]):break
  finally:
   kv.free_seq(0)
  self.last_decode_s=time.perf_counter()-td0;self.last_decode_tokens,self.last_branch_steps=dt,bs
  return out,fr,ds,hes
@torch.inference_mode()
def serve_loop_eagle2(engine:Eagle2TreeEngineB1,server:Any,rank:int,world_size:int,max_context:int,early_stop_boxed:bool,think_cap:int,boxed_re,rbrace_ids:frozenset[int],rep_fn,finalizer_cls,idle_hb_s:float=30.0)->None:
 ft=torch.zeros((1,),dtype=torch.int32);te=engine.tok.encode("</think>");te_id=te[0]if len(te)==1 else-1
 mc=int(os.environ.get("Q1_MAX_TOKENS_CAP","0"));ro=os.environ.get("Q1_REP_STOP","0")=="1"
 rw,rmr,rmt=int(os.environ.get("Q1_REP_WINDOW","64")),int(os.environ.get("Q1_REP_MIN_REPEATS","6")),int(os.environ.get("Q1_REP_MIN_TOKENS","2048"))
 fin=finalizer_cls(engine.tok,server)if rank==0 else None
 st={"completed_requests":0,"total_decode_steps":0,"total_seq_steps":0,"total_decode_tokens":0,"total_prefill_calls":0,"total_prefill_s":0.0,"total_decode_s":0.0,"bucket_steps":{"1":0},"dyn_k_counts":{},"suffix_steps":0,"suffix_tokens":0,"hybrid_suf_seqs":0,"hybrid_suf_tokens":0,"early_stop_boxed_count":0,"rep_stop_count":0,"recent_requests":[]}
 gco=gc.isenabled()
 if gco:gc.collect();gc.disable()
 try:
  while True:
   rm=rf=None
   if rank==0:
    try:it=server.pending.get(timeout=idle_hb_s)
    except queue.Empty:it=None
    if it is not None:
     rid,po,mt,fu=it;pids=po if isinstance(po,list)else engine.tok.encode(po)
     if not pids or len(pids)>=max_context:fu.set_exception(ValueError(f"Prompt token length {len(pids)} out of range [1, {max_context-1}]"))
     else:
      em=min(mt,max_context-len(pids))
      if mc>0:em=min(em,mc)
      rm=(rid,pids,em);rf=fu
    ft[0]=1 if rm is not None else 0
   if world_size>1:dist.broadcast(ft,src=0)
   if int(ft[0].item())==0:continue
   if world_size>1:bx=[rm]if rank==0 else[None];dist.broadcast_object_list(bx,src=0);rm=bx[0]
   rid,pids,em=rm;ste,pst,cl,hrep=False,0,0,False
   def _chk(oids:List[int])->Optional[str]:
    nonlocal ste,pst,cl,hrep
    ns=oids[cl:];cl=len(oids)
    if not ste:
     if te_id>=0 and te_id in ns and(not think_cap or len(oids)-len(ns)+ns.index(te_id)<think_cap):ste=True;pst=len(oids)-len(ns)+ns.index(te_id)+1
     elif think_cap and len(oids)>=think_cap:del oids[think_cap:];return"length"
    if early_stop_boxed and ste and pst<len(oids)and(not rbrace_ids or any(t in rbrace_ids for t in ns)):
     if boxed_re.search(engine.tok.decode(oids[pst:],skip_special_tokens=False))is not None:return"stop"
    if ro and rep_fn(oids,rmt,rw,rmr):hrep=True;return"length"
    return None
   t0=time.perf_counter()
   oids,fr,ns,hes=engine.generate_one(pids,em,stop_checker=_chk if(early_stop_boxed or think_cap or ro)else None)
   lat=max(1e-6,time.perf_counter()-t0)
   st["completed_requests"]+=1;st["total_prefill_calls"]+=1;st["total_prefill_s"]+=engine.last_prefill_s
   st["total_decode_s"]+=engine.last_decode_s;st["total_decode_steps"]+=ns;st["total_seq_steps"]+=ns
   st["total_decode_tokens"]+=engine.last_decode_tokens;st["bucket_steps"]["1"]+=ns
   if hes:st["early_stop_boxed_count"]+=1
   if hrep:st["rep_stop_count"]+=1
   if rank==0 and fin is not None:
    scp={k:(dict(v)if isinstance(v,dict)else v)for k,v in st.items()if k!="recent_requests"}
    fin.enqueue(rid,oids,len(pids),fr,lat,scp,rf)
 finally:
  if fin is not None:fin.close()
  if gco:gc.enable()
