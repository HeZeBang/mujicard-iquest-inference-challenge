from __future__ import annotations
import array,os,socket,tempfile
import torch,torch.distributed as dist
from.ext_loader import load_q1_ext
_P2P_MOD=None
_SB=-(1<<63)
_BF,_F32,_I32,_I64,_F8=torch.bfloat16,torch.float32,torch.int32,torch.int64,torch.float8_e4m3fn
def _get_p2p_module(tp_rank):
 global _P2P_MOD
 if _P2P_MOD is None:_P2P_MOD=load_q1_ext(name="q1_p2p_allreduce",src_filename="p2p_allreduce.cu",extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","--use_fast_math"],extra_ldflags=["-lcuda"],tp_rank=tp_rank)
 return _P2P_MOD
def _share_fd_via_unix_socket(tp_rank,tp_size,fd_to_send):
 meta,srv=[None],None
 if tp_rank==0:
  sp=os.path.join(tempfile.gettempdir(),f"q1_nvls_p{os.environ.get('MASTER_PORT','0')}_{os.getpid()}_{os.urandom(4).hex()}.sock")
  if os.path.exists(sp):os.unlink(sp)
  srv=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);srv.bind(sp);srv.listen(tp_size);meta[0]=sp
 dist.broadcast_object_list(meta,src=0);sp=meta[0]
 if tp_rank==0:
  try:
   for _ in range(tp_size-1):
    c,_=srv.accept()
    try:c.sendmsg([b"F"],[(socket.SOL_SOCKET,socket.SCM_RIGHTS,array.array("i",[fd_to_send]))]);c.recv(1)
    finally:c.close()
  finally:
   srv.close()
   try:os.unlink(sp)
   except OSError:pass
  return fd_to_send
 cli=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);cli.connect(sp)
 try:
  fds=array.array("i");_,anc,_,_=cli.recvmsg(1,socket.CMSG_SPACE(fds.itemsize))
  for lvl,typ,dat in anc:
   if lvl==socket.SOL_SOCKET and typ==socket.SCM_RIGHTS:fds.frombytes(dat[:len(dat)-(len(dat)%fds.itemsize)])
  cli.sendall(b"K")
  if len(fds)!=1:raise RuntimeError(f"Expected 1 FD, got {len(fds)}")
  return int(fds[0])
 finally:cli.close()
def _pdl_on():
 v=os.environ.get("Q1_PDL","")
 return v!="0"if v else os.environ.get("Q1_ENABLE_PDL","1")!="0"
def _cp(dst,src,T=None):
 if dst is not None:(dst[:T]if T is not None else dst).copy_(src);return dst
 return src
class P2PAllReducer:
 def __init__(self,tp_rank,tp_size,max_bytes=16*1024*1024,p2p_threshold_bytes=1800*1024):
  self.tp_rank,self.tp_size,self.max_bytes=tp_rank,tp_size,max_bytes
  self.p2p_threshold_bytes=min(max_bytes,p2p_threshold_bytes)
  self.nvls_enabled=self.nvls_direct_enabled=self.nvls_direct_f32_enabled=False
  self.nvls_direct_f32_slots=0;self._gpu_pg=self.ctx=None
  self.nvls_direct_f32_max_t=int(os.environ.get("Q1_NVLS_DIRECT_F32_MAX_T","32"))
  self.nvls_2shot_min_tokens=int(os.environ.get("Q1_NVLS_2SHOT_TOKENS","24"))
  self.nvls_2shot_min_tokens_direct=int(os.environ.get("Q1_NVLS_2SHOT_TOKENS_DIRECT",str(self.nvls_2shot_min_tokens)))
  h200=False
  try:
   if torch.cuda.is_available():h200=torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count>=100
  except Exception:pass
  self.nvls_blocks_1shot=int(os.environ.get("Q1_NVLS_BLOCKS_1SHOT","24"if h200 else"128"))
  self.nvls_blocks_2shot=int(os.environ.get("Q1_NVLS_BLOCKS_2SHOT","512"if h200 else"312"))
  if tp_size>1:
   self.ctx=_get_p2p_module(tp_rank).P2PAllReduceContext(tp_rank,tp_size,max_bytes)
   ah=[None]*tp_size;dist.all_gather_object(ah,self.ctx.get_ipc_handles());dist.barrier();self.ctx.open_peer_handles(ah);dist.barrier()
   ao=[None]*tp_size;dist.all_gather_object(ao,(os.environ.get("Q1_DISABLE_NVLS","0")!="1")and bool(self.ctx.nvls_is_supported()))
   if all(ao):
    try:self._init_nvls()
    except Exception as exc:
     if tp_rank==0:print(f"[COMM] WARN: NVLS init failed ({exc}), fallback P2P+NCCL",flush=True)
     self.nvls_enabled=False
   if not self.nvls_enabled and dist.is_initialized()and dist.get_backend()!="nccl":
    os.environ.setdefault("NCCL_NVLS_ENABLE","0");self._gpu_pg=dist.new_group(backend="nccl")
    cd=torch.cuda.current_device();dist.all_reduce(torch.zeros((1,),device=f"cuda:{cd}",dtype=_F32),group=self._gpu_pg);torch.cuda.synchronize(cd)
   if tp_rank==0:
    if self.nvls_enabled:print(f"[COMM] NVLS (TP={tp_size}, slot={self.ctx.nvls_get_slot_bytes()>>20}MB, 1S<{self.nvls_2shot_min_tokens}t/{self.nvls_blocks_1shot}CTA, 2S>={self.nvls_2shot_min_tokens}t/{self.nvls_blocks_2shot}CTA, DirectF32={'ON'if self.nvls_direct_f32_enabled else'OFF'}({self.nvls_direct_f32_slots}x{self.ctx.nvls_get_direct_f32_max_t()}T), PDL={'ON'if _pdl_on()else'OFF'}, L2PF={os.environ.get('Q1_AR_L2_PREFETCH','2')})",flush=True)
    else:print(f"[COMM] Hybrid NVLink (TP={tp_size}, P2P<={self.p2p_threshold_bytes>>10}KB)",flush=True)
 def _init_nvls(self):
  meta,fd=[0,0],-1
  if self.tp_rank==0:fd=int(self.ctx.nvls_create_and_export_fd());meta=[int(self.ctx.nvls_get_total_bytes()),int(self.ctx.nvls_get_slot_bytes())]
  dist.broadcast_object_list(meta,src=0);rx=_share_fd_via_unix_socket(self.tp_rank,self.tp_size,fd)
  try:
   if self.tp_rank!=0:self.ctx.nvls_import_fd_and_add_device(rx,meta[0],meta[1])
  finally:
   if rx>=0:os.close(rx)
  dist.barrier();self.ctx.nvls_bind_and_map(self.nvls_blocks_1shot,self.nvls_blocks_2shot);dist.barrier()
  self.nvls_enabled=bool(self.ctx.has_nvls())
  self.nvls_direct_enabled=bool(self.nvls_enabled and os.environ.get("Q1_NVLS_DIRECT","1")=="1")
  self.nvls_direct_f32_enabled=bool(self.nvls_enabled and os.environ.get("Q1_NVLS_DIRECT_F32","1")=="1")
  self.nvls_direct_f32_slots=int(self.ctx.nvls_get_direct_f32_slots())if self.nvls_enabled else 0
  if self.nvls_enabled:
   self.ctx.nvls_set_pdl(_pdl_on())
   if os.environ.get("Q1_NVLS_CS_F32","0")=="1":self.ctx.nvls_set_cs_f32(True)
 def _g(self,x):o=[torch.empty_like(x)for _ in range(self.tp_size)];dist.all_gather(o,x,group=self._gpu_pg);return o
 def _ms(self,am,as_,gm):
  gs=torch.zeros_like(gm,dtype=_F32);z=torch.zeros_like(gs)
  for r in range(self.tp_size):gs=gs+torch.where(as_[r]>0.0,as_[r]*torch.exp(am[r]-gm),z)
  return gs
 def _use_2shot(self,num_tokens):return num_tokens>=self.nvls_2shot_min_tokens
 def _use_2shot_direct(self,num_tokens):return num_tokens>=self.nvls_2shot_min_tokens_direct
 def _can_nvls_h3072(self,x,allow_f32=False):return self.nvls_enabled and self.ctx is not None and(x.dtype==_BF or(allow_f32 and x.dtype==_F32))and x.is_contiguous()and x.dim()==2 and x.size(1)==3072 and(x.numel()*2)<=self.ctx.nvls_get_slot_bytes()
 def can_nvls_f32_h3072(self,num_tokens):return self.tp_size>1 and self.nvls_enabled and self.ctx is not None and(num_tokens*6144)<=self.ctx.nvls_get_slot_bytes()
 def distributed_argmax_f32(self,local_logits,vocab_start):
  if self.tp_size==1:return(local_logits.argmax(-1)+vocab_start).to(_I32)
  if self.nvls_enabled and self.ctx is not None and local_logits.dtype==_F32 and local_logits.is_contiguous()and local_logits.dim()==2 and 0<local_logits.size(0)<=4096:
   o=torch.empty((local_logits.size(0),),device=local_logits.device,dtype=_I32);self.ctx.nvls_argmax_f32(local_logits,int(vocab_start),o);return o
  lm,li=local_logits.max(-1);sm,si=torch.stack(self._g(lm),0),torch.stack(self._g(li+vocab_start),0)
  return si.gather(0,sm.argmax(0).unsqueeze(0)).squeeze(0).to(_I32)
 def distributed_argmax_packed_u64(self,packed_u64,out_tok=None):
  if self.tp_size==1:return _cp(out_tok,((~packed_u64)&0xFFFFFFFF).to(_I32))
  if self.nvls_enabled and self.ctx is not None and packed_u64.dtype==_I64 and packed_u64.is_contiguous()and packed_u64.dim()==1 and 0<packed_u64.size(0)<=4096:
   if out_tok is None:out_tok=torch.empty((packed_u64.size(0),),device=packed_u64.device,dtype=_I32)
   self.ctx.nvls_argmax_packed_u64(packed_u64,out_tok);return out_tok
  st=torch.stack(self._g(packed_u64.contiguous().view(-1)),0);win=(st^_SB).max(0).values^_SB
  return _cp(out_tok,((~win)&0xFFFFFFFF).to(_I32))
 def reduce_packed_argmax_u64(self,packed_u64,out_tok=None):return self.distributed_argmax_packed_u64(packed_u64,out_tok=out_tok)
 def reduce_packed_argmax_u64_conf(self,packed_u64,local_max,local_sumexp,out_tok=None,out_p1=None):
  T=int(packed_u64.numel())
  if self.tp_size==1:
   s=local_sumexp.view(-1).float()
   return _cp(out_tok,((~packed_u64.view(-1))&0xFFFFFFFF).to(_I32),T),_cp(out_p1,torch.where(s>0.0,1.0/s,torch.zeros_like(s)),T)
  if self.nvls_enabled and self.ctx is not None and packed_u64.dtype==_I64 and local_max.dtype==_F32 and local_sumexp.dtype==_F32 and packed_u64.is_contiguous()and local_max.is_contiguous()and local_sumexp.is_contiguous()and 0<T<=16:
   if out_tok is None:out_tok=torch.empty((T,),device=packed_u64.device,dtype=_I32)
   if out_p1 is None:out_p1=torch.empty((T,),device=packed_u64.device,dtype=_F32)
   self.ctx.nvls_reduce_packed_argmax_u64_conf(packed_u64,local_max,local_sumexp,out_tok,out_p1);return out_tok,out_p1
  ap,am,as_=self._g(packed_u64.contiguous().view(-1)),self._g(local_max.contiguous().view(-1).float()),self._g(local_sumexp.contiguous().view(-1).float())
  win=(torch.stack(ap,0)^_SB).max(0).values^_SB;gs=self._ms(am,as_,torch.stack(am,0).max(0).values)
  return _cp(out_tok,((~win)&0xFFFFFFFF).to(_I32),T),_cp(out_p1,torch.where(gs>0.0,1.0/gs,torch.zeros_like(gs)),T)
 def reduce_top3_conf(self,local_ids,local_vals,local_sumexp,out_ids=None,out_probs=None):
  T=int(local_ids.size(0))
  if self.tp_size==1:
   s=local_sumexp.view(T,1).float();pr=torch.where(s>0.0,torch.exp(local_vals.float()-local_vals[:,:1].float())/s,torch.zeros_like(local_vals,dtype=_F32))
   return _cp(out_ids,local_ids.to(_I32),T),_cp(out_probs,pr,T)
  if self.nvls_enabled and self.ctx is not None and local_ids.dim()==2 and local_ids.size(1)==3 and local_vals.dim()==2 and local_vals.size(1)==3 and local_ids.dtype==_I32 and local_vals.dtype==_F32 and local_sumexp.dtype==_F32 and local_ids.is_contiguous()and local_vals.is_contiguous()and local_sumexp.is_contiguous()and 0<T<=16:
   if out_ids is None:out_ids=torch.empty((T,3),device=local_ids.device,dtype=_I32)
   if out_probs is None:out_probs=torch.empty((T,3),device=local_ids.device,dtype=_F32)
   self.ctx.nvls_reduce_top3_conf(local_ids,local_vals,local_sumexp,out_ids,out_probs);return out_ids,out_probs
  ai,av,as_=self._g(local_ids.contiguous().to(_I32)),self._g(local_vals.contiguous().float()),self._g(local_sumexp.contiguous().view(T).float())
  cv,ci=torch.cat(av,-1),torch.cat(ai,-1);ou=(cv+0.0).view(_I32).to(_I64)&0xFFFFFFFF
  pk=((torch.where((ou&0x80000000)!=0,(~ou)&0xFFFFFFFF,ou|0x80000000)<<32)|((~ci.to(_I64))&0xFFFFFFFF))^_SB
  _,tp=torch.topk(pk,3,dim=-1);tv,ids=cv.gather(-1,tp),ci.gather(-1,tp).to(_I32)
  gm=tv[:,0];gs=self._ms([v[:,0]for v in av],as_,gm);is_=torch.where(gs>0.0,1.0/gs,torch.zeros_like(gs)).unsqueeze(-1)
  pr=torch.where(tv>-1e30,torch.exp(tv-gm.unsqueeze(-1))*is_,torch.zeros_like(tv))
  return _cp(out_ids,ids,T),_cp(out_probs,pr,T)
 def distributed_argmax_bf16(self,local_logits,vocab_start,valid_v=0,out_tok=None):
  if self.tp_size==1:return _cp(out_tok,((local_logits[:,:valid_v]if 0<valid_v<local_logits.size(1)else local_logits).argmax(-1)+vocab_start).to(_I32))
  if self.nvls_enabled and self.ctx is not None and local_logits.dtype==_BF and local_logits.is_contiguous()and local_logits.dim()==2 and 0<local_logits.size(0)<=4096:
   if out_tok is None:out_tok=torch.empty((local_logits.size(0),),device=local_logits.device,dtype=_I32)
   self.ctx.nvls_argmax_bf16(local_logits,int(vocab_start),int(valid_v),out_tok);return out_tok
  lm,li=(local_logits[:,:valid_v]if 0<valid_v<local_logits.size(1)else local_logits).float().max(-1)
  sm,si=torch.stack(self._g(lm),0),torch.stack(self._g(li+vocab_start),0)
  return _cp(out_tok,si.gather(0,sm.argmax(0).unsqueeze(0)).squeeze(0).to(_I32))
 def distributed_argmax_bf16_conf(self,local_logits,vocab_start,valid_v=0,out_tok=None,out_p1=None):
  vf=(local_logits[:,:valid_v]if 0<valid_v<local_logits.size(1)else local_logits).float()
  lm,li=vf.max(-1);ls=torch.exp(vf-lm.unsqueeze(-1)).sum(-1);gi=(li+vocab_start).to(_I32)
  if self.tp_size==1:return _cp(out_tok,gi),_cp(out_p1,(1.0/ls).to(_F32))
  if self.nvls_enabled and self.ctx is not None and 0<vf.size(0)<=16:
   ou=(lm+0.0).contiguous().view(_I32).to(_I64)&0xFFFFFFFF
   pk=((torch.where((ou&0x80000000)!=0,(~ou)&0xFFFFFFFF,ou|0x80000000)<<32)|((~gi.to(_I64))&0xFFFFFFFF)).contiguous()
   return self.reduce_packed_argmax_u64_conf(pk,lm.contiguous(),ls.contiguous(),out_tok=out_tok,out_p1=out_p1)
  am,as_,ai=self._g(lm),self._g(ls),self._g(gi);sm,si=torch.stack(am,0),torch.stack(ai,0)
  return _cp(out_tok,si.gather(0,sm.argmax(0).unsqueeze(0)).squeeze(0).to(_I32)),_cp(out_p1,1.0/self._ms(am,as_,sm.max(0).values))
 def distributed_top3_bf16_conf(self,local_logits,vocab_start,valid_v=0,out_ids=None,out_probs=None):
  vf=(local_logits[:,:valid_v]if 0<valid_v<local_logits.size(1)else local_logits).float()
  lv,li=torch.topk(vf,3,dim=-1);ls=torch.exp(vf-lv[:,:1]).sum(-1);gi=(li+vocab_start).to(_I32)
  return self.reduce_top3_conf(gi,lv.contiguous(),ls.contiguous(),out_ids=out_ids,out_probs=out_probs)
 def can_nvls_direct_h3072(self,num_tokens):return self.tp_size>1 and self.nvls_direct_enabled and self.ctx is not None and num_tokens>0 and(num_tokens*6144)<=self.ctx.nvls_get_slot_bytes()
 def get_nvls_direct_in_buf(self,num_tokens,slot_id=0):return self.ctx.nvls_get_direct_in_tensor(int(num_tokens),int(slot_id))if self.can_nvls_direct_h3072(num_tokens)else None
 def can_nvls_direct_f32_h3072(self,num_tokens,slot_id=0):return self.tp_size>1 and self.nvls_direct_f32_enabled and self.ctx is not None and 0<=slot_id<self.nvls_direct_f32_slots and 0<num_tokens<=min(self.nvls_direct_f32_max_t,self.ctx.nvls_get_direct_f32_max_t())and num_tokens<min(self.nvls_2shot_min_tokens,self.nvls_2shot_min_tokens_direct)
 def get_nvls_direct_f32_buf(self,num_tokens,slot_id=0):return self.ctx.nvls_get_direct_f32_tensor(int(num_tokens),int(slot_id))if self.can_nvls_direct_f32_h3072(num_tokens,slot_id=slot_id)else None
 def zero_nvls_direct_f32_slot(self,slot_id,num_tokens=0):
  if self.nvls_enabled and self.ctx is not None:self.ctx.nvls_zero_direct_f32_slot(int(slot_id),int(num_tokens))
 def zero_nvls_direct_f32_slots(self,num_slots=0):
  if self.nvls_enabled and self.ctx is not None:self.ctx.nvls_zero_direct_f32_slots(int(num_slots))
 def _pa_bufs(self,T,H,d,sa,sb,sf):
  return(None if sa else torch.empty((T,H),device=d,dtype=_BF),None if sb else torch.empty((T,H),device=d,dtype=_BF),None if sf else torch.empty((T,H),device=d,dtype=_F8),None if sf else torch.empty((T,1),device=d,dtype=_F32))
 def all_reduce_direct_post_attn_norm_quant(self,num_tokens,direct_slot,attn_res,attn_out_norm_w,ffn_norm_w,attn_scale,eps,zero_f32_slot=-1,prefetch_tensor=None,skip_bf16_a=False,skip_bf16_b=False,skip_fp8=False):
  T=int(num_tokens);ho,fb,f8,fs=self._pa_bufs(T,3072,attn_res.device,skip_bf16_a,skip_bf16_b,skip_fp8)
  self.ctx.nvls_all_reduce_direct_post_attn_norm_quant(T,int(direct_slot),attn_res,attn_out_norm_w,ffn_norm_w,ho,fb,f8,fs,float(attn_scale),float(eps),self._use_2shot_direct(T),int(zero_f32_slot),prefetch_tensor);return ho,fb,f8,fs
 def all_reduce_direct_f32_post_attn_norm_quant(self,num_tokens,direct_slot,attn_res,attn_out_norm_w,ffn_norm_w,attn_scale,eps,zero_f32_slot=-1,prefetch_tensor=None,skip_bf16_a=False,skip_bf16_b=False,skip_fp8=False):
  T=int(num_tokens);ho,fb,f8,fs=self._pa_bufs(T,3072,attn_res.device,skip_bf16_a,skip_bf16_b,skip_fp8)
  self.ctx.nvls_all_reduce_direct_f32_post_attn_norm_quant(T,int(direct_slot),attn_res,attn_out_norm_w,ffn_norm_w,ho,fb,f8,fs,float(attn_scale),float(eps),int(zero_f32_slot),prefetch_tensor);return ho,fb,f8,fs
 def all_reduce_direct_f32_mtp_post_moe_norm_quant(self,num_tokens,direct_slot,h_res,ffn_out_norm_w,final_norm_w,ffn_scale,eps,zero_f32_slot=-1,prefetch_tensor=None,skip_fp8=False):
  return self.all_reduce_direct_f32_post_attn_norm_quant(num_tokens,direct_slot,h_res,ffn_out_norm_w,final_norm_w,ffn_scale,eps,zero_f32_slot,prefetch_tensor,True,False,skip_fp8)[1:]
 def all_reduce_direct_f32_post_moe_norm_quant(self,num_tokens,direct_slot,h_res,next_attn_norm_w,ffn_scale,eps,zero_f32_slot=-1,prefetch_tensor=None):
  T,d=int(num_tokens),h_res.device
  xn,f8,xs=torch.empty((T,3072),device=d,dtype=_BF),torch.empty((T,3072),device=d,dtype=_F8),torch.empty((T,1),device=d,dtype=_F32)
  self.ctx.nvls_all_reduce_direct_f32_post_moe_norm_quant(T,int(direct_slot),h_res,next_attn_norm_w,xn,f8,xs,float(ffn_scale),float(eps),int(zero_f32_slot),prefetch_tensor);return xn,f8,xs
 def all_reduce_direct_f32_post_moe_norm(self,num_tokens,direct_slot,h_res,final_norm_w,ffn_scale,eps,zero_f32_slot=-1,prefetch_tensor=None):
  T=int(num_tokens);o=torch.empty((T,3072),device=h_res.device,dtype=_BF)
  self.ctx.nvls_all_reduce_direct_f32_post_moe_norm(T,int(direct_slot),h_res,final_norm_w,o,float(ffn_scale),float(eps),int(zero_f32_slot),prefetch_tensor);return o
 def all_reduce_direct_f32_residual_scale(self,num_tokens,direct_slot,residual,scale,zero_f32_slot=-1,prefetch_tensor=None):
  o=torch.empty_like(residual);self.ctx.nvls_all_reduce_direct_f32_residual_scale(int(num_tokens),int(direct_slot),residual,o,float(scale),int(zero_f32_slot),prefetch_tensor);return o
 def uses_p2p(self,x):return self._can_nvls_h3072(x)or(self.tp_size>1 and self.ctx is not None and x.dtype==_BF and x.is_contiguous()and x.numel()%8==0 and x.nbytes<=self.p2p_threshold_bytes)
 def all_reduce(self,x):
  if self.tp_size<=1:return x
  if self._can_nvls_h3072(x):o=torch.empty_like(x);self.ctx.nvls_all_reduce_bf16(x,o,self._use_2shot(x.size(0)));return o
  if self.nvls_enabled and self.ctx is not None and x.dtype==_BF and x.is_contiguous()and x.dim()==2 and x.size(1)==3072:
   mt,o=max(1,self.ctx.nvls_get_slot_bytes()//6144),torch.empty_like(x)
   for s in range(0,x.size(0),mt):e=min(x.size(0),s+mt);self.ctx.nvls_all_reduce_bf16(x[s:e],o[s:e],self._use_2shot(e-s))
   return o
  dist.all_reduce(x,op=dist.ReduceOp.SUM,group=self._gpu_pg);return x
 def all_reduce_residual_scale(self,x,residual,scale):
  from.kernels.norm_rope import residual_add_scale
  if self.tp_size<=1:return residual_add_scale(residual,x,scale)
  if self._can_nvls_h3072(x,allow_f32=True)and residual.dtype==_BF and residual.is_contiguous():
   o=torch.empty_like(residual);self.ctx.nvls_all_reduce_residual_scale_bf16(x,residual,o,float(scale),self._use_2shot(x.size(0)));return o
  if self.nvls_enabled and self.ctx is not None and x.dtype in(_BF,_F32)and residual.dtype==_BF and x.is_contiguous()and residual.is_contiguous()and x.dim()==2 and x.size(1)==3072:
   mt,o=max(1,self.ctx.nvls_get_slot_bytes()//6144),torch.empty_like(residual)
   for s in range(0,x.size(0),mt):e=min(x.size(0),s+mt);self.ctx.nvls_all_reduce_residual_scale_bf16(x[s:e],residual[s:e],o[s:e],float(scale),self._use_2shot(e-s))
   return o
  if x.dtype==_F32:x=x.to(_BF)
  dist.all_reduce(x,op=dist.ReduceOp.SUM,group=self._gpu_pg);return residual_add_scale(residual,x,scale)
 def all_reduce_post_attn_norm_quant(self,attn_out,attn_res,attn_out_norm_w,ffn_norm_w,attn_scale,eps,zero_f32_slot=-1,prefetch_tensor=None,skip_bf16_a=False,skip_bf16_b=False,skip_fp8=False):
  from.kernels.norm_rope import post_attn_fused_norm_quant_fp8
  if self.tp_size>1 and self._can_nvls_h3072(attn_out,allow_f32=True)and attn_res.dtype==_BF and attn_res.is_contiguous():
   T,H=attn_out.shape;ho,fb,f8,fs=self._pa_bufs(T,H,attn_out.device,skip_bf16_a,skip_bf16_b,skip_fp8)
   self.ctx.nvls_all_reduce_post_attn_norm_quant(attn_out,attn_res,attn_out_norm_w,ffn_norm_w,ho,fb,f8,fs,float(attn_scale),float(eps),self._use_2shot(T),int(zero_f32_slot),prefetch_tensor);return ho,fb,f8,fs
  if attn_out.dtype==_F32:attn_out=attn_out.to(_BF)
  return post_attn_fused_norm_quant_fp8(attn_res,self.all_reduce(attn_out),attn_out_norm_w,ffn_norm_w,attn_scale=attn_scale,eps=eps)
 def all_reduce_post_moe_norm_quant(self,ffn_out,h_res,next_attn_norm_w,ffn_scale,eps,prefetch_tensor=None):
  from.kernels.norm_rope import residual_add_scale_rmsnorm_quant_fp8
  if self.tp_size>1 and self._can_nvls_h3072(ffn_out,allow_f32=True)and h_res.dtype==_BF and h_res.is_contiguous():
   T,H=ffn_out.shape;d=ffn_out.device
   xn,f8,xs=torch.empty((T,H),device=d,dtype=_BF),torch.empty((T,H),device=d,dtype=_F8),torch.empty((T,1),device=d,dtype=_F32)
   self.ctx.nvls_all_reduce_post_moe_norm_quant(ffn_out,h_res,next_attn_norm_w,xn,f8,xs,float(ffn_scale),float(eps),self._use_2shot(T),prefetch_tensor);return xn,f8,xs
  if ffn_out.dtype==_F32:ffn_out=ffn_out.to(_BF)
  return residual_add_scale_rmsnorm_quant_fp8(h_res,self.all_reduce(ffn_out),next_attn_norm_w,scale=ffn_scale,eps=eps)
 def all_reduce_post_moe_norm(self,ffn_out,h_res,final_norm_w,ffn_scale,eps,prefetch_tensor=None):
  from.kernels.norm_rope import residual_add_scale,rmsnorm
  if self.tp_size>1 and self._can_nvls_h3072(ffn_out,allow_f32=True)and h_res.dtype==_BF and h_res.is_contiguous():
   T,H=ffn_out.shape;o=torch.empty((T,H),device=ffn_out.device,dtype=_BF)
   self.ctx.nvls_all_reduce_post_moe_norm(ffn_out,h_res,final_norm_w,o,float(ffn_scale),float(eps),self._use_2shot(T),prefetch_tensor);return o
  if ffn_out.dtype==_F32:ffn_out=ffn_out.to(_BF)
  return rmsnorm(residual_add_scale(h_res,self.all_reduce(ffn_out),ffn_scale),final_norm_w,eps)
class P2PWeightExchanger:
 def __init__(self,tp_rank,tp_size,device,cap_bytes=2_450_000_000):
  self.tp_rank,self.tp_size,self.device,self._closed=tp_rank,tp_size,device,False
  self._xchg=_get_p2p_module(tp_rank).P2PWeightExchange(tp_rank,tp_size,int(cap_bytes))
  ah=[None]*tp_size;dist.all_gather_object(ah,self._xchg.get_ipc_handle());dist.barrier();self._xchg.open_peer_handles(ah);dist.barrier()
 def staging_tensor(self):return self._xchg.staging_tensor()if self._xchg is not None and hasattr(self._xchg,"staging_tensor")else None
 def exchange_wave(self,send_buf,recv_buf,w_size):
  if self.tp_rank<w_size:self._xchg.copy_to_staging(send_buf)
  torch.cuda.synchronize(self.device);dist.barrier();self._xchg.pull_from_peers(recv_buf,int(w_size));torch.cuda.synchronize(self.device);dist.barrier()
 def close(self):
  if self._closed:return
  self._closed=True;torch.cuda.synchronize(self.device);dist.barrier();self._xchg.close_peers();dist.barrier();self._xchg.free_local();self._xchg=None
def create_ipc_mirror(tp_rank,total_bytes):return _get_p2p_module(tp_rank).P2PIpcMirror(int(total_bytes))
