from __future__ import annotations
import math
import os
import torch
import triton
import triton.language as tl
from. .ext_loader import load_q1_ext
from.fp8_ops import dynamic_quant_fp8_per_token
LOG2E=1.4426950408889634
LN2=0.6931471805599453
_HOPPER_ATTN_MOD=None
def _get_hopper_attn_module():
 global _HOPPER_ATTN_MOD
 if _HOPPER_ATTN_MOD is not None:
  return _HOPPER_ATTN_MOD
 _HOPPER_ATTN_MOD=load_q1_ext(name='q1_hopper_sink_attn',src_filename='hopper_sink_attn.cu',extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a'],extra_ldflags=['-lcuda'])
 return _HOPPER_ATTN_MOD
_H200_SM_CACHE=None
def _is_h200_sm():
 global _H200_SM_CACHE
 if _H200_SM_CACHE is None:
  try:
   _H200_SM_CACHE=torch.cuda.is_available()and torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count>=100
  except Exception:
   _H200_SM_CACHE=False
 return _H200_SM_CACHE
def select_stage2_combine_kernel(num_splits,s2_mode=0,T=1):
 if num_splits<=1:
  return'fused_stage1'
 if 2<=num_splits<=10:
  return f'unroll<{num_splits}>'
 return'fast'
def _choose_hopper_num_splits(B,q_len,sliding_window,n_kv=1):
 env_sp=os.environ.get('Q1_HOPPER_ATTN_SPLITS')
 if env_sp is not None:
  return int(env_sp)
 is_h200=_is_h200_sm()
 if sliding_window is not None and sliding_window<=512:
  if B>=16 and n_kv==1:
   return 1
  if is_h200 and B<=4:
   return int(os.environ.get('Q1_HOPPER_MTP_SPLITS','9'))
  return 4 if B<=4 else 2
 if is_h200 and B<=2:
  if n_kv>=2:
   if sliding_window is None:
    return int(os.environ.get('Q1_HOPPER_FULL_SPLITS_TP4_B1','66'))if B==1 else int(os.environ.get('Q1_HOPPER_FULL_SPLITS_TP4_B2','33'))
   return int(os.environ.get('Q1_HOPPER_SWA_SPLITS_TP4_B1','48'))if B==1 else int(os.environ.get('Q1_HOPPER_SWA_SPLITS_TP4_B2','33'))
  if sliding_window is None:
   return int(os.environ.get('Q1_HOPPER_FULL_SPLITS_B1','96'))if B==1 else int(os.environ.get('Q1_HOPPER_FULL_SPLITS_B2','64'))
  return int(os.environ.get('Q1_HOPPER_SWA_SPLITS','33'))
 if sliding_window is None:
  for b_lim,sp in((1,64),(4,39),(8,30),(16,16),(32,8),(64,6),(128,4)):
   if B<=b_lim:
    return sp
  return 1
 for b_lim,sp in((4,32),(16,16),(32,8),(64,4),(128,3)):
  if B<=b_lim:
   return sp
 return 1
def paged_grouped_sink_attn_fp8(q,k_cache,v_cache,k_scale,v_scale,sink_k,block_table,seq_ids,base_positions,q_len,sliding_window=None,ring_size=0,return_fp8=False,tree_spec=None,q_fp8=None,q_scale=None,sink_logit=None,tree_mask=None,tree_depth=None,prefetch_tensor=None):
 use_prequant=q_fp8 is not None and q_scale is not None
 q_ref=q_fp8 if use_prequant else q
 assert q_ref is not None
 T,n_q,D=q_ref.shape
 B=T//q_len
 n_kv=sink_k.shape[0]
 gqa=n_q//n_kv
 block_size=k_cache.shape[1]
 k_cache_t=k_cache.permute(0,2,1,3)
 v_cache_t=v_cache.permute(0,2,3,1)
 k_scale_t=k_scale.permute(0,2,1)
 v_scale_t=v_scale.permute(0,2,1)
 if os.environ.get('Q1_DISABLE_HOPPER_ATTN','0')!='1'and n_kv in(1,2)and(gqa==6)and(D==128)and(block_size==64)and(q_len in(1,3,4,5,6,7,8,9,10))and(B<=512)and k_cache_t.is_contiguous()and v_cache_t.is_contiguous()and k_scale_t.is_contiguous()and v_scale_t.is_contiguous()and(v_cache.stride(0)==n_kv*8192)and(v_cache.stride(1)==1)and(v_cache.stride(3)==64):
  num_splits=_choose_hopper_num_splits(B,q_len,sliding_window,n_kv=n_kv)
  if n_kv>1 and return_fp8 and(num_splits<2):
   num_splits=2
  win_sz=sliding_window if sliding_window is not None else 0
  mod=_get_hopper_attn_module()
  kv=(k_cache_t,v_cache_t,k_scale_t,v_scale_t,sink_k.contiguous(),block_table.contiguous(),seq_ids.contiguous(),base_positions.contiguous())
  use_tree=tree_mask is not None and tree_depth is not None and(q_len in(5,6,7,8,9,10))
  ta=(tree_mask.contiguous(),tree_depth.contiguous())if use_tree else()
  pf=prefetch_tensor if prefetch_tensor is not None and prefetch_tensor.numel()>0 else None
  if use_prequant:
   sl_opt=sink_logit.contiguous()if sink_logit is not None else None
   qa=(q_fp8.contiguous(),q_scale.contiguous(),sl_opt)
   if return_fp8:
    out_fp8=torch.empty((T,n_q*D),device=q_fp8.device,dtype=torch.float8_e4m3fn)
    out_scale=torch.empty((T,1),device=q_fp8.device,dtype=torch.float32)
    fn=mod.hopper_wgmma_tree_sink_attn_prequant_q_quant_out if use_tree else mod.hopper_wgmma_paged_sink_attn_prequant_q_quant_out
    fn(*qa,*kv,*ta,out_fp8,out_scale,q_len,win_sz,ring_size,num_splits,pf)
    return(out_fp8,out_scale)
   out=torch.empty((T,n_q,D),device=q_fp8.device,dtype=torch.bfloat16)
   fn=mod.hopper_wgmma_tree_sink_attn_prequant_q if use_tree else mod.hopper_wgmma_paged_sink_attn_prequant_q
   fn(*qa,*kv,*ta,out,q_len,win_sz,ring_size,num_splits,pf)
   return out
  if return_fp8:
   out_fp8=torch.empty((T,n_q*D),device=q.device,dtype=torch.float8_e4m3fn)
   out_scale=torch.empty((T,1),device=q.device,dtype=torch.float32)
   fn=mod.hopper_wgmma_tree_sink_attn_fp8_quant_out if use_tree else mod.hopper_wgmma_paged_sink_attn_fp8_quant_out
   fn(q.contiguous(),*kv,*ta,out_fp8,out_scale,q_len,win_sz,ring_size,num_splits,pf)
   return(out_fp8,out_scale)
  out=torch.empty_like(q)
  fn=mod.hopper_wgmma_tree_sink_attn_fp8 if use_tree else mod.hopper_wgmma_paged_sink_attn_fp8
  fn(q.contiguous(),*kv,*ta,out,q_len,win_sz,ring_size,num_splits,pf)
  return out
 assert q is not None,'Non-Hopper fallback requires BF16 q tensor'
 q_sids=seq_ids.unsqueeze(1).expand(B,q_len).reshape(-1).contiguous()
 q_pos=(base_positions.unsqueeze(1)+torch.arange(q_len,device=q.device,dtype=torch.int32).unsqueeze(0)).reshape(-1).contiguous()
 out=paged_varlen_sink_attn_fp8(q,k_cache,v_cache,k_scale,v_scale,sink_k,block_table,q_sids,q_pos,sliding_window=sliding_window,ring_size=ring_size)
 if return_fp8:
  return dynamic_quant_fp8_per_token(out.view(T,n_q*D))
 return out
def paged_decode_sink_attn_fp8(q,k_cache,v_cache,k_scale,v_scale,sink_k,block_table,seq_lens,seq_ids=None,sliding_window=None,ring_size=0,return_fp8=False,q_fp8=None,q_scale=None,sink_logit=None,prefetch_tensor=None,base_positions=None):
 q_ref=q_fp8 if q_fp8 is not None else q
 assert q_ref is not None
 B=q_ref.shape[0]
 if seq_ids is None:
  seq_ids=torch.arange(B,device=q_ref.device,dtype=torch.int32)
 base_pos=base_positions if base_positions is not None and base_positions.dtype==torch.int32 else(seq_lens-1).to(torch.int32)
 return paged_grouped_sink_attn_fp8(q,k_cache,v_cache,k_scale,v_scale,sink_k,block_table,seq_ids,base_pos,q_len=1,sliding_window=sliding_window,ring_size=ring_size,return_fp8=return_fp8,q_fp8=q_fp8,q_scale=q_scale,sink_logit=sink_logit,prefetch_tensor=prefetch_tensor)
@triton.jit
def _paged_varlen_prefill_fused_sink_kernel(Q_ptr,K_cache_ptr,V_cache_ptr,K_scale_ptr,V_scale_ptr,Sink_ptr,BlockTable_ptr,SeqIds_ptr,Pos_ptr,Out_ptr,stride_qt,stride_qh,stride_cb,stride_cs,stride_ch,stride_vb,stride_vs,stride_vh,stride_vd,stride_sb,stride_ss,stride_sh,stride_sink_h,stride_bt_b,stride_ot,stride_oh,SM_SCALE_LOG2:tl.constexpr,GQA_GROUP:tl.constexpr,Q_TILE:tl.constexpr,HEAD_DIM:tl.constexpr,BLOCK_SIZE:tl.constexpr,WINDOW_SIZE:tl.constexpr,RING_SIZE:tl.constexpr):
 t_idx=tl.program_id(0)
 h_kv=tl.program_id(1)
 seq_id=tl.load(SeqIds_ptr+t_idx).to(tl.int32)
 q_pos=tl.load(Pos_ptr+t_idx).to(tl.int32)
 seq_len=q_pos+1
 start_pos=0
 if WINDOW_SIZE>0:
  start_pos=tl.maximum(0,seq_len-WINDOW_SIZE)
 first_blk=start_pos//BLOCK_SIZE
 last_blk=q_pos//BLOCK_SIZE
 r_offs=tl.arange(0,Q_TILE)
 r_valid=r_offs<GQA_GROUP
 q_head=h_kv*GQA_GROUP+r_offs
 d=tl.arange(0,HEAD_DIM)
 q_bf16=tl.load(Q_ptr+t_idx*stride_qt+q_head[:,None]*stride_qh+d[None,:],mask=r_valid[:,None],other=0.0).to(tl.bfloat16)
 sink_f=tl.load(Sink_ptr+h_kv*stride_sink_h+d).to(tl.float32)
 m_i=tl.sum(q_bf16.to(tl.float32)*sink_f[None,:],axis=1)*SM_SCALE_LOG2
 l_i=tl.full((Q_TILE,),1.0,dtype=tl.float32)
 acc=tl.zeros((Q_TILE,HEAD_DIM),dtype=tl.float32)
 t_offs=tl.arange(0,BLOCK_SIZE)
 ring_blks=RING_SIZE//BLOCK_SIZE if RING_SIZE>0 else 1
 for logical_blk in range(first_blk,last_blk+1):
  table_blk=logical_blk%ring_blks if RING_SIZE>0 else logical_blk
  phys_blk=tl.load(BlockTable_ptr+seq_id*stride_bt_b+table_blk).to(tl.int64)
  kv_pos=logical_blk*BLOCK_SIZE+t_offs
  kv_valid=(kv_pos>=start_pos)&(kv_pos<=q_pos)
  k_ptrs=K_cache_ptr+phys_blk*stride_cb+t_offs[:,None]*stride_cs+h_kv*stride_ch+d[None,:]
  v_ptrs=V_cache_ptr+phys_blk*stride_vb+t_offs[:,None]*stride_vs+h_kv*stride_vh+d[None,:]*stride_vd
  ks=tl.load(K_scale_ptr+phys_blk*stride_sb+t_offs*stride_ss+h_kv*stride_sh,mask=kv_valid,other=0.0)*SM_SCALE_LOG2
  vs=tl.load(V_scale_ptr+phys_blk*stride_sb+t_offs*stride_ss+h_kv*stride_sh,mask=kv_valid,other=0.0)
  k_bf16=tl.load(k_ptrs,mask=kv_valid[:,None],other=0.0).to(tl.bfloat16)
  v_bf16=tl.load(v_ptrs,mask=kv_valid[:,None],other=0.0).to(tl.bfloat16)
  scores=tl.dot(q_bf16,tl.trans(k_bf16))*ks[None,:]
  valid_2d=r_valid[:,None]&kv_valid[None,:]
  scores=tl.where(valid_2d,scores,-float('inf'))
  m_blk=tl.max(scores,axis=1)
  m_new=tl.maximum(m_i,m_blk)
  alpha=tl.math.exp2(m_i-m_new)
  p=tl.where(valid_2d,tl.math.exp2(scores-m_new[:,None]),0.0)
  l_i=l_i*alpha+tl.sum(p,axis=1)
  acc=acc*alpha[:,None]+tl.dot((p*vs[None,:]).to(tl.bfloat16),v_bf16)
  m_i=m_new
 out_final=acc/l_i[:,None]
 tl.store(Out_ptr+t_idx*stride_ot+q_head[:,None]*stride_oh+d[None,:],out_final.to(Out_ptr.dtype.element_ty),mask=r_valid[:,None])
def paged_varlen_sink_attn_fp8(q,k_cache,v_cache,k_scale,v_scale,sink_k,block_table,q_seq_ids,q_positions,sliding_window=None,ring_size=0,fixed_q_len=0,seq_ids_b=None,base_pos_b=None,return_fp8=False,tree_spec=None,q_fp8=None,q_scale=None,sink_logit=None,tree_mask=None,tree_depth=None,prefetch_tensor=None):
 if fixed_q_len>0:
  q_ref=q_fp8 if q_fp8 is not None else q
  assert q_ref is not None
  B=q_ref.shape[0]//fixed_q_len
  if seq_ids_b is None:
   seq_ids_b=q_seq_ids.view(B,fixed_q_len)[:,0].contiguous()
  if base_pos_b is None:
   base_pos_b=q_positions.view(B,fixed_q_len)[:,0].contiguous()
  return paged_grouped_sink_attn_fp8(q,k_cache,v_cache,k_scale,v_scale,sink_k,block_table,seq_ids_b,base_pos_b,q_len=fixed_q_len,sliding_window=sliding_window,ring_size=ring_size,return_fp8=return_fp8,tree_spec=tree_spec,q_fp8=q_fp8,q_scale=q_scale,sink_logit=sink_logit,tree_mask=tree_mask,tree_depth=tree_depth,prefetch_tensor=prefetch_tensor)
 assert q is not None,'Varlen prefill requires BF16 q tensor'
 T,n_q,D=q.shape
 n_kv=sink_k.shape[0]
 gqa=n_q//n_kv
 block_size=k_cache.shape[1]
 sm_scale_log2=1.0/math.sqrt(D)*LOG2E
 q_tile=max(16,triton.next_power_of_2(gqa))
 out=torch.empty_like(q)
 _paged_varlen_prefill_fused_sink_kernel[T,n_kv](q,k_cache,v_cache,k_scale,v_scale,sink_k,block_table,q_seq_ids,q_positions,out,q.stride(0),q.stride(1),k_cache.stride(0),k_cache.stride(1),k_cache.stride(2),v_cache.stride(0),v_cache.stride(1),v_cache.stride(2),v_cache.stride(3),k_scale.stride(0),k_scale.stride(1),k_scale.stride(2),sink_k.stride(0),block_table.stride(0),out.stride(0),out.stride(1),SM_SCALE_LOG2=sm_scale_log2,GQA_GROUP=gqa,Q_TILE=q_tile,HEAD_DIM=D,BLOCK_SIZE=block_size,WINDOW_SIZE=sliding_window if sliding_window is not None else 0,RING_SIZE=ring_size,num_warps=4,num_stages=2)
 return out
