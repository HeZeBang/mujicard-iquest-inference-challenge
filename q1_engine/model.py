from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Optional
import torch
import torch.distributed as dist
import torch.nn.functional as F
from.comm import P2PAllReducer
from.config import IQuestQ1Config
from.kv_cache import HybridFP8KVCache
from.kernels.fp8_moe import fused_moe_fp8,fused_moe_w4a8
from.kernels.int4_ops import INT4Weight,int4_linear,int4_fa
from.kernels.fp8_ops import can_fp8_linear_direct_out,dynamic_quant_fp8_per_token,fp8_linear,fp8_linear_prequant,silu_mul_quant_fp8
from.kernels.fused_cuda_ops import bf16_linear_f32_out,fused_qkv_norm_rope_store_kv,lm_head_bf16_local_argmax,lm_head_fp8_argmax_local,route_topk8_bf16_redux
from.kernels.norm_rope import build_rope_cache,post_attn_fused_norm_quant_fp8,residual_add_rmsnorm,residual_add_scale_rmsnorm_quant_fp8,rmsnorm,rmsnorm_quant_fp8
from.kernels.sink_attention import paged_decode_sink_attn_fp8,paged_varlen_sink_attn_fp8
@dataclass
class FP8Weight:
 weight:torch.Tensor
 scale:torch.Tensor
 weight_swiz:Optional[torch.Tensor]=None
@dataclass
class FP8MoEWeights:
 router_w:torch.Tensor
 w13_fp8:Optional[torch.Tensor]=None
 w13_scale:Optional[torch.Tensor]=None
 w2_fp8:Optional[torch.Tensor]=None
 w2_scale:Optional[torch.Tensor]=None
 w13_fp8_tp:Optional[torch.Tensor]=None
 w13_scale_tp:Optional[torch.Tensor]=None
 w2_fp8_tp:Optional[torch.Tensor]=None
 w2_scale_tp:Optional[torch.Tensor]=None
 w13_w4_ep:Optional[torch.Tensor]=None
 w2_w4_ep:Optional[torch.Tensor]=None
 w13_w4_tp:Optional[torch.Tensor]=None
 w2_w4_tp:Optional[torch.Tensor]=None
@dataclass
class DecoderLayerWeights:
 layer_idx:int
 is_swa:bool
 is_moe:bool
 attn_scale:float
 ffn_scale:float
 attention_norm:torch.Tensor
 attn_out_norm:torch.Tensor
 feed_forward_norm:torch.Tensor
 ffn_out_norm:Optional[torch.Tensor]
 qkv_proj:FP8Weight
 o_proj:FP8Weight
 q_norm:torch.Tensor
 k_norm:torch.Tensor
 sink_k:torch.Tensor
 dense_gate_up:Optional[FP8Weight]=None
 dense_down:Optional[FP8Weight]=None
 moe:Optional[FP8MoEWeights]=None
class IQuestQ1Model:
 def __init__(self,cfg,tp_rank,tp_size,device,max_seq_len=32768,comm=None,moe_ep=False,moe_ep_contiguous=False,moe_w4=False,moe_w4_hybrid=False):
  self.cfg=cfg
  self.tp_rank=tp_rank
  self.tp_size=tp_size
  self.device=device
  self.comm=comm if comm is not None else P2PAllReducer(tp_rank,tp_size)
  self.moe_ep=bool(moe_ep and tp_size==8)
  self.moe_ep_contiguous=bool(moe_ep_contiguous)
  self.moe_w4=bool(moe_w4 and tp_size in(4,8))
  self.moe_w4_hybrid=bool(self.moe_w4 and self.moe_ep and moe_w4_hybrid)
  self.w4_tp_max_t=int(os.environ.get('Q1_W4_TP_MAX_T','72'))
  self.fp8_tp_max_t=int(os.environ.get('Q1_FP8_TP_MAX_T','64'))
  self.moe_direct_f32=os.environ.get('Q1_MOE_DIRECT_IN_F32','1')!='0'
  self.ar_l2_prefetch=os.environ.get('Q1_AR_L2_PREFETCH','2')!='0'
  self.attn_prequant_q=os.environ.get('Q1_ATTN_PREQUANT_Q','1')!='0'
  self.dense_swiz=os.environ.get('Q1_DENSE_SWIZ','1')!='0'
  assert cfg.num_attention_heads%tp_size==0
  assert cfg.num_key_value_heads%tp_size==0
  self.n_q_local=cfg.num_attention_heads//tp_size
  self.n_kv_local=cfg.num_key_value_heads//tp_size
  self.q_size=self.n_q_local*cfg.head_dim
  self.kv_size=self.n_kv_local*cfg.head_dim
  self.vocab_per_rank=cfg.vocab_size//tp_size
  self.vocab_start=tp_rank*self.vocab_per_rank
  self.cos_full,self.sin_full=build_rope_cache(max_seq_len,cfg.rotary_dim,cfg.rope_theta,device)
  self.cos_swa,self.sin_swa=build_rope_cache(max_seq_len,cfg.rotary_dim,cfg.swa_rope_theta,device)
  self.embed_tokens=None
  self.final_norm=None
  self.lm_head_w=None
  self.lm_head_fp8=None
  self.lm_head_int4=None
  self.lm_head_valid_v=0
  self.layers=[]
  _nl=cfg.num_hidden_layers
  self._moe_prune_cfg=[(8,8,0.0)]*_nl
  self.moe_prune_prefill=os.environ.get('Q1_MOE_PRUNE_PREFILL','0')=='1'
  _z=os.environ.get('Q1_MOE_PRUNE_ZONES','').strip()
  if _z:
   for _sp in(s.strip()for s in _z.split(';')if s.strip()):
    _rg,_vs=_sp.split(':',1)
    _ps=[x.strip()for x in _vs.split(',')]
    _mk=max(1,min(8,int(_ps[0])))
    _mnk=max(1,min(_mk,int(_ps[1])))if len(_ps)>1 and _ps[1]else _mk
    _rt=max(0.0,float(_ps[2]))if len(_ps)>2 and _ps[2]else 0.0
    if'-'in _rg:
     _a,_b=_rg.split('-',1)
     _lo,_hi=(max(1,int(_a)),min(_nl-1,int(_b)))
    else:
     _el,_eh=(int(x)for x in _rg.split(',',1))
     _lo,_hi=(max(1,_el+1),min(_nl-1,_nl-1-_eh))
    for _i in range(_lo,_hi+1):
     self._moe_prune_cfg[_i]=(_mk,_mnk,_rt)
  else:
   _mk=max(1,min(8,int(os.environ.get('Q1_MOE_MID_TOP_K',os.environ.get('Q1_MOE_TOP_K','8')))))
   _rt=max(0.0,float(os.environ.get('Q1_MOE_MID_REL_THRESH',os.environ.get('Q1_MOE_REL_THRESH','0.0'))))
   _ms=os.environ.get('Q1_MOE_MID_MIN_K',os.environ.get('Q1_MOE_MIN_K','')).strip()
   _mnk=max(1,min(_mk,int(_ms)))if _ms else min(_mk,4)if _rt>0.0 else _mk
   _ke=max(0,int(os.environ.get('Q1_MOE_PRUNE_KEEP_EDGES','2')))
   _el=max(0,int(os.environ.get('Q1_MOE_EDGE_LO',str(_ke))))
   _eh=max(0,int(os.environ.get('Q1_MOE_EDGE_HI',str(_ke))))
   if _mk<8 or _rt>0.0:
    for _i in range(max(1,_el+1),min(_nl,_nl-_eh)):
     self._moe_prune_cfg[_i]=(_mk,_mnk,_rt)
  self._q_fp8_buf=None
  self._q_scale_buf=None
  if self.attn_prequant_q and device.type=='cuda':
   cap_t=int(os.environ.get('Q1_PREQUANT_Q_CAP_T','512'))
   self._q_fp8_buf=torch.empty((cap_t,self.n_q_local,cfg.head_dim),device=device,dtype=torch.float8_e4m3fn)
   self._q_scale_buf=torch.empty((cap_t,self.n_q_local),device=device,dtype=torch.float32)
 def _get_prequant_q_scratch(self,T):
  if self._q_fp8_buf is not None and T<=self._q_fp8_buf.shape[0]:
   return(self._q_fp8_buf[:T],self._q_scale_buf[:T])
  return(torch.empty((T,self.n_q_local,self.cfg.head_dim),device=self.device,dtype=torch.float8_e4m3fn),torch.empty((T,self.n_q_local),device=self.device,dtype=torch.float32))
 def _can_use_prequant_q(self,T,is_decode,fixed_q_len,k_cache,v_cache):
  if not self.attn_prequant_q or os.environ.get('Q1_DISABLE_HOPPER_ATTN','0')=='1':
   return False
  q_len=1 if is_decode else fixed_q_len
  if q_len not in(1,3,4,5,6,7,8,9,10):
   return False
  if T//q_len>512:
   return False
  return k_cache.shape[1]==64 and v_cache.stride(0)==self.n_kv_local*8192 and(v_cache.stride(1)==1)and(v_cache.stride(3)==64)
 def _all_reduce(self,x):
  return self.comm.all_reduce(x)
 def forward_layer(self,layer,hidden_states,positions,kv_cache,slot_mapping_full,slot_mapping_swa,is_decode,seq_lens=None,q_seq_ids=None,fixed_q_len=0,seq_ids_b=None,base_pos_b=None,pending_pre_attn=None,next_attn_norm=None,next_qkv_w=None,final_norm=None,tree_spec=None,tree_mask=None,tree_depth=None):
  cfg=self.cfg
  lkv=kv_cache.layers[layer.layer_idx]
  bt=kv_cache.block_table_for_layer(layer.layer_idx)
  slot_map=slot_mapping_swa if layer.is_swa else slot_mapping_full
  cos_c,sin_c=(self.cos_swa,self.sin_swa)if layer.is_swa else(self.cos_full,self.sin_full)
  window=cfg.sliding_window if layer.is_swa else None
  if pending_pre_attn is not None:
   x_norm,x_fp8,x_scale=pending_pre_attn
  else:
   x_norm,x_fp8,x_scale=rmsnorm_quant_fp8(hidden_states,layer.attention_norm,cfg.rms_norm_eps)
  qkv=fp8_linear_prequant(x_fp8,x_scale,layer.qkv_proj.weight,layer.qkv_proj.scale,w_swiz=layer.qkv_proj.weight_swiz)
  T=qkv.shape[0]
  use_pq_q=self._can_use_prequant_q(T,is_decode,fixed_q_len,lkv.k_cache,lkv.v_cache)
  q=None
  q_fp8=None
  q_scale=None
  if use_pq_q:
   q_fp8_buf,q_scale_buf=self._get_prequant_q_scratch(T)
   q_fp8,q_scale=fused_qkv_norm_rope_store_kv(qkv,layer.q_norm,layer.k_norm,positions,cos_c,sin_c,lkv.k_cache,lkv.v_cache,lkv.k_scale,lkv.v_scale,slot_map,self.n_q_local,self.n_kv_local,cfg.rms_norm_eps,return_fp8_q=True,write_bf16_q=False,q_fp8=q_fp8_buf,q_scale=q_scale_buf)
  else:
   q=fused_qkv_norm_rope_store_kv(qkv,layer.q_norm,layer.k_norm,positions,cos_c,sin_c,lkv.k_cache,lkv.v_cache,lkv.k_scale,lkv.v_scale,slot_map,self.n_q_local,self.n_kv_local,cfg.rms_norm_eps)
  attn_res=hidden_states if layer.layer_idx==0 else x_norm
  direct_o=self.comm.get_nvls_direct_in_buf(T,slot_id=0)if attn_res.dtype==torch.bfloat16 and attn_res.is_contiguous()and can_fp8_linear_direct_out(T,cfg.hidden_size,self.q_size)else None
  if is_decode:
   attn_fp8,attn_scale=paged_decode_sink_attn_fp8(q,lkv.k_cache,lkv.v_cache,lkv.k_scale,lkv.v_scale,layer.sink_k,bt,seq_lens,seq_ids=q_seq_ids,sliding_window=window,ring_size=lkv.ring_size,return_fp8=True,q_fp8=q_fp8,q_scale=q_scale,prefetch_tensor=layer.o_proj.weight_swiz if layer.o_proj.weight_swiz is not None else layer.o_proj.weight,base_positions=positions)
   attn_out=fp8_linear_prequant(attn_fp8,attn_scale,layer.o_proj.weight,layer.o_proj.scale,out=direct_o,w_swiz=layer.o_proj.weight_swiz)
  elif fixed_q_len>0:
   attn_fp8,attn_scale=paged_varlen_sink_attn_fp8(q,lkv.k_cache,lkv.v_cache,lkv.k_scale,lkv.v_scale,layer.sink_k,bt,q_seq_ids,positions,sliding_window=window,ring_size=lkv.ring_size,fixed_q_len=fixed_q_len,seq_ids_b=seq_ids_b,base_pos_b=base_pos_b,return_fp8=True,tree_spec=tree_spec,q_fp8=q_fp8,q_scale=q_scale,tree_mask=tree_mask,tree_depth=tree_depth,prefetch_tensor=layer.o_proj.weight_swiz if layer.o_proj.weight_swiz is not None else layer.o_proj.weight)
   attn_out=fp8_linear_prequant(attn_fp8,attn_scale,layer.o_proj.weight,layer.o_proj.scale,out=direct_o,w_swiz=layer.o_proj.weight_swiz)
  else:
   attn_out=paged_varlen_sink_attn_fp8(q,lkv.k_cache,lkv.v_cache,lkv.k_scale,lkv.v_scale,layer.sink_k,bt,q_seq_ids,positions,sliding_window=window,ring_size=lkv.ring_size,fixed_q_len=0)
   attn_out=fp8_linear(attn_out.view(T,self.q_size),layer.o_proj.weight,layer.o_proj.scale,out=direct_o,w_swiz=layer.o_proj.weight_swiz)
  direct_f32_slot=layer.layer_idx if layer.is_moe and self.moe_direct_f32 and(attn_res.dtype==torch.bfloat16)and attn_res.is_contiguous()and self.comm.can_nvls_direct_f32_h3072(T,slot_id=layer.layer_idx)else-1
  pf_ffn=(layer.moe.router_w if layer.is_moe and layer.moe is not None else(layer.dense_gate_up.weight_swiz if self.dense_swiz and 0<T<=16 and(layer.dense_gate_up.weight_swiz is not None)else layer.dense_gate_up.weight)if layer.dense_gate_up is not None else None)if self.ar_l2_prefetch else None
  if direct_o is not None:
   h,ffn_in,ffn_fp8,ffn_scale=self.comm.all_reduce_direct_post_attn_norm_quant(T,0,attn_res,layer.attn_out_norm,layer.feed_forward_norm,attn_scale=layer.attn_scale,eps=cfg.rms_norm_eps,zero_f32_slot=direct_f32_slot,prefetch_tensor=pf_ffn,skip_bf16_b=not layer.is_moe)
  else:
   h,ffn_in,ffn_fp8,ffn_scale=self.comm.all_reduce_post_attn_norm_quant(attn_out,attn_res,layer.attn_out_norm,layer.feed_forward_norm,attn_scale=layer.attn_scale,eps=cfg.rms_norm_eps,zero_f32_slot=direct_f32_slot,prefetch_tensor=pf_ffn,skip_bf16_b=not layer.is_moe)
  if not layer.is_moe:
   gu=fp8_linear_prequant(ffn_fp8,ffn_scale,layer.dense_gate_up.weight,layer.dense_gate_up.scale,w_swiz=layer.dense_gate_up.weight_swiz)
   act_fp8,act_scale=silu_mul_quant_fp8(gu)
   if next_attn_norm is not None:
    direct_d=self.comm.get_nvls_direct_in_buf(T,slot_id=1)if h.dtype==torch.bfloat16 and h.is_contiguous()and can_fp8_linear_direct_out(T,cfg.hidden_size,layer.dense_down.weight.shape[1])else None
    ffn_out=fp8_linear_prequant(act_fp8,act_scale,layer.dense_down.weight,layer.dense_down.scale,out=direct_d,w_swiz=layer.dense_down.weight_swiz)
    pf_qkv=next_qkv_w if self.ar_l2_prefetch else None
    if direct_d is not None:
     _,x_norm_next,x_fp8_next,x_scale_next=self.comm.all_reduce_direct_post_attn_norm_quant(T,1,h,layer.ffn_out_norm,next_attn_norm,attn_scale=layer.ffn_scale,eps=cfg.rms_norm_eps,prefetch_tensor=pf_qkv,skip_bf16_a=True)
    else:
     _,x_norm_next,x_fp8_next,x_scale_next=self.comm.all_reduce_post_attn_norm_quant(ffn_out,h,layer.ffn_out_norm,next_attn_norm,attn_scale=layer.ffn_scale,eps=cfg.rms_norm_eps,prefetch_tensor=pf_qkv,skip_bf16_a=True)
    return(None,(x_norm_next,x_fp8_next,x_scale_next))
   ffn_out=fp8_linear_prequant(act_fp8,act_scale,layer.dense_down.weight,layer.dense_down.scale,w_swiz=layer.dense_down.weight_swiz)
   ffn_out=self._all_reduce(ffn_out)
   out=residual_add_rmsnorm(h,ffn_out,layer.ffn_out_norm,scale=layer.ffn_scale,eps=cfg.rms_norm_eps)
   return(out,None)
  mk,mnk,rt=self._moe_prune_cfg[layer.layer_idx]
  if(mk<8 or rt>0.0)and(self.moe_prune_prefill or is_decode or fixed_q_len>0):
   tw,tid=route_topk8_bf16_redux(ffn_in,layer.moe.router_w,max_k=mk,min_k=mnk,rel_thresh=rt)
  else:
   tw,tid=route_topk8_bf16_redux(ffn_in,layer.moe.router_w)
  direct_f32_buf=self.comm.get_nvls_direct_f32_buf(T,slot_id=direct_f32_slot)if direct_f32_slot>=0 else None
  use_f32_out=direct_f32_buf is not None or self.comm.can_nvls_f32_h3072(T)
  if layer.moe.w13_w4_ep is not None or layer.moe.w13_w4_tp is not None:
   ffn_out=fused_moe_w4a8(ffn_in,layer.moe.w13_w4_ep,layer.moe.w2_w4_ep,layer.moe.w13_w4_tp,layer.moe.w2_w4_tp,tw,tid,x_fp8=ffn_fp8,x_scale=ffn_scale,return_f32=use_f32_out,ep_rank=self.tp_rank,ep_contiguous=self.moe_ep_contiguous,tp_max_t=self.w4_tp_max_t,out_f32=direct_f32_buf,skip_zero_out=direct_f32_buf is not None)
  elif layer.moe.w13_fp8_tp is not None and T<=self.fp8_tp_max_t:
   ffn_out=fused_moe_fp8(ffn_in,layer.moe.w13_fp8_tp,layer.moe.w13_scale_tp,layer.moe.w2_fp8_tp,layer.moe.w2_scale_tp,tw,tid,x_fp8=ffn_fp8,x_scale=ffn_scale,return_f32=use_f32_out,ep_rank=-1,ep_size=1,out_f32=direct_f32_buf,skip_zero_out=direct_f32_buf is not None)
  else:
   ffn_out=fused_moe_fp8(ffn_in,layer.moe.w13_fp8,layer.moe.w13_scale,layer.moe.w2_fp8,layer.moe.w2_scale,tw,tid,x_fp8=ffn_fp8,x_scale=ffn_scale,return_f32=use_f32_out,ep_rank=self.tp_rank if self.moe_ep else-1,ep_size=self.tp_size if self.moe_ep else 1,ep_contiguous=self.moe_ep_contiguous,out_f32=direct_f32_buf,skip_zero_out=direct_f32_buf is not None)
  pf_qkv=next_qkv_w if self.ar_l2_prefetch else None
  if next_attn_norm is not None:
   if direct_f32_buf is not None:
    next_pre_attn=self.comm.all_reduce_direct_f32_post_moe_norm_quant(T,direct_f32_slot,h,next_attn_norm,ffn_scale=layer.ffn_scale,eps=cfg.rms_norm_eps,prefetch_tensor=pf_qkv)
   else:
    next_pre_attn=self.comm.all_reduce_post_moe_norm_quant(ffn_out,h,next_attn_norm,ffn_scale=layer.ffn_scale,eps=cfg.rms_norm_eps,prefetch_tensor=pf_qkv)
   return(None,next_pre_attn)
  if final_norm is not None:
   if direct_f32_buf is not None:
    out=self.comm.all_reduce_direct_f32_post_moe_norm(T,direct_f32_slot,h,final_norm,ffn_scale=layer.ffn_scale,eps=cfg.rms_norm_eps,prefetch_tensor=pf_qkv)
   else:
    out=self.comm.all_reduce_post_moe_norm(ffn_out,h,final_norm,ffn_scale=layer.ffn_scale,eps=cfg.rms_norm_eps,prefetch_tensor=pf_qkv)
   return(out,None)
  if direct_f32_buf is not None:
   out=self.comm.all_reduce_direct_f32_residual_scale(T,direct_f32_slot,h,layer.ffn_scale,prefetch_tensor=pf_qkv)
  else:
   out=self.comm.all_reduce_residual_scale(ffn_out,h,layer.ffn_scale)
  return(out,None)
 def forward_hidden(self,input_ids,positions,kv_cache,slot_mapping_full,slot_mapping_swa,is_decode,seq_lens=None,q_seq_ids=None,fixed_q_len=0,seq_ids_b=None,base_pos_b=None,return_normed=False,tree_spec=None,tree_mask=None,tree_depth=None):
  if not is_decode and fixed_q_len>0:
   B=input_ids.shape[0]//fixed_q_len
   if seq_ids_b is None:
    seq_ids_b=q_seq_ids.view(B,fixed_q_len)[:,0].contiguous()
   if base_pos_b is None:
    base_pos_b=positions.view(B,fixed_q_len)[:,0].contiguous()
  hidden_states=F.embedding(input_ids,self.embed_tokens)
  T_tok=int(input_ids.shape[0])
  prefer_swiz_pf=self.dense_swiz and 0<T_tok<=16
  pending_pre_attn=None
  last_idx=len(self.layers)-1
  for i,layer in enumerate(self.layers):
   next_layer=self.layers[i+1]if i<last_idx else None
   next_norm=next_layer.attention_norm if next_layer is not None else None
   if next_layer is not None:
    next_qkv_w=next_layer.qkv_proj.weight_swiz if prefer_swiz_pf and next_layer.qkv_proj.weight_swiz is not None else next_layer.qkv_proj.weight
   else:
    next_qkv_w=self.lm_head_int4.w_fused if self.lm_head_int4 is not None else self.lm_head_fp8.weight if self.lm_head_fp8 is not None else self.lm_head_w
   fin_norm=self.final_norm if return_normed and i==last_idx else None
   hidden_states,pending_pre_attn=self.forward_layer(layer,hidden_states,positions,kv_cache,slot_mapping_full,slot_mapping_swa,is_decode=is_decode,seq_lens=seq_lens,q_seq_ids=q_seq_ids,fixed_q_len=fixed_q_len,seq_ids_b=seq_ids_b,base_pos_b=base_pos_b,pending_pre_attn=pending_pre_attn,next_attn_norm=next_norm,next_qkv_w=next_qkv_w,final_norm=fin_norm,tree_spec=tree_spec,tree_mask=tree_mask,tree_depth=tree_depth)
  return hidden_states
 def greedy_sample_from_normed(self,normed):
  if self.lm_head_int4 is not None:
   t=int4_fa(normed,self.lm_head_int4,self.comm,self.vocab_start)
   if t is not None:
    return t
   return self.comm.distributed_argmax_bf16(int4_linear(normed,self.lm_head_int4),self.vocab_start,valid_v=self.lm_head_valid_v)
  if self.lm_head_fp8 is not None:
   if os.environ.get('Q1_TARGET_LM_FUSED','1')!='0'and normed.dim()==2 and(1<=normed.size(0)<=16)and(normed.size(1)==3072)and(self.lm_head_fp8.weight.size(0)%64==0):
    x_fp8,x_scale=dynamic_quant_fp8_per_token(normed.contiguous())
    pu,_,_=lm_head_fp8_argmax_local(x_fp8,x_scale,self.lm_head_fp8.weight,self.lm_head_fp8.scale,vocab_start=self.vocab_start,valid_v=self.lm_head_valid_v)
    return self.comm.distributed_argmax_packed_u64(pu)
   return self.comm.distributed_argmax_bf16(fp8_linear(normed,self.lm_head_fp8.weight,self.lm_head_fp8.scale),self.vocab_start,valid_v=self.lm_head_valid_v)
  if os.environ.get('Q1_TARGET_LM_FUSED','1')!='0'and normed.dim()==2 and(normed.dtype==torch.bfloat16)and(1<=normed.size(0)<=16)and(normed.size(1)==3072)and(self.lm_head_w.size(0)%64==0):
   _,_,packed_u64=lm_head_bf16_local_argmax(normed,self.lm_head_w,self.vocab_start)
   return self.comm.distributed_argmax_packed_u64(packed_u64)
  local_logits=bf16_linear_f32_out(normed,self.lm_head_w)
  return self.comm.distributed_argmax_f32(local_logits,self.vocab_start)
 def greedy_sample_from_hidden(self,hidden_states):
  _,best_tok=self.norm_and_greedy_sample(hidden_states)
  return best_tok
 def norm_and_greedy_sample(self,hidden_states):
  if self.lm_head_int4 is None and self.lm_head_fp8 is not None and(os.environ.get('Q1_TARGET_LM_FUSED','1')!='0')and(hidden_states.dim()==2)and(1<=hidden_states.size(0)<=16)and(hidden_states.size(1)==3072)and(self.lm_head_fp8.weight.size(0)%64==0):
   normed,x_fp8,x_scale=rmsnorm_quant_fp8(hidden_states,self.final_norm,self.cfg.rms_norm_eps)
   pu,_,_=lm_head_fp8_argmax_local(x_fp8,x_scale,self.lm_head_fp8.weight,self.lm_head_fp8.scale,vocab_start=self.vocab_start,valid_v=self.lm_head_valid_v)
   return(normed,self.comm.distributed_argmax_packed_u64(pu))
  normed=rmsnorm(hidden_states,self.final_norm,self.cfg.rms_norm_eps)
  best_tok=self.greedy_sample_from_normed(normed)
  return(normed,best_tok)
