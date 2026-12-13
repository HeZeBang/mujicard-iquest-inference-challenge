from __future__ import annotations
import os
import time
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open
from.config import IQuestQ1MTPConfig
from.kv_cache import HybridFP8KVCache
from.kernels.fp8_moe import fused_moe_bf16,fused_moe_fp8,fused_moe_w4a8,quantize_pack_w13_fp4ex16,quantize_pack_w2_fp4ex16
from.kernels.fp8_ops import can_fp8_linear_direct_out,fp8_linear,fp8_linear_prequant,fp8_linear_prequant_rmsnorm_quant,fp8_lm_head_local_argmax,quantize_experts_fp8_per_expert,quantize_weight_fp8_per_channel,repack_weight_fp8_swiz128
from.kernels.fused_cuda_ops import lm_head_fp8_argmax_local,lm_head_fp8_argmax_conf_local,lm_head_fp8_top3_conf_local,bf16_linear_f32_out,bf16_linear_rmsnorm_quant_fp8,fused_mtp_eh_combine_norm_quant_fp8,fused_mtp_eh_norm_bf16,fused_mtp_eh_norm_quant_fp8,fused_mtp_hnorm_quant_fp8,fused_mtp_refresh_eh_prep_bf16,fused_mtp_refresh_eh_prep_fp8,fused_mtp_refresh_hnorm_prep_fp8,fused_qkv_norm_rope_store_kv,lm_head_bf16_local_argmax,route_topk8_bf16_redux
from.kernels.int4_ops import INT4Weight,int4_linear,int4_fa,quantize_weight_int4_asym_g128
from.kernels.norm_rope import build_rope_cache,rmsnorm,rmsnorm_quant_fp8
from.kernels.sink_attention import paged_decode_sink_attn_fp8,paged_varlen_sink_attn_fp8
from.model import FP8MoEWeights,FP8Weight
class IQuestQ1MTP:
 def __init__(self,cfg,tp_rank,tp_size,device,max_seq_len=32768,comm=None,use_bf16=True):
  self.cfg=cfg
  self.tp_rank=tp_rank
  self.tp_size=tp_size
  self.device=device
  self.comm=comm
  self.use_bf16=use_bf16
  self.n_q_local=cfg.num_attention_heads//tp_size
  self.n_kv_local=cfg.num_key_value_heads//tp_size
  self.q_size=self.n_q_local*cfg.head_dim
  self.kv_size=self.n_kv_local*cfg.head_dim
  self.vocab_per_rank=cfg.vocab_size//tp_size
  self.vocab_start=tp_rank*self.vocab_per_rank
  self.cos_swa,self.sin_swa=build_rope_cache(max_seq_len,cfg.rotary_dim,cfg.swa_rope_theta,device)
  self.embed_tokens=None
  self.lm_head_w=None
  self.lm_head_fp8=None
  self.lm_head_int4=None
  self.mtp_top_k=max(1,min(8,int(os.environ.get('Q1_MTP_TOP_K','8'))))
  self.mtp_rel_thresh=max(0.0,float(os.environ.get('Q1_MTP_REL_THRESH','0.0')))
  _mmk=os.environ.get('Q1_MTP_MIN_K','').strip()
  self.mtp_min_k=max(1,min(self.mtp_top_k,int(_mmk)))if _mmk else min(self.mtp_top_k,3)if self.mtp_rel_thresh>0.0 else self.mtp_top_k
  self.lm_head_valid_v=0
  self.lm_head_vocab_ids=None
  self.w13_w4_flat=None
  self.w2_w4_flat=None
  self.use_w4_gemv=os.environ.get('Q1_MTP_W4_GEMV','0')=='1'
  self.use_direct_f32=os.environ.get('Q1_MTP_DIRECT_F32','0')=='1'
  self.enorm=None
  self.hnorm=None
  self.eh_proj_bf16=None
  self.eh_proj=None
  self.eh_e_proj=None
  self.eh_diag=None
  self.eh_h_off=None
  self.final_layernorm=None
  self.attention_norm=None
  self.attn_out_norm=None
  self.feed_forward_norm=None
  self.ffn_out_norm=None
  self.qkv_proj_bf16=None
  self.kv_proj_bf16=None
  self.o_proj_bf16=None
  self.qkv_proj=None
  self.kv_proj=None
  self.o_proj=None
  self.q_norm=None
  self.k_norm=None
  self.sink_k=None
  self.router_w=None
  self.w13_bf16=None
  self.w2_bf16=None
  self.moe=None
  self.attn_prequant_q=os.environ.get('Q1_ATTN_PREQUANT_Q','1')!='0'
  self._q_fp8_buf=None
  self._q_scale_buf=None
  if self.attn_prequant_q and device.type=='cuda':
   cap_t=int(os.environ.get('Q1_PREQUANT_Q_CAP_T','64'))
   self._q_fp8_buf=torch.empty((cap_t,self.n_q_local,cfg.head_dim),device=device,dtype=torch.float8_e4m3fn)
   self._q_scale_buf=torch.empty((cap_t,self.n_q_local),device=device,dtype=torch.float32)
 def _can_use_prequant_q(self,T,is_decode,k_cache,v_cache):
  if not is_decode or not self.attn_prequant_q or os.environ.get('Q1_DISABLE_HOPPER_ATTN','0')=='1'or(T>512):
   return False
  return k_cache.shape[1]==64 and v_cache.stride(0)==self.n_kv_local*8192 and(v_cache.stride(1)==1)and(v_cache.stride(3)==64)
 def _all_reduce(self,x):
  if self.comm is not None:
   return self.comm.all_reduce(x)
  if self.tp_size>1:
   dist.all_reduce(x,op=dist.ReduceOp.SUM)
  return x
 def _eh_norm_proj(self,input_ids,hidden_states):
  eps=self.cfg.rms_norm_eps
  if self.eh_h_off is not None:
   h_n,h_fp8,h_scale=fused_mtp_hnorm_quant_fp8(hidden_states,self.hnorm,eps)
   off_out=fp8_linear_prequant(h_fp8,h_scale,self.eh_h_off.weight,self.eh_h_off.scale,w_swiz=self.eh_h_off.weight_swiz)
   return fused_mtp_eh_combine_norm_quant_fp8(input_ids,self.eh_e_proj,self.eh_diag,h_n,off_out,self.attention_norm,eps)
  if self.eh_proj_bf16 is not None:
   eh_bf16=fused_mtp_eh_norm_bf16(input_ids,self.embed_tokens,hidden_states,self.enorm,self.hnorm,eps)
   return bf16_linear_rmsnorm_quant_fp8(eh_bf16,self.eh_proj_bf16,self.attention_norm,eps)
  eh_fp8,eh_scale=fused_mtp_eh_norm_quant_fp8(input_ids,self.embed_tokens,hidden_states,self.enorm,self.hnorm,eps)
  return fp8_linear_prequant_rmsnorm_quant(eh_fp8,eh_scale,self.eh_proj.weight,self.eh_proj.scale,self.attention_norm,eps)
 def forward_hidden(self,input_ids,hidden_states,positions,kv_cache,slot_mapping_mtp,is_decode,seq_lens=None,q_seq_ids=None,return_fp8_out=False):
  cfg=self.cfg
  lkv=kv_cache.mtp_kv
  bt=kv_cache.mtp_block_table
  if not self.use_bf16:
   h_in,x_fp8,x_scale=self._eh_norm_proj(input_ids,hidden_states)
   qkv=fp8_linear_prequant(x_fp8,x_scale,self.qkv_proj.weight,self.qkv_proj.scale,w_swiz=self.qkv_proj.weight_swiz)
   T=qkv.shape[0]
   q=q_fp8=q_scale=None
   if self._can_use_prequant_q(T,is_decode,lkv.k_cache,lkv.v_cache):
    qb,sb=(self._q_fp8_buf[:T],self._q_scale_buf[:T])if self._q_fp8_buf is not None and T<=self._q_fp8_buf.shape[0]else(None,None)
    q_fp8,q_scale=fused_qkv_norm_rope_store_kv(qkv,self.q_norm,self.k_norm,positions,self.cos_swa,self.sin_swa,lkv.k_cache,lkv.v_cache,lkv.k_scale,lkv.v_scale,slot_mapping_mtp,self.n_q_local,self.n_kv_local,cfg.rms_norm_eps,return_fp8_q=True,write_bf16_q=False,q_fp8=qb,q_scale=sb)
   else:
    q=fused_qkv_norm_rope_store_kv(qkv,self.q_norm,self.k_norm,positions,self.cos_swa,self.sin_swa,lkv.k_cache,lkv.v_cache,lkv.k_scale,lkv.v_scale,slot_mapping_mtp,self.n_q_local,self.n_kv_local,cfg.rms_norm_eps)
   direct_o=self.comm.get_nvls_direct_in_buf(T,slot_id=0)if self.comm is not None and h_in.dtype==torch.bfloat16 and h_in.is_contiguous()and can_fp8_linear_direct_out(T,cfg.hidden_size,self.q_size)else None
   if is_decode:
    attn_fp8,attn_scale=paged_decode_sink_attn_fp8(q,lkv.k_cache,lkv.v_cache,lkv.k_scale,lkv.v_scale,self.sink_k,bt,seq_lens,seq_ids=q_seq_ids,sliding_window=cfg.sliding_window,ring_size=lkv.ring_size,return_fp8=True,q_fp8=q_fp8,q_scale=q_scale,prefetch_tensor=self.o_proj.weight_swiz if self.o_proj.weight_swiz is not None else self.o_proj.weight,base_positions=positions)
    attn_out=fp8_linear_prequant(attn_fp8,attn_scale,self.o_proj.weight,self.o_proj.scale,out=direct_o,w_swiz=self.o_proj.weight_swiz)
   else:
    attn_out=paged_varlen_sink_attn_fp8(q,lkv.k_cache,lkv.v_cache,lkv.k_scale,lkv.v_scale,self.sink_k,bt,q_seq_ids,positions,sliding_window=cfg.sliding_window,ring_size=lkv.ring_size)
    attn_out=fp8_linear(attn_out.view(T,self.q_size),self.o_proj.weight,self.o_proj.scale,out=direct_o,w_swiz=self.o_proj.weight_swiz)
   use_dir_f32=bool(self.use_direct_f32 and self.comm is not None and self.comm.can_nvls_direct_f32_h3072(T,slot_id=0)and hasattr(self.comm,'all_reduce_direct_f32_mtp_post_moe_norm_quant'))
   if self.comm is not None:
    zf=0 if use_dir_f32 else-1
    if direct_o is not None:
     h,ffn_in,ffn_fp8,ffn_scale=self.comm.all_reduce_direct_post_attn_norm_quant(T,0,h_in,self.attn_out_norm,self.feed_forward_norm,attn_scale=cfg.attn_out_scale,eps=cfg.rms_norm_eps,zero_f32_slot=zf)
    else:
     h,ffn_in,ffn_fp8,ffn_scale=self.comm.all_reduce_post_attn_norm_quant(attn_out,h_in,self.attn_out_norm,self.feed_forward_norm,attn_scale=cfg.attn_out_scale,eps=cfg.rms_norm_eps,zero_f32_slot=zf)
    can_f32=True if use_dir_f32 else self.comm.can_nvls_f32_h3072(T)
   else:
    attn_out=self._all_reduce(attn_out)
    attn_normed=rmsnorm(attn_out,self.attn_out_norm,cfg.rms_norm_eps)
    h=(h_in.float()+attn_normed.float()*cfg.attn_out_scale).to(torch.bfloat16)
    ffn_in,ffn_fp8,ffn_scale=rmsnorm_quant_fp8(h,self.feed_forward_norm,cfg.rms_norm_eps)
    can_f32=False
   tw,tid=route_topk8_bf16_redux(ffn_in,self.moe.router_w,max_k=self.mtp_top_k,min_k=self.mtp_min_k,rel_thresh=self.mtp_rel_thresh)
   dir_f32_buf=self.comm.get_nvls_direct_f32_buf(T,slot_id=0)if use_dir_f32 else None
   if self.w13_w4_flat is not None and T<=3:
    from.kernels.fp8_moe import fused_mtp_w4_cluster_gemv
    ffn_out=fused_mtp_w4_cluster_gemv(ffn_in,self.w13_w4_flat,self.w2_w4_flat,tw,tid,out_f32=dir_f32_buf,return_f32=can_f32)
   elif self.moe.w13_w4_tp is not None:
    ffn_out=fused_moe_w4a8(ffn_in,None,None,self.moe.w13_w4_tp,self.moe.w2_w4_tp,tw,tid,x_fp8=ffn_fp8,x_scale=ffn_scale,return_f32=can_f32,tp_max_t=4096,out_f32=dir_f32_buf,skip_zero_out=use_dir_f32)
   else:
    ffn_out=fused_moe_fp8(ffn_in,self.moe.w13_fp8,self.moe.w13_scale,self.moe.w2_fp8,self.moe.w2_scale,tw,tid,x_fp8=ffn_fp8,x_scale=ffn_scale,return_f32=can_f32,out_f32=dir_f32_buf,skip_zero_out=use_dir_f32)
   if self.comm is not None:
    if use_dir_f32:
     h_out,h_out_fp8,h_out_scale=self.comm.all_reduce_direct_f32_mtp_post_moe_norm_quant(T,0,h,self.ffn_out_norm,self.final_layernorm,ffn_scale=cfg.ffn_out_scale,eps=cfg.rms_norm_eps,skip_fp8=not return_fp8_out)
    else:
     _,h_out,h_out_fp8,h_out_scale=self.comm.all_reduce_post_attn_norm_quant(ffn_out,h,self.ffn_out_norm,self.final_layernorm,attn_scale=cfg.ffn_out_scale,eps=cfg.rms_norm_eps)
    return(h_out,h_out_fp8,h_out_scale)if return_fp8_out else h_out
   ffn_out=self._all_reduce(ffn_out.to(torch.bfloat16))
   ffn_normed=rmsnorm(ffn_out,self.ffn_out_norm,cfg.rms_norm_eps)
   h_fp32=h.float()+ffn_normed.float()*cfg.ffn_out_scale
   h_out=rmsnorm(h_fp32,self.final_layernorm,cfg.rms_norm_eps).to(torch.bfloat16)
   return(h_out,None,None)if return_fp8_out else h_out
  embeds=F.embedding(input_ids,self.embed_tokens)
  e_n=rmsnorm(embeds,self.enorm,cfg.rms_norm_eps)
  h_n=rmsnorm(hidden_states,self.hnorm,cfg.rms_norm_eps)
  eh_in=torch.cat([e_n,h_n],dim=-1)
  if self.use_bf16:
   h_in=F.linear(eh_in,self.eh_proj_bf16)
  else:
   h_in=fp8_linear(eh_in,self.eh_proj.weight,self.eh_proj.scale)
  x_norm=rmsnorm(h_in,self.attention_norm,cfg.rms_norm_eps)
  if self.use_bf16:
   qkv=F.linear(x_norm,self.qkv_proj_bf16)
  else:
   qkv=fp8_linear(x_norm,self.qkv_proj.weight,self.qkv_proj.scale,w_swiz=self.qkv_proj.weight_swiz)
  T=qkv.shape[0]
  q=fused_qkv_norm_rope_store_kv(qkv,self.q_norm,self.k_norm,positions,self.cos_swa,self.sin_swa,lkv.k_cache,lkv.v_cache,lkv.k_scale,lkv.v_scale,slot_mapping_mtp,self.n_q_local,self.n_kv_local,cfg.rms_norm_eps)
  if is_decode:
   attn_out=paged_decode_sink_attn_fp8(q,lkv.k_cache,lkv.v_cache,lkv.k_scale,lkv.v_scale,self.sink_k,bt,seq_lens,seq_ids=q_seq_ids,sliding_window=cfg.sliding_window,ring_size=lkv.ring_size,base_positions=positions)
  else:
   attn_out=paged_varlen_sink_attn_fp8(q,lkv.k_cache,lkv.v_cache,lkv.k_scale,lkv.v_scale,self.sink_k,bt,q_seq_ids,positions,sliding_window=cfg.sliding_window,ring_size=lkv.ring_size)
  if self.use_bf16:
   attn_out=F.linear(attn_out.view(T,self.q_size),self.o_proj_bf16)
  else:
   attn_out=fp8_linear(attn_out.view(T,self.q_size),self.o_proj.weight,self.o_proj.scale,w_swiz=self.o_proj.weight_swiz)
  attn_out=self._all_reduce(attn_out)
  attn_normed=rmsnorm(attn_out,self.attn_out_norm,cfg.rms_norm_eps)
  h_fp32=h_in.float()+attn_normed.float()*cfg.attn_out_scale
  ffn_in=rmsnorm(h_fp32,self.feed_forward_norm,cfg.rms_norm_eps).to(torch.bfloat16)
  if self.use_bf16:
   tw,tid=route_topk8_bf16_redux(ffn_in,self.router_w)
   ffn_out=fused_moe_bf16(ffn_in,self.w13_bf16,self.w2_bf16,tw,tid)
  else:
   tw,tid=route_topk8_bf16_redux(ffn_in,self.moe.router_w)
   ffn_out=fused_moe_fp8(ffn_in,self.moe.w13_fp8,self.moe.w13_scale,self.moe.w2_fp8,self.moe.w2_scale,tw,tid)
  ffn_out=self._all_reduce(ffn_out)
  ffn_normed=rmsnorm(ffn_out,self.ffn_out_norm,cfg.rms_norm_eps)
  h_fp32=h_fp32+ffn_normed.float()*cfg.ffn_out_scale
  return rmsnorm(h_fp32,self.final_layernorm,cfg.rms_norm_eps).to(torch.bfloat16)
 def greedy_sample(self,h_out):
  if os.environ.get('Q1_TARGET_LM_FUSED','1')!='0'and self.comm is not None and(h_out.dim()==2)and(h_out.dtype==torch.bfloat16)and(1<=h_out.size(0)<=16)and(h_out.size(1)==3072)and(self.lm_head_w.size(0)%64==0):
   _,_,packed_u64=lm_head_bf16_local_argmax(h_out,self.lm_head_w,self.vocab_start)
   return self.comm.distributed_argmax_packed_u64(packed_u64)
  local_logits=bf16_linear_f32_out(h_out,self.lm_head_w)
  if self.comm is not None:
   return self.comm.distributed_argmax_f32(local_logits,self.vocab_start)
  local_max,local_idx=local_logits.max(dim=-1)
  global_idx=local_idx+self.vocab_start
  if self.tp_size==1:
   return global_idx.to(torch.int32)
  all_max=[torch.empty_like(local_max)for _ in range(self.tp_size)]
  all_idx=[torch.empty_like(global_idx)for _ in range(self.tp_size)]
  dist.all_gather(all_max,local_max)
  dist.all_gather(all_idx,global_idx)
  stacked_max=torch.stack(all_max,dim=0)
  stacked_idx=torch.stack(all_idx,dim=0)
  best_rank=stacked_max.argmax(dim=0)
  return stacked_idx.gather(0,best_rank.unsqueeze(0)).squeeze(0).to(torch.int32)
 def greedy_sample_int4(self,h_out,out_tok=None):
  t=int4_fa(h_out,self.lm_head_int4,self.comm,self.vocab_start,out_tok)
  if t is not None:
   return t
  ll=int4_linear(h_out,self.lm_head_int4)
  if self.comm is not None:
   return self.comm.distributed_argmax_bf16(ll,self.vocab_start,valid_v=self.lm_head_valid_v,out_tok=out_tok)
  vs=ll[:,:self.lm_head_valid_v]if self.lm_head_valid_v>0 else ll
  r=(vs.argmax(dim=-1)+self.vocab_start).to(torch.int32)
  if out_tok is not None:
   out_tok.copy_(r)
   return out_tok
  return r
 def greedy_sample_fp8(self,h_out_fp8,h_out_scale,out_tok=None):
  if os.environ.get('Q1_MTP_LM_FUSED','1')!='0'and 1<=h_out_fp8.size(0)<=16 and(self.lm_head_fp8.weight.size(0)%64==0)and(h_out_fp8.size(1)%128==0):
   if self.lm_head_vocab_ids is not None:
    packed_u64,_,_=lm_head_fp8_argmax_local(h_out_fp8,h_out_scale,self.lm_head_fp8.weight,self.lm_head_fp8.scale,vocab_start=self.vocab_start,valid_v=self.lm_head_valid_v,vocab_ids=self.lm_head_vocab_ids)
   else:
    _,_,packed_u64=fp8_lm_head_local_argmax(h_out_fp8,h_out_scale,self.lm_head_fp8.weight,self.lm_head_fp8.scale,vocab_start=self.vocab_start,valid_v=self.lm_head_valid_v)
   if self.comm is not None:
    return self.comm.distributed_argmax_packed_u64(packed_u64,out_tok=out_tok)
   res=(~packed_u64&4294967295).to(torch.int32)
   if out_tok is not None:
    out_tok.copy_(res)
    return out_tok
   return res
  local_logits=fp8_linear_prequant(h_out_fp8,h_out_scale,self.lm_head_fp8.weight,self.lm_head_fp8.scale)
  if self.comm is not None:
   return self.comm.distributed_argmax_bf16(local_logits,self.vocab_start,valid_v=self.lm_head_valid_v,out_tok=out_tok)
  v_slice=local_logits[:,:self.lm_head_valid_v]if self.lm_head_valid_v>0 else local_logits
  idx=v_slice.argmax(dim=-1)
  res=(self.lm_head_vocab_ids[idx]if self.lm_head_vocab_ids is not None else idx+self.vocab_start).to(torch.int32)
  if out_tok is not None:
   out_tok.copy_(res)
   return out_tok
  return res
 def greedy_sample_fp8_conf(self,h_out_fp8,h_out_scale,out_tok=None,out_p1=None):
  if os.environ.get('Q1_MTP_LM_FUSED','1')!='0'and 1<=h_out_fp8.size(0)<=16 and(h_out_fp8.size(1)==3072)and(self.lm_head_fp8.weight.size(0)%64==0):
   kw={'vocab_ids':self.lm_head_vocab_ids}if self.lm_head_vocab_ids is not None else{}
   pu,lm,lse=lm_head_fp8_argmax_conf_local(h_out_fp8,h_out_scale,self.lm_head_fp8.weight,self.lm_head_fp8.scale,vocab_start=self.vocab_start,valid_v=self.lm_head_valid_v,**kw)
   if self.comm is not None:
    return self.comm.reduce_packed_argmax_u64_conf(pu,lm,lse,out_tok=out_tok,out_p1=out_p1)
   res_tok=(~pu&4294967295).to(torch.int32)
   res_p1=torch.where(lse>0.0,1.0/lse,torch.zeros_like(lse))
   if out_tok is not None:
    out_tok.copy_(res_tok)
    res_tok=out_tok
   if out_p1 is not None:
    out_p1.copy_(res_p1)
    res_p1=out_p1
   return(res_tok,res_p1)
  local_logits=fp8_linear_prequant(h_out_fp8,h_out_scale,self.lm_head_fp8.weight,self.lm_head_fp8.scale)
  if self.comm is not None:
   return self.comm.distributed_argmax_bf16_conf(local_logits,self.vocab_start,valid_v=self.lm_head_valid_v,out_tok=out_tok,out_p1=out_p1)
  v_slice=local_logits[:,:self.lm_head_valid_v]if self.lm_head_valid_v>0 else local_logits
  p1,idx=F.softmax(v_slice.float(),dim=-1).max(dim=-1)
  res_tok,res_p1=((self.lm_head_vocab_ids[idx]if self.lm_head_vocab_ids is not None else idx+self.vocab_start).to(torch.int32),p1.to(torch.float32))
  if out_tok is not None:
   out_tok.copy_(res_tok)
   res_tok=out_tok
  if out_p1 is not None:
   out_p1.copy_(res_p1)
   res_p1=out_p1
  return(res_tok,res_p1)
 def greedy_sample_fp8_top2(self,h_out_fp8,h_out_scale,out_tok1=None,out_tok2=None):
  if os.environ.get('Q1_MTP_LM_FUSED','1')!='0'and 1<=h_out_fp8.size(0)<=16 and(h_out_fp8.size(1)==3072)and(self.lm_head_fp8.weight.size(0)%64==0):
   v_lim=self.lm_head_valid_v if self.lm_head_valid_v>0 else int(self.lm_head_fp8.weight.shape[0])
   kw={'vocab_ids':self.lm_head_vocab_ids}if self.lm_head_vocab_ids is not None else{}
   li,lv,lse=lm_head_fp8_top3_conf_local(h_out_fp8,h_out_scale,self.lm_head_fp8.weight,self.lm_head_fp8.scale,self.vocab_start,v_lim,**kw)
   ids=self.comm.reduce_top3_conf(li,lv,lse)[0]if self.comm is not None else li
   t1,t2=(ids[:,0].contiguous(),ids[:,1].contiguous())
   if out_tok1 is not None:
    out_tok1.copy_(t1)
    t1=out_tok1
   if out_tok2 is not None:
    out_tok2.copy_(t2)
    t2=out_tok2
   return(t1,t2)
  local_logits=fp8_linear_prequant(h_out_fp8,h_out_scale,self.lm_head_fp8.weight,self.lm_head_fp8.scale)
  if self.comm is not None:
   ids,_=self.comm.distributed_top3_bf16_conf(local_logits,self.vocab_start,valid_v=self.lm_head_valid_v)
   t1,t2=(ids[:,0].contiguous(),ids[:,1].contiguous())
  else:
   v_slice=local_logits[:,:self.lm_head_valid_v]if self.lm_head_valid_v>0 else local_logits
   _,top2_i=torch.topk(v_slice.float(),k=2,dim=-1)
   t1,t2=((top2_i[:,0]+self.vocab_start).to(torch.int32),(top2_i[:,1]+self.vocab_start).to(torch.int32))
  if out_tok1 is not None:
   out_tok1.copy_(t1)
   t1=out_tok1
  if out_tok2 is not None:
   out_tok2.copy_(t2)
   t2=out_tok2
  return(t1,t2)
 def draft_step(self,input_ids,hidden_states,positions,kv_cache,slot_mapping_mtp,seq_lens,seq_ids,out_tok=None):
  if not self.use_bf16 and self.lm_head_int4 is not None:
   h_out=self.forward_hidden(input_ids,hidden_states,positions,kv_cache,slot_mapping_mtp,is_decode=True,seq_lens=seq_lens,q_seq_ids=seq_ids,return_fp8_out=False)
   return(h_out,self.greedy_sample_int4(h_out,out_tok=out_tok))
  if not self.use_bf16 and self.lm_head_fp8 is not None:
   h_out,h_out_fp8,h_out_scale=self.forward_hidden(input_ids,hidden_states,positions,kv_cache,slot_mapping_mtp,is_decode=True,seq_lens=seq_lens,q_seq_ids=seq_ids,return_fp8_out=True)
   if h_out_fp8 is not None:
    tok=self.greedy_sample_fp8(h_out_fp8,h_out_scale,out_tok=out_tok)
    return(h_out,tok)
   tok=self.greedy_sample(h_out)
   if out_tok is not None:
    out_tok.copy_(tok)
    tok=out_tok
   return(h_out,tok)
  h_out=self.forward_hidden(input_ids,hidden_states,positions,kv_cache,slot_mapping_mtp,is_decode=True,seq_lens=seq_lens,q_seq_ids=seq_ids)
  tok=self.greedy_sample(h_out)
  if out_tok is not None:
   out_tok.copy_(tok)
   tok=out_tok
  return(h_out,tok)
 def forward_eagle2_top3_conf(self,input_ids,hidden_states,positions,kv_cache,slot_mapping_mtp,seq_lens,seq_ids,tree_ops,ar_buf):
  if not self.use_bf16 and self.lm_head_fp8 is not None:
   h_out,h_fp8,h_sc=self.forward_hidden(input_ids,hidden_states,positions,kv_cache,slot_mapping_mtp,is_decode=True,seq_lens=seq_lens,q_seq_ids=seq_ids,return_fp8_out=True)
   if h_fp8 is not None and self.comm is not None and(os.environ.get('Q1_MTP_TOP3_WGMMA','1')!='0'):
    v_lim=self.lm_head_valid_v if self.lm_head_valid_v>0 else int(self.lm_head_fp8.weight.shape[0])
    kw={'vocab_ids':self.lm_head_vocab_ids}if self.lm_head_vocab_ids is not None else{}
    li,lv,lse=lm_head_fp8_top3_conf_local(h_fp8,h_sc,self.lm_head_fp8.weight,self.lm_head_fp8.scale,self.vocab_start,v_lim,**kw)
    oi,op=self.comm.reduce_top3_conf(li,lv,lse)
    return(h_out,oi,op)
   logits=fp8_linear_prequant(h_fp8,h_sc,self.lm_head_fp8.weight,self.lm_head_fp8.scale)if h_fp8 is not None else F.linear(h_out,self.lm_head_w)
  elif not self.use_bf16 and self.lm_head_int4 is not None:
   h_out=self.forward_hidden(input_ids,hidden_states,positions,kv_cache,slot_mapping_mtp,is_decode=True,seq_lens=seq_lens,q_seq_ids=seq_ids,return_fp8_out=False)
   logits=int4_linear(h_out,self.lm_head_int4)
  else:
   h_out=self.forward_hidden(input_ids,hidden_states,positions,kv_cache,slot_mapping_mtp,is_decode=True,seq_lens=seq_lens,q_seq_ids=seq_ids)
   logits=F.linear(h_out,self.lm_head_w)
  v_lim=self.lm_head_valid_v if self.lm_head_valid_v>0 else int(logits.shape[-1])
  tree_ops.local_top3_lse_pack_bf16(logits,ar_buf,self.vocab_start,v_lim,self.tp_rank,self.tp_size)
  if self.tp_size>1:
   ar_buf=self._all_reduce(ar_buf)
  T=int(logits.shape[0])
  out_ids=torch.empty((T,3),device=logits.device,dtype=torch.int32)
  out_probs=torch.empty((T,3),device=logits.device,dtype=torch.float32)
  tree_ops.reduce_top3_from_ar_buf(ar_buf,out_ids,out_probs,self.tp_size)
  return(h_out,out_ids,out_probs)
 def refresh_kv_from_verify(self,drafts_2d,out_hids_3d,ver_pos,ver_sid,valid_mask,kv_cache):
  cfg=self.cfg
  lkv=kv_cache.mtp_kv
  if not self.use_bf16 and self.kv_proj is not None:
   if self.eh_h_off is not None:
    _,K=drafts_2d.shape
    h_n,h_fp8,h_scale,ref_pos,ref_slot=fused_mtp_refresh_hnorm_prep_fp8(out_hids_3d,ver_pos,ver_sid,valid_mask,self.hnorm,K,kv_cache.mtp_ring_size,kv_cache.block_size,kv_cache.mtp_blocks_per_seq,cfg.rms_norm_eps)
    off_out=fp8_linear_prequant(h_fp8,h_scale,self.eh_h_off.weight,self.eh_h_off.scale,w_swiz=self.eh_h_off.weight_swiz)
    _,x_fp8,x_scale=fused_mtp_eh_combine_norm_quant_fp8(drafts_2d.reshape(-1),self.eh_e_proj,self.eh_diag,h_n,off_out,self.attention_norm,cfg.rms_norm_eps)
   elif self.eh_proj_bf16 is not None:
    eh_bf16,ref_pos,ref_slot=fused_mtp_refresh_eh_prep_bf16(drafts_2d,out_hids_3d,ver_pos,ver_sid,valid_mask,self.embed_tokens,self.enorm,self.hnorm,kv_cache.mtp_ring_size,kv_cache.block_size,kv_cache.mtp_blocks_per_seq,cfg.rms_norm_eps)
    _,x_fp8,x_scale=bf16_linear_rmsnorm_quant_fp8(eh_bf16,self.eh_proj_bf16,self.attention_norm,cfg.rms_norm_eps)
   else:
    eh_fp8,eh_scale,ref_pos,ref_slot=fused_mtp_refresh_eh_prep_fp8(drafts_2d,out_hids_3d,ver_pos,ver_sid,valid_mask,self.embed_tokens,self.enorm,self.hnorm,kv_cache.mtp_ring_size,kv_cache.block_size,kv_cache.mtp_blocks_per_seq,cfg.rms_norm_eps)
    _,x_fp8,x_scale=fp8_linear_prequant_rmsnorm_quant(eh_fp8,eh_scale,self.eh_proj.weight,self.eh_proj.scale,self.attention_norm,cfg.rms_norm_eps)
   kv=fp8_linear_prequant(x_fp8,x_scale,self.kv_proj.weight,self.kv_proj.scale,w_swiz=self.kv_proj.weight_swiz)
   _=fused_qkv_norm_rope_store_kv(kv,self.q_norm,self.k_norm,ref_pos,self.cos_swa,self.sin_swa,lkv.k_cache,lkv.v_cache,lkv.k_scale,lkv.v_scale,ref_slot,0,self.n_kv_local,cfg.rms_norm_eps)
   return
  B,K=drafts_2d.shape
  K1=K+1
  ref_tok=drafts_2d.to(torch.int64).reshape(-1)
  ref_hid=out_hids_3d[:,:K,:].reshape(-1,cfg.hidden_size)
  ref_pos=ver_pos.view(B,K1)[:,1:].contiguous().reshape(-1)
  ref_sid=ver_sid.view(B,K1)[:,1:].contiguous().reshape(-1)
  ref_valid=valid_mask.unsqueeze(1).expand(B,K).reshape(-1)
  neg_ones=torch.full((B*K,),-1,device=ref_pos.device,dtype=torch.int32)
  ref_slot=torch.where(ref_valid,kv_cache.compute_slot_mapping(ref_sid,ref_pos,is_swa=True,is_mtp=True),neg_ones)
  self.refresh_kv_only(ref_tok,ref_hid,ref_pos,kv_cache,ref_slot)
 def refresh_kv_only(self,input_ids,hidden_states,positions,kv_cache,slot_mapping_mtp):
  cfg=self.cfg
  lkv=kv_cache.mtp_kv
  if not self.use_bf16:
   _,x_fp8,x_scale=self._eh_norm_proj(input_ids,hidden_states)
   if self.kv_proj is not None:
    kv=fp8_linear_prequant(x_fp8,x_scale,self.kv_proj.weight,self.kv_proj.scale,w_swiz=self.kv_proj.weight_swiz)
    _=fused_qkv_norm_rope_store_kv(kv,self.q_norm,self.k_norm,positions,self.cos_swa,self.sin_swa,lkv.k_cache,lkv.v_cache,lkv.k_scale,lkv.v_scale,slot_mapping_mtp,0,self.n_kv_local,cfg.rms_norm_eps)
    return
   qkv=fp8_linear_prequant(x_fp8,x_scale,self.qkv_proj.weight,self.qkv_proj.scale,w_swiz=self.qkv_proj.weight_swiz)
  else:
   embeds=F.embedding(input_ids,self.embed_tokens)
   e_n=rmsnorm(embeds,self.enorm,cfg.rms_norm_eps)
   h_n=rmsnorm(hidden_states,self.hnorm,cfg.rms_norm_eps)
   h_in=F.linear(torch.cat([e_n,h_n],dim=-1),self.eh_proj_bf16)
   x_norm=rmsnorm(h_in,self.attention_norm,cfg.rms_norm_eps)
   qkv=F.linear(x_norm,self.qkv_proj_bf16)
  _=fused_qkv_norm_rope_store_kv(qkv,self.q_norm,self.k_norm,positions,self.cos_swa,self.sin_swa,lkv.k_cache,lkv.v_cache,lkv.k_scale,lkv.v_scale,slot_mapping_mtp,self.n_q_local,self.n_kv_local,cfg.rms_norm_eps)
def load_iquest_q1_mtp_fp8(model_dir,tp_rank,tp_size,device,max_seq_len=32768,comm=None,use_bf16=True,mtp_dir=None,shared_embed_tokens=None,shared_lm_head_w=None):
 t0=time.perf_counter()
 mtp_dir=mtp_dir or os.path.join(model_dir,'mtp')
 cfg=IQuestQ1MTPConfig.from_dir(mtp_dir)
 mtp=IQuestQ1MTP(cfg,tp_rank=tp_rank,tp_size=tp_size,device=device,max_seq_len=max_seq_len,comm=comm,use_bf16=use_bf16)
 q_per_rank=cfg.num_attention_heads//tp_size*cfg.head_dim
 kv_per_rank=cfg.num_key_value_heads//tp_size*cfg.head_dim
 q_s,q_e=(tp_rank*q_per_rank,(tp_rank+1)*q_per_rank)
 kv_s,kv_e=(tp_rank*kv_per_rank,(tp_rank+1)*kv_per_rank)
 nk_per_rank=cfg.num_key_value_heads//tp_size
 nk_s,nk_e=(tp_rank*nk_per_rank,(tp_rank+1)*nk_per_rank)
 moe_i_per_rank=cfg.intermediate_size//tp_size
 mi_s,mi_e=(tp_rank*moe_i_per_rank,(tp_rank+1)*moe_i_per_rank)
 v_per_rank=cfg.vocab_size//tp_size
 v_s,v_e=(tp_rank*v_per_rank,(tp_rank+1)*v_per_rank)
 sf_path=os.path.join(mtp_dir,'model.safetensors')
 use_int4_lm=not use_bf16 and os.environ.get('Q1_MTP_LM_INT4','0')=='1'
 use_fp8_lm=not use_bf16 and(not use_int4_lm)and(os.environ.get('Q1_MTP_LM_BF16','0')!='1')
 if tp_rank==0:
  try:
   _mfd=os.open(sf_path,os.O_RDONLY)
   try:
    os.posix_fadvise(_mfd,0,os.fstat(_mfd).st_size,os.POSIX_FADV_WILLNEED)
   finally:
    os.close(_mfd)
  except(AttributeError,OSError):
   pass
 reused_embed=False
 reused_lm_head=False
 with safe_open(sf_path,framework='pt',device='cpu')as f:
  if shared_embed_tokens is not None and tuple(shared_embed_tokens.shape)==(cfg.vocab_size,cfg.hidden_size):
   if shared_embed_tokens.device==device and shared_embed_tokens.dtype==torch.bfloat16:
    mtp.embed_tokens=shared_embed_tokens
   else:
    mtp.embed_tokens=shared_embed_tokens.to(device=device,dtype=torch.bfloat16)
   reused_embed=True
  else:
   mtp.embed_tokens=f.get_tensor('embed_tokens.weight').to(device=device,dtype=torch.bfloat16)
  sl_k=int(os.environ.get('Q1_MTP_BPE_SHORTLIST','0'))if use_fp8_lm else 0
  sl_loc=None
  if sl_k>0:
   from.kernels.fused_cuda_ops import build_bpe_shortlist
   sl_all=build_bpe_shortlist(model_dir,sl_k,vocab_size=cfg.vocab_size,tp_size=tp_size)
   sl_per=int(sl_all.numel())//tp_size
   sl_loc=sl_all[tp_rank*sl_per:(tp_rank+1)*sl_per]
   lo,hi=(int(sl_loc[0]),int(sl_loc[-1])+1)
   if shared_lm_head_w is not None and tuple(shared_lm_head_w.shape)==(v_per_rank,cfg.hidden_size)and(lo>=v_s)and(hi<=v_e):
    lm_w_bf16=shared_lm_head_w.index_select(0,(sl_loc-v_s).to(device=shared_lm_head_w.device,dtype=torch.long)).to(device=device,dtype=torch.bfloat16).contiguous()
    reused_lm_head=True
   else:
    lm_w_bf16=f.get_slice('lm_head.weight')[lo:hi,:].index_select(0,(sl_loc-lo).long()).to(device=device,dtype=torch.bfloat16).contiguous()
  elif shared_lm_head_w is not None and tuple(shared_lm_head_w.shape)==(v_per_rank,cfg.hidden_size):
   if shared_lm_head_w.device==device and shared_lm_head_w.dtype==torch.bfloat16 and shared_lm_head_w.is_contiguous():
    lm_w_bf16=shared_lm_head_w
   else:
    lm_w_bf16=shared_lm_head_w.to(device=device,dtype=torch.bfloat16).contiguous()
   reused_lm_head=True
  else:
   lm_w_bf16=f.get_slice('lm_head.weight')[v_s:v_e,:].to(device=device,dtype=torch.bfloat16).contiguous()
  if use_int4_lm:
   mtp.lm_head_int4=quantize_weight_int4_asym_g128(lm_w_bf16)
   mtp.lm_head_valid_v=int(lm_w_bf16.shape[0])
   del lm_w_bf16
  elif use_fp8_lm:
   lm_q,lm_s=quantize_weight_fp8_per_channel(lm_w_bf16)
   v_local=lm_q.shape[0]
   v_pad=(v_local+63)//64*64
   if v_pad!=v_local:
    lm_q_pad=torch.zeros((v_pad,lm_q.shape[1]),device=device,dtype=torch.float8_e4m3fn)
    lm_q_pad[:v_local].copy_(lm_q)
    lm_s_pad=torch.ones((1,v_pad),device=device,dtype=torch.float32)
    lm_s_pad[:,:v_local].copy_(lm_s)
    mtp.lm_head_fp8=FP8Weight(lm_q_pad,lm_s_pad)
    del lm_q,lm_s
   else:
    mtp.lm_head_fp8=FP8Weight(lm_q,lm_s)
   if sl_loc is not None:
    vid=torch.zeros((v_pad,),device=device,dtype=torch.int32)
    vid[:v_local].copy_(sl_loc.to(device=device,dtype=torch.int32))
    mtp.lm_head_vocab_ids=vid
   mtp.lm_head_valid_v=v_local
   del lm_w_bf16
  else:
   mtp.lm_head_w=lm_w_bf16
  mtp.enorm=f.get_tensor('mtp.enorm.weight').to(device=device,dtype=torch.bfloat16).contiguous()
  mtp.hnorm=f.get_tensor('mtp.hnorm.weight').to(device=device,dtype=torch.bfloat16).contiguous()
  use_eh_split=not use_bf16 and cfg.hidden_size==3072 and(os.environ.get('Q1_MTP_EH_SPLIT','1')!='0')
  use_eh_bf16=not use_bf16 and(not use_eh_split)and(os.environ.get('Q1_MTP_EH_BF16','1')!='0')
  eh_w=f.get_tensor('mtp.eh_proj.weight').to(device=device,dtype=torch.bfloat16).contiguous()
  if use_eh_split:
   H=cfg.hidden_size
   V=int(mtp.embed_tokens.shape[0])
   w_e_t=eh_w[:,:H].float().t().contiguous()
   enorm_f=mtp.enorm.float()
   e_proj=torch.empty((V,H),device=device,dtype=torch.bfloat16)
   chunk=16384
   for r0 in range(0,V,chunk):
    r1=min(V,r0+chunk)
    emb=mtp.embed_tokens[r0:r1].float()
    rstd=torch.rsqrt(emb.pow(2).mean(dim=-1,keepdim=True)+cfg.rms_norm_eps)
    e_n=(emb*rstd*enorm_f).to(torch.bfloat16).float()
    e_proj[r0:r1].copy_((e_n@w_e_t).to(torch.bfloat16))
   mtp.eh_e_proj=e_proj
   del w_e_t,enorm_f
   w_h=eh_w[:,H:].clone()
   mtp.eh_diag=torch.diagonal(w_h).float().contiguous()
   w_h.fill_diagonal_(0.0)
   mtp.eh_h_off=FP8Weight(*quantize_weight_fp8_per_channel(w_h))
   if os.environ.get('Q1_DENSE_SWIZ','1')!='0'and device.type=='cuda'and(mtp.eh_h_off.weight.shape[0]%64==0)and(mtp.eh_h_off.weight.shape[1]%128==0):
    mtp.eh_h_off.weight_swiz=repack_weight_fp8_swiz128(mtp.eh_h_off.weight)
   del w_h,eh_w
  elif use_bf16 or use_eh_bf16:
   mtp.eh_proj_bf16=eh_w
  else:
   mtp.eh_proj=FP8Weight(*quantize_weight_fp8_per_channel(eh_w))
   del eh_w
  mtp.final_layernorm=f.get_tensor('mtp.final_layernorm.weight').to(device=device,dtype=torch.bfloat16).contiguous()
  pfx='mtp.mtp_model_layer'
  mtp.attention_norm=f.get_tensor(f'{pfx}.attention_norm.weight').to(device=device,dtype=torch.bfloat16).contiguous()
  mtp.attn_out_norm=f.get_tensor(f'{pfx}.attn_out_norm.weight').to(device=device,dtype=torch.bfloat16).contiguous()
  mtp.feed_forward_norm=f.get_tensor(f'{pfx}.feed_forward_norm.weight').to(device=device,dtype=torch.bfloat16).contiguous()
  mtp.ffn_out_norm=f.get_tensor(f'{pfx}.ffn_out_norm.weight').to(device=device,dtype=torch.bfloat16).contiguous()
  mtp.q_norm=f.get_tensor(f'{pfx}.self_attn.q_norm.weight').to(device=device,dtype=torch.bfloat16).contiguous()
  mtp.k_norm=f.get_tensor(f'{pfx}.self_attn.k_norm.weight').to(device=device,dtype=torch.bfloat16).contiguous()
  mtp.sink_k=f.get_slice(f'{pfx}.self_attn.sink_k')[nk_s:nk_e,:].to(device=device,dtype=torch.bfloat16).contiguous()
  q_w=f.get_slice(f'{pfx}.self_attn.q_proj.weight')[q_s:q_e,:].to(device=device,dtype=torch.bfloat16)
  k_w=f.get_slice(f'{pfx}.self_attn.k_proj.weight')[kv_s:kv_e,:].to(device=device,dtype=torch.bfloat16)
  v_w=f.get_slice(f'{pfx}.self_attn.v_proj.weight')[kv_s:kv_e,:].to(device=device,dtype=torch.bfloat16)
  qkv_w=torch.cat([q_w,k_w,v_w],dim=0).contiguous()
  del q_w,k_w,v_w
  o_w=f.get_slice(f'{pfx}.self_attn.o_proj.weight')[:,q_s:q_e].to(device=device,dtype=torch.bfloat16).contiguous()
  router_w=f.get_tensor(f'{pfx}.mlp.router.weight').to(device=device,dtype=torch.bfloat16).contiguous()
  fc_sl=f.get_slice(f'{pfx}.mlp.experts.fc')
  g_p=fc_sl[:,mi_s:mi_e,:].to(device=device,dtype=torch.bfloat16)
  u_p=fc_sl[:,cfg.intermediate_size+mi_s:cfg.intermediate_size+mi_e,:].to(device=device,dtype=torch.bfloat16)
  w13=torch.cat([g_p,u_p],dim=1).contiguous()
  del g_p,u_p
  w2=f.get_slice(f'{pfx}.mlp.experts.proj')[:,:,mi_s:mi_e].to(device=device,dtype=torch.bfloat16).contiguous()
  use_mtp_w4=not use_bf16 and os.environ.get('Q1_MTP_W4','0')=='1'and(tp_size in(4,8))and(cfg.num_experts==256)and(moe_i_per_rank in(192,384))and(cfg.hidden_size==3072)
  if use_bf16:
   mtp.qkv_proj_bf16=qkv_w
   mtp.kv_proj_bf16=qkv_w[q_per_rank:,:].contiguous()
   mtp.o_proj_bf16=o_w
   mtp.router_w=router_w
   mtp.w13_bf16=w13
   mtp.w2_bf16=w2
  else:
   mtp.qkv_proj=FP8Weight(*quantize_weight_fp8_per_channel(qkv_w))
   mtp.kv_proj=FP8Weight(mtp.qkv_proj.weight[q_per_rank:,:].contiguous(),mtp.qkv_proj.scale[:,q_per_rank:].contiguous())
   mtp.o_proj=FP8Weight(*quantize_weight_fp8_per_channel(o_w))
   if os.environ.get('Q1_DENSE_SWIZ','1')!='0'and device.type=='cuda':
    if mtp.qkv_proj.weight.shape[0]%64==0 and mtp.qkv_proj.weight.shape[1]%128==0:
     mtp.qkv_proj.weight_swiz=repack_weight_fp8_swiz128(mtp.qkv_proj.weight)
    if mtp.o_proj.weight.shape[0]%64==0 and mtp.o_proj.weight.shape[1]%128==0:
     mtp.o_proj.weight_swiz=repack_weight_fp8_swiz128(mtp.o_proj.weight)
    if mtp.kv_proj.weight.shape[0]%64==0 and mtp.kv_proj.weight.shape[1]%128==0:
     mtp.kv_proj.weight_swiz=repack_weight_fp8_swiz128(mtp.kv_proj.weight)
   del qkv_w,o_w
   if mtp.use_w4_gemv and tp_size==4 and(cfg.num_experts==256)and(moe_i_per_rank==384)and(cfg.hidden_size==3072):
    from.kernels.fp8_moe import pack_mtp_w4_flat_e2m1
    mtp.w13_w4_flat,mtp.w2_w4_flat=pack_mtp_w4_flat_e2m1(w13,w2)
   if use_mtp_w4:
    w13_w4_tp=quantize_pack_w13_fp4ex16(w13)
    w2_w4_tp=quantize_pack_w2_fp4ex16(w2)
    del w13,w2
    mtp.moe=FP8MoEWeights(router_w=router_w,w13_w4_tp=w13_w4_tp,w2_w4_tp=w2_w4_tp)
   else:
    w13_q,w13_s=quantize_experts_fp8_per_expert(w13)
    w2_q,w2_s=quantize_experts_fp8_per_expert(w2)
    del w13,w2
    mtp.moe=FP8MoEWeights(router_w=router_w,w13_fp8=w13_q,w13_scale=w13_s,w2_fp8=w2_q,w2_scale=w2_s)
 torch.cuda.synchronize(device)
 torch.cuda.empty_cache()
 if tp_rank==0:
  dtype_tag='BF16'if use_bf16 else'FP8 + W4A8 MoE'if use_mtp_w4 else'FP8 W8A8'
  if use_eh_split:
   dtype_tag+=' + ehSplit4x(E_proj+DiagFP8)'
  elif use_eh_bf16:
   dtype_tag+=' + ehBF16(fused)'
  if mtp.w13_w4_flat is not None:
   dtype_tag+=' + W4Gemv'
  if mtp.lm_head_vocab_ids is not None:
   dtype_tag+=f' + SL({mtp.lm_head_valid_v})'
  if reused_embed:
   dtype_tag+=' + shared_embed'
  if reused_lm_head:
   dtype_tag+=' + shared_lm_head'
  print(f'[LOADER] Loaded MTP layer ({dtype_tag}, TP={tp_size}) in {time.perf_counter()-t0:.2f}s',flush=True)
 return mtp
