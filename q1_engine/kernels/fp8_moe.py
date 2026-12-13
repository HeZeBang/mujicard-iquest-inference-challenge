from __future__ import annotations
import os
import torch
from. .ext_loader import load_q1_ext
from.fp8_ops import dynamic_quant_fp8_per_token
_WGMMA_MOE_MOD=None
_WGMMA_MOE_W4A8_MODS={}
_MTP_W4_GEMV_MOD=None
def get_w4_codebook():
 mode=os.environ.get('Q1_W4_CODEBOOK','e2m1').strip().lower()
 if mode in('','e2m1','fp4e2m1','fp4-e2m1'):
  return'e2m1'
 raise ValueError(f"Unsupported Q1_W4_CODEBOOK={mode!r}; expected 'e2m1'")
def _get_wgmma_moe_w4a8_module():
 mode=get_w4_codebook()
 mod=_WGMMA_MOE_W4A8_MODS.get(mode)
 if mod is not None:
  return mod
 if mode=='e2m1':
  name='q1_wgmma_moe_w4a8_e2m1'
  cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a','-DQ1_W4_E2M1=1']
 else:
  name='q1_wgmma_moe_w4a8'
  cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a']
 mod=load_q1_ext(name=name,src_filename='wgmma_moe_w4a8.cu',extra_cuda_cflags=cflags,extra_ldflags=['-lcuda'])
 _WGMMA_MOE_W4A8_MODS[mode]=mod
 return mod
def quantize_pack_w13_fp4ex16(w13_bf16):
 return _get_wgmma_moe_w4a8_module().quantize_pack_w13_fp4ex16(w13_bf16)
def quantize_pack_w13_fp4ex16_to_tp(w13_bf16,send_tp):
 mod=_get_wgmma_moe_w4a8_module()
 if hasattr(mod,'quantize_pack_w13_fp4ex16_to_tp'):
  mod.quantize_pack_w13_fp4ex16_to_tp(w13_bf16,send_tp)
  return True
 return False
def quantize_pack_w2_fp4ex16(w2_bf16):
 return _get_wgmma_moe_w4a8_module().quantize_pack_w2_fp4ex16(w2_bf16)
def quantize_pack_w2_fp4ex16_to_tp(w2_bf16,send_tp):
 mod=_get_wgmma_moe_w4a8_module()
 if hasattr(mod,'quantize_pack_w2_fp4ex16_to_tp'):
  mod.quantize_pack_w2_fp4ex16_to_tp(w2_bf16,send_tp)
  return True
 return False
def fused_moe_w4a8(x,w13_w4_ep,w2_w4_ep,w13_w4_tp,w2_w4_tp,topk_weights,topk_ids,x_fp8=None,x_scale=None,return_f32=False,ep_rank=-1,ep_contiguous=False,tp_max_t=48,out_f32=None,skip_zero_out=False):
 M,H=x.shape
 if x_fp8 is None or x_scale is None:
  x_fp8,x_scale=dynamic_quant_fp8_per_token(x.contiguous())
 xs_1d=x_scale.view(-1)
 mod=_get_wgmma_moe_w4a8_module()
 assert w13_w4_tp is not None and w2_w4_tp is not None
 if M<=4096:
  return mod.wgmma_moe_w4a8_tp_forward(x_fp8,xs_1d,w13_w4_tp,w2_w4_tp,topk_weights,topk_ids,return_f32,out_f32,skip_zero_out)
 if out_f32 is not None and return_f32:
  out_view=out_f32.view(-1)[:M*H].view(M,H)
  for s in range(0,M,4096):
   e_idx=min(M,s+4096)
   mod.wgmma_moe_w4a8_tp_forward(x_fp8[s:e_idx],xs_1d[s:e_idx],w13_w4_tp,w2_w4_tp,topk_weights[s:e_idx],topk_ids[s:e_idx],True,out_view[s:e_idx],skip_zero_out)
  return out_view
 out=torch.empty((M,H),device=x.device,dtype=torch.float32 if return_f32 else torch.bfloat16)
 for s in range(0,M,4096):
  e_idx=min(M,s+4096)
  chunk=mod.wgmma_moe_w4a8_tp_forward(x_fp8[s:e_idx],xs_1d[s:e_idx],w13_w4_tp,w2_w4_tp,topk_weights[s:e_idx],topk_ids[s:e_idx],return_f32)
  out[s:e_idx].copy_(chunk)
 return out
def _get_mtp_w4_cluster_gemv_module():
 global _MTP_W4_GEMV_MOD
 if _MTP_W4_GEMV_MOD is None:
  _MTP_W4_GEMV_MOD=load_q1_ext(name='q1_mtp_w4_cluster_gemv',src_filename='mtp_w4_cluster_gemv.cu',extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a','-DQ1_W4_E2M1=1'],extra_ldflags=['-lcuda'])
 return _MTP_W4_GEMV_MOD
def pack_mtp_w4_flat_e2m1(w13_bf16,w2_bf16):
 q13,s13,q2,s2=_get_mtp_w4_cluster_gemv_module().pack_mtp_w4_flat_e2m1(w13_bf16.contiguous(),w2_bf16.contiguous())
 return((q13,s13),(q2,s2))
def fused_mtp_w4_cluster_gemv(x_bf16,w13_w4_tp,w2_w4_tp,topk_weights,topk_ids,out_f32=None,return_f32=True):
 return _get_mtp_w4_cluster_gemv_module().mtp_w4_cluster_gemv(x_bf16.contiguous(),topk_ids.contiguous(),topk_weights.contiguous(),w13_w4_tp[0],w13_w4_tp[1],w2_w4_tp[0],w2_w4_tp[1],out_f32,bool(return_f32),False)
def _get_wgmma_moe_module():
 global _WGMMA_MOE_MOD
 if _WGMMA_MOE_MOD is not None:
  return _WGMMA_MOE_MOD
 _WGMMA_MOE_MOD=load_q1_ext(name='q1_wgmma_moe',src_filename='wgmma_moe.cu',extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a'],extra_ldflags=['-lcuda'])
 return _WGMMA_MOE_MOD
def fused_moe_fp8(x,w13_fp8,w13_scale,w2_fp8,w2_scale,topk_weights,topk_ids,cfg_override=None,x_fp8=None,x_scale=None,return_f32=False,ep_rank=-1,ep_size=1,ep_contiguous=False,out_f32=None,skip_zero_out=False):
 M,H=x.shape
 E,two_I,_=w13_fp8.shape
 I=two_I//2
 top_k=topk_ids.shape[1]
 assert E==256 and H==3072 and(I==384)and(top_k==8)and(M>0)
 if x_fp8 is None or x_scale is None:
  x_fp8,x_scale=dynamic_quant_fp8_per_token(x.contiguous())
 xs_1d=x_scale.view(-1)
 mod=_get_wgmma_moe_module()
 if M<=4096:
  if return_f32:
   return mod.wgmma_moe_fp8_i384_f32_out(x_fp8,xs_1d,w13_fp8,w13_scale,w2_fp8,w2_scale,topk_weights,topk_ids,out_f32,skip_zero_out)
  out=torch.empty((M,H),device=x.device,dtype=torch.bfloat16)
  mod.wgmma_moe_fp8_i384(x_fp8,xs_1d,w13_fp8,w13_scale,w2_fp8,w2_scale,topk_weights,topk_ids,out)
  return out
 out=torch.empty((M,H),device=x.device,dtype=torch.float32 if return_f32 else torch.bfloat16)
 for s in range(0,M,4096):
  e_idx=min(M,s+4096)
  if return_f32:
   out[s:e_idx].copy_(mod.wgmma_moe_fp8_i384_f32_out(x_fp8[s:e_idx],xs_1d[s:e_idx],w13_fp8,w13_scale,w2_fp8,w2_scale,topk_weights[s:e_idx],topk_ids[s:e_idx]))
  else:
   mod.wgmma_moe_fp8_i384(x_fp8[s:e_idx],xs_1d[s:e_idx],w13_fp8,w13_scale,w2_fp8,w2_scale,topk_weights[s:e_idx],topk_ids[s:e_idx],out[s:e_idx])
 return out
def fused_moe_bf16(x,w13_bf16,w2_bf16,topk_weights,topk_ids):
 M,H=x.shape
 I=w13_bf16.shape[1]//2
 out=torch.zeros((M,H),device=x.device,dtype=torch.float32)
 flat_e=topk_ids.reshape(-1)
 flat_w=topk_weights.reshape(-1).float()
 tok_idx=torch.arange(M,device=x.device).repeat_interleave(topk_ids.shape[1])
 for e in flat_e.unique().tolist():
  if e<0:
   continue
  mask=flat_e==e
  ti=tok_idx[mask]
  gu=torch.nn.functional.linear(x[ti],w13_bf16[e])
  g,u=gu.split([I,I],dim=-1)
  act=(torch.nn.functional.silu(g.float())*u.float()).to(torch.bfloat16)
  y=torch.nn.functional.linear(act,w2_bf16[e]).float()*flat_w[mask].unsqueeze(-1)
  out.index_add_(0,ti,y)
 return out.to(torch.bfloat16)
