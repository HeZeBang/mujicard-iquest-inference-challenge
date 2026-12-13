from __future__ import annotations
from dataclasses import dataclass
import torch
from. .ext_loader import load_q1_ext
_WGMMA_INT4_MOD=None
def get_int4_module():
 global _WGMMA_INT4_MOD
 if _WGMMA_INT4_MOD is not None:
  return _WGMMA_INT4_MOD
 _WGMMA_INT4_MOD=load_q1_ext(name='q1_wgmma_int4_u4s8',src_filename='wgmma_int4_u4s8.cu',extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a','--use_fast_math'])
 return _WGMMA_INT4_MOD
@dataclass
class INT4Weight:
 w_fused:torch.Tensor
 n_valid:int
 k_dim:int
def quantize_weight_int4_asym_g128(w_bf16):
 w_fused=get_int4_module().quantize_pack_wgmma_int4_g128(w_bf16.contiguous())
 return INT4Weight(w_fused=w_fused,n_valid=int(w_bf16.shape[0]),k_dim=int(w_bf16.shape[1]))
quantize_weight_int4_asym_g64=quantize_weight_int4_asym_g128
def int4_linear(x_bf16,w,out=None):
 M=x_bf16.shape[0]
 if out is None:
  out=torch.empty((M,w.n_valid),device=x_bf16.device,dtype=torch.bfloat16)
 mod=get_int4_module()
 if M<=16:
  mod.wgmma_int4_u4s8_linear_bf16(x_bf16,w.w_fused,out)
 else:
  for s in range(0,M,16):
   e=min(s+16,M)
   mod.wgmma_int4_u4s8_linear_bf16(x_bf16[s:e],w.w_fused,out[s:e])
 return out
_FA=__import__('os').environ.get('Q1_INT4_FUSED_ARGMAX','1')!='0'
def int4_fa(x,w,c,vs,o=None):
 M=x.shape[0]
 if not _FA or M>16 or(not c)or(not c.nvls_enabled):
  return None
 d=x.device
 v=torch.empty((M,),device=d,dtype=torch.float)
 i=torch.empty((M,),device=d,dtype=torch.int32)
 get_int4_module().wgmma_int4_u4s8_local_argmax(x,w.w_fused,v,i,w.n_valid)
 o=torch.empty_like(i)if o is None else o
 c.ctx.nvls_arg1(v,i,int(vs),o)
 return o
