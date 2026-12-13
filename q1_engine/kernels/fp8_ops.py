from __future__ import annotations
import os
import torch
import triton
import triton.language as tl
from. .ext_loader import load_q1_ext
FP8_E4M3_MAX=448.0
_SMALL_M_GEMM_MOD=None
def _get_small_m_gemm_module():
 global _SMALL_M_GEMM_MOD
 if _SMALL_M_GEMM_MOD is not None:
  return _SMALL_M_GEMM_MOD
 _SMALL_M_GEMM_MOD=load_q1_ext(name='q1_small_m_fp8_gemm',src_filename='small_m_fp8_gemm.cu',extra_cuda_cflags=['-O3','-gencode=arch=compute_90a,code=sm_90a'],extra_ldflags=['-lcuda'])
 return _SMALL_M_GEMM_MOD
def _use_custom_small_m(M,N,K):
 if os.environ.get('Q1_DISABLE_CUSTOM_GEMM','0')=='1':
  return False
 if M<=0 or N%64!=0 or K%128!=0:
  return False
 if N<=2048 and K>=2048 and(M<=896):
  return True
 if N==3072 and K in(768,1536,3072):
  return M<=256 or 448<=M<=640 or 896<=M<=1024
 if N>=2048 and K<=1024 and(M<=256):
  return True
 if N==3072 and K==6144 and(M<=256 or 448<=M<=512):
  return True
 if N>=16384 and K==3072 and(M<=64):
  return True
 return False
def quantize_weight_fp8_per_channel(w):
 w_f32=w.float()
 amax=w_f32.abs().amax(dim=-1,keepdim=True).clamp(min=1e-12)
 scale=amax/FP8_E4M3_MAX
 w_q=(w_f32/scale).clamp(-FP8_E4M3_MAX,FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
 w_scale=scale.squeeze(-1).unsqueeze(0).contiguous()
 return(w_q,w_scale)
def quantize_experts_fp8_per_expert(w):
 E=int(w.shape[0])
 amax=w.abs().amax(dim=(1,2)).float().clamp(min=1e-12)
 scale=(amax/FP8_E4M3_MAX).contiguous()
 if E<=32:
  w_q=(w.float()/scale[:,None,None]).clamp(-FP8_E4M3_MAX,FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
  return(w_q,scale)
 w_q=torch.empty(w.shape,device=w.device,dtype=torch.float8_e4m3fn)
 for e0 in range(0,E,32):
  e1=min(E,e0+32)
  w_q[e0:e1].copy_((w[e0:e1].float()/scale[e0:e1,None,None]).clamp(-FP8_E4M3_MAX,FP8_E4M3_MAX).to(torch.float8_e4m3fn))
 return(w_q,scale)
@triton.jit
def _dynamic_quant_fp8_per_token_kernel(X_ptr,Q_ptr,S_ptr,stride_x,stride_q,K:tl.constexpr,BLOCK_K:tl.constexpr):
 row=tl.program_id(0)
 cols=tl.arange(0,BLOCK_K)
 mask=cols<K
 x=tl.load(X_ptr+row*stride_x+cols,mask=mask,other=0.0).to(tl.float32)
 amax=tl.max(tl.abs(x),axis=0)
 scale=tl.maximum(amax/448.0,1e-12)
 q=tl.clamp(x/scale,-448.0,448.0).to(tl.float8e4nv)
 tl.store(Q_ptr+row*stride_q+cols,q,mask=mask)
 tl.store(S_ptr+row,scale)
def dynamic_quant_fp8_per_token(x):
 M,K=x.shape
 x_fp8=torch.empty((M,K),device=x.device,dtype=torch.float8_e4m3fn)
 x_scale=torch.empty((M,1),device=x.device,dtype=torch.float32)
 BLOCK_K=triton.next_power_of_2(K)
 _dynamic_quant_fp8_per_token_kernel[M,](x,x_fp8,x_scale,x.stride(0),x_fp8.stride(0),K=K,BLOCK_K=BLOCK_K,num_warps=8 if BLOCK_K>=2048 else 4)
 return(x_fp8,x_scale)
@triton.jit
def _silu_mul_quant_fp8_kernel(GU_ptr,Q_ptr,S_ptr,stride_gu,stride_q,H:tl.constexpr,BLOCK_H:tl.constexpr):
 row=tl.program_id(0)
 cols=tl.arange(0,BLOCK_H)
 mask=cols<H
 g=tl.load(GU_ptr+row*stride_gu+cols,mask=mask,other=0.0).to(tl.float32)
 u=tl.load(GU_ptr+row*stride_gu+H+cols,mask=mask,other=0.0).to(tl.float32)
 act=(g*tl.sigmoid(g)*u).to(GU_ptr.dtype.element_ty).to(tl.float32)
 amax=tl.max(tl.abs(act),axis=0)
 scale=tl.maximum(amax/448.0,1e-12)
 q=tl.clamp(act/scale,-448.0,448.0).to(tl.float8e4nv)
 tl.store(Q_ptr+row*stride_q+cols,q,mask=mask)
 tl.store(S_ptr+row,scale)
def silu_mul_quant_fp8(gu):
 M,two_h=gu.shape
 H=two_h//2
 q_fp8=torch.empty((M,H),device=gu.device,dtype=torch.float8_e4m3fn)
 q_scale=torch.empty((M,1),device=gu.device,dtype=torch.float32)
 BLOCK_H=triton.next_power_of_2(H)
 _silu_mul_quant_fp8_kernel[M,](gu,q_fp8,q_scale,gu.stride(0),q_fp8.stride(0),H=H,BLOCK_H=BLOCK_H,num_warps=8 if BLOCK_H>=2048 else 4)
 return(q_fp8,q_scale)
def _use_dense_swiz():
 return os.environ.get('Q1_DENSE_SWIZ','1')!='0'
def repack_weight_fp8_swiz128(w_fp8):
 return _get_small_m_gemm_module().repack_fp8_swiz128(w_fp8.contiguous())
def can_fp8_linear_direct_out(M,N,K):
 if _use_custom_small_m(M,N,K):
  return True
 return os.environ.get('Q1_NVLS_DIRECT_SCALED_MM','1')=='1'
def fp8_linear_prequant(x_fp8,x_scale,w_fp8,w_scale,out=None,w_swiz=None):
 M,K=x_fp8.shape
 N=w_fp8.shape[0]
 if w_swiz is not None and 0<M<=16 and _use_dense_swiz()and(os.environ.get('Q1_DISABLE_CUSTOM_GEMM','0')!='1')and x_fp8.is_contiguous()and w_swiz.is_contiguous():
  out_buf=torch.empty((M,N),device=x_fp8.device,dtype=torch.bfloat16)if out is None else out
  if _get_small_m_gemm_module().small_m_fp8_linear_swiz(x_fp8,x_scale,w_swiz,w_scale,out_buf):
   return out_buf
 if _use_custom_small_m(M,N,K)and x_fp8.is_contiguous()and w_fp8.is_contiguous():
  if out is None:
   out=torch.empty((M,N),device=x_fp8.device,dtype=torch.bfloat16)
  _get_small_m_gemm_module().small_m_fp8_linear(x_fp8,x_scale,w_fp8,w_scale,out,0)
  return out
 if out is not None:
  return torch._scaled_mm(x_fp8,w_fp8.t(),scale_a=x_scale,scale_b=w_scale,out_dtype=torch.bfloat16,out=out)
 return torch._scaled_mm(x_fp8,w_fp8.t(),scale_a=x_scale,scale_b=w_scale,out_dtype=torch.bfloat16)
def fp8_linear_prequant_rmsnorm_quant(x_fp8,x_scale,w_fp8,w_scale,norm_w,eps=1e-06):
 M,K=x_fp8.shape
 N=w_fp8.shape[0]
 if M>0 and M<=128 and(N==3072)and(K>=512)and(K%128==0)and(os.environ.get('Q1_DISABLE_CUSTOM_GEMM','0')!='1')and x_fp8.is_contiguous()and w_fp8.is_contiguous()and norm_w.is_contiguous():
  out_bf16=torch.empty((M,N),device=x_fp8.device,dtype=torch.bfloat16)
  out_fp8=torch.empty((M,N),device=x_fp8.device,dtype=torch.float8_e4m3fn)
  out_q_scale=torch.empty((M,1),device=x_fp8.device,dtype=torch.float32)
  _get_small_m_gemm_module().small_m_fp8_linear_rmsnorm_quant(x_fp8,x_scale,w_fp8,w_scale,norm_w,out_bf16,out_fp8,out_q_scale,eps)
  return(out_bf16,out_fp8,out_q_scale)
 from.norm_rope import rmsnorm_quant_fp8
 out_bf16=fp8_linear_prequant(x_fp8,x_scale,w_fp8,w_scale)
 _,out_fp8,out_q_scale=rmsnorm_quant_fp8(out_bf16,norm_w,eps)
 return(out_bf16,out_fp8,out_q_scale)
def fp8_linear(x,w_fp8,w_scale,out=None,w_swiz=None):
 orig_shape=x.shape
 K=orig_shape[-1]
 x_2d=x.reshape(-1,K).contiguous()
 x_fp8,x_scale=dynamic_quant_fp8_per_token(x_2d)
 out_2d=out.view(-1,w_fp8.shape[0])if out is not None else None
 y=fp8_linear_prequant(x_fp8,x_scale,w_fp8,w_scale,out=out_2d,w_swiz=w_swiz)
 return y.view(*orig_shape[:-1],w_fp8.shape[0])
def fp8_lm_head_local_argmax(x_fp8,x_scale,w_fp8,w_scale,vocab_start=0,valid_v=0,need_val_idx=False):
 M=x_fp8.shape[0]
 dev=x_fp8.device
 out_max_val=torch.empty((M if need_val_idx else 0,),device=dev,dtype=torch.float32)
 out_local_idx=torch.empty((M if need_val_idx else 0,),device=dev,dtype=torch.int32)
 out_packed_u64=torch.empty((M,),device=dev,dtype=torch.int64)
 _get_small_m_gemm_module().small_m_fp8_lm_head_argmax(x_fp8.contiguous(),x_scale.contiguous(),w_fp8,w_scale,out_max_val,out_local_idx,out_packed_u64,int(vocab_start),int(valid_v))
 return(out_max_val,out_local_idx,out_packed_u64)
