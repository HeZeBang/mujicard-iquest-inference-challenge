from __future__ import annotations
import torch
import triton
import triton.language as tl
@triton.jit
def _rmsnorm_kernel(X_ptr,W_ptr,Y_ptr,stride_x,stride_y,N:tl.constexpr,EPS:tl.constexpr,BLOCK_N:tl.constexpr):
 row=tl.program_id(0)
 cols=tl.arange(0,BLOCK_N)
 mask=cols<N
 x=tl.load(X_ptr+row*stride_x+cols,mask=mask,other=0.0).to(tl.float32)
 w=tl.load(W_ptr+cols,mask=mask,other=0.0).to(tl.float32)
 var=tl.sum(x*x,axis=0)/N
 rstd=tl.rsqrt(var+EPS)
 y=x*rstd*w
 tl.store(Y_ptr+row*stride_y+cols,y.to(Y_ptr.dtype.element_ty),mask=mask)
def rmsnorm(x,weight,eps=1e-06):
 orig_shape=x.shape
 N=orig_shape[-1]
 x_2d=x.reshape(-1,N)
 M=x_2d.shape[0]
 y=torch.empty_like(x_2d)
 BLOCK_N=triton.next_power_of_2(N)
 num_warps=8 if BLOCK_N>=2048 else 4
 _rmsnorm_kernel[M,](x_2d,weight,y,x_2d.stride(0),y.stride(0),N=N,EPS=eps,BLOCK_N=BLOCK_N,num_warps=num_warps)
 return y.view(orig_shape)
@triton.jit
def _rmsnorm_residual_add_scale_kernel(RES_ptr,X_ptr,W_ptr,Y_ptr,stride_r,stride_x,stride_y,SCALE:tl.constexpr,N:tl.constexpr,EPS:tl.constexpr,BLOCK_N:tl.constexpr):
 row=tl.program_id(0)
 cols=tl.arange(0,BLOCK_N)
 mask=cols<N
 res=tl.load(RES_ptr+row*stride_r+cols,mask=mask,other=0.0).to(tl.float32)
 x=tl.load(X_ptr+row*stride_x+cols,mask=mask,other=0.0).to(tl.float32)
 w=tl.load(W_ptr+cols,mask=mask,other=0.0).to(tl.float32)
 var=tl.sum(x*x,axis=0)/N
 rstd=tl.rsqrt(var+EPS)
 norm_x=(x*rstd*w).to(X_ptr.dtype.element_ty).to(tl.float32)
 y=res+norm_x*SCALE
 tl.store(Y_ptr+row*stride_y+cols,y.to(Y_ptr.dtype.element_ty),mask=mask)
def residual_add_rmsnorm(residual,x,weight,scale=1.0,eps=1e-06):
 orig_shape=x.shape
 N=orig_shape[-1]
 r_2d=residual.reshape(-1,N)
 x_2d=x.reshape(-1,N)
 M=x_2d.shape[0]
 y=torch.empty_like(r_2d)
 BLOCK_N=triton.next_power_of_2(N)
 _rmsnorm_residual_add_scale_kernel[M,](r_2d,x_2d,weight,y,r_2d.stride(0),x_2d.stride(0),y.stride(0),SCALE=scale,N=N,EPS=eps,BLOCK_N=BLOCK_N,num_warps=8 if BLOCK_N>=2048 else 4)
 return y.view(orig_shape)
@triton.jit
def _residual_add_scale_kernel(RES_ptr,X_ptr,Y_ptr,SCALE:tl.constexpr,N_ELEM,BLOCK:tl.constexpr):
 pid=tl.program_id(0)
 offs=pid*BLOCK+tl.arange(0,BLOCK)
 mask=offs<N_ELEM
 r=tl.load(RES_ptr+offs,mask=mask,other=0.0).to(tl.float32)
 x=tl.load(X_ptr+offs,mask=mask,other=0.0).to(tl.float32)
 y=r+x*SCALE
 tl.store(Y_ptr+offs,y.to(Y_ptr.dtype.element_ty),mask=mask)
def residual_add_scale(residual,x,scale):
 y=torch.empty_like(residual)
 n=residual.numel()
 BLOCK=1024
 _residual_add_scale_kernel[triton.cdiv(n,BLOCK),](residual,x,y,SCALE=scale,N_ELEM=n,BLOCK=BLOCK,num_warps=4)
 return y
@triton.jit
def _rmsnorm_quant_fp8_kernel(X_ptr,W_ptr,Y_BF16_ptr,Y_FP8_ptr,Y_SCALE_ptr,stride_x,stride_yb,stride_yq,N:tl.constexpr,EPS:tl.constexpr,BLOCK_N:tl.constexpr):
 row=tl.program_id(0)
 cols=tl.arange(0,BLOCK_N)
 mask=cols<N
 x=tl.load(X_ptr+row*stride_x+cols,mask=mask,other=0.0).to(tl.float32)
 w=tl.load(W_ptr+cols,mask=mask,other=0.0).to(tl.float32)
 var=tl.sum(x*x,axis=0)/N
 rstd=tl.rsqrt(var+EPS)
 y_bf16=(x*rstd*w).to(tl.bfloat16)
 tl.store(Y_BF16_ptr+row*stride_yb+cols,y_bf16,mask=mask)
 y_f32=tl.where(mask,y_bf16.to(tl.float32),0.0)
 amax=tl.max(tl.abs(y_f32),axis=0)
 scale=tl.maximum(amax/448.0,1e-12)
 yq=tl.clamp(y_f32/scale,-448.0,448.0).to(tl.float8e4nv)
 tl.store(Y_FP8_ptr+row*stride_yq+cols,yq,mask=mask)
 tl.store(Y_SCALE_ptr+row,scale)
def rmsnorm_quant_fp8(x,weight,eps=1e-06):
 M,N=x.shape
 y_bf16=torch.empty((M,N),device=x.device,dtype=torch.bfloat16)
 y_fp8=torch.empty((M,N),device=x.device,dtype=torch.float8_e4m3fn)
 y_scale=torch.empty((M,1),device=x.device,dtype=torch.float32)
 BLOCK_N=triton.next_power_of_2(N)
 _rmsnorm_quant_fp8_kernel[M,](x,weight,y_bf16,y_fp8,y_scale,x.stride(0),y_bf16.stride(0),y_fp8.stride(0),N=N,EPS=eps,BLOCK_N=BLOCK_N,num_warps=8 if BLOCK_N>=2048 else 4)
 return(y_bf16,y_fp8,y_scale)
@triton.jit
def _residual_add_scale_rmsnorm_quant_fp8_kernel(RES_ptr,X_ptr,W_ptr,Y_BF16_ptr,Y_FP8_ptr,Y_SCALE_ptr,stride_r,stride_x,stride_yb,stride_yq,SCALE:tl.constexpr,N:tl.constexpr,EPS:tl.constexpr,BLOCK_N:tl.constexpr):
 row=tl.program_id(0)
 cols=tl.arange(0,BLOCK_N)
 mask=cols<N
 res=tl.load(RES_ptr+row*stride_r+cols,mask=mask,other=0.0).to(tl.float32)
 x=tl.load(X_ptr+row*stride_x+cols,mask=mask,other=0.0).to(tl.float32)
 w=tl.load(W_ptr+cols,mask=mask,other=0.0).to(tl.float32)
 out_bf16=(res+x*SCALE).to(tl.bfloat16)
 out_f32=tl.where(mask,out_bf16.to(tl.float32),0.0)
 var=tl.sum(out_f32*out_f32,axis=0)/N
 rstd=tl.rsqrt(var+EPS)
 y_bf16=(out_f32*rstd*w).to(tl.bfloat16)
 tl.store(Y_BF16_ptr+row*stride_yb+cols,y_bf16,mask=mask)
 y_f32=tl.where(mask,y_bf16.to(tl.float32),0.0)
 amax=tl.max(tl.abs(y_f32),axis=0)
 scale=tl.maximum(amax/448.0,1e-12)
 yq=tl.clamp(y_f32/scale,-448.0,448.0).to(tl.float8e4nv)
 tl.store(Y_FP8_ptr+row*stride_yq+cols,yq,mask=mask)
 tl.store(Y_SCALE_ptr+row,scale)
def residual_add_scale_rmsnorm_quant_fp8(residual,x,weight,scale,eps=1e-06):
 M,N=x.shape
 y_bf16=torch.empty((M,N),device=x.device,dtype=torch.bfloat16)
 y_fp8=torch.empty((M,N),device=x.device,dtype=torch.float8_e4m3fn)
 y_scale=torch.empty((M,1),device=x.device,dtype=torch.float32)
 BLOCK_N=triton.next_power_of_2(N)
 _residual_add_scale_rmsnorm_quant_fp8_kernel[M,](residual,x,weight,y_bf16,y_fp8,y_scale,residual.stride(0),x.stride(0),y_bf16.stride(0),y_fp8.stride(0),SCALE=scale,N=N,EPS=eps,BLOCK_N=BLOCK_N,num_warps=8 if BLOCK_N>=2048 else 4)
 return(y_bf16,y_fp8,y_scale)
@triton.jit
def _post_attn_fused_norm_quant_fp8_kernel(RES_ptr,AO_ptr,W_AO_ptr,W_FFN_ptr,H_ptr,FFN_BF16_ptr,FFN_FP8_ptr,FFN_SCALE_ptr,stride_r,stride_ao,stride_h,stride_fb,stride_fq,ATTN_SCALE:tl.constexpr,N:tl.constexpr,EPS:tl.constexpr,BLOCK_N:tl.constexpr):
 row=tl.program_id(0)
 cols=tl.arange(0,BLOCK_N)
 mask=cols<N
 res=tl.load(RES_ptr+row*stride_r+cols,mask=mask,other=0.0).to(tl.float32)
 ao=tl.load(AO_ptr+row*stride_ao+cols,mask=mask,other=0.0).to(tl.float32)
 w_ao=tl.load(W_AO_ptr+cols,mask=mask,other=0.0).to(tl.float32)
 var_ao=tl.sum(ao*ao,axis=0)/N
 rstd_ao=tl.rsqrt(var_ao+EPS)
 norm_ao=(ao*rstd_ao*w_ao).to(tl.bfloat16).to(tl.float32)
 h_bf16=(res+norm_ao*ATTN_SCALE).to(tl.bfloat16)
 tl.store(H_ptr+row*stride_h+cols,h_bf16,mask=mask)
 h_f32=tl.where(mask,h_bf16.to(tl.float32),0.0)
 var_h=tl.sum(h_f32*h_f32,axis=0)/N
 rstd_h=tl.rsqrt(var_h+EPS)
 w_ffn=tl.load(W_FFN_ptr+cols,mask=mask,other=0.0).to(tl.float32)
 ffn_bf16=(h_f32*rstd_h*w_ffn).to(tl.bfloat16)
 tl.store(FFN_BF16_ptr+row*stride_fb+cols,ffn_bf16,mask=mask)
 ffn_f32=tl.where(mask,ffn_bf16.to(tl.float32),0.0)
 amax=tl.max(tl.abs(ffn_f32),axis=0)
 scale=tl.maximum(amax/448.0,1e-12)
 ffn_q=tl.clamp(ffn_f32/scale,-448.0,448.0).to(tl.float8e4nv)
 tl.store(FFN_FP8_ptr+row*stride_fq+cols,ffn_q,mask=mask)
 tl.store(FFN_SCALE_ptr+row,scale)
def post_attn_fused_norm_quant_fp8(attn_res,attn_out,attn_out_norm_w,ffn_norm_w,attn_scale,eps=1e-06):
 M,N=attn_out.shape
 h_bf16=torch.empty((M,N),device=attn_out.device,dtype=torch.bfloat16)
 ffn_bf16=torch.empty((M,N),device=attn_out.device,dtype=torch.bfloat16)
 ffn_fp8=torch.empty((M,N),device=attn_out.device,dtype=torch.float8_e4m3fn)
 ffn_scale=torch.empty((M,1),device=attn_out.device,dtype=torch.float32)
 BLOCK_N=triton.next_power_of_2(N)
 _post_attn_fused_norm_quant_fp8_kernel[M,](attn_res,attn_out,attn_out_norm_w,ffn_norm_w,h_bf16,ffn_bf16,ffn_fp8,ffn_scale,attn_res.stride(0),attn_out.stride(0),h_bf16.stride(0),ffn_bf16.stride(0),ffn_fp8.stride(0),ATTN_SCALE=attn_scale,N=N,EPS=eps,BLOCK_N=BLOCK_N,num_warps=8 if BLOCK_N>=2048 else 4)
 return(h_bf16,ffn_bf16,ffn_fp8,ffn_scale)
def build_rope_cache(max_seq_len,rotary_dim,theta,device):
 inv_freq=1.0/float(theta)**(torch.arange(0,rotary_dim,2,device=device,dtype=torch.float64)/float(rotary_dim))
 t=torch.arange(max_seq_len,device=device,dtype=torch.float64)
 freqs=torch.outer(t,inv_freq)
 return(torch.cos(freqs).to(torch.float32).contiguous(),torch.sin(freqs).to(torch.float32).contiguous())
