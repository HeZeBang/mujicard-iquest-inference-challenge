from __future__ import annotations
import os
import torch
def get_w4_norm_eq_mode():
 raw=os.environ.get('Q1_W4_NORM_EQ','off').strip().lower()
 if raw in('','0','off','false','none'):
  return'off'
 if raw in('1','on','true','joint','cont','auto'):
  return'joint'
 if raw in('pow2','p2','exact'):
  return'pow2'
 if raw in('norm','norm_only'):
  return'norm'
 raise ValueError(f"Unsupported Q1_W4_NORM_EQ={raw!r}; expected 'off', 'joint', 'pow2', or 'norm'")
def compute_channel_eq_scales(norm_w,w13_bf16=None,mode='joint',alpha=0.25,beta=0.5,clamp_min=0.25,clamp_max=4.0,chunk_experts=32):
 H=norm_w.shape[-1]
 device=norm_w.device
 if mode=='off':
  return torch.ones((H,),device=device,dtype=torch.float32)
 g_abs=norm_w.detach().float().abs().clamp(min=0.001)
 if mode=='norm'or w13_bf16 is None:
  s_raw=g_abs.pow(alpha)
 else:
  sq_sum=torch.zeros((H,),device=w13_bf16.device,dtype=torch.float32)
  if w13_bf16.ndim==3:
   E,N,_=w13_bf16.shape
   for e0 in range(0,E,chunk_experts):
    wf=w13_bf16[e0:min(E,e0+chunk_experts)].float()
    sq_sum.add_((wf*wf).sum(dim=(0,1)))
    del wf
   total_rows=float(E*N)
  elif w13_bf16.ndim==2:
   wf=w13_bf16.float()
   sq_sum.add_((wf*wf).sum(dim=0))
   del wf
   total_rows=float(w13_bf16.shape[0])
  else:
   raise ValueError(f'Expected 2D or 3D w13_bf16, got {tuple(w13_bf16.shape)}')
  w_rms=torch.sqrt((sq_sum/max(total_rows,1.0)).clamp(min=1e-12)).to(device=device)
  s_raw=g_abs.pow(alpha)/w_rms.pow(beta)
 s=(s_raw/s_raw.median().clamp(min=1e-06)).clamp(min=clamp_min,max=clamp_max)
 if mode=='pow2':
  s=torch.pow(2.0,torch.round(torch.log2(s))).clamp(min=clamp_min,max=clamp_max)
 return s.contiguous()
def scale_w13_bf16_inplace(w13_bf16,eq_scale,chunk_experts=32):
 s=eq_scale.to(device=w13_bf16.device,dtype=torch.float32).view(1,1,-1)
 if w13_bf16.ndim==2:
  w13_bf16.copy_((w13_bf16.float()*s.view(1,-1)).to(torch.bfloat16))
  return w13_bf16
 E=w13_bf16.shape[0]
 for e0 in range(0,E,chunk_experts):
  e1=min(E,e0+chunk_experts)
  w13_bf16[e0:e1].copy_((w13_bf16[e0:e1].float()*s).to(torch.bfloat16))
 return w13_bf16
def apply_eq_scale_to_norm_and_router(feed_forward_norm,router_w,eq_scale):
 s=eq_scale.to(device=feed_forward_norm.device,dtype=torch.float32)
 norm_new=(feed_forward_norm.float()/s).to(torch.bfloat16).contiguous()
 router_new=(router_w.float()*s.unsqueeze(0)).to(torch.bfloat16).contiguous()if router_w is not None else None
 return(norm_new,router_new)
def fuse_lora_delta_bf16(w_bf16,lora_a=None,lora_b=None,expert_loras=None,scale=1.0,inplace=False,chunk_experts=32):
 out=w_bf16 if inplace else w_bf16.clone()
 if scale==0.0:
  return out
 dev=out.device
 sc=float(scale)
 if expert_loras:
  if out.ndim!=3:
   raise ValueError(f'expert_loras requires 3D weight, got {tuple(out.shape)}')
  E=out.shape[0]
  for e_idx,(a_e,b_e)in expert_loras.items():
   if not 0<=e_idx<E:
    raise ValueError(f'Expert index {e_idx} out of bounds for E={E}')
   af=a_e.to(device=dev,dtype=torch.float32)
   bf=b_e.to(device=dev,dtype=torch.float32)
   out[e_idx].copy_((out[e_idx].float()+bf@af*sc).to(torch.bfloat16))
  return out
 if lora_a is None or lora_b is None:
  return out
 if out.ndim==2:
  af=lora_a.to(device=dev,dtype=torch.float32)
  bf=lora_b.to(device=dev,dtype=torch.float32)
  out.copy_((out.float()+bf@af*sc).to(torch.bfloat16))
  return out
 if out.ndim==3:
  E=out.shape[0]
  if lora_a.ndim==2 and lora_b.ndim==2:
   delta=lora_b.to(device=dev,dtype=torch.float32)@lora_a.to(device=dev,dtype=torch.float32)*sc
   for e0 in range(0,E,chunk_experts):
    e1=min(E,e0+chunk_experts)
    out[e0:e1].copy_((out[e0:e1].float()+delta.unsqueeze(0)).to(torch.bfloat16))
   return out
  if lora_a.ndim==3 and lora_b.ndim==3:
   for e0 in range(0,E,chunk_experts):
    e1=min(E,e0+chunk_experts)
    af=lora_a[e0:e1].to(device=dev,dtype=torch.float32)
    bf=lora_b[e0:e1].to(device=dev,dtype=torch.float32)
    out[e0:e1].copy_((out[e0:e1].float()+torch.bmm(bf,af)*sc).to(torch.bfloat16))
   return out
 raise ValueError(f'Unsupported LoRA shapes: w={tuple(out.shape)}, A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}')
