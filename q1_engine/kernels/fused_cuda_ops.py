from __future__ import annotations
import json,os,torch
from. .ext_loader import load_q1_ext
_M=None;E=torch.empty;F32=torch.float32;I32=torch.int32;I64=torch.int64;BF16=torch.bfloat16;FP8=torch.float8_e4m3fn
def get_fused_cuda_module():
 global _M
 if _M is None:_M=load_q1_ext(name="q1_fused_ops",src_filename="q1_fused_ops.cu",extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a"],extra_ldflags=["-lcuda"])
 return _M
def bf16_linear_f32_out(x,w):
 o=E((x.shape[0],w.shape[0]),device=x.device,dtype=F32);get_fused_cuda_module().bf16_gemm_f32_out(x.contiguous(),w,o);return o
def lm_head_bf16_local_argmax(x,w,vocab_start=0,need_val_idx=False,vocab_ids=None):
 T,d=x.shape[0],x.device;n=T if need_val_idx else 0
 mv,li,pu=E((n,),device=d,dtype=F32),E((n,),device=d,dtype=I32),E((T,),device=d,dtype=I64)
 get_fused_cuda_module().lm_head_bf16_argmax(x.contiguous(),w,mv,li,pu,int(vocab_start),vocab_ids);return mv,li,pu
def _lm_fp8(x_fp8,x_scale,w_fp8,w_scale,vs,vv,conf,gc,ni=True,vi=None):
 T,d=x_fp8.shape[0],x_fp8.device;mv,li,pu=E((T,),device=d,dtype=F32),E((T if ni else 0,),device=d,dtype=I32),E((T,),device=d,dtype=I64);m=get_fused_cuda_module()
 if conf:se=E((T,),device=d,dtype=F32);m.lm_head_fp8_argmax_conf(x_fp8.contiguous(),x_scale.contiguous(),w_fp8,w_scale,mv,li,pu,se,int(vs),int(vv),int(gc),vi);return mv,li,pu,se
 m.lm_head_fp8_argmax(x_fp8.contiguous(),x_scale.contiguous(),w_fp8,w_scale,mv,li,pu,int(vs),int(vv),int(gc),vi);return mv,li,pu
def lm_head_fp8_local_argmax(x_fp8,x_scale,w_fp8,w_scale,vocab_start=0,valid_v=0,compute_conf=False,grid_ctas=0,vocab_ids=None):return _lm_fp8(x_fp8,x_scale,w_fp8,w_scale,vocab_start,valid_v,compute_conf,grid_ctas,True,vocab_ids)
def lm_head_fp8_argmax_local(x_fp8,x_scale,w_fp8,w_scale,vocab_start=0,valid_v=0,grid_ctas=0,vocab_ids=None):mv,li,pu=_lm_fp8(x_fp8,x_scale,w_fp8,w_scale,vocab_start,valid_v,False,grid_ctas,True,vocab_ids);return pu,mv,li
def lm_head_fp8_argmax_conf_local(x_fp8,x_scale,w_fp8,w_scale,vocab_start=0,valid_v=0,grid_ctas=0,vocab_ids=None):mv,_,pu,se=_lm_fp8(x_fp8,x_scale,w_fp8,w_scale,vocab_start,valid_v,True,grid_ctas,False,vocab_ids);return pu,mv,se
def lm_head_fp8_top3_conf_local(x_fp8,x_scale,w_fp8,w_scale,vocab_start=0,valid_v=0,vocab_ids=None):
 T,d=x_fp8.shape[0],x_fp8.device;ids,vals,se=E((T,3),device=d,dtype=I32),E((T,3),device=d,dtype=F32),E((T,),device=d,dtype=F32)
 get_fused_cuda_module().lm_head_fp8_top3_conf_local(x_fp8.contiguous(),x_scale.contiguous(),w_fp8,w_scale,ids,vals,se,int(vocab_start),int(valid_v),vocab_ids);return ids,vals,se
def route_topk8_bf16_redux(x,router_w_bf16,max_k=8,min_k=8,rel_thresh=0.0):
 M,H=x.shape;m=get_fused_cuda_module();tw,ti=E((M,8),device=x.device,dtype=F32),E((M,8),device=x.device,dtype=I32);mk,mnk,rt=int(max_k),int(min_k),float(rel_thresh)
 if os.environ.get("Q1_ROUTER_1K","1")!="0"and 1<=M<=int(os.environ.get("Q1_ROUTER_1K_MAX_M","10"))and H==3072 and router_w_bf16.shape[0]==256:
  m.route_topk8_1k_bf16(x.contiguous(),router_w_bf16,tw,ti,mk,mnk,rt);return tw,ti
 if os.environ.get("Q1_DISABLE_TMA_ROUTER","0")!="1"and M<=2048 and router_w_bf16.shape[0]==256 and(H%64)==0:
  m.route_topk8_tma_bf16(x.contiguous(),router_w_bf16,tw,ti,0,mk,mnk,rt);return tw,ti
 lg=E((M,256),device=x.device,dtype=F32);m.bf16_gemm_f32_out(x.contiguous(),router_w_bf16,lg);m.softmax_topk8_redux_256(lg,tw,ti,mk,mnk,rt);return tw,ti
def fused_mtp_eh_norm_quant_fp8(input_ids,embed_tokens,hidden_states,enorm_w,hnorm_w,eps=1e-6):
 T,d=input_ids.shape[0],hidden_states.device;ef,es=E((T,6144),device=d,dtype=FP8),E((T,1),device=d,dtype=F32)
 get_fused_cuda_module().fused_mtp_eh_norm_quant_fp8(input_ids.contiguous(),embed_tokens,hidden_states.contiguous(),enorm_w,hnorm_w,ef,es,float(eps));return ef,es
def fused_mtp_refresh_eh_prep_fp8(drafts_2d,out_hids_3d,ver_pos,ver_sid,valid_mask,embed_tokens,enorm_w,hnorm_w,mtp_ring,block_size,mtp_bps,eps=1e-6):
 B,K=drafts_2d.shape;M,d=B*K,out_hids_3d.device;ef,es,rp,rs=E((M,6144),device=d,dtype=FP8),E((M,1),device=d,dtype=F32),E((M,),device=d,dtype=I32),E((M,),device=d,dtype=I32)
 get_fused_cuda_module().fused_mtp_refresh_eh_prep_fp8(drafts_2d.contiguous(),out_hids_3d.contiguous(),ver_pos.contiguous(),ver_sid.contiguous(),valid_mask.contiguous(),embed_tokens,enorm_w,hnorm_w,ef,es,rp,rs,mtp_ring,block_size,mtp_bps,float(eps));return ef,es,rp,rs
def fused_qkv_norm_rope_store_kv(qkv,q_norm_w,k_norm_w,positions,cos_cache,sin_cache,k_cache,v_cache,k_scale,v_scale,slot_mapping,n_q,n_kv,eps=1e-6,return_fp8_q=False,write_bf16_q=False,q_fp8=None,q_scale=None,q_out=None):
 T,d=qkv.shape[0],qkv.device
 if not return_fp8_q:
  if q_out is None:q_out=E((T,n_q,128),device=d,dtype=BF16)
  get_fused_cuda_module().fused_qkv_norm_rope_store_kv_fp8(qkv,q_norm_w,k_norm_w,positions,cos_cache,sin_cache,q_out,k_cache,v_cache,k_scale,v_scale,slot_mapping,n_q,n_kv,float(eps));return q_out
 if q_out is None:q_out=E((T,n_q,128)if write_bf16_q else(0,),device=d,dtype=BF16)
 if q_fp8 is None:q_fp8=E((T,n_q,128),device=d,dtype=FP8)
 if q_scale is None:q_scale=E((T,n_q),device=d,dtype=F32)
 get_fused_cuda_module().fused_qkv_norm_rope_store_kv_fp8_qfp8(qkv,q_norm_w,k_norm_w,positions,cos_cache,sin_cache,q_out,q_fp8,q_scale,k_cache,v_cache,k_scale,v_scale,slot_mapping,n_q,n_kv,float(eps),bool(write_bf16_q))
 return(q_out,q_fp8,q_scale)if write_bf16_q else(q_fp8,q_scale)
def fused_mtp_prep_all_k(base_pos,seq_ids,pool_ids,valid_mask,hidden_pool,K,mtp_ring,block_size,mtp_bps,pos_all=None,len_all=None,slot_all=None,cur_hid=None):
 B,H,d=base_pos.shape[0],hidden_pool.shape[1],base_pos.device
 if pos_all is None:pos_all=E((K,B),device=d,dtype=I32)
 if len_all is None:len_all=E((K,B),device=d,dtype=I32)
 if slot_all is None:slot_all=E((K,B),device=d,dtype=I32)
 if cur_hid is None:cur_hid=E((B,H),device=d,dtype=BF16)
 get_fused_cuda_module().fused_mtp_prep_all_k(base_pos,seq_ids,pool_ids,valid_mask,hidden_pool,pos_all,len_all,slot_all,cur_hid,K,mtp_ring,block_size,mtp_bps);return pos_all,len_all,slot_all,cur_hid
def fused_verify_prep(anchor_tok,drafts_2d,base_pos,seq_ids,valid_mask,full_bt,swa_bt,K,block_size,swa_ring):
 B,K1,d=anchor_tok.shape[0],K+1,anchor_tok.device
 vi,vp,vs,vf,vss,vb=E((B*K1,),device=d,dtype=I64),E((B*K1,),device=d,dtype=I32),E((B*K1,),device=d,dtype=I32),E((B*K1,),device=d,dtype=I32),E((B*K1,),device=d,dtype=I32),E((B,),device=d,dtype=I32)
 get_fused_cuda_module().fused_verify_prep(anchor_tok,drafts_2d.contiguous(),base_pos,seq_ids,valid_mask,full_bt,swa_bt,vi,vp,vs,vf,vss,vb,K,block_size,swa_ring);return vi,vp,vs,vf,vss,vb
def fused_verify_prep_hybrid(anchor_tok,drafts_2d,use_suf,suf_drafts,base_pos,seq_ids,valid_mask,full_bt,swa_bt,K,block_size,swa_ring):
 if not drafts_2d.is_contiguous():raise ValueError("contiguous drafts_2d required")
 B,K1,d=anchor_tok.shape[0],K+1,anchor_tok.device
 vi,vp,vs,vf,vss,vb=E((B*K1,),device=d,dtype=I64),E((B*K1,),device=d,dtype=I32),E((B*K1,),device=d,dtype=I32),E((B*K1,),device=d,dtype=I32),E((B*K1,),device=d,dtype=I32),E((B,),device=d,dtype=I32)
 get_fused_cuda_module().fused_verify_prep_hybrid(anchor_tok,drafts_2d,use_suf,suf_drafts,base_pos,seq_ids,valid_mask,full_bt,swa_bt,vi,vp,vs,vf,vss,vb,K,block_size,swa_ring);return vi,vp,vs,vf,vss,vb
def fused_accept_update_pack(drafts_2d,preds_2d,out_hids_3d,pool_ids,hidden_pool,out_pack=None):
 B,K=drafts_2d.shape
 if out_pack is None:out_pack=E((B,2*K+2),device=drafts_2d.device,dtype=I32)
 get_fused_cuda_module().fused_accept_update_pack(drafts_2d.contiguous(),preds_2d.contiguous(),out_hids_3d.contiguous(),pool_ids,hidden_pool,out_pack);return out_pack
def fused_accept_advance_pack(drafts_2d,preds_2d,out_hids_3d,in_base_pos,in_seq_ids,in_pool_ids,in_valid_mask,hidden_pool,next_anchor_tok,next_base_pos,next_seq_ids,next_pool_ids,next_valid_mask,eos_token_id,max_seq_len,dummy_pool_id,out_pack=None):
 B,K=drafts_2d.shape
 if out_pack is None:out_pack=E((B,2*K+2),device=drafts_2d.device,dtype=I32)
 get_fused_cuda_module().fused_accept_advance_pack(drafts_2d.contiguous(),preds_2d.contiguous(),out_hids_3d.contiguous(),in_base_pos,in_seq_ids,in_pool_ids,in_valid_mask,hidden_pool,out_pack,next_anchor_tok,next_base_pos,next_seq_ids,next_pool_ids,next_valid_mask,int(eos_token_id),int(max_seq_len),int(dummy_pool_id));return out_pack
def fused_mtp_eh_norm_bf16(input_ids,embed_tokens,hidden_states,enorm_w,hnorm_w,eps=1e-6):
 o=E((input_ids.shape[0],6144),device=hidden_states.device,dtype=BF16);get_fused_cuda_module().fused_mtp_eh_norm_bf16(input_ids.contiguous(),embed_tokens,hidden_states.contiguous(),enorm_w,hnorm_w,o,float(eps));return o
def fused_mtp_refresh_eh_prep_bf16(drafts_2d,out_hids_3d,ver_pos,ver_sid,valid_mask,embed_tokens,enorm_w,hnorm_w,mtp_ring,block_size,mtp_bps,eps=1e-6):
 B,K=drafts_2d.shape;M,d=B*K,out_hids_3d.device;eb,rp,rs=E((M,6144),device=d,dtype=BF16),E((M,),device=d,dtype=I32),E((M,),device=d,dtype=I32)
 get_fused_cuda_module().fused_mtp_refresh_eh_prep_bf16(drafts_2d.contiguous(),out_hids_3d.contiguous(),ver_pos.contiguous(),ver_sid.contiguous(),valid_mask.contiguous(),embed_tokens,enorm_w,hnorm_w,eb,rp,rs,mtp_ring,block_size,mtp_bps,float(eps));return eb,rp,rs
def bf16_linear_rmsnorm_quant_fp8(x,w,norm_w,eps=1e-6,sk_override=0):
 M,K=x.shape;N=w.shape[0]
 if M>0 and M<=128 and N==3072 and(K%64)==0 and os.environ.get("Q1_DISABLE_CUSTOM_GEMM","0")!="1"and x.is_contiguous()and w.is_contiguous()and norm_w.is_contiguous():
  ob,of,os_=E((M,N),device=x.device,dtype=BF16),E((M,N),device=x.device,dtype=FP8),E((M,1),device=x.device,dtype=F32)
  get_fused_cuda_module().bf16_linear_rmsnorm_quant_fp8(x,w,norm_w,ob,of,os_,float(eps),int(sk_override));return ob,of,os_
 from.norm_rope import rmsnorm_quant_fp8
 ob=torch.nn.functional.linear(x,w);_,of,os_=rmsnorm_quant_fp8(ob,norm_w,eps);return ob,of,os_
def fused_mtp_hnorm_quant_fp8(hidden_states,hnorm_w,eps=1e-6):
 T,d=hidden_states.shape[0],hidden_states.device;hn,hf,hs=E((T,3072),device=d,dtype=BF16),E((T,3072),device=d,dtype=FP8),E((T,1),device=d,dtype=F32)
 get_fused_cuda_module().fused_mtp_hnorm_quant_fp8(hidden_states.contiguous(),hnorm_w,hn,hf,hs,float(eps));return hn,hf,hs
def fused_mtp_refresh_hnorm_prep_fp8(out_hids_3d,ver_pos,ver_sid,valid_mask,hnorm_w,K,mtp_ring,block_size,mtp_bps,eps=1e-6):
 M,d=out_hids_3d.shape[0]*K,out_hids_3d.device;hn,hf,hs,rp,rs=E((M,3072),device=d,dtype=BF16),E((M,3072),device=d,dtype=FP8),E((M,1),device=d,dtype=F32),E((M,),device=d,dtype=I32),E((M,),device=d,dtype=I32)
 get_fused_cuda_module().fused_mtp_refresh_hnorm_prep_fp8(out_hids_3d.contiguous(),ver_pos.contiguous(),ver_sid.contiguous(),valid_mask.contiguous(),hnorm_w,hn,hf,hs,rp,rs,int(K),int(mtp_ring),int(block_size),int(mtp_bps),float(eps));return hn,hf,hs,rp,rs
def fused_mtp_eh_combine_norm_quant_fp8(input_ids,e_proj,eh_diag,h_n,off_out,norm_w,eps=1e-6):
 T,d=input_ids.shape[0],h_n.device;oh,of,os_=E((T,3072),device=d,dtype=BF16),E((T,3072),device=d,dtype=FP8),E((T,1),device=d,dtype=F32)
 get_fused_cuda_module().fused_mtp_eh_combine_norm_quant_fp8(input_ids.contiguous(),e_proj,eh_diag,h_n,off_out,norm_w,oh,of,os_,float(eps));return oh,of,os_
_AB=frozenset(chr(c)for c in range(33,127))|frozenset(("Ġ","Ċ","ĉ","č"))
_MC=frozenset("|{}$^_=+-*/()[]<>0123456789")
_LX="boxed pmod bmod mod qquad quad equiv implies iff binom tbinom dbinom gcd lcm cdot cdots ldots ddots vdots dfrac tfrac frac sqrt sum prod int iint oint infty leq geq neq le ge ll gg pm mp times div approx sim simeq cong propto subset subseteq supset supseteq cup cap setminus emptyset varnothing notin forall exists neg land lor to mapsto rightarrow leftarrow Rightarrow Leftarrow Leftrightarrow leftrightarrow alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi pi rho sigma tau upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Phi Psi Omega left right big Big bigg Bigg text textbf textit mathrm mathbf mathbb mathcal mathfrak overline underline widehat widetilde hat bar vec tilde dot angle measuredangle triangle perp parallel circ degree sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh log ln exp lim limsup liminf sup inf max min arg det dim ker deg Pr floor lfloor rfloor ceil lceil rceil choose cases align aligned equation matrix pmatrix bmatrix vmatrix array begin end hline not mid nmid therefore because partial nabla prime star ast oplus otimes displaystyle textstyle scriptstyle limits nolimits stackrel overset underset underbrace overbrace overrightarrow dots".split()
def build_bpe_shortlist(model_dir:str,k:int=32768,vocab_size:int=0,tp_size:int=4)->torch.Tensor:
 tok=json.load(open(os.path.join(model_dir,"tokenizer.json")))
 V,M,A=tok["model"]["vocab"],tok["model"].get("merges",[]),tok.get("added_tokens",[])
 if vocab_size<=0:vocab_size=max(max(V.values(),default=-1),max((int(e["id"])for e in A),default=-1))+1
 id2s={v:s for s,v in V.items()};tp=max(1,int(tp_size));tgt=min(int(vocab_size),max(tp,(int(k)//tp)*tp));seen,sel=set(),[]
 def add(v):
  if v is not None and 0<=v<vocab_size and v not in seen and len(sel)<tgt:seen.add(v);sel.append(int(v))
 asc=lambda s:bool(s)and all(c in _AB for c in s)
 added={int(e["id"])for e in A}
 for e in sorted(A,key=lambda x:x["id"]):
  if not str(e.get("content","")).startswith("<|reserved_"):add(int(e["id"]))
 mo=[v for m in M if(v:=V.get("".join(m)if isinstance(m,list)else m.replace(" ","")))is not None];ms=set(mo)
 for v in sorted(v for v in V.values()if v not in added and v not in ms):add(v)
 for w in _LX:
  for p in("","\\","Ġ","Ġ\\"):add(V.get(p+w))
 for v in mo:
  if len(sel)>=tgt:break
  if asc(id2s[v])and"\\"in id2s[v]:add(v)
 bs=[*range(33,127),*range(161,173),*range(174,256)];bd={chr(c):b for b,c in zip(bs+[b for b in range(256)if b not in bs],bs+[*range(256,512-len(bs))])}
 for v in mo[:16384]:
  if len(sel)>=tgt:break
  s=id2s[v]
  if not asc(s)and all(c in bd for c in s):
   try:
    if all(0x2000<=ord(c)<=0x22FF or 0x00B0<=ord(c)<=0x00F7 or 0x20<=ord(c)<0x7F for c in bytes(bd[c]for c in s).decode()):add(v)
   except UnicodeDecodeError:pass
 if tgt>=24576:
  for v in mo:
   if len(sel)>=tgt:break
   s=id2s[v]
   if asc(s)and len(s)<=4 and any(c in _MC for c in s):add(v)
 for seq in((v for v in mo if asc(id2s[v])),mo,range(vocab_size)):
  for v in seq:
   if len(sel)>=tgt:break
   add(v)
 sel.sort();return torch.tensor(sel,dtype=I32)
