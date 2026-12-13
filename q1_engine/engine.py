from __future__ import annotations
import gc
import math
import os
import time
from dataclasses import dataclass,field
from typing import Dict,List,Optional,Tuple
import torch
import torch.distributed as dist
import numpy as np
from.kv_cache import HybridFP8KVCache
from.kernels.fused_cuda_ops import fused_accept_advance_pack,fused_accept_update_pack,fused_mtp_prep_all_k,fused_verify_prep,fused_verify_prep_hybrid
from.model import IQuestQ1Model
from.mtp import IQuestQ1MTP
from.tokenizer import IQuestTokenizer
_ROLL_MASK64=(1<<64)-1
_ROLL_BASE=1000003
_ROLL_POW={ng:pow(_ROLL_BASE,ng-1,1<<64)for ng in(5,6,8,12)}
@dataclass
class SeqState:
 req_idx:int
 slot_id:int
 prompt_ids:List[int]
 output_ids:List[int]=field(default_factory=list)
 all_ids:List[int]=field(default_factory=list)
 seq_len:int=0
 last_hidden:Optional[torch.Tensor]=None
 suffix_maps:Optional[Dict[int,Dict[int,int]]]=None
 suffix_roll_h:Optional[Dict[int,int]]=None
 suffix_indexed_len:int=0
 suf_ema:float=4.0
 finished:bool=False
 finish_reason:str=''
 start_t:float=0.0
 end_t:float=0.0
@dataclass
class SuffixVerifyGraphBucket:
 batch_size:int
 num_spec:int
 step_graph:torch.cuda.CUDAGraph
 in_raw:torch.Tensor
 in_anchor_tok:torch.Tensor
 in_drafts:torch.Tensor
 in_base_pos:torch.Tensor
 in_seq_ids:torch.Tensor
 in_pool_ids:torch.Tensor
 in_valid_mask:torch.Tensor
 out_pack:torch.Tensor
 h_in_raw:torch.Tensor
 h_anchor_tok:torch.Tensor
 h_drafts:torch.Tensor
 h_base_pos:torch.Tensor
 h_seq_ids:torch.Tensor
 h_pool_ids:torch.Tensor
 h_valid_mask:torch.Tensor
 h_out_pack:torch.Tensor
 np_anchor_tok:np.ndarray
 np_drafts:np.ndarray
 np_base_pos:np.ndarray
 np_seq_ids:np.ndarray
 np_pool_ids:np.ndarray
 np_valid_mask:np.ndarray
 np_out_pack:np.ndarray
 keepalive_refs:Tuple[torch.Tensor,...]=()
@dataclass
class DecodeGraphBucket:
 batch_size:int
 graph:torch.cuda.CUDAGraph
 input_ids:torch.Tensor
 positions:torch.Tensor
 seq_ids:torch.Tensor
 seq_lens:torch.Tensor
 slot_full:torch.Tensor
 slot_swa:torch.Tensor
 next_tokens:torch.Tensor
@dataclass
class UnifiedMTPGraphBucket:
 batch_size:int
 num_spec:int
 step_graph:torch.cuda.CUDAGraph
 in_raw:torch.Tensor
 in_anchor_tok:torch.Tensor
 in_base_pos:torch.Tensor
 in_seq_ids:torch.Tensor
 in_pool_ids:torch.Tensor
 in_valid_mask:torch.Tensor
 out_pack:torch.Tensor
 h_in_raw:torch.Tensor
 h_anchor_tok:torch.Tensor
 h_base_pos:torch.Tensor
 h_seq_ids:torch.Tensor
 h_pool_ids:torch.Tensor
 h_valid_mask:torch.Tensor
 h_out_pack:torch.Tensor
 np_anchor_tok:np.ndarray
 np_base_pos:np.ndarray
 np_seq_ids:np.ndarray
 np_pool_ids:np.ndarray
 np_valid_mask:np.ndarray
 np_out_pack:np.ndarray
 keepalive_refs:Tuple[torch.Tensor,...]=()
 has_hybrid_suffix:bool=False
 in_use_suf:Optional[torch.Tensor]=None
 in_suf_drafts:Optional[torch.Tensor]=None
 h_use_suf:Optional[torch.Tensor]=None
 h_suf_drafts:Optional[torch.Tensor]=None
 np_use_suf:Optional[np.ndarray]=None
 np_suf_drafts:Optional[np.ndarray]=None
 prev_any_hybrid_suf:bool=False
 has_pingpong:bool=False
 pingpong_graphs:Optional[Tuple[torch.cuda.CUDAGraph,torch.cuda.CUDAGraph]]=None
 state_raw:Optional[Tuple[torch.Tensor,torch.Tensor]]=None
 out_packs:Optional[Tuple[torch.Tensor,torch.Tensor]]=None
 h_out_packs:Optional[Tuple[torch.Tensor,torch.Tensor]]=None
 np_out_packs:Optional[Tuple[np.ndarray,np.ndarray]]=None
 ev_done:Optional[Tuple[torch.cuda.Event,torch.cuda.Event]]=None
class Q1OfflineEngine:
 def __init__(self,model,tokenizer,mtp_model=None,num_spec_tokens=5,bucket_num_spec=None,adaptive_k=True,max_batch_size=64,max_seq_len=16640,use_cuda_graph=True,graph_buckets=None,kv_pool_gib=42.0,use_suffix_spec=True):
  self.model=model
  self.mtp=mtp_model
  self.use_suffix_spec=bool(use_suffix_spec and use_cuda_graph and(mtp_model is not None))
  self.suffix_v12=bool(self.use_suffix_spec and os.environ.get('Q1_SUFFIX_V12','1')!='0')
  self.suffix_hybrid=bool(self.suffix_v12 and os.environ.get('Q1_SUFFIX_HYBRID','1')!='0')
  self.suffix_hybrid_strict=bool(self.suffix_hybrid and os.environ.get('Q1_SUFFIX_HYBRID_STRICT','1')!='0')
  self.suffix_hybrid_max_b=int(os.environ.get('Q1_SUFFIX_HYBRID_MAX_B','32'))
  self.suffix_k=9
  self.num_spec=num_spec_tokens if mtp_model is not None else 0
  if mtp_model is not None and bucket_num_spec:
   self.bucket_num_spec=dict(bucket_num_spec)
  else:
   self.bucket_num_spec={}
  self.use_dyn_k=False
  self.dyn_bucket_spec={}
  mid_k_override=os.environ.get('Q1_BUCKET_K_MID')
  if mid_k_override and self.bucket_num_spec:
   mk=int(mid_k_override)
   for b_val in(10,12,14,16,20,24,28,32):
    if b_val in self.bucket_num_spec:
     self.bucket_num_spec[b_val]=mk
  b14_k_override=os.environ.get('Q1_BUCKET_K_B14')
  if b14_k_override:
   bk=int(b14_k_override)
   for b_val in(1,2,3,4):
    self.bucket_num_spec[b_val]=bk
  self.aux_overlap=bool(use_cuda_graph and mtp_model is not None and(os.environ.get('Q1_MTP_AUX_OVERLAP','1')=='1'))
  self.tree_preset=None
  _async_env=os.environ.get('Q1_ASYNC_STEP','').strip()
  _want_async=_async_env!='0'if _async_env!=''else max_batch_size==1
  self.async_step=bool(_want_async and use_cuda_graph and(mtp_model is not None))
  self._async_active=False
  self._async_slot=-1
  self._async_bucket=0
  self.max_num_spec=max([self.num_spec]+list(self.bucket_num_spec.values())+([self.suffix_k]if self.use_suffix_spec else[]))if mtp_model is not None else 0
  self.tok=tokenizer
  self.device=model.device
  self.tp_rank=model.tp_rank
  self.max_batch_size=max_batch_size
  self.max_seq_len=max_seq_len
  self.kv_cache=HybridFP8KVCache(model.cfg,n_kv_local=model.n_kv_local,max_num_seqs=max_batch_size,max_seq_len=max_seq_len,device=self.device,include_mtp=mtp_model is not None,mtp_window=mtp_model.cfg.sliding_window if mtp_model is not None else 512,kv_pool_gib=kv_pool_gib)
  if self.tp_rank==0:
   pool_parts=[]
   if self.kv_cache.dynamic_swa_pool:
    pool_parts.append(f'dyn_swa={self.kv_cache.num_swa_blocks} blks ({self.kv_cache.num_swa_blocks*self.kv_cache.block_size:,} tok)')
   if self.kv_cache.dynamic_full_pool:
    pool_parts.append(f'dyn_full={self.kv_cache.num_full_blocks} blks ({self.kv_cache.num_full_blocks*self.kv_cache.block_size:,} tok)')
   pool_s=', '+', '.join(pool_parts)if pool_parts else''
   print(f'[ENGINE] Allocated HybridFP8KVCache (B={max_batch_size}, L={max_seq_len}, MTP={mtp_model is not None}{pool_s}): {self.kv_cache.total_gib:.2f} GiB/GPU',flush=True)
  self.last_hidden_pool=torch.zeros((max_batch_size+1,model.cfg.hidden_size),device=self.device,dtype=torch.bfloat16)
  self.use_cuda_graph=use_cuda_graph
  self.decode_graphs={}
  self.mtp_graphs={}
  self.dyn_mtp_graphs={}
  self.tree_mtp_graphs={}
  self.suffix_graphs={}
  self._last_dyn_k=None
  self._aux_stream=None
  self._ev_fork=None
  self._ev_join=None
  if self.aux_overlap:
   self._aux_stream=torch.cuda.Stream(device=self.device)
   self._ev_fork=torch.cuda.Event()
   self._ev_join=torch.cuda.Event()
  self.bucket_sizes=[]
  if use_cuda_graph:
   default_buckets=[b for b in(1,2,3,4,6,8,10,12,14,16,20,24,28,32,36,40,48,56,64,80,96,128,160,192,224,256,320,384,448,500,512)if b<=max_batch_size]
   if max_batch_size not in default_buckets:
    default_buckets.append(max_batch_size)
   self.bucket_sizes=sorted(set(graph_buckets or default_buckets))
   if self.mtp is not None:
    self._capture_mtp_graphs()
    if self.use_suffix_spec:
     self._capture_suffix_graphs()
   else:
    self._capture_decode_graphs()
 @torch.inference_mode()
 def _capture_decode_graphs(self):
  t0=time.perf_counter()
  if self.tp_rank==0:
   print(f'[ENGINE] Capturing decode CUDA Graphs for buckets {self.bucket_sizes}...',flush=True)
  graph_pool=torch.cuda.graph_pool_handle()
  for B in self.bucket_sizes:
   buf_inp=torch.zeros((B,),device=self.device,dtype=torch.int64)
   buf_pos=torch.zeros((B,),device=self.device,dtype=torch.int32)
   buf_seq_ids=torch.arange(B,device=self.device,dtype=torch.int32)
   buf_seq_lens=torch.ones((B,),device=self.device,dtype=torch.int32)
   buf_slot_full=torch.full((B,),-1,device=self.device,dtype=torch.int32)
   buf_slot_swa=torch.full((B,),-1,device=self.device,dtype=torch.int32)
   s=torch.cuda.Stream(device=self.device)
   s.wait_stream(torch.cuda.current_stream(self.device))
   with torch.cuda.stream(s):
    for _ in range(2):
     h=self.model.forward_hidden(buf_inp,buf_pos,self.kv_cache,buf_slot_full,buf_slot_swa,is_decode=True,seq_lens=buf_seq_lens,q_seq_ids=buf_seq_ids)
     _=self.model.greedy_sample_from_hidden(h)
   torch.cuda.current_stream(self.device).wait_stream(s)
   torch.cuda.synchronize(self.device)
   g=torch.cuda.CUDAGraph()
   with torch.cuda.graph(g,pool=graph_pool):
    h=self.model.forward_hidden(buf_inp,buf_pos,self.kv_cache,buf_slot_full,buf_slot_swa,is_decode=True,seq_lens=buf_seq_lens,q_seq_ids=buf_seq_ids)
    buf_next=self.model.greedy_sample_from_hidden(h)
   torch.cuda.synchronize(self.device)
   self.decode_graphs[B]=DecodeGraphBucket(batch_size=B,graph=g,input_ids=buf_inp,positions=buf_pos,seq_ids=buf_seq_ids,seq_lens=buf_seq_lens,slot_full=buf_slot_full,slot_swa=buf_slot_swa,next_tokens=buf_next)
  if self.tp_rank==0:
   print(f'[ENGINE] Captured {len(self.decode_graphs)} decode CUDA Graphs in {time.perf_counter()-t0:.2f}s',flush=True)
 def _sample_and_refresh_mtp(self,vh_norm,drafts_2d,ver_pos,ver_sid,in_valid_mask,B,K,K1,H,refresh_kv):
  out_hids_3d=vh_norm.view(B,K1,H)
  can_overlap=self.aux_overlap and refresh_kv and(K>=1)and(self._aux_stream is not None)and(not self.mtp.use_bf16)and(self.mtp.kv_proj is not None)
  if can_overlap:
   cur_stream=torch.cuda.current_stream(self.device)
   self._ev_fork.record(cur_stream)
   self._aux_stream.wait_event(self._ev_fork)
   with torch.cuda.stream(self._aux_stream):
    self.mtp.refresh_kv_from_verify(drafts_2d,out_hids_3d,ver_pos,ver_sid,in_valid_mask,self.kv_cache)
   self._ev_join.record(self._aux_stream)
   v_tok=self.model.greedy_sample_from_normed(vh_norm)
   cur_stream.wait_event(self._ev_join)
   return(v_tok.view(B,K1),out_hids_3d)
  v_tok=self.model.greedy_sample_from_normed(vh_norm)
  if K>=1 and refresh_kv:
   self.mtp.refresh_kv_from_verify(drafts_2d,out_hids_3d,ver_pos,ver_sid,in_valid_mask,self.kv_cache)
  return(v_tok.view(B,K1),out_hids_3d)
 @torch.inference_mode()
 def _capture_mtp_graphs(self):
  t0=time.perf_counter()
  H=self.model.cfg.hidden_size
  dummy_pool_id=self.max_batch_size
  k_map={B:self.bucket_num_spec.get(B,self.num_spec)for B in self.bucket_sizes}
  if self.tp_rank==0:
   hyb_tag=f' [Mode1B hybrid_suf<={self.suffix_hybrid_max_b}]'if self.suffix_hybrid else''
   if self.dyn_bucket_spec:
    dyn_sched=', '.join((f'{b}:K{'/'.join(map(str,t))}'for b,(t,_)in self.dyn_bucket_spec.items()))
    static_sched=', '.join((f'{b}:K{k}'for b,k in k_map.items()if b not in self.dyn_bucket_spec))
    print(f'[ENGINE] Capturing Dynamic-K ({dyn_sched}) + Adaptive ({static_sched}) MTP+Verify CUDA Graphs{hyb_tag}...',flush=True)
   elif len(set(k_map.values()))==1:
    K0=next(iter(k_map.values()))
    print(f'[ENGINE] Capturing Unified MTPx{K0}+Verify(x{K0+1})+Accept CUDA Graphs{hyb_tag} for buckets {self.bucket_sizes}...',flush=True)
   else:
    sched=', '.join((f'{b}:K{k}'for b,k in k_map.items()))
    print(f'[ENGINE] Capturing Unified Adaptive MTP+Verify+Accept CUDA Graphs{hyb_tag} ({sched})...',flush=True)
  graph_pool=torch.cuda.graph_pool_handle()
  def _capture_fn(fn):
   s=torch.cuda.Stream(device=self.device)
   s.wait_stream(torch.cuda.current_stream(self.device))
   with torch.cuda.stream(s):
    for _ in range(2):
     res=fn()
   torch.cuda.current_stream(self.device).wait_stream(s)
   torch.cuda.synchronize(self.device)
   g=torch.cuda.CUDAGraph()
   with torch.cuda.graph(g,pool=graph_pool):
    res=fn()
   torch.cuda.synchronize(self.device)
   return(g,res)
  for B in self.bucket_sizes:
   o0=0
   o1=o0+(8*B+7&~7)
   o2=o1+(8*B+7&~7)
   o3=o2+(4*B+7&~7)
   o4=o3+(4*B+7&~7)
   raw_bytes=o4+(B+7&~7)
   in_raw=torch.zeros((raw_bytes,),device=self.device,dtype=torch.uint8)
   in_anchor_tok=in_raw[o0:o0+8*B].view(torch.int64)
   in_pool_ids=in_raw[o1:o1+8*B].view(torch.int64)
   in_base_pos=in_raw[o2:o2+4*B].view(torch.int32)
   in_seq_ids=in_raw[o3:o3+4*B].view(torch.int32)
   in_valid_mask=in_raw[o4:o4+B].view(torch.bool)
   in_pool_ids.fill_(dummy_pool_id)
   h_in_raw=torch.zeros((raw_bytes,),dtype=torch.uint8,pin_memory=True)
   h_anchor_tok=h_in_raw[o0:o0+8*B].view(torch.int64)
   h_pool_ids=h_in_raw[o1:o1+8*B].view(torch.int64)
   h_base_pos=h_in_raw[o2:o2+4*B].view(torch.int32)
   h_seq_ids=h_in_raw[o3:o3+4*B].view(torch.int32)
   h_valid_mask=h_in_raw[o4:o4+B].view(torch.bool)
   h_pool_ids.fill_(dummy_pool_id)
   K=k_map[B]
   K1=K+1
   use_pingpong=bool(self.async_step and B==1)
   use_hybrid=bool(self.suffix_hybrid and B<=self.suffix_hybrid_max_b and(not use_pingpong))
   in_use_suf=torch.zeros((B,),device=self.device,dtype=torch.bool)if use_hybrid else None
   in_suf_drafts=torch.zeros((B,K),device=self.device,dtype=torch.int32)if use_hybrid else None
   refresh_kv_u=os.environ.get('Q1_MTP_KV_REFRESH','1')=='1'
   if use_pingpong:
    in_raw_1=torch.zeros((raw_bytes,),device=self.device,dtype=torch.uint8)
    in_anchor_tok_1=in_raw_1[o0:o0+8*B].view(torch.int64)
    in_pool_ids_1=in_raw_1[o1:o1+8*B].view(torch.int64)
    in_base_pos_1=in_raw_1[o2:o2+4*B].view(torch.int32)
    in_seq_ids_1=in_raw_1[o3:o3+4*B].view(torch.int32)
    in_valid_mask_1=in_raw_1[o4:o4+B].view(torch.bool)
    in_pool_ids_1.fill_(dummy_pool_id)
    slots_in=((in_anchor_tok,in_base_pos,in_seq_ids,in_pool_ids,in_valid_mask),(in_anchor_tok_1,in_base_pos_1,in_seq_ids_1,in_pool_ids_1,in_valid_mask_1))
    buf_drafts_pair=(torch.zeros((K,B),device=self.device,dtype=torch.int32),torch.zeros((K,B),device=self.device,dtype=torch.int32))
    out_packs_pair=(torch.zeros((B,2*K+2),device=self.device,dtype=torch.int32),torch.zeros((B,2*K+2),device=self.device,dtype=torch.int32))
    def _make_pingpong_step(slot):
     cur_anc,cur_bp,cur_sid,cur_pid,cur_msk=slots_in[slot]
     nxt_anc,nxt_bp,nxt_sid,nxt_pid,nxt_msk=slots_in[slot^1]
     b_drf=buf_drafts_pair[slot]
     op=out_packs_pair[slot]
     def _fn():
      pos_all,len_all,slot_all,cur_hid=fused_mtp_prep_all_k(cur_bp,cur_sid,cur_pid,cur_msk,self.last_hidden_pool,K,self.kv_cache.mtp_ring_size,self.kv_cache.block_size,self.kv_cache.mtp_blocks_per_seq)
      cur_tok=cur_anc
      for k in range(K):
       cur_hid,d_tok=self.mtp.draft_step(cur_tok,cur_hid,pos_all[k],self.kv_cache,slot_all[k],len_all[k],cur_sid,out_tok=b_drf[k])
       cur_tok=d_tok
      drafts_2d=b_drf.view(1,K)if B==1 else b_drf.transpose(0,1).contiguous()
      ver_inp,ver_pos,ver_sid,ver_sf,ver_ss,ver_base_pos_b=fused_verify_prep(cur_anc,drafts_2d,cur_bp,cur_sid,cur_msk,self.kv_cache.full_block_table,self.kv_cache.swa_block_table,K,self.kv_cache.block_size,self.kv_cache.swa_ring_size)
      vh_norm=self.model.forward_hidden(ver_inp,ver_pos,self.kv_cache,ver_sf,ver_ss,is_decode=False,q_seq_ids=ver_sid,fixed_q_len=K1,seq_ids_b=cur_sid,base_pos_b=ver_base_pos_b,return_normed=True)
      preds_2d,out_hids_3d=self._sample_and_refresh_mtp(vh_norm,drafts_2d,ver_pos,ver_sid,cur_msk,B,K,K1,H,refresh_kv_u)
      return fused_accept_advance_pack(drafts_2d,preds_2d,out_hids_3d,cur_bp,cur_sid,cur_pid,cur_msk,self.last_hidden_pool,nxt_anc,nxt_bp,nxt_sid,nxt_pid,nxt_msk,self.tok.EOS_TOKEN_ID,self.max_seq_len,dummy_pool_id,out_pack=op)
     return _fn
    sg0,out_pack=_capture_fn(_make_pingpong_step(0))
    sg1,_=_capture_fn(_make_pingpong_step(1))
    sg=sg0
    h_out_pack=torch.zeros((B,2*K+2),dtype=torch.int32,pin_memory=True)
    h_out_pack_1=torch.zeros((B,2*K+2),dtype=torch.int32,pin_memory=True)
    ev_done=(torch.cuda.Event(blocking=False),torch.cuda.Event(blocking=False))
    h_use_suf=None
    h_suf_drafts=None
    np_use_suf=None
    np_suf_drafts=None
    keepalive=(buf_drafts_pair[0],buf_drafts_pair[1],in_raw_1,in_anchor_tok_1,in_pool_ids_1,in_base_pos_1,in_seq_ids_1,in_valid_mask_1,out_packs_pair[0],out_packs_pair[1])
    self.mtp_graphs[B]=UnifiedMTPGraphBucket(batch_size=B,num_spec=K,step_graph=sg,in_raw=in_raw,in_anchor_tok=in_anchor_tok,in_base_pos=in_base_pos,in_seq_ids=in_seq_ids,in_pool_ids=in_pool_ids,in_valid_mask=in_valid_mask,out_pack=out_pack,h_in_raw=h_in_raw,h_anchor_tok=h_anchor_tok,h_base_pos=h_base_pos,h_seq_ids=h_seq_ids,h_pool_ids=h_pool_ids,h_valid_mask=h_valid_mask,h_out_pack=h_out_pack,np_anchor_tok=h_anchor_tok.numpy(),np_base_pos=h_base_pos.numpy(),np_seq_ids=h_seq_ids.numpy(),np_pool_ids=h_pool_ids.numpy(),np_valid_mask=h_valid_mask.numpy(),np_out_pack=h_out_pack.numpy(),keepalive_refs=keepalive,has_hybrid_suffix=False,has_pingpong=True,pingpong_graphs=(sg0,sg1),state_raw=(in_raw,in_raw_1),out_packs=out_packs_pair,h_out_packs=(h_out_pack,h_out_pack_1),np_out_packs=(h_out_pack.numpy(),h_out_pack_1.numpy()),ev_done=ev_done)
    continue
   buf_drafts=torch.zeros((K,B),device=self.device,dtype=torch.int32)
   def _unified_step():
    pos_all,len_all,slot_all,cur_hid=fused_mtp_prep_all_k(in_base_pos,in_seq_ids,in_pool_ids,in_valid_mask,self.last_hidden_pool,K,self.kv_cache.mtp_ring_size,self.kv_cache.block_size,self.kv_cache.mtp_blocks_per_seq)
    cur_tok=in_anchor_tok
    for k in range(K):
     cur_hid,d_tok=self.mtp.draft_step(cur_tok,cur_hid,pos_all[k],self.kv_cache,slot_all[k],len_all[k],in_seq_ids,out_tok=buf_drafts[k])
     cur_tok=d_tok
    drafts_2d=buf_drafts.view(1,K)if B==1 else buf_drafts.transpose(0,1).contiguous()
    if use_hybrid:
     ver_inp,ver_pos,ver_sid,ver_sf,ver_ss,ver_base_pos_b=fused_verify_prep_hybrid(in_anchor_tok,drafts_2d,in_use_suf,in_suf_drafts,in_base_pos,in_seq_ids,in_valid_mask,self.kv_cache.full_block_table,self.kv_cache.swa_block_table,K,self.kv_cache.block_size,self.kv_cache.swa_ring_size)
    else:
     ver_inp,ver_pos,ver_sid,ver_sf,ver_ss,ver_base_pos_b=fused_verify_prep(in_anchor_tok,drafts_2d,in_base_pos,in_seq_ids,in_valid_mask,self.kv_cache.full_block_table,self.kv_cache.swa_block_table,K,self.kv_cache.block_size,self.kv_cache.swa_ring_size)
    vh_norm=self.model.forward_hidden(ver_inp,ver_pos,self.kv_cache,ver_sf,ver_ss,is_decode=False,q_seq_ids=ver_sid,fixed_q_len=K1,seq_ids_b=in_seq_ids,base_pos_b=ver_base_pos_b,return_normed=True)
    preds_2d,out_hids_3d=self._sample_and_refresh_mtp(vh_norm,drafts_2d,ver_pos,ver_sid,in_valid_mask,B,K,K1,H,refresh_kv_u)
    return fused_accept_update_pack(drafts_2d,preds_2d,out_hids_3d,in_pool_ids,self.last_hidden_pool)
   sg,out_pack=_capture_fn(_unified_step)
   h_out_pack=torch.zeros((B,2*K+2),dtype=torch.int32,pin_memory=True)
   if use_hybrid:
    h_use_suf=torch.zeros((B,),dtype=torch.bool,pin_memory=True)
    h_suf_drafts=torch.zeros((B,K),dtype=torch.int32,pin_memory=True)
    np_use_suf=h_use_suf.numpy()
    np_suf_drafts=h_suf_drafts.numpy()
   else:
    h_use_suf=None
    h_suf_drafts=None
    np_use_suf=None
    np_suf_drafts=None
   self.mtp_graphs[B]=UnifiedMTPGraphBucket(batch_size=B,num_spec=K,step_graph=sg,in_raw=in_raw,in_anchor_tok=in_anchor_tok,in_base_pos=in_base_pos,in_seq_ids=in_seq_ids,in_pool_ids=in_pool_ids,in_valid_mask=in_valid_mask,out_pack=out_pack,h_in_raw=h_in_raw,h_anchor_tok=h_anchor_tok,h_base_pos=h_base_pos,h_seq_ids=h_seq_ids,h_pool_ids=h_pool_ids,h_valid_mask=h_valid_mask,h_out_pack=h_out_pack,np_anchor_tok=h_anchor_tok.numpy(),np_base_pos=h_base_pos.numpy(),np_seq_ids=h_seq_ids.numpy(),np_pool_ids=h_pool_ids.numpy(),np_valid_mask=h_valid_mask.numpy(),np_out_pack=h_out_pack.numpy(),keepalive_refs=(buf_drafts,),has_hybrid_suffix=use_hybrid,in_use_suf=in_use_suf,in_suf_drafts=in_suf_drafts,h_use_suf=h_use_suf,h_suf_drafts=h_suf_drafts,np_use_suf=np_use_suf,np_suf_drafts=np_suf_drafts)
  if self.tp_rank==0:
   tree_tag=f'{len(self.tree_mtp_graphs)} Tree-MTP({self.tree_preset.name}) + 'if self.tree_mtp_graphs and self.tree_preset is not None else''
   aux_tag=' [AuxStreamOverlap]'if self.aux_overlap else''
   pp_tag=' [AsyncPingPong]'if any((gb.has_pingpong for gb in self.mtp_graphs.values()))else''
   print(f'[ENGINE] Captured {tree_tag}{len(self.dyn_mtp_graphs)} Dynamic-K + {len(self.mtp_graphs)} Unified MTP+Verify CUDA Graphs{aux_tag}{pp_tag} in {time.perf_counter()-t0:.2f}s',flush=True)
 @torch.inference_mode()
 def _capture_suffix_graphs(self):
  t0=time.perf_counter()
  H=self.model.cfg.hidden_size
  K=self.suffix_k
  K1=K+1
  dummy_pool_id=self.max_batch_size
  suf_buckets=[b for b in(1,2,3,4)if b in self.mtp_graphs or b in self.dyn_mtp_graphs or b in self.tree_mtp_graphs]
  if not suf_buckets:
   return
  refresh_kv=os.environ.get('Q1_MTP_KV_REFRESH','1')=='1'
  graph_pool=torch.cuda.graph_pool_handle()
  for B in suf_buckets:
   o0=0
   o1=o0+(8*B+7&~7)
   o2=o1+(8*B+7&~7)
   o3=o2+(4*B*K+7&~7)
   o4=o3+(4*B+7&~7)
   o5=o4+(4*B+7&~7)
   raw_bytes=o5+(B+7&~7)
   in_raw=torch.zeros((raw_bytes,),device=self.device,dtype=torch.uint8)
   in_anchor_tok=in_raw[o0:o0+8*B].view(torch.int64)
   in_pool_ids=in_raw[o1:o1+8*B].view(torch.int64)
   in_drafts=in_raw[o2:o2+4*B*K].view(torch.int32).view(B,K)
   in_base_pos=in_raw[o3:o3+4*B].view(torch.int32)
   in_seq_ids=in_raw[o4:o4+4*B].view(torch.int32)
   in_valid_mask=in_raw[o5:o5+B].view(torch.bool)
   in_pool_ids.fill_(dummy_pool_id)
   neg_B=torch.full((B,),-1,device=self.device,dtype=torch.int32)
   def _suffix_step():
    ver_inp,ver_pos,ver_sid,ver_sf,ver_ss,ver_base_pos_b=fused_verify_prep(in_anchor_tok,in_drafts,in_base_pos,in_seq_ids,in_valid_mask,self.kv_cache.full_block_table,self.kv_cache.swa_block_table,K,self.kv_cache.block_size,self.kv_cache.swa_ring_size)
    vh_norm=self.model.forward_hidden(ver_inp,ver_pos,self.kv_cache,ver_sf,ver_ss,is_decode=False,q_seq_ids=ver_sid,fixed_q_len=K1,seq_ids_b=in_seq_ids,base_pos_b=ver_base_pos_b,return_normed=True)
    preds_2d,out_hids_3d=self._sample_and_refresh_mtp(vh_norm,in_drafts,ver_pos,ver_sid,in_valid_mask,B,K,K1,H,refresh_kv)
    if refresh_kv:
     anc_hid=self.last_hidden_pool[in_pool_ids]
     anc_slot=torch.where(in_valid_mask,self.kv_cache.compute_slot_mapping(in_seq_ids,in_base_pos,is_swa=True,is_mtp=True),neg_B)
     self.mtp.refresh_kv_only(in_anchor_tok,anc_hid,in_base_pos,self.kv_cache,anc_slot)
    return fused_accept_update_pack(in_drafts,preds_2d,out_hids_3d,in_pool_ids,self.last_hidden_pool)
   s=torch.cuda.Stream(device=self.device)
   s.wait_stream(torch.cuda.current_stream(self.device))
   with torch.cuda.stream(s):
    for _ in range(2):
     _=_suffix_step()
   torch.cuda.current_stream(self.device).wait_stream(s)
   torch.cuda.synchronize(self.device)
   sg=torch.cuda.CUDAGraph()
   with torch.cuda.graph(sg,pool=graph_pool):
    out_pack=_suffix_step()
   torch.cuda.synchronize(self.device)
   h_in_raw=torch.zeros((raw_bytes,),dtype=torch.uint8,pin_memory=True)
   h_anchor_tok=h_in_raw[o0:o0+8*B].view(torch.int64)
   h_pool_ids=h_in_raw[o1:o1+8*B].view(torch.int64)
   h_drafts=h_in_raw[o2:o2+4*B*K].view(torch.int32).view(B,K)
   h_base_pos=h_in_raw[o3:o3+4*B].view(torch.int32)
   h_seq_ids=h_in_raw[o4:o4+4*B].view(torch.int32)
   h_valid_mask=h_in_raw[o5:o5+B].view(torch.bool)
   h_pool_ids.fill_(dummy_pool_id)
   h_out_pack=torch.zeros((B,2*K+2),dtype=torch.int32,pin_memory=True)
   self.suffix_graphs[B]=SuffixVerifyGraphBucket(batch_size=B,num_spec=K,step_graph=sg,in_raw=in_raw,in_anchor_tok=in_anchor_tok,in_drafts=in_drafts,in_base_pos=in_base_pos,in_seq_ids=in_seq_ids,in_pool_ids=in_pool_ids,in_valid_mask=in_valid_mask,out_pack=out_pack,h_in_raw=h_in_raw,h_anchor_tok=h_anchor_tok,h_drafts=h_drafts,h_base_pos=h_base_pos,h_seq_ids=h_seq_ids,h_pool_ids=h_pool_ids,h_valid_mask=h_valid_mask,h_out_pack=h_out_pack,np_anchor_tok=h_anchor_tok.numpy(),np_drafts=h_drafts.numpy(),np_base_pos=h_base_pos.numpy(),np_seq_ids=h_seq_ids.numpy(),np_pool_ids=h_pool_ids.numpy(),np_valid_mask=h_valid_mask.numpy(),np_out_pack=h_out_pack.numpy(),keepalive_refs=(neg_B,))
  if self.tp_rank==0:
   ver_tag='v12-fused'if self.suffix_v12 else'legacy-fused'
   print(f'[ENGINE] Captured {len(self.suffix_graphs)} Suffix-Cache VerifyOnly(K={K}, {ver_tag}) CUDA Graphs for buckets {suf_buckets} in {time.perf_counter()-t0:.2f}s',flush=True)
 def _lookup_suffix_draft(self,s,max_k=9):
  if max_k<=0 or len(s.output_ids)<64:
   return(0,None)
  toks=s.all_ids
  L=len(toks)
  if L<12:
   return(0,None)
  ng_order=(12,8)if self.suffix_hybrid_strict else(12,8,6,5)
  smaps=s.suffix_maps
  roll_h=s.suffix_roll_h
  if smaps is None or roll_h is None:
   smaps={ng:{}for ng in ng_order}
   roll_h={ng:0 for ng in ng_order}
   s.suffix_maps=smaps
   s.suffix_roll_h=roll_h
   s.suffix_indexed_len=0
  prev=s.suffix_indexed_len
  base=_ROLL_BASE
  mask=_ROLL_MASK64
  if prev<L:
   for ng in ng_order:
    m=smaps[ng]
    pow_ng=_ROLL_POW[ng]
    if prev<ng:
     h=0
     for j in range(ng):
      h=h*base+toks[j]&mask
     m[h]=ng
     for t in range(ng+1,L):
      h=(h-toks[t-1-ng]*pow_ng)*base+toks[t-1]&mask
      m[h]=t
     h=(h-toks[L-1-ng]*pow_ng)*base+toks[L-1]&mask
     roll_h[ng]=h
    else:
     h=roll_h[ng]
     m[h]=prev
     for t in range(prev+1,L):
      h=(h-toks[t-1-ng]*pow_ng)*base+toks[t-1]&mask
      m[h]=t
     h=(h-toks[L-1-ng]*pow_ng)*base+toks[L-1]&mask
     roll_h[ng]=h
   s.suffix_indexed_len=L
  for ng in ng_order:
   pos=smaps[ng].get(roll_h[ng],-1)
   if pos>=ng and toks[pos-ng:pos]==toks[L-ng:L]:
    if pos+max_k<=L:
     return(ng,toks[pos:pos+max_k])
    period=L-pos
    if period>0:
     span=toks[pos:L]
     return(ng,[span[j%period]for j in range(max_k)])
    return(ng,[toks[L-1]]*max_k)
  return(0,None)
 def _should_trigger_suffix_verify(self,matched_n,suf_ema):
  if self.suffix_hybrid_strict:
   return matched_n>=12
  return matched_n>=12 or(matched_n>=8 and suf_ema>=4.5)
 def _should_trigger_suffix_hybrid(self,matched_n,suf_ema):
  if self.suffix_hybrid_strict:
   return matched_n>=12 or(matched_n>=8 and suf_ema>=4.2)
  return matched_n>=8 or(matched_n>=6 and suf_ema>=3.0)or(matched_n>=5 and suf_ema>=3.8)
 @staticmethod
 def _query_suffix_draft(s,K=9):
  if len(s.output_ids)<1024:
   return(0,0,None)
  toks=s.all_ids
  n=len(toks)
  if s.suffix_maps is None:
   s.suffix_maps={16:{}}
   s.suffix_indexed_len=0
  end_idx=n-1
  m16=s.suffix_maps[16]
  if s.suffix_indexed_len<end_idx:
   start_t=max(16,s.suffix_indexed_len)
   for t in range(start_t,end_idx):
    m16[tuple(toks[t-16:t])]=t
   s.suffix_indexed_len=end_idx
  if n<16:
   return(0,0,None)
  pos=m16.get(tuple(toks[n-16:n]),-1)
  if pos<0:
   return(0,0,None)
  dist_back=n-pos
  if dist_back>1024:
   return(0,0,None)
  if pos+K<=n:
   return(16,dist_back,toks[pos:pos+K])
  span=toks[pos:n]
  period=len(span)
  if period==0:
   return(0,0,None)
  draft=[span[j%period]for j in range(K)]
  return(16,dist_back,draft)
 @torch.inference_mode()
 def _try_decode_step_suffix(self,active,precomputed_matches=None):
  n=len(active)
  if not self.suffix_graphs or n<=0 or n>4:
   return None
  B=n if n in self.suffix_graphs else 1 if n==1 else 2 if n==2 else 4
  gb=self.suffix_graphs.get(B)
  if gb is None:
   return None
  K=gb.num_spec
  if any((s.seq_len+K+2>=self.max_seq_len for s in active)):
   return None
  drafts=[]
  if not self.suffix_v12:
   matches=[self._query_suffix_draft(s,K)for s in active]
   if not all((m[0]>=16 and m[2]is not None for m in matches)):
    return None
   drafts=[m[2]for m in matches]
  else:
   for i,s in enumerate(active):
    if precomputed_matches is not None:
     matched_n,draft=precomputed_matches[i]
     if draft is not None and len(draft)<K:
      matched_n,draft=self._lookup_suffix_draft(s,K)
    else:
     matched_n,draft=self._lookup_suffix_draft(s,K)
    if draft is None or not self._should_trigger_suffix_verify(matched_n,s.suf_ema):
     return None
    drafts.append(draft[:K]if len(draft)>K else draft)
  dummy_pool_id=self.max_batch_size
  self.kv_cache.ensure_blocks_batch(active,K+2)
  np_anc=gb.np_anchor_tok
  np_drf=gb.np_drafts
  np_pos=gb.np_base_pos
  np_sid=gb.np_seq_ids
  np_pid=gb.np_pool_ids
  np_msk=gb.np_valid_mask
  for i,s in enumerate(active):
   np_anc[i]=s.output_ids[-1]
   np_drf[i]=drafts[i]
   np_pos[i]=s.seq_len
   np_sid[i]=s.slot_id
   np_pid[i]=s.slot_id
  np_msk[:n]=True
  if n<B:
   np_anc[n:]=0
   np_drf[n:]=0
   np_pos[n:]=0
   np_sid[n:]=active[0].slot_id
   np_pid[n:]=dummy_pool_id
   np_msk[n:]=False
  gb.in_raw.copy_(gb.h_in_raw,non_blocking=True)
  gb.step_graph.replay()
  gb.h_out_pack[:n].copy_(gb.out_pack[:n])
  packed=gb.np_out_pack[:n].tolist()
  emitted_batch=[]
  total_accepted_tokens=0
  n_acc_col=2*K+1
  for i,s in enumerate(active):
   row=packed[i]
   n_acc=row[n_acc_col]
   acc_len=n_acc+1
   new_toks=row[:n_acc]+[row[K+n_acc]]
   emitted_batch.append(new_toks)
   total_accepted_tokens+=acc_len
   s.seq_len+=acc_len
   if self.suffix_v12:
    s.suf_ema=0.7*s.suf_ema+0.3*acc_len
  return(emitted_batch,total_accepted_tokens)
 def _pick_bucket(self,n):
  for b in self.bucket_sizes:
   if b>=n:
    return b
  return self.bucket_sizes[-1]
 @torch.inference_mode()
 def _prefill_batch(self,seqs):
  flat_ids=[]
  flat_pos=[]
  flat_seq=[]
  last_indices=[]
  seq_ranges=[]
  cur=0
  for s in seqs:
   L=len(s.prompt_ids)
   self.kv_cache.ensure_full_blocks(s.slot_id,L+self.max_num_spec+4)
   seq_ranges.append((cur,cur+L))
   flat_ids.extend(s.prompt_ids)
   flat_pos.extend(range(L))
   flat_seq.extend([s.slot_id]*L)
   cur+=L
   last_indices.append(cur-1)
   s.seq_len=L
  inp=torch.tensor(flat_ids,device=self.device,dtype=torch.int64)
  pos=torch.tensor(flat_pos,device=self.device,dtype=torch.int32)
  q_seq=torch.tensor(flat_seq,device=self.device,dtype=torch.int32)
  slot_full=self.kv_cache.compute_slot_mapping(q_seq,pos,is_swa=False)
  slot_swa=self.kv_cache.compute_slot_mapping(q_seq,pos,is_swa=True)
  all_normed=self.model.forward_hidden(inp,pos,self.kv_cache,slot_full,slot_swa,is_decode=False,q_seq_ids=q_seq,return_normed=True)
  last_idx_t=torch.tensor(last_indices,device=self.device,dtype=torch.int64)
  last_h_norm=all_normed[last_idx_t]
  first_toks=self.model.greedy_sample_from_normed(last_h_norm).tolist()
  if self.mtp is not None:
   mtp_ids,mtp_pos,mtp_seq,mtp_h_idx=([],[],[],[])
   mtp_win=self.mtp.cfg.sliding_window
   for s,(st,ed)in zip(seqs,seq_ranges):
    L=ed-st
    if L>=2:
     start_i=max(1,L-mtp_win)
     for i in range(start_i,L):
      mtp_ids.append(s.prompt_ids[i])
      mtp_pos.append(i)
      mtp_seq.append(s.slot_id)
      mtp_h_idx.append(st+i-1)
   if mtp_ids:
    m_inp=torch.tensor(mtp_ids,device=self.device,dtype=torch.int64)
    m_pos=torch.tensor(mtp_pos,device=self.device,dtype=torch.int32)
    m_seq=torch.tensor(mtp_seq,device=self.device,dtype=torch.int32)
    m_hid=all_normed[torch.tensor(mtp_h_idx,device=self.device,dtype=torch.int64)]
    m_slot=self.kv_cache.compute_slot_mapping(m_seq,m_pos,is_swa=True,is_mtp=True)
    _=self.mtp.forward_hidden(m_inp,m_hid,m_pos,self.kv_cache,m_slot,is_decode=False,q_seq_ids=m_seq)
   slot_ids_t=torch.tensor([s.slot_id for s in seqs],device=self.device,dtype=torch.int64)
   self.last_hidden_pool.index_copy_(0,slot_ids_t,last_h_norm)
   for s,tid in zip(seqs,first_toks):
    if tid==self.tok.EOS_TOKEN_ID:
     s.finished=True
     s.finish_reason='stop'
     s.end_t=time.perf_counter()
    else:
     s.output_ids.append(tid)
     s.all_ids.append(tid)
  else:
   for s,tid in zip(seqs,first_toks):
    if tid==self.tok.EOS_TOKEN_ID:
     s.finished=True
     s.finish_reason='stop'
     s.end_t=time.perf_counter()
    else:
     s.output_ids.append(tid)
     s.all_ids.append(tid)
 @torch.inference_mode()
 def _decode_step_plain(self,active):
  n=len(active)
  in_toks=[s.output_ids[-1]for s in active]
  cur_pos=[s.seq_len for s in active]
  seq_ids=[s.slot_id for s in active]
  new_lens=[s.seq_len+1 for s in active]
  for s in active:
   self.kv_cache.ensure_full_blocks(s.slot_id,s.seq_len+2)
   s.seq_len+=1
  if self.use_cuda_graph:
   B=self._pick_bucket(n)
   gb=self.decode_graphs[B]
   pad=B-n
   inp_t=torch.tensor(in_toks+[0]*pad,device=self.device,dtype=torch.int64)
   pos_t=torch.tensor(cur_pos+[0]*pad,device=self.device,dtype=torch.int32)
   sid_t=torch.tensor(seq_ids+[0]*pad,device=self.device,dtype=torch.int32)
   len_t=torch.tensor(new_lens+[1]*pad,device=self.device,dtype=torch.int32)
   sf_t=self.kv_cache.compute_slot_mapping(sid_t,pos_t,is_swa=False)
   ss_t=self.kv_cache.compute_slot_mapping(sid_t,pos_t,is_swa=True)
   if pad>0:
    sf_t[n:]=-1
    ss_t[n:]=-1
   gb.input_ids.copy_(inp_t)
   gb.positions.copy_(pos_t)
   gb.seq_ids.copy_(sid_t)
   gb.seq_lens.copy_(len_t)
   gb.slot_full.copy_(sf_t)
   gb.slot_swa.copy_(ss_t)
   gb.graph.replay()
   toks=gb.next_tokens[:n].tolist()
  else:
   inp_t=torch.tensor(in_toks,device=self.device,dtype=torch.int64)
   pos_t=torch.tensor(cur_pos,device=self.device,dtype=torch.int32)
   sid_t=torch.tensor(seq_ids,device=self.device,dtype=torch.int32)
   len_t=torch.tensor(new_lens,device=self.device,dtype=torch.int32)
   sf_t=self.kv_cache.compute_slot_mapping(sid_t,pos_t,is_swa=False)
   ss_t=self.kv_cache.compute_slot_mapping(sid_t,pos_t,is_swa=True)
   h=self.model.forward_hidden(inp_t,pos_t,self.kv_cache,sf_t,ss_t,is_decode=True,seq_lens=len_t,q_seq_ids=sid_t)
   toks=self.model.greedy_sample_from_hidden(h).tolist()
  return[[t]for t in toks]
 @torch.inference_mode()
 def _decode_step_mtp(self,active,precomputed_matches=None,hybrid_stats=None):
  n=len(active)
  self._last_dyn_k=None
  if self.use_cuda_graph:
   B=self._pick_bucket(n)
   gb=self.mtp_graphs[B]
   K=gb.num_spec
   dummy_pool_id=self.max_batch_size
   self.kv_cache.ensure_blocks_batch(active,K+2)
   np_anc=gb.np_anchor_tok
   np_pos=gb.np_base_pos
   np_sid=gb.np_seq_ids
   np_pid=gb.np_pool_ids
   np_msk=gb.np_valid_mask
   for i,s in enumerate(active):
    sid=s.slot_id
    np_anc[i]=s.output_ids[-1]
    np_pos[i]=s.seq_len
    np_sid[i]=sid
    np_pid[i]=sid
    np_msk[i]=True
   if n<B:
    np_anc[n:]=0
    np_pos[n:]=0
    np_sid[n:]=active[0].slot_id
    np_pid[n:]=dummy_pool_id
    np_msk[n:]=False
   gb.in_raw.copy_(gb.h_in_raw,non_blocking=True)
   used_suf_flags=None
   if gb.has_hybrid_suffix:
    np_us=gb.np_use_suf
    np_sd=gb.np_suf_drafts
    np_us[:]=False
    used_suf_flags=[False]*n
    any_hybrid_suf=False
    for i,s in enumerate(active):
     if precomputed_matches is not None:
      matched_n,draft=precomputed_matches[i]
      if draft is not None and len(draft)<K:
       matched_n,draft=self._lookup_suffix_draft(s,K)
     else:
      matched_n,draft=self._lookup_suffix_draft(s,K)
     if draft is not None and self._should_trigger_suffix_hybrid(matched_n,s.suf_ema):
      np_us[i]=True
      np_sd[i]=draft[:K]if len(draft)>K else draft
      used_suf_flags[i]=True
      any_hybrid_suf=True
    if any_hybrid_suf or gb.prev_any_hybrid_suf:
     gb.in_use_suf.copy_(gb.h_use_suf,non_blocking=True)
     gb.prev_any_hybrid_suf=any_hybrid_suf
    if any_hybrid_suf:
     gb.in_suf_drafts.copy_(gb.h_suf_drafts,non_blocking=True)
   gb.step_graph.replay()
   gb.h_out_pack[:n].copy_(gb.out_pack[:n])
   packed=gb.np_out_pack[:n].tolist()
   emitted_batch=[]
   total_accepted_tokens=0
   n_acc_col=2*K+1
   hyb_seqs=0
   hyb_toks=0
   for i,s in enumerate(active):
    row=packed[i]
    n_acc=row[n_acc_col]
    acc_len=n_acc+1
    new_toks=row[:n_acc]+[row[K+n_acc]]
    emitted_batch.append(new_toks)
    total_accepted_tokens+=acc_len
    s.seq_len+=acc_len
    if used_suf_flags is not None and used_suf_flags[i]:
     s.suf_ema=0.7*s.suf_ema+0.3*acc_len
     hyb_seqs+=1
     hyb_toks+=acc_len
   if hybrid_stats is not None and hyb_seqs>0:
    hybrid_stats[0]+=hyb_seqs
    hybrid_stats[1]+=hyb_toks
   return(emitted_batch,total_accepted_tokens)
  K=self.num_spec
  K1=K+1
  for s in active:
   self.kv_cache.ensure_full_blocks(s.slot_id,s.seq_len+K+2)
  anchor_toks=[s.output_ids[-1]for s in active]
  base_pos=[s.seq_len for s in active]
  seq_ids=[s.slot_id for s in active]
  cur_tok=torch.tensor(anchor_toks,device=self.device,dtype=torch.int64)
  sid_t=torch.tensor(seq_ids,device=self.device,dtype=torch.int32)
  pid_t=sid_t.to(torch.int64)
  cur_hid=self.last_hidden_pool[pid_t]
  base_pos_t=torch.tensor(base_pos,device=self.device,dtype=torch.int32)
  draft_toks_list=[]
  for k in range(K):
   pos_k=base_pos_t+k
   len_k=pos_k+1
   slot_k=self.kv_cache.compute_slot_mapping(sid_t,pos_k,is_swa=True,is_mtp=True)
   cur_hid,d_tok=self.mtp.draft_step(cur_tok,cur_hid,pos_k,self.kv_cache,slot_k,len_k,sid_t)
   cur_tok=d_tok.to(torch.int64)
   draft_toks_list.append(d_tok)
  drafts_2d=torch.stack(draft_toks_list,dim=1)
  anchor_t=torch.tensor(anchor_toks,device=self.device,dtype=torch.int64)
  ver_tok_2d=torch.cat([anchor_t.unsqueeze(1),drafts_2d.to(torch.int64)],dim=1)
  k_offs=torch.arange(K1,device=self.device,dtype=torch.int32)
  ver_pos_2d=base_pos_t[:,None]+k_offs[None,:]
  ver_sid_2d=sid_t[:,None].expand(n,K1).contiguous()
  ver_inp=ver_tok_2d.reshape(-1)
  ver_pos=ver_pos_2d.reshape(-1)
  ver_sid=ver_sid_2d.reshape(-1)
  ver_sf=self.kv_cache.compute_slot_mapping(ver_sid,ver_pos,is_swa=False)
  ver_ss=self.kv_cache.compute_slot_mapping(ver_sid,ver_pos,is_swa=True)
  vh_norm=self.model.forward_hidden(ver_inp,ver_pos,self.kv_cache,ver_sf,ver_ss,is_decode=False,q_seq_ids=ver_sid,fixed_q_len=K1,return_normed=True)
  v_tok=self.model.greedy_sample_from_normed(vh_norm)
  preds_2d=v_tok.view(n,K1)
  out_hids_3d=vh_norm.view(n,K1,-1)
  matches=(preds_2d[:,:K]==drafts_2d).to(torch.int32)
  n_acc_t=torch.cumprod(matches,dim=1).sum(dim=1)
  next_h=out_hids_3d[torch.arange(n,device=self.device),n_acc_t]
  self.last_hidden_pool.index_copy_(0,pid_t,next_h)
  packed=torch.cat([drafts_2d,preds_2d,n_acc_t.to(torch.int32).unsqueeze(1)],dim=1).tolist()
  emitted_batch=[]
  total_accepted_tokens=0
  n_acc_col=2*K+1
  for i,s in enumerate(active):
   row=packed[i]
   n_acc=row[n_acc_col]
   new_toks=row[:n_acc]+[row[K+n_acc]]
   emitted_batch.append(new_toks)
   total_accepted_tokens+=n_acc+1
   s.seq_len+=n_acc+1
  return(emitted_batch,total_accepted_tokens)
 def can_async_step(self,active):
  if not(self.async_step and self.use_cuda_graph and(self.mtp is not None)and(len(active)==1)):
   return False
  gb=self.mtp_graphs.get(1)
  if gb is None or not gb.has_pingpong:
   return False
  return active[0].seq_len+gb.num_spec+2<self.max_seq_len
 def is_async_inflight(self):
  return self._async_active
 def has_suffix_verify_ready(self,active):
  n=len(active)
  if not self.suffix_graphs or n<=0 or n>4:
   return False
  B=n if n in self.suffix_graphs else 1 if n==1 else 2 if n==2 else 4
  gb=self.suffix_graphs.get(B)
  if gb is None:
   return False
  K=gb.num_spec
  if any((s.seq_len+K+2>=self.max_seq_len for s in active)):
   return False
  if not self.suffix_v12:
   return all((self._query_suffix_draft(s,K)[0]>=16 for s in active))
  for s in active:
   matched_n,draft=self._lookup_suffix_draft(s,K)
   if draft is None or not self._should_trigger_suffix_verify(matched_n,s.suf_ema):
    return False
  return True
 @torch.inference_mode()
 def decode_step_async_start(self,active):
  if not self.can_async_step(active):
   return False
  gb=self.mtp_graphs[1]
  K=gb.num_spec
  s=active[0]
  self.kv_cache.ensure_blocks_batch(active,2*(K+2))
  sid=s.slot_id
  gb.np_anchor_tok[0]=s.output_ids[-1]
  gb.np_base_pos[0]=s.seq_len
  gb.np_seq_ids[0]=sid
  gb.np_pool_ids[0]=sid
  gb.np_valid_mask[0]=True
  gb.state_raw[0].copy_(gb.h_in_raw,non_blocking=True)
  gb.pingpong_graphs[0].replay()
  gb.h_out_packs[0].copy_(gb.out_packs[0],non_blocking=True)
  gb.ev_done[0].record()
  self._async_active=True
  self._async_slot=0
  self._async_bucket=1
  return True
 @torch.inference_mode()
 def decode_step_async_step(self,active,speculate_next=True):
  assert self._async_active and len(active)==1
  gb=self.mtp_graphs[self._async_bucket]
  K=gb.num_spec
  cur=self._async_slot
  nxt=cur^1
  self._last_dyn_k=None
  if speculate_next:
   self.kv_cache.ensure_blocks_batch(active,2*(K+2))
   gb.pingpong_graphs[nxt].replay()
   gb.h_out_packs[nxt].copy_(gb.out_packs[nxt],non_blocking=True)
   gb.ev_done[nxt].record()
  gb.ev_done[cur].synchronize()
  row=gb.np_out_packs[cur][0].tolist()
  n_acc=row[2*K+1]
  acc_len=n_acc+1
  new_toks=row[:n_acc]+[row[K+n_acc]]
  active[0].seq_len+=acc_len
  if speculate_next:
   self._async_slot=nxt
  else:
   self._async_active=False
   self._async_slot=-1
  return([new_toks],acc_len)
 def decode_step_async_discard(self,wait=False):
  if not self._async_active:
   return
  slot=self._async_slot
  gb=self.mtp_graphs.get(self._async_bucket)
  self._async_active=False
  self._async_slot=-1
  if gb is not None and gb.has_pingpong and(wait or self.kv_cache.dynamic_full_pool or self.kv_cache.dynamic_swa_pool):
   gb.ev_done[slot].synchronize()
 @torch.inference_mode()
 def generate_batch(self,prompts,max_new_tokens=16384,sort_lpt=True,lpt_mode=None,lpt_weights_path='',time_budget_s=None,log_interval_s=15.0,prefill_min_batch=8):
  t0=time.perf_counter()
  prefill_min_batch=int(os.environ.get('Q1_PREFILL_MIN_BATCH',str(prefill_min_batch)))
  deadline=t0+time_budget_s if time_budget_s is not None else None
  encoded=[self.tok.encode(p)for p in prompts]
  mode=lpt_mode if lpt_mode is not None else'length'if sort_lpt else'none'
  order=list(range(len(prompts)))
  if mode!='none':
   order.sort(key=lambda i:len(encoded[i]),reverse=True)
  waiting=list(order)
  free_slots=list(range(self.max_batch_size))
  active=[]
  completed={}
  total_decode_tokens=0
  total_decode_steps=0
  total_seq_steps=0
  suffix_steps=0
  suffix_seq_steps=0
  suffix_tokens=0
  hybrid_suf_stats=[0,0]
  prefill_calls=0
  prefill_time_s=0.0
  bucket_steps={}
  dyn_k_counts={}
  last_log_t=t0
  drain_for_suffix=False
  gc_was_enabled=gc.isenabled()
  if gc_was_enabled:
   gc.collect()
   gc.disable()
  while waiting or active:
   if deadline is not None and total_decode_steps&15==0:
    hit_deadline=time.perf_counter()>=deadline if self.tp_rank==0 else False
    if self.model.tp_size>1 and dist.is_initialized():
     flag_box=[hit_deadline]
     dist.broadcast_object_list(flag_box,src=0)
     hit_deadline=bool(flag_box[0])
    if hit_deadline:
     self.decode_step_async_discard(wait=True)
     break
   while not self.is_async_inflight()and waiting and free_slots and(total_decode_steps==0 or not active or len(free_slots)>=prefill_min_batch or(len(waiting)<=len(free_slots))):
    to_admit=[]
    est_blks_needed=0
    est_swa_needed=0
    est_prefill_toks=0
    blk_sz=self.kv_cache.block_size
    while waiting and free_slots and(len(to_admit)<64):
     p_len=len(encoded[waiting[0]])
     if to_admit and est_prefill_toks+p_len>4096:
      break
     next_len=p_len+self.max_num_spec+4
     next_blks=(next_len+blk_sz-1)//blk_sz
     next_swa=min(self.kv_cache.swa_blocks_per_seq,next_blks)
     reserve=8*(len(active)+len(to_admit))+32
     swa_reserve=4*(len(active)+len(to_admit))+64
     if not self.kv_cache.has_free_full_blocks(est_blks_needed+next_blks+reserve):
      break
     if not self.kv_cache.has_free_swa_blocks(est_swa_needed+next_swa+swa_reserve):
      break
     est_blks_needed+=next_blks
     est_swa_needed+=next_swa
     est_prefill_toks+=p_len
     req_idx=waiting.pop(0)
     slot_id=free_slots.pop(0)
     s=SeqState(req_idx=req_idx,slot_id=slot_id,prompt_ids=encoded[req_idx],all_ids=list(encoded[req_idx]),start_t=time.perf_counter())
     to_admit.append(s)
    if not to_admit:
     if not active and waiting:
      drop_idx=waiting.pop(0)
      if self.tp_rank==0:
       print(f'[ENGINE WARN] Dropping prompt idx={drop_idx} (len={len(encoded[drop_idx])}) exceeding KV/max_seq_len={self.max_seq_len}',flush=True)
      completed[drop_idx]=SeqState(req_idx=drop_idx,slot_id=-1,prompt_ids=encoded[drop_idx],finished=True,finish_reason='length',start_t=time.perf_counter(),end_t=time.perf_counter())
     break
    t_pf0=time.perf_counter()
    self._prefill_batch(to_admit)
    prefill_time_s+=time.perf_counter()-t_pf0
    prefill_calls+=1
    for s in to_admit:
     if s.finished:
      completed[s.req_idx]=s
      self.kv_cache.free_seq(s.slot_id)
      free_slots.append(s.slot_id)
     else:
      active.append(s)
    if total_decode_steps>0:
     break
   if not active:
    continue
   cur_bucket=self._pick_bucket(len(active))if self.use_cuda_graph else len(active)
   bucket_steps[cur_bucket]=bucket_steps.get(cur_bucket,0)+1
   if self.mtp is not None:
    if self.is_async_inflight():
     want_admit=bool(waiting and free_slots and(len(free_slots)>=prefill_min_batch or len(waiting)<=len(free_slots)))
     want_spec=not drain_for_suffix and(not want_admit)and(max_new_tokens-len(active[0].output_ids)>1)
     emitted_batch,step_toks=self.decode_step_async_step(active,speculate_next=want_spec)
    else:
     precomputed_matches=None
     if self.suffix_v12 and self.use_cuda_graph:
      n_act=len(active)
      need_v=bool(n_act<=4 and cur_bucket in self.suffix_graphs)
      if cur_bucket in self.tree_mtp_graphs:
       need_h=False
       k_mtp=self.tree_mtp_graphs[cur_bucket].preset.max_depth
      elif cur_bucket in self.dyn_mtp_graphs:
       dgb=self.dyn_mtp_graphs[cur_bucket]
       need_h=bool(dgb.has_hybrid_suffix)
       k_mtp=dgb.max_spec
      else:
       ugb=self.mtp_graphs[cur_bucket]
       need_h=bool(ugb.has_hybrid_suffix)
       k_mtp=ugb.num_spec
      if need_v or need_h:
       lookup_k=max(self.suffix_k,k_mtp)if need_v else k_mtp
       precomputed_matches=[self._lookup_suffix_draft(s,lookup_k)for s in active]
     suf_res=self._try_decode_step_suffix(active,precomputed_matches=precomputed_matches)
     if suf_res is not None:
      emitted_batch,step_toks=suf_res
      suffix_steps+=1
      suffix_seq_steps+=len(active)
      suffix_tokens+=step_toks
     elif self.can_async_step(active):
      self.decode_step_async_start(active)
      want_spec=max_new_tokens-len(active[0].output_ids)>1
      emitted_batch,step_toks=self.decode_step_async_step(active,speculate_next=want_spec)
     else:
      emitted_batch,step_toks=self._decode_step_mtp(active,precomputed_matches=precomputed_matches,hybrid_stats=hybrid_suf_stats)
      if self._last_dyn_k is not None:
       dk_b,dk_k=self._last_dyn_k
       km=dyn_k_counts.setdefault(dk_b,{})
       km[dk_k]=km.get(dk_k,0)+1
    total_decode_tokens+=step_toks
   else:
    emitted_batch=self._decode_step_plain(active)
    total_decode_tokens+=len(active)
   total_decode_steps+=1
   total_seq_steps+=len(active)
   still_active=[]
   for s,new_toks in zip(active,emitted_batch):
    for tid in new_toks:
     if tid==self.tok.EOS_TOKEN_ID:
      s.finished=True
      s.finish_reason='stop'
      s.end_t=time.perf_counter()
      break
     s.output_ids.append(tid)
     s.all_ids.append(tid)
     if len(s.output_ids)>=max_new_tokens or s.seq_len+self.max_num_spec+2>=self.max_seq_len:
      s.finished=True
      s.finish_reason='length'
      s.end_t=time.perf_counter()
      break
    if s.finished:
     if self.is_async_inflight():
      self.decode_step_async_discard()
     s.suffix_maps=None
     s.suffix_roll_h=None
     completed[s.req_idx]=s
     self.kv_cache.free_seq(s.slot_id)
     free_slots.append(s.slot_id)
    else:
     still_active.append(s)
   active=still_active
   if self.is_async_inflight()and active:
    drain_for_suffix=self.has_suffix_verify_ready(active)
   else:
    drain_for_suffix=False
   now=time.perf_counter()
   if self.tp_rank==0 and now-last_log_t>=log_interval_s:
    el=now-t0
    acc_len=total_decode_tokens/max(1,total_seq_steps)
    suf_log=''
    if suffix_steps>0 or hybrid_suf_stats[0]>0:
     sv_acc=suffix_tokens/max(1,suffix_seq_steps)if suffix_steps>0 else 0.0
     sh_acc=hybrid_suf_stats[1]/max(1,hybrid_suf_stats[0])if hybrid_suf_stats[0]>0 else 0.0
     suf_log=f' sufV={suffix_steps}st({sv_acc:.2f}) sufH={hybrid_suf_stats[0]}seqs({sh_acc:.2f})'
    print(f'[ENGINE t={el:6.1f}s] done={len(completed):3d}/{len(prompts)} active={len(active):2d} wait={len(waiting):3d} steps={total_decode_steps:5d} acc_len={acc_len:.2f}{suf_log} out_tps={total_decode_tokens/el:7.1f} tok/s',flush=True)
    last_log_t=now
  partial_timeouts=0
  if active:
   now_end=time.perf_counter()
   for s in active:
    s.finished=True
    s.finish_reason='timeout'
    s.end_t=now_end
    s.suffix_maps=None
    completed[s.req_idx]=s
    self.kv_cache.free_seq(s.slot_id)
    free_slots.append(s.slot_id)
    partial_timeouts+=1
   active.clear()
  if gc_was_enabled:
   gc.enable()
  wall_s=time.perf_counter()-t0
  results=[]
  total_in=0
  total_out=0
  for i in range(len(prompts)):
   s=completed.get(i)
   if s is None:
    results.append({'idx':i,'text':'','prompt_tokens':len(encoded[i]),'completion_tokens':0,'finish_reason':'timeout','latency_s':wall_s})
   else:
    text=self.tok.decode(s.output_ids,skip_special_tokens=True)
    total_in+=len(s.prompt_ids)
    total_out+=len(s.output_ids)
    results.append({'idx':i,'text':text,'prompt_tokens':len(s.prompt_ids),'completion_tokens':len(s.output_ids),'finish_reason':s.finish_reason,'latency_s':round(s.end_t-s.start_t,2)})
  mean_accept_len=total_decode_tokens/max(1,total_seq_steps)
  suf_v_acc=round(suffix_tokens/max(1,suffix_seq_steps),3)if suffix_steps>0 else 0.0
  hyb_suf_seqs,hyb_suf_toks=hybrid_suf_stats
  suf_h_acc=round(hyb_suf_toks/max(1,hyb_suf_seqs),3)if hyb_suf_seqs>0 else 0.0
  if self.tp_rank==0 and(suffix_steps>0 or hyb_suf_seqs>0):
   print(f'[ENGINE SUFFIX] sufV={suffix_steps}st({suf_v_acc:.2f}) [{suffix_seq_steps} seqs] | sufH={hyb_suf_seqs}seqs({suf_h_acc:.2f}) | total_steps={total_decode_steps} total_seq_steps={total_seq_steps}',flush=True)
  dyn_total_steps=sum((sum(km.values())for km in dyn_k_counts.values()))
  dyn_sum_k=sum((k*c for km in dyn_k_counts.values()for k,c in km.items()))
  finished_non_timeout=sum((1 for s in completed.values()if s.finish_reason!='timeout'))
  stats={'wall_s':round(wall_s,2),'completed':finished_non_timeout,'partial_timeouts':partial_timeouts,'total':len(prompts),'decode_steps':total_decode_steps,'mean_accept_len':round(mean_accept_len,3),'total_in_tokens':total_in,'total_out_tokens':total_out,'e2e_out_tps':round(total_out/max(1e-06,wall_s),1),'e2e_total_tps':round((total_in+total_out)/max(1e-06,wall_s),1),'avg_ms_per_step':round(1000.0*wall_s/max(1,total_decode_steps),2),'prefill_calls':prefill_calls,'prefill_s':round(prefill_time_s,2),'suffix_steps':suffix_steps,'suffix_seq_steps':suffix_seq_steps,'suffix_acc_len':suf_v_acc,'suffix_hybrid_seqs':hyb_suf_seqs,'suffix_hybrid_tokens':hyb_suf_toks,'suffix_hybrid_acc_len':suf_h_acc,'bucket_steps':{str(k):v for k,v in sorted(bucket_steps.items())},'bucket_num_spec':{str(b):self.bucket_num_spec.get(b,self.num_spec)for b in self.bucket_sizes}if self.mtp is not None and self.use_cuda_graph else{},'dyn_k_counts':{str(b):{str(k):c for k,c in sorted(km.items())}for b,km in sorted(dyn_k_counts.items())},'dyn_k_avg':round(dyn_sum_k/max(1,dyn_total_steps),3)if dyn_total_steps>0 else 0.0}
  return(results,stats)
