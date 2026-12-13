from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from.config import IQuestQ1Config
@dataclass
class LayerKV:
 k_cache:torch.Tensor
 v_cache:torch.Tensor
 k_scale:torch.Tensor
 v_scale:torch.Tensor
 is_swa:bool
 ring_size:int
class HybridFP8KVCache:
 def __init__(self,cfg,n_kv_local,max_num_seqs,max_seq_len,device,block_size=64,include_mtp=False,mtp_window=512,kv_pool_gib=42.0):
  self.cfg=cfg
  self.n_kv_local=n_kv_local
  self.max_num_seqs=max_num_seqs
  self.max_seq_len=max_seq_len
  self.block_size=block_size
  self.device=device
  self.swa_ring_size=((cfg.sliding_window+block_size-1)//block_size+1)*block_size
  self.swa_blocks_per_seq=self.swa_ring_size//block_size
  self.full_blocks_per_seq=(max_seq_len+block_size-1)//block_size
  num_full_layers=sum((1 for l in range(cfg.num_hidden_layers)if not cfg.is_swa_layer(l)))
  num_swa_layers=cfg.num_hidden_layers-num_full_layers
  bytes_per_blk_layer=block_size*n_kv_local*(2*cfg.head_dim+8)
  num_swa_blocks=max_num_seqs*self.swa_blocks_per_seq
  static_full_blocks=max_num_seqs*self.full_blocks_per_seq
  n_mtp=max_num_seqs*((mtp_window+block_size-1)//block_size+1)if include_mtp else 0
  mtp_bytes=n_mtp*bytes_per_blk_layer
  static_swa_bytes=num_swa_layers*num_swa_blocks*bytes_per_blk_layer
  fixed_bytes=static_swa_bytes+mtp_bytes
  static_total_gib=(fixed_bytes+num_full_layers*static_full_blocks*bytes_per_blk_layer)/1024**3
  pool_bytes=int(kv_pool_gib*1024**3)if kv_pool_gib>0 else 0
  if kv_pool_gib>0 and num_swa_layers>0 and(static_swa_bytes>int(pool_bytes*0.45)):
   self.dynamic_swa_pool=True
   swa_budget=int((pool_bytes-mtp_bytes)*0.45)
   num_swa_blocks=min(num_swa_blocks,max(max_num_seqs*8+64,swa_budget//(num_swa_layers*bytes_per_blk_layer)))
   self.num_swa_blocks=num_swa_blocks
   self.swa_block_table=torch.zeros((max_num_seqs,self.swa_blocks_per_seq),device=device,dtype=torch.int32)
   self.free_swa_blocks=list(range(num_swa_blocks-1,0,-1))
   self.seq_swa_blocks=[[]for _ in range(max_num_seqs)]
   actual_swa_bytes=num_swa_layers*num_swa_blocks*bytes_per_blk_layer
  else:
   self.dynamic_swa_pool=False
   self.num_swa_blocks=num_swa_blocks
   self.swa_block_table=torch.arange(num_swa_blocks,device=device,dtype=torch.int32).view(max_num_seqs,self.swa_blocks_per_seq).contiguous()
   self.free_swa_blocks=[]
   self.seq_swa_blocks=[[]for _ in range(max_num_seqs)]
   actual_swa_bytes=static_swa_bytes
  fixed_bytes=actual_swa_bytes+mtp_bytes
  if kv_pool_gib>0 and(static_total_gib>kv_pool_gib or self.dynamic_swa_pool)and(num_full_layers>0):
   avail_full_bytes=max(pool_bytes-fixed_bytes,(max_num_seqs*16+64)*num_full_layers*bytes_per_blk_layer)
   num_full_blocks=min(static_full_blocks,avail_full_bytes//(num_full_layers*bytes_per_blk_layer))
   self.dynamic_full_pool=True
   self.num_full_blocks=num_full_blocks
   self.full_block_table=torch.zeros((max_num_seqs,self.full_blocks_per_seq),device=device,dtype=torch.int32)
   self.free_full_blocks=list(range(num_full_blocks-1,0,-1))
   self.seq_full_blocks=[[]for _ in range(max_num_seqs)]
  else:
   self.dynamic_full_pool=False
   num_full_blocks=static_full_blocks
   self.num_full_blocks=num_full_blocks
   self.full_block_table=torch.arange(num_full_blocks,device=device,dtype=torch.int32).view(max_num_seqs,self.full_blocks_per_seq).contiguous()
   self.free_full_blocks=[]
   self.seq_full_blocks=[[]for _ in range(max_num_seqs)]
  self.layers=[]
  total_bytes=0
  for l in range(cfg.num_hidden_layers):
   is_swa=cfg.is_swa_layer(l)
   n_blk=num_swa_blocks if is_swa else num_full_blocks
   ring=self.swa_ring_size if is_swa else 0
   k_c=torch.zeros((n_blk,n_kv_local,block_size,cfg.head_dim),device=device,dtype=torch.float8_e4m3fn).permute(0,2,1,3)
   v_c=torch.zeros((n_blk,n_kv_local,cfg.head_dim,block_size),device=device,dtype=torch.float8_e4m3fn).permute(0,3,1,2)
   k_s=torch.ones((n_blk,n_kv_local,block_size),device=device,dtype=torch.float32).permute(0,2,1)
   v_s=torch.ones((n_blk,n_kv_local,block_size),device=device,dtype=torch.float32).permute(0,2,1)
   total_bytes+=k_c.nbytes+v_c.nbytes+k_s.nbytes+v_s.nbytes
   self.layers.append(LayerKV(k_c,v_c,k_s,v_s,is_swa=is_swa,ring_size=ring))
  self.mtp_kv=None
  self.mtp_block_table=None
  if include_mtp:
   self.mtp_ring_size=((mtp_window+block_size-1)//block_size+1)*block_size
   self.mtp_blocks_per_seq=self.mtp_ring_size//block_size
   n_mtp=max_num_seqs*self.mtp_blocks_per_seq
   self.mtp_block_table=torch.arange(n_mtp,device=device,dtype=torch.int32).view(max_num_seqs,self.mtp_blocks_per_seq).contiguous()
   k_c=torch.zeros((n_mtp,n_kv_local,block_size,cfg.head_dim),device=device,dtype=torch.float8_e4m3fn).permute(0,2,1,3)
   v_c=torch.zeros((n_mtp,n_kv_local,cfg.head_dim,block_size),device=device,dtype=torch.float8_e4m3fn).permute(0,3,1,2)
   k_s=torch.ones((n_mtp,n_kv_local,block_size),device=device,dtype=torch.float32).permute(0,2,1)
   v_s=torch.ones((n_mtp,n_kv_local,block_size),device=device,dtype=torch.float32).permute(0,2,1)
   total_bytes+=k_c.nbytes+v_c.nbytes+k_s.nbytes+v_s.nbytes
   self.mtp_kv=LayerKV(k_c,v_c,k_s,v_s,is_swa=True,ring_size=self.mtp_ring_size)
  self.total_gib=total_bytes/1024**3
  self._bt_stage_cap=8192
  self._bt_stage_pos=0
  pin=device.type=='cuda'
  self._h_bt_rows=torch.empty((self._bt_stage_cap,),dtype=torch.int64,pin_memory=pin)
  self._h_bt_cols=torch.empty((self._bt_stage_cap,),dtype=torch.int64,pin_memory=pin)
  self._h_bt_vals=torch.empty((self._bt_stage_cap,),dtype=torch.int32,pin_memory=pin)
  self._np_bt_rows=self._h_bt_rows.numpy()
  self._np_bt_cols=self._h_bt_cols.numpy()
  self._np_bt_vals=self._h_bt_vals.numpy()
  self._d_bt_rows=torch.empty((self._bt_stage_cap,),device=device,dtype=torch.int64)
  self._d_bt_cols=torch.empty((self._bt_stage_cap,),device=device,dtype=torch.int64)
  self._d_bt_vals=torch.empty((self._bt_stage_cap,),device=device,dtype=torch.int32)
 def has_free_full_blocks(self,needed):
  if not self.dynamic_full_pool:
   return True
  return len(self.free_full_blocks)>=needed
 def has_free_swa_blocks(self,needed):
  if not self.dynamic_swa_pool:
   return True
  return len(self.free_swa_blocks)>=needed
 def _flush_bt_updates(self,table,start,cnt):
  if cnt<=0:
   return
  end=start+cnt
  self._d_bt_rows[start:end].copy_(self._h_bt_rows[start:end],non_blocking=True)
  self._d_bt_cols[start:end].copy_(self._h_bt_cols[start:end],non_blocking=True)
  self._d_bt_vals[start:end].copy_(self._h_bt_vals[start:end],non_blocking=True)
  table[self._d_bt_rows[start:end],self._d_bt_cols[start:end]]=self._d_bt_vals[start:end]
 def _ensure_single_pool_blocks(self,seq_id,needed_blks,seq_blocks,free_blocks,table,pool_name):
  cur_blks=seq_blocks[seq_id]
  cur=len(cur_blks)
  if needed_blks<=cur:
   return
  add=needed_blks-cur
  if len(free_blocks)<add:
   raise RuntimeError(f'Dynamic FP8 KV {pool_name}-block pool exhausted (need {add}, free {len(free_blocks)})')
  start=self._bt_stage_pos
  cnt=0
  for c in range(cur,needed_blks):
   pb=free_blocks.pop()
   cur_blks.append(pb)
   idx=start+cnt
   self._np_bt_rows[idx]=seq_id
   self._np_bt_cols[idx]=c
   self._np_bt_vals[idx]=pb
   cnt+=1
   if start+cnt==self._bt_stage_cap:
    self._flush_bt_updates(table,start,cnt)
    if self.device.type=='cuda':
     torch.cuda.current_stream(self.device).synchronize()
    start=0
    cnt=0
  self._flush_bt_updates(table,start,cnt)
  self._bt_stage_pos=(start+cnt)%self._bt_stage_cap
 def ensure_swa_blocks(self,seq_id,needed_tokens):
  if not self.dynamic_swa_pool:
   return
  needed_blks=min(self.swa_blocks_per_seq,(needed_tokens+self.block_size-1)//self.block_size)
  self._ensure_single_pool_blocks(seq_id,needed_blks,self.seq_swa_blocks,self.free_swa_blocks,self.swa_block_table,'SWA')
 def ensure_full_blocks(self,seq_id,needed_tokens):
  if self.dynamic_swa_pool:
   self.ensure_swa_blocks(seq_id,needed_tokens)
  if not self.dynamic_full_pool:
   return
  needed_blks=min(self.full_blocks_per_seq,(needed_tokens+self.block_size-1)//self.block_size)
  self._ensure_single_pool_blocks(seq_id,needed_blks,self.seq_full_blocks,self.free_full_blocks,self.full_block_table,'full')
 def _ensure_pool_batch(self,active_seqs,pad_tokens,max_bps,seq_blocks,free_blocks,table,pool_name,ahead_reserve):
  bs=self.block_size
  start=self._bt_stage_pos
  cnt=0
  for s in active_seqs:
   sid=s.slot_id
   needed_blks=min(max_bps,(s.seq_len+pad_tokens+bs-1)//bs)
   cur_blks=seq_blocks[sid]
   cur=len(cur_blks)
   if needed_blks>cur:
    need=needed_blks-cur
    if len(free_blocks)<need:
     raise RuntimeError(f'Dynamic FP8 KV {pool_name}-block pool exhausted (need {need}, free {len(free_blocks)})')
    target=needed_blks
    if target<max_bps and len(free_blocks)>ahead_reserve+need+1:
     target=needed_blks+1
    for c in range(cur,target):
     pb=free_blocks.pop()
     cur_blks.append(pb)
     idx=start+cnt
     self._np_bt_rows[idx]=sid
     self._np_bt_cols[idx]=c
     self._np_bt_vals[idx]=pb
     cnt+=1
     if start+cnt==self._bt_stage_cap:
      self._flush_bt_updates(table,start,cnt)
      if self.device.type=='cuda':
       torch.cuda.current_stream(self.device).synchronize()
      start=0
      cnt=0
  self._flush_bt_updates(table,start,cnt)
  self._bt_stage_pos=(start+cnt)%self._bt_stage_cap
 def ensure_blocks_batch(self,active_seqs,pad_tokens):
  if not(self.dynamic_swa_pool or self.dynamic_full_pool):
   return
  n_active=len(active_seqs)
  if self.dynamic_swa_pool:
   self._ensure_pool_batch(active_seqs,pad_tokens,self.swa_blocks_per_seq,self.seq_swa_blocks,self.free_swa_blocks,self.swa_block_table,'SWA',4*n_active+64)
  if self.dynamic_full_pool:
   self._ensure_pool_batch(active_seqs,pad_tokens,self.full_blocks_per_seq,self.seq_full_blocks,self.free_full_blocks,self.full_block_table,'full',8*n_active+128)
 def reset_mtp_seq(self,seq_id):
  if self.mtp_kv is not None:
   b0=seq_id*self.mtp_blocks_per_seq
   b1=b0+self.mtp_blocks_per_seq
   self.mtp_kv.k_cache[b0:b1].zero_()
   self.mtp_kv.v_cache[b0:b1].zero_()
   self.mtp_kv.k_scale[b0:b1].fill_(1.0)
   self.mtp_kv.v_scale[b0:b1].fill_(1.0)
 def free_seq(self,seq_id):
  self.reset_mtp_seq(seq_id)
  if self.dynamic_swa_pool:
   s_blks=self.seq_swa_blocks[seq_id]
   if s_blks:
    ns=len(s_blks)
    self.swa_block_table[seq_id,:ns].zero_()
    self.free_swa_blocks.extend(s_blks)
    s_blks.clear()
  if not self.dynamic_full_pool:
   return
  blks=self.seq_full_blocks[seq_id]
  if blks:
   n=len(blks)
   self.full_block_table[seq_id,:n].zero_()
   self.free_full_blocks.extend(blks)
   blks.clear()
 def block_table_for_layer(self,layer_idx):
  return self.swa_block_table if self.layers[layer_idx].is_swa else self.full_block_table
 def compute_slot_mapping(self,seq_ids,positions,is_swa,is_mtp=False):
  if is_mtp:
   ring=self.mtp_ring_size
   b_per_seq=self.mtp_blocks_per_seq
   eff_pos=positions%ring
   logical_blk=eff_pos//self.block_size
   off=eff_pos%self.block_size
   phys_blk=seq_ids*b_per_seq+logical_blk
   return(phys_blk*self.block_size+off).to(torch.int32)
  if is_swa:
   ring=self.swa_ring_size
   b_per_seq=self.swa_blocks_per_seq
   eff_pos=positions%ring
   logical_blk=eff_pos//self.block_size
   off=eff_pos%self.block_size
   if self.dynamic_swa_pool:
    phys_blk=self.swa_block_table[seq_ids.to(torch.int64),logical_blk.to(torch.int64)]
   else:
    phys_blk=seq_ids*b_per_seq+logical_blk
   return(phys_blk*self.block_size+off).to(torch.int32)
  logical_blk=positions//self.block_size
  off=positions%self.block_size
  if self.dynamic_full_pool:
   phys_blk=self.full_block_table[seq_ids.to(torch.int64),logical_blk.to(torch.int64)]
  else:
   phys_blk=seq_ids*self.full_blocks_per_seq+logical_blk
  return(phys_blk*self.block_size+off).to(torch.int32)
