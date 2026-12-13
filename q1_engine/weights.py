from __future__ import annotations
import ctypes
import errno
import fcntl
import hashlib
import itertools
import json
import os
import queue
import struct
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass,field
from typing import Dict,List,Tuple
import torch
import torch.distributed as dist
from safetensors import safe_open
from.comm import P2PWeightExchanger,create_ipc_mirror
from.config import IQuestQ1Config
from.kernels.fp8_moe import _get_wgmma_moe_w4a8_module,get_w4_codebook,quantize_pack_w13_fp4ex16_to_tp,quantize_pack_w2_fp4ex16_to_tp
from.kernels.fp8_ops import quantize_experts_fp8_per_expert,quantize_weight_fp8_per_channel,repack_weight_fp8_swiz128
from.kernels.int4_ops import quantize_weight_int4_asym_g128
from.model import DecoderLayerWeights,FP8MoEWeights,FP8Weight,IQuestQ1Model
from.quant_bridge import apply_eq_scale_to_norm_and_router,compute_channel_eq_scales,fuse_lora_delta_bf16,get_w4_norm_eq_mode,scale_w13_bf16_inplace
DEV_CACHE_SCHEMA_VERSION='q1_dev_cache_v1'
FP4EX16_CODEBOOK_SIG='fp4_lloyd2:pack=0x9c_0x63'
FP8_QUANT_SIG='fp8_e4m3fn_max448_per_ch_per_exp'
_DTYPE_BY_NAME={'bfloat16':torch.bfloat16,'float8_e4m3fn':torch.float8_e4m3fn,'float32':torch.float32,'uint8':torch.uint8}
_NAME_BY_DTYPE={v:k for k,v in _DTYPE_BY_NAME.items()}
_HDR_CACHE_LOCK=threading.Lock()
_SAFETENSORS_HDR_CACHE={}
def _init_libc_pread():
 try:
  fn=ctypes.CDLL(None,use_errno=True).pread
  fn.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int64]
  fn.restype=ctypes.c_ssize_t
  return fn
 except Exception:
  return None
_LIBC_PREAD=_init_libc_pread()
def _pread_exact_to_ptr(fd,dst_ptr,nbytes,file_off):
 pos=0
 while pos<nbytes:
  r=_LIBC_PREAD(fd,dst_ptr+pos,nbytes-pos,file_off+pos)
  if r>0:
   pos+=r
  elif r==0:
   raise EOFError(f'Unexpected EOF in pread at {file_off+pos} ({pos}/{nbytes})')
  else:
   err=ctypes.get_errno()
   if err!=errno.EINTR:
    raise OSError(err,os.strerror(err))
def _align512(n):
 return(n+511)//512*512
def _fadvise_range(fd,offset,length,advice):
 if length>0:
  try:
   os.posix_fadvise(fd,offset,length,advice)
  except(AttributeError,OSError):
   pass
def _write_atomic_bytes(path,data):
 tmp=f'{path}.tmp.{os.getpid()}.{threading.get_ident()}'
 try:
  with open(tmp,'wb')as fp:
   fp.write(data)
  os.replace(tmp,path)
 except BaseException:
  try:
   os.unlink(tmp)
  except OSError:
   pass
  raise
def _write_atomic_json(path,obj):
 _write_atomic_bytes(path,json.dumps(obj,separators=(',',':')).encode('utf-8'))
def _read_json_opt(path):
 try:
  with open(path,'r')as fp:
   return json.load(fp)
 except Exception:
  return None
class _ParallelPreadPool:
 def __init__(self,n_threads,sub_chunk_bytes=16*1024*1024):
  self.n_threads=max(1,int(n_threads))
  self.sub_chunk=max(4096,int(sub_chunk_bytes))
  self._closed=False
  self._job=None
  self._threads=[]
  if self.n_threads>1:
   self._start=threading.Barrier(self.n_threads+1)
   self._done=threading.Barrier(self.n_threads+1)
   self._threads=[threading.Thread(target=self._worker,name=f'q1-pread-{i}',daemon=True)for i in range(self.n_threads)]
   for t in self._threads:
    t.start()
 def _worker(self):
  while True:
   self._start.wait()
   if self._closed:
    return
   fd,dst_ptr,file_off,nbytes,step,counter,errs=self._job
   try:
    while not errs:
     st=next(counter)
     if st>=nbytes:
      break
     ed=nbytes if st+step>nbytes else st+step
     _pread_exact_to_ptr(fd,dst_ptr+st,ed-st,file_off+st)
   except BaseException as exc:
    errs.append(exc)
   finally:
    self._done.wait()
 def pread_into(self,fd,dst_ptr,nbytes,file_off):
  if nbytes<=0:
   return
  if self.n_threads==1 or nbytes<=65536:
   _pread_exact_to_ptr(fd,dst_ptr,nbytes,file_off)
   return
  step=max(4096,min(self.sub_chunk,max(4096,nbytes//self.n_threads))//4096*4096)
  errs=[]
  self._job=(fd,dst_ptr,file_off,nbytes,step,itertools.count(0,step),errs)
  self._start.wait()
  self._done.wait()
  self._job=None
  if errs:
   raise errs[0]
 def close(self):
  if self._closed:
   return
  self._closed=True
  if self._threads:
   try:
    self._start.wait()
   except threading.BrokenBarrierError:
    pass
   for t in self._threads:
    t.join(timeout=5.0)
   self._threads.clear()
 def __enter__(self):
  return self
 def __exit__(self,*args):
  self.close()
def _get_safetensors_header(fpath,fd=None):
 with _HDR_CACHE_LOCK:
  cached=_SAFETENSORS_HDR_CACHE.get(fpath)
 if cached is not None:
  return cached
 own_fd=fd is None
 if own_fd:
  fd=os.open(fpath,os.O_RDONLY)
 try:
  hlen=struct.unpack('<Q',os.pread(fd,8,0))[0]
  entry=(8+hlen,json.loads(os.pread(fd,hlen,8)))
 finally:
  if own_fd:
   os.close(fd)
 with _HDR_CACHE_LOCK:
  return _SAFETENSORS_HDR_CACHE.setdefault(fpath,entry)
def _pread_bf16_slice_cpu(fd,data_base,meta,row_slice=None,col_slice=None):
 shape=tuple((int(x)for x in meta['shape']))
 s0,s1=meta['data_offsets']
 data_off=data_base+int(s0)
 if row_slice is not None:
  r0,r1=row_slice
  inner=1
  for d in shape[1:]:
   inner*=d
  row_bytes=inner*2
  out=torch.empty((r1-r0,*shape[1:]),dtype=torch.bfloat16)
  if r1>r0 and row_bytes>0:
   _pread_exact_to_ptr(fd,out.data_ptr(),(r1-r0)*row_bytes,data_off+r0*row_bytes)
  return out
 full=torch.empty(shape,dtype=torch.bfloat16)
 nbytes=int(s1)-int(s0)
 if nbytes>0:
  _pread_exact_to_ptr(fd,full.data_ptr(),nbytes,data_off)
 return full[:,col_slice[0]:col_slice[1]].contiguous()if col_slice is not None else full
_FULL_SUBS=('attention_norm.weight','attn_out_norm.weight','feed_forward_norm.weight','ffn_out_norm.weight','self_attn.q_norm.weight','self_attn.k_norm.weight','mlp.router.weight')
def _slice_spec_for_key(k,slices):
 if k in('model.embed_tokens.weight','model.norm.weight'):
  return(None,None)
 if k=='lm_head.weight':
  return(slices['v'],None)
 if not k.startswith('model.layers.'):
  return None
 sub='.'.join(k.split('.')[3:])
 if sub in _FULL_SUBS:
  return(None,None)
 row_map={'self_attn.sink_k':'nk','self_attn.q_proj.weight':'q','self_attn.k_proj.weight':'kv','self_attn.v_proj.weight':'kv','mlp.gate_proj.weight':'di','mlp.up_proj.weight':'di'}
 if sub in row_map:
  return(slices[row_map[sub]],None)
 if sub=='self_attn.o_proj.weight':
  return(None,slices['q'])
 if sub=='mlp.down_proj.weight':
  return(None,slices['di'])
 return None
def _read_other_shard_cpu(model_dir,fn,keys,slices):
 fpath=os.path.join(model_dir,fn)
 out=[]
 if _LIBC_PREAD is not None:
  fd=os.open(fpath,os.O_RDONLY)
  try:
   data_base,hdr=_get_safetensors_header(fpath,fd=fd)
   if all((hdr[k]['dtype']=='BF16'for k in keys if k in hdr)):
    plan=[(k,hdr[k],*sp)for k in keys if(sp:=_slice_spec_for_key(k,slices))is not None]
    willneed=getattr(os,'POSIX_FADV_WILLNEED',None)
    if willneed is not None:
     for _,meta,r_sl,_ in plan:
      s0,s1=meta['data_offsets']
      if r_sl is not None:
       inner=1
       for d in meta['shape'][1:]:
        inner*=int(d)
       _fadvise_range(fd,data_base+int(s0)+r_sl[0]*inner*2,(r_sl[1]-r_sl[0])*inner*2,willneed)
      else:
       _fadvise_range(fd,data_base+int(s0),int(s1)-int(s0),willneed)
    for k,meta,r_sl,c_sl in plan:
     out.append((k,_pread_bf16_slice_cpu(fd,data_base,meta,row_slice=r_sl,col_slice=c_sl)))
    return out
  finally:
   os.close(fd)
 with safe_open(fpath,framework='pt',device='cpu')as f:
  for k in keys:
   sp=_slice_spec_for_key(k,slices)
   if sp is None:
    continue
   sl,(r_sl,c_sl)=(f.get_slice(k),sp)
   out.append((k,sl[r_sl[0]:r_sl[1],:]if r_sl else sl[:,c_sl[0]:c_sl[1]]if c_sl else sl[:]))
 return out
@dataclass
class _LoRAMergeState:
 r:int
 alpha:float
 scale:float
 adapters:Dict[Tuple[int,str],Tuple[torch.Tensor,torch.Tensor]]
 lora_scale:float=1.0
 router_deltas:Dict[int,torch.Tensor]=field(default_factory=dict)
 moe_adapters:Dict[Tuple[int,str],Tuple[torch.Tensor,torch.Tensor]]=field(default_factory=dict)
 merged_count:int=0
 router_merged_count:int=0
 digest:str=''
 expected_attn:int=0
def _load_lora_state(lora_dir,cfg,slices,lora_scale=1.0):
 cfg_p=os.path.join(lora_dir,'lora_config.json')
 ad_p=os.path.join(lora_dir,'lora_adapter.safetensors')
 if not os.path.isfile(ad_p):
  ad_p=os.path.join(lora_dir,'adapter_model.safetensors')
 if not(os.path.isfile(ad_p)and os.path.isfile(cfg_p)):
  raise FileNotFoundError(f'Missing LoRA files in {lora_dir}')
 with open(cfg_p,'r')as fp:
  lcfg=json.load(fp)
 r,alpha,lora_scale=(int(lcfg.get('r',0)),float(lcfg.get('alpha',0.0)),float(lora_scale))
 qs,qe=slices['q']
 kvs,kve=slices['kv']
 qd,kvd=(cfg.num_attention_heads*cfg.head_dim,cfg.num_key_value_heads*cfg.head_dim)
 adapters,rdeltas,madapters=({},{},{})
 with safe_open(ad_p,framework='pt',device='cpu')as f:
  ks=set(f.keys())
  for l_idx in range(cfg.num_hidden_layers):
   p=f'model.layers.{l_idx}.self_attn'
   if f'{p}.qkv_proj.lora_A'in ks and f'{p}.qkv_proj.lora_B'in ks:
    at,sb=(f.get_tensor(f'{p}.qkv_proj.lora_A').contiguous(),f.get_slice(f'{p}.qkv_proj.lora_B'))
    if at.shape!=(r,cfg.hidden_size)or tuple(sb.get_shape())!=(qd+2*kvd,r):
     raise ValueError(f'Bad qkv LoRA at L{l_idx}')
    adapters[l_idx,'qkv_proj']=(at,torch.cat([sb[qs:qe,:],sb[qd+kvs:qd+kve,:],sb[qd+kvd+kvs:qd+kvd+kve,:]],0).contiguous())
   if f'{p}.o_proj.lora_A'in ks and f'{p}.o_proj.lora_B'in ks:
    sa,bt=(f.get_slice(f'{p}.o_proj.lora_A'),f.get_tensor(f'{p}.o_proj.lora_B').contiguous())
    if tuple(sa.get_shape())!=(r,qd)or bt.shape!=(cfg.hidden_size,r):
     raise ValueError(f'Bad o_proj LoRA at L{l_idx}')
    adapters[l_idx,'o_proj']=(sa[:,qs:qe].contiguous(),bt)
   for rk in(f'model.layers.{l_idx}.mlp.router.weight_delta',f'model.layers.{l_idx}.mlp.router.router_delta',f'model.layers.{l_idx}.mlp.router_delta',f'model.layers.{l_idx}.router_delta'):
    if rk in ks:
     rd=f.get_tensor(rk).contiguous()
     if tuple(rd.shape)!=(cfg.num_experts,cfg.hidden_size):
      raise ValueError(f'Bad router delta at L{l_idx}')
     rdeltas[l_idx]=rd
     break
   for mk in('experts.fc','experts.proj'):
    ka,kb=(f'model.layers.{l_idx}.mlp.{mk}.lora_A',f'model.layers.{l_idx}.mlp.{mk}.lora_B')
    if ka in ks and kb in ks:
     madapters[l_idx,mk]=(f.get_tensor(ka).contiguous(),f.get_tensor(kb).contiguous())
 if not(adapters or rdeltas or madapters):
  raise ValueError(f'No matching LoRA adapters or router deltas found in {ad_p}')
 if r<=0 and(adapters or madapters):
  raise ValueError(f'Invalid LoRA rank r={r}')
 h=hashlib.sha256()
 with open(cfg_p,'rb')as fp:
  h.update(fp.read())
 with open(ad_p,'rb')as fp:
  while(chunk:=fp.read(1<<20)):
   h.update(chunk)
 return _LoRAMergeState(r,alpha,alpha/r*lora_scale if r>0 else 0.0,adapters,lora_scale,rdeltas,madapters,digest=h.hexdigest()[:16],expected_attn=len(adapters))
def _merge_lora_into_weight(w,ls,li,tgt):
 if ls is None or ls.scale==0.0:
  return w
 pair=ls.adapters.pop((li,tgt),None)
 if pair is None:
  return w
 ls.merged_count+=1
 return fuse_lora_delta_bf16(w,lora_a=pair[0],lora_b=pair[1],scale=ls.scale,inplace=True)
def _merge_router_delta(w,ls,li):
 if ls is None or not ls.router_deltas or ls.lora_scale==0.0:
  return w
 dc=ls.router_deltas.pop(li,None)
 if dc is None:
  return w
 ls.router_merged_count+=1
 return(w.float()+dc.to(device=w.device,dtype=torch.float32)*ls.lora_scale).to(torch.bfloat16).contiguous()
def _merge_moe_lora_inplace(w,ls,li,mk):
 if ls is None or not ls.moe_adapters or ls.scale==0.0:
  return w
 pair=ls.moe_adapters.pop((li,mk),None)
 if pair is None:
  return w
 ls.merged_count+=1
 return fuse_lora_delta_bf16(w,lora_a=pair[0],lora_b=pair[1],scale=ls.scale,inplace=True)
def _apply_other_shard_gpu(items,model,layer_buf,device,lora_state=None,keep_attn_bf16=False):
 for k,cpu_t in items:
  if k=='model.embed_tokens.weight':
   model.embed_tokens=cpu_t.to(device=device,dtype=torch.bfloat16)
   continue
  if k=='model.norm.weight':
   model.final_norm=cpu_t.to(device=device,dtype=torch.bfloat16)
   continue
  if k=='lm_head.weight':
   model.lm_head_w=cpu_t.to(device=device,dtype=torch.bfloat16).contiguous()
   continue
  parts=k.split('.')
  l_idx=int(parts[2])
  buf,sub=(layer_buf[l_idx],'.'.join(parts[3:]))
  if sub in _FULL_SUBS or sub=='self_attn.sink_k':
   t=cpu_t.to(device=device,dtype=torch.bfloat16).contiguous()
   if sub=='mlp.router.weight':
    t=_merge_router_delta(t,lora_state,l_idx)
   buf[sub]=t
  elif sub in('self_attn.q_proj.weight','self_attn.k_proj.weight','self_attn.v_proj.weight','mlp.gate_proj.weight','mlp.up_proj.weight'):
   buf[sub]=cpu_t.to(device=device,dtype=torch.bfloat16)
  elif sub in('self_attn.o_proj.weight','mlp.down_proj.weight'):
   w=cpu_t.to(device=device,dtype=torch.bfloat16)
   if sub=='self_attn.o_proj.weight':
    w=_merge_lora_into_weight(w,lora_state,l_idx,'o_proj')
   buf['o_proj'if sub.startswith('self_attn')else'dense_down']=w.contiguous()if keep_attn_bf16 else FP8Weight(*quantize_weight_fp8_per_channel(w))
   del w
  if all((x in buf for x in('self_attn.q_proj.weight','self_attn.k_proj.weight','self_attn.v_proj.weight'))):
   qkv=torch.cat([buf.pop(x)for x in('self_attn.q_proj.weight','self_attn.k_proj.weight','self_attn.v_proj.weight')],dim=0)
   qkv=_merge_lora_into_weight(qkv,lora_state,l_idx,'qkv_proj')
   buf['qkv_proj']=qkv.contiguous()if keep_attn_bf16 else FP8Weight(*quantize_weight_fp8_per_channel(qkv))
   del qkv
  if'mlp.gate_proj.weight'in buf and'mlp.up_proj.weight'in buf:
   gu=torch.cat([buf.pop('mlp.gate_proj.weight'),buf.pop('mlp.up_proj.weight')],dim=0)
   buf['dense_gate_up']=gu.contiguous()if keep_attn_bf16 else FP8Weight(*quantize_weight_fp8_per_channel(gu))
   del gu
def _pid_alive(pid):
 if pid<=0:
  return False
 try:
  os.kill(pid,0)
  return True
 except PermissionError:
  return True
 except OSError:
  return False
class _PeerWaveCoordinator:
 def __init__(self,model_dir,tp_rank,tp_size,num_waves,coord_dir=None,instance_id=None,num_instances=None,timeout_s=None,enabled=None):
  self.tp_rank,self.tp_size,self.num_waves=(int(tp_rank),int(tp_size),int(num_waves))
  self.pid=os.getpid()
  self.timeout_s=float(timeout_s if timeout_s is not None else os.environ.get('Q1_LOADER_PEER_TIMEOUT_S','15.0'))
  self.stagger_waves=max(0,int(os.environ.get('Q1_LOADER_STAGGER_WAVES','1')))
  self.num_instances=int(num_instances)if num_instances is not None else int(os.environ.get('Q1_LOADER_NUM_INSTANCES','0'))
  env_id=os.environ.get('Q1_LOADER_INSTANCE_ID','').strip()
  explicit_id=instance_id if instance_id is not None else int(env_id)if env_id else None
  share_env=os.environ.get('Q1_LOADER_PEER_CACHE_SHARE','auto').strip().lower()
  if enabled is not None:
   self.active=bool(enabled)
  elif share_env in('0','false','off','no'):
   self.active=False
  elif share_env in('1','true','on','yes'):
   self.active=True
  else:
   self.active=self.num_instances>1 or self.tp_size<8
  self.role,self.instance_id,self.leader_pid,self._registered=('solo',0 if explicit_id is None else int(explicit_id),0,False)
  self.key=hashlib.sha256(f'{os.path.realpath(model_dir)}:{self.tp_size}:{self.num_waves}'.encode()).hexdigest()[:16]
  self.coord_dir=coord_dir or os.environ.get('Q1_LOADER_COORD_DIR','').strip()or('/dev/shm'if os.path.isdir('/dev/shm')and os.access('/dev/shm',os.W_OK)else tempfile.gettempdir())
  self._lock_path=os.path.join(self.coord_dir,f'q1_loader_coord_{self.key}_r{self.tp_rank}.lock')
  self._state_path=os.path.join(self.coord_dir,f'q1_loader_coord_{self.key}_r{self.tp_rank}.json')
  self._prog_path=os.path.join(self.coord_dir,f'q1_loader_prog_{self.key}_r{self.tp_rank}.txt')
  if self.active:
   self._register(explicit_id)
 def _register(self,explicit_id):
  os.makedirs(self.coord_dir,exist_ok=True)
  now=time.time()
  try:
   with open(self._lock_path,'a+')as lf:
    fcntl.flock(lf.fileno(),fcntl.LOCK_EX)
    st=_read_json_opt(self._state_path)or{}
    l_pid=int(st.get('leader_pid',0))
    live=not st.get('leader_done',False)and _pid_alive(l_pid)and(now-float(st.get('ts',0.0))<600.0)
    if explicit_id==0 if explicit_id is not None else not(live and l_pid!=self.pid):
     self.role,self.instance_id,self.leader_pid=('leader',0,self.pid)
     st={'leader_pid':self.pid,'leader_done':False,'followers':[],'num_instances':max(2 if explicit_id==0 else 1,self.num_instances),'ts':now}
     self._write_prog(-1)
    else:
     self.role,self.instance_id,self.leader_pid=('follower',int(explicit_id)if explicit_id is not None else 1,l_pid if live else 0)
     fols=[p for p in st.get('followers',[])if _pid_alive(int(p))]
     if self.pid not in fols:
      fols.append(self.pid)
     st['followers'],st['ts']=(fols,now)
     if explicit_id is None:
      st['num_instances']=max(2,int(st.get('num_instances',2)))
    _write_atomic_json(self._state_path,st)
    self._registered=True
  except OSError:
   self.active,self.role=(False,'solo')
 def _write_prog(self,w):
  try:
   _write_atomic_bytes(self._prog_path,f'{w}\n'.encode('ascii'))
  except OSError:
   pass
 def _read_prog(self):
  try:
   with open(self._prog_path,'r')as pf:
    return int(pf.read().strip())
  except Exception:
   return-1
 def has_downstream_peer(self):
  if not self.active:
   return False
  if self.num_instances>1 and self.instance_id<self.num_instances-1:
   return True
  st=_read_json_opt(self._state_path)if self.role=='leader'else None
  return bool(st and any((_pid_alive(int(p))for p in st.get('followers',[]))))
 def should_drop_cache(self,drop_env):
  v=drop_env.strip().lower()
  return True if v in('1','true','on','yes')else False if v in('0','false','off','no')else not self.has_downstream_peer()
 def wait_for_wave(self,wave_idx):
  if not self.active or self.role!='follower'or self.stagger_waves<=0:
   return False
  t0=time.perf_counter()
  while True:
   if self.leader_pid<=0 and(st:=_read_json_opt(self._state_path)):
    l_pid=int(st.get('leader_pid',0))
    if l_pid>0 and l_pid!=self.pid and _pid_alive(l_pid):
     self.leader_pid=l_pid
   if self._read_prog()>=wave_idx:
    return True
   if self.leader_pid>0 and(not _pid_alive(self.leader_pid))or time.perf_counter()-t0>=self.timeout_s:
    return False
   time.sleep(0.005)
 def mark_wave_io_done(self,wave_idx):
  if self.active and self.role=='leader':
   self._write_prog(wave_idx)
 def close(self):
  if not self._registered:
   return
  try:
   with open(self._lock_path,'a+')as lf:
    fcntl.flock(lf.fileno(),fcntl.LOCK_EX)
    if(st:=_read_json_opt(self._state_path))is not None:
     if self.role=='leader'and int(st.get('leader_pid',0))==self.pid:
      st['leader_done']=True
      self._write_prog(self.num_waves)
     elif self.role=='follower':
      st['followers']=[p for p in st.get('followers',[])if int(p)!=self.pid]
     _write_atomic_json(self._state_path,st)
  except OSError:
   pass
def _should_use_ipc_mirror(device_type,num_waves):
 ipc_dir=os.environ.get('Q1_LOADER_IPC_DIR','').strip()
 env_id=os.environ.get('Q1_LOADER_INSTANCE_ID','').strip()
 if not ipc_dir or device_type!='cuda'or num_waves<=0 or(int(os.environ.get('Q1_LOADER_NUM_INSTANCES','0'))!=2)or(env_id not in('0','1'))or(os.environ.get('Q1_LOADER_IPC_MIRROR','1').strip().lower()in('0','false','off','no')):
  return(False,'',-1)
 return(True,ipc_dir,int(env_id))
def _pack_ipc_wave_slot(slot_u8,recv_buf,extras):
 recv_u8=recv_buf.contiguous().view(torch.uint8).reshape(-1)
 recv_bytes=int(recv_u8.numel())
 if recv_bytes>slot_u8.numel():
  raise ValueError(f'IPC mirror slot overflow: recv_bytes={recv_bytes} > slot={slot_u8.numel()}')
 if recv_bytes>0:
  slot_u8[:recv_bytes].copy_(recv_u8,non_blocking=True)
 off,extra_meta=(_align512(recv_bytes),[])
 for l_idx,key,t in extras:
  u8=t.contiguous().view(torch.uint8).reshape(-1)
  nb=int(u8.numel())
  if off+nb>slot_u8.numel():
   raise ValueError(f'IPC mirror slot overflow on {key}: {off+nb} > slot={slot_u8.numel()}')
  if nb>0:
   slot_u8[off:off+nb].copy_(u8,non_blocking=True)
  extra_meta.append({'layer':int(l_idx),'key':key,'offset':off,'nbytes':nb,'dtype':_NAME_BY_DTYPE[t.dtype],'shape':[int(x)for x in t.shape]})
  off=_align512(off+nb)
 return{'recv_bytes':recv_bytes,'total_bytes':off,'extras':extra_meta}
def _unpack_ipc_wave_slot(pull_fn,slot_base_off,meta,recv_buf,layer_buf,device):
 recv_bytes=int(meta['recv_bytes'])
 if recv_bytes!=int(recv_buf.nbytes):
  raise ValueError(f'IPC mirror recv_bytes mismatch: expected {recv_buf.nbytes}, got {recv_bytes}')
 if recv_bytes>0:
  pull_fn(recv_buf,slot_base_off,recv_bytes)
 for ex in meta.get('extras',[]):
  dst=torch.empty(tuple((int(x)for x in ex['shape'])),device=device,dtype=_DTYPE_BY_NAME[ex['dtype']])
  if int(ex['nbytes'])>0:
   pull_fn(dst,slot_base_off+int(ex['offset']),int(ex['nbytes']))
  layer_buf[int(ex['layer'])][ex['key']]=dst
class _IpcWaveMirror:
 def __init__(self,ipc_dir,role,tp_rank,tp_size,num_waves,slot_bytes,wave_sig,startup_timeout_s=None,wave_timeout_s=None,mirror_factory=None):
  self.ipc_dir,self.role,self.wave_sig=(ipc_dir,role,wave_sig)
  self.tp_rank,self.tp_size,self.num_waves=(int(tp_rank),int(tp_size),int(num_waves))
  self.slot_bytes,self.total_bytes=(int(slot_bytes),2*int(slot_bytes))
  self.pid=os.getpid()
  self.startup_timeout_s=float(startup_timeout_s if startup_timeout_s is not None else os.environ.get('Q1_LOADER_IPC_TIMEOUT_S','60.0'))
  self.wave_timeout_s=float(wave_timeout_s if wave_timeout_s is not None else os.environ.get('Q1_LOADER_IPC_WAVE_TIMEOUT_S','120.0'))
  self._mirror_factory=mirror_factory or create_ipc_mirror
  self._buf=None
  self._buf_u8=None
  self.active=self._closed=self._aborted=False
  self.leader_pid=self.follower_pid=0
  self._created=[]
 def _p(self,name):
  return os.path.join(self.ipc_dir,name)
 def _mark_aborted(self):
  try:
   _write_atomic_json(self._p(f'rank_{self.tp_rank}_{('leader'if self.role=='leader'else'follower')}.json'),{'status':'aborted','pid':self.pid,'tp_rank':self.tp_rank})
  except OSError:
   pass
 def setup(self,sync_all_ok=None):
  os.makedirs(self.ipc_dir,exist_ok=True)
  r=self.tp_rank
  h_p,l_p,f_p=(self._p(f'rank_{r}_handle.bin'),self._p(f'rank_{r}_leader.json'),self._p(f'rank_{r}_follower.json'))
  if self.role=='leader':
   for stale in[f_p,self._p(f'close_r{r}.ack')]+[self._p(f'wave_{w}_r{r}.{e}')for w in range(self.num_waves)for e in('ready','ack')]:
    try:
     os.unlink(stale)
    except OSError:
     pass
   local_ok,handle=(False,b'')
   try:
    self._buf=self._mirror_factory(r,self.total_bytes)
    handle,self._buf_u8,local_ok=(self._buf.export_handle(),self._buf.buffer_tensor(),True)
   except Exception:
    self._close_buf()
   if sync_all_ok(local_ok)if sync_all_ok else local_ok:
    _write_atomic_bytes(h_p,handle)
    _write_atomic_json(l_p,{'status':'ok','pid':self.pid,'tp_rank':r,'tp_size':self.tp_size,'num_waves':self.num_waves,'slot_bytes':self.slot_bytes,'wave_sig':self.wave_sig})
    self._created.extend([h_p,l_p])
    self.active=True
    return True
   self._close_buf()
   _write_atomic_json(l_p,{'status':'fallback','pid':self.pid})
   self._created.append(l_p)
   return False
  local_ok,t0,lmeta=(False,time.perf_counter(),None)
  while time.perf_counter()-t0<self.startup_timeout_s:
   if(lmeta:=_read_json_opt(l_p))is not None:
    break
   time.sleep(0.002)
  if lmeta and lmeta.get('status')=='ok'and(lmeta.get('wave_sig')==self.wave_sig)and(int(lmeta.get('num_waves',-1))==self.num_waves)and(int(lmeta.get('slot_bytes',0))>0)and _pid_alive(int(lmeta.get('pid',0))):
   try:
    with open(h_p,'rb')as fp:
     handle=fp.read()
    self._buf=self._mirror_factory(r,0)
    self._buf.open_handle(handle)
    self.slot_bytes,self.leader_pid,local_ok=(int(lmeta['slot_bytes']),int(lmeta['pid']),True)
    self.total_bytes=2*self.slot_bytes
   except Exception:
    self._close_buf()
  if sync_all_ok(local_ok)if sync_all_ok else local_ok:
   _write_atomic_json(f_p,{'status':'ok','pid':self.pid,'tp_rank':r})
   self.active=True
   return True
  self._close_buf()
  _write_atomic_json(f_p,{'status':'fallback','pid':self.pid,'tp_rank':r})
  return False
 def _wait_follower_file(self,path,timeout_s):
  t0,last_chk=(time.perf_counter(),0.0)
  f_p,c_p=(self._p(f'rank_{self.tp_rank}_follower.json'),self._p(f'close_r{self.tp_rank}.ack'))
  while not os.path.isfile(path):
   now=time.perf_counter()
   if now-last_chk>=0.02:
    last_chk=now
    if(fmeta:=_read_json_opt(f_p))is not None:
     if fmeta.get('status')!='ok':
      self.active=False
      return False
     if self.follower_pid<=0:
      self.follower_pid=int(fmeta.get('pid',0))
    if path!=c_p and(cmeta:=_read_json_opt(c_p))is not None and cmeta.get('aborted'):
     self.active=False
     return False
    if self.follower_pid>0 and(not _pid_alive(self.follower_pid)):
     self.active=False
     return False
   if now-t0>=timeout_s:
    self._aborted=True
    self.active=False
    self._mark_aborted()
    return False
   time.sleep(0.0005)
  return True
 def leader_publish_wave(self,w_idx,recv_buf,extras,sync_fn):
  if not self.active or self._buf_u8 is None:
   return False
  if w_idx>=2 and(not self._wait_follower_file(self._p(f'wave_{w_idx-2}_r{self.tp_rank}.ack'),self.wave_timeout_s)):
   return False
  slot=w_idx&1
  meta=_pack_ipc_wave_slot(self._buf_u8[slot*self.slot_bytes:(slot+1)*self.slot_bytes],recv_buf,extras)
  sync_fn()
  rpath=self._p(f'wave_{w_idx}_r{self.tp_rank}.ready')
  _write_atomic_json(rpath,{'wave':int(w_idx),'slot':slot,**meta})
  self._created.append(rpath)
  return True
 def follower_pull_wave(self,w_idx,recv_buf,layer_buf,device,sync_fn):
  rpath,l_p=(self._p(f'wave_{w_idx}_r{self.tp_rank}.ready'),self._p(f'rank_{self.tp_rank}_leader.json'))
  t0,last_chk=(time.perf_counter(),0.0)
  while not os.path.isfile(rpath):
   now=time.perf_counter()
   if now-last_chk>=0.05:
    last_chk=now
    lmeta=_read_json_opt(l_p)
    if(lmeta is None or lmeta.get('status')!='ok')or(self.leader_pid>0 and(not _pid_alive(self.leader_pid))):
     raise RuntimeError(f'IPC leader aborted/died r={self.tp_rank} w={w_idx}')
   if now-t0>=self.wave_timeout_s:
    raise TimeoutError(f'IPC wave timeout r={self.tp_rank} w={w_idx}')
   time.sleep(0.0005)
  meta=_read_json_opt(rpath)
  if meta is None or int(meta.get('wave',-1))!=w_idx:
   raise RuntimeError(f'Corrupt IPC manifest r={self.tp_rank} w={w_idx}')
  _unpack_ipc_wave_slot(self._buf.pull_slice,int(meta['slot'])*self.slot_bytes,meta,recv_buf,layer_buf,device)
  sync_fn()
  _write_atomic_json(self._p(f'wave_{w_idx}_r{self.tp_rank}.ack'),{'wave':int(w_idx),'slot':int(meta['slot'])})
 def _close_buf(self):
  self._buf_u8=None
  if self._buf is not None:
   try:
    self._buf.close()
   finally:
    self._buf=None
 def close(self,aborted=False):
  if self._closed:
   return
  self._closed,r=(True,self.tp_rank)
  c_p=self._p(f'close_r{r}.ack')
  if self.role=='follower':
   self._close_buf()
   if aborted:
    self._mark_aborted()
   if self.active or aborted:
    try:
     _write_atomic_json(c_p,{'pid':self.pid,'aborted':bool(aborted)})
    except OSError:
     pass
   return
  eff_aborted=bool(aborted or self._aborted)
  if self.active or eff_aborted:
   if eff_aborted:
    self._mark_aborted()
   else:
    self._wait_follower_file(c_p,self.wave_timeout_s)
  self._close_buf()
  if not eff_aborted:
   for p in self._created+[self._p(f'rank_{r}_follower.json'),c_p]+[self._p(f'wave_{w}_r{r}.ack')for w in range(self.num_waves)]:
    try:
     os.unlink(p)
    except OSError:
     pass
def _eq_tail_offset(tp_size,row_bytes):
 return _align512(int(tp_size)*int(row_bytes))
def _pack_eq_tail(send_pool,meta_off,eq_s):
 eq_u8=eq_s.detach().float().contiguous().view(torch.uint8).reshape(-1)
 nb=int(eq_u8.numel())
 send_pool[meta_off:meta_off+nb].copy_(eq_u8)
 return nb
def _unpack_eq_tail(peer_buf,meta_off,H):
 return peer_buf[meta_off:meta_off+H*4].view(torch.float32)
def _pread_bytes_fallback(fd,dst_u8,nbytes,file_off):
 mv,pos=(memoryview(dst_u8.numpy()),0)
 while pos<nbytes:
  data=os.pread(fd,nbytes-pos,file_off+pos)
  if not data:
   raise EOFError(f'Unexpected EOF at {file_off+pos}')
  mv[pos:pos+len(data)]=data
  pos+=len(data)
def _stream_bf16_tensor_into_stage(fpath,key,dst_stage_u8,stage_free_ev,pinned_pair,pinned_ptrs,pinned_evs,pinned_used,pinned_ci,pread_pool,h2d_stream,drop_cache=False,on_io_done=None):
 fd=os.open(fpath,os.O_RDONLY)
 data_off=nbytes=0
 try:
  data_base,hdr=_get_safetensors_header(fpath,fd=fd)
  meta=hdr[key]
  assert meta['dtype']=='BF16',f'Expected BF16 for {key}, got {meta['dtype']}'
  s0,s1=meta['data_offsets']
  nbytes,data_off=(int(s1)-int(s0),data_base+int(s0))
  if(seq_adv:=getattr(os,'POSIX_FADV_SEQUENTIAL',None))is not None:
   _fadvise_range(fd,data_off,nbytes,seq_adv)
  if stage_free_ev is not None:
   with torch.cuda.stream(h2d_stream):
    h2d_stream.wait_event(stage_free_ev)
  t_gpu_u8,buf_cap,t_io,t_h2d=(dst_stage_u8[:nbytes],pinned_pair[0].numel(),0.0,0.0)
  for off in range(0,nbytes,buf_cap):
   p_slot,cur_len=(pinned_ci[0]&1,min(buf_cap,nbytes-off))
   if pinned_used[p_slot]:
    t_w0=time.perf_counter()
    pinned_evs[p_slot].synchronize()
    t_h2d+=time.perf_counter()-t_w0
   ta=time.perf_counter()
   if _LIBC_PREAD is not None:
    pread_pool.pread_into(fd,pinned_ptrs[p_slot],cur_len,data_off+off)
   else:
    _pread_bytes_fallback(fd,pinned_pair[p_slot],cur_len,data_off+off)
   tb=time.perf_counter()
   with torch.cuda.stream(h2d_stream):
    t_gpu_u8[off:off+cur_len].copy_(pinned_pair[p_slot][:cur_len],non_blocking=True)
    pinned_evs[p_slot].record(h2d_stream)
   pinned_used[p_slot]=True
   pinned_ci[0]+=1
   t_io+=tb-ta
   t_h2d+=time.perf_counter()-tb
  if on_io_done is not None:
   on_io_done()
  done_ev=torch.cuda.Event()
  done_ev.record(h2d_stream)
  return(t_gpu_u8.view(torch.bfloat16).view(meta['shape']),done_ev,t_io,t_h2d)
 finally:
  if drop_cache and nbytes>0 and((dn:=getattr(os,'POSIX_FADV_DONTNEED',None))is not None):
   _fadvise_range(fd,data_off,nbytes,dn)
  os.close(fd)
def _exchange_wave_fast(exchanger,send_buf,recv_buf,w_size,tp_rank,tp_size,comm_stream,send_pool=None,meta_src_off=0,recv_meta=None):
 if tp_size==1:
  with torch.cuda.stream(comm_stream):
   recv_buf.copy_(send_buf[:w_size])
   if recv_meta is not None and send_pool is not None:
    nb=recv_meta.nbytes//w_size
    recv_meta[0].copy_(send_pool[meta_src_off:meta_src_off+nb].view(recv_meta.dtype).view(recv_meta.shape[1:]))
  return
 if exchanger is not None:
  with torch.cuda.stream(comm_stream):
   if tp_rank<w_size:
    exchanger._xchg.copy_to_staging(send_pool[:meta_src_off+recv_meta.nbytes//w_size]if recv_meta is not None and send_pool is not None else send_buf)
  comm_stream.synchronize()
  dist.barrier()
  with torch.cuda.stream(comm_stream):
   if recv_meta is not None:
    exchanger._xchg.pull_from_peers_with_meta(recv_buf,recv_meta,int(w_size),int(meta_src_off))
   else:
    exchanger._xchg.pull_from_peers(recv_buf,int(w_size))
  comm_stream.synchronize()
  dist.barrier()
  return
 with torch.cuda.stream(comm_stream):
  if w_size==tp_size:
   dist.all_to_all_single(recv_buf,send_buf)
  else:
   for src in range(w_size):
    dist.scatter(recv_buf[src],scatter_list=[send_buf[r]for r in range(tp_size)]if tp_rank==src else None,src=src)
 if recv_meta is not None and send_pool is not None:
  my_m=send_pool[meta_src_off:meta_src_off+recv_meta.nbytes//w_size].view(recv_meta.dtype).reshape(-1)
  if dist.get_backend()=='nccl':
   g=torch.empty((tp_size*my_m.numel(),),device=recv_meta.device,dtype=recv_meta.dtype)
   with torch.cuda.stream(comm_stream):
    dist.all_gather_into_tensor(g,my_m)
  else:
   g=torch.empty((tp_size*my_m.numel(),),dtype=recv_meta.dtype)
   dist.all_gather_into_tensor(g,my_m.cpu())
   g=g.to(device=recv_meta.device)
  recv_meta.copy_(g.view(tp_size,*recv_meta.shape[1:])[:w_size])
@dataclass
class _MoEWaveSpec:
 kind:str
 is_fc:bool
 tag:str
 shards:List[Tuple[str,int,str]]
 moe_ep:bool=False
def _wave_geom(ws,E,H,I_local,nb_i_local,w2_tp_kb,w2_tp_tile_b,E_local=0,I_full=0):
 if ws.kind=='w4':
  if ws.is_fc:
   b=E*nb_i_local*24*8448
   return(b,(E,nb_i_local,24,8448),'w13_w4_tp',None,b,0)
  b=E*48*w2_tp_kb*w2_tp_tile_b
  return(b,(E,48,w2_tp_kb,w2_tp_tile_b),'w2_w4_tp',None,b,0)
 if ws.moe_ep:
  q_shape=(E_local,2*I_full,H)if ws.is_fc else(E_local,H,I_full)
  q_bytes=E_local*(2*I_full*H if ws.is_fc else H*I_full)
  s_bytes=E_local*4
  q_key,s_key=('w13_fp8','w13_scale')if ws.is_fc else('w2_fp8','w2_scale')
  return(q_bytes+_align512(s_bytes),q_shape,q_key,s_key,q_bytes,s_bytes)
 q_shape=(E,2*I_local,H)if ws.is_fc else(E,H,I_local)
 q_bytes=E*(2*I_local*H if ws.is_fc else H*I_local)
 s_bytes=E*4
 q_key,s_key=('w13_fp8','w13_scale')if ws.is_fc else('w2_fp8','w2_scale')
 return(q_bytes+_align512(s_bytes),q_shape,q_key,s_key,q_bytes,s_bytes)
def _assign_wave_views(ws,recv_buf,layer_buf,q_shape,q_key,s_key,q_bytes,s_bytes):
 for src,(_,l_idx,_)in enumerate(ws.shards):
  if s_key is None:
   layer_buf[l_idx][q_key]=recv_buf[src].view(q_shape)
  else:
   layer_buf[l_idx][q_key]=recv_buf[src,:q_bytes].view(q_shape).view(torch.float8_e4m3fn)
   layer_buf[l_idx][s_key]=recv_buf[src,q_bytes:q_bytes+s_bytes].view(torch.float32)
def _load_other_shards_parallel(model_dir,other_shards,model,layer_buf,slices,tp_rank,tp_size,device,n_threads,lora_state=None,keep_attn_bf16=False):
 if len(other_shards)<=1:
  for fn,keys in other_shards:
   _apply_other_shard_gpu(_read_other_shard_cpu(model_dir,fn,keys,slices),model,layer_buf,device,lora_state=lora_state,keep_attn_bf16=keep_attn_bf16)
  return
 rot=len(other_shards)*tp_rank//max(1,tp_size)
 rank_other=other_shards[rot:]+other_shards[:rot]
 other_workers=min(len(rank_other),max(1,int(os.environ.get('Q1_LOADER_OTHER_THREADS',str(min(6,max(2,n_threads//2)))))))
 with ThreadPoolExecutor(max_workers=other_workers)as other_exec:
  win=min(len(rank_other),max(4,other_workers*2))
  futs=[other_exec.submit(_read_other_shard_cpu,model_dir,fn,keys,slices)for fn,keys in rank_other[:win]]
  next_i=win
  for idx in range(len(rank_other)):
   items=futs[idx].result()
   futs[idx]=None
   if next_i<len(rank_other):
    futs.append(other_exec.submit(_read_other_shard_cpu,model_dir,*rank_other[next_i],slices))
    next_i+=1
   _apply_other_shard_gpu(items,model,layer_buf,device,lora_state=lora_state,keep_attn_bf16=keep_attn_bf16)
   del items
def _load_all_fast_pipelined(model_dir,other_shards,wave_specs,model,layer_buf,cfg,slices,tp_rank,tp_size,device,use_w4,use_p2p_xchg,moe_ep_contiguous=False,lora_state=None,keep_attn_bf16=False):
 E,H,I=(cfg.num_experts,cfg.hidden_size,cfg.intermediate_size)
 E_local,I_local,nb_i_local=(E//tp_size,I//tp_size,I//64//tp_size)
 w2_tp_k128=I_local%128==0
 w2_tp_kb,w2_tp_tile_b=(I_local//128,4352)if w2_tp_k128 else(I_local//64,2176)
 norm_eq_mode,eq_pad_bytes=(get_w4_norm_eq_mode()if use_w4 else'off',_align512(H*4))
 main_stream=torch.cuda.current_stream(device)
 buf_mb=max(16,int(os.environ.get('Q1_LOADER_BUF_MB','256')))
 n_threads=max(1,int(os.environ.get('Q1_LOADER_THREADS','12')))
 sub_chunk_mb=max(1,int(os.environ.get('Q1_LOADER_SUBCHUNK_MB','16')))
 stage_slots=max(2,min(6,int(os.environ.get('Q1_LOADER_STAGE_SLOTS','4'))))
 prefetch_waves=max(0,int(os.environ.get('Q1_LOADER_PREFETCH_WAVES','3')))
 drop_cache_env=os.environ.get('Q1_LOADER_DROP_CACHE','auto')
 if not wave_specs:
  t_other0=time.perf_counter()
  _load_other_shards_parallel(model_dir,other_shards,model,layer_buf,slices,tp_rank,tp_size,device,n_threads,lora_state=lora_state,keep_attn_bf16=keep_attn_bf16)
  main_stream.synchronize()
  if tp_rank==0:
   print(f'[LOADER non-MoE] {len(other_shards)} shards in {time.perf_counter()-t_other0:.2f}s | MoE waves: 0',flush=True)
  return
 max_shard_bytes=max_send_bytes=max_ipc_slot_bytes=0
 for ws in wave_specs:
  w_size=len(ws.shards)
  max_shard_bytes=max(max_shard_bytes,E*(2*I*H if ws.is_fc else H*I)*2)
  row_b=_wave_geom(ws,E,H,I_local,nb_i_local,w2_tp_kb,w2_tp_tile_b,E_local=E_local,I_full=I)[0]
  has_eq=bool(ws.kind=='w4'and ws.is_fc and(norm_eq_mode!='off'))
  send_b=_eq_tail_offset(tp_size,row_b)+eq_pad_bytes if has_eq else tp_size*row_b
  extra_b=w_size*(_align512(H*2)+_align512(E*H*2))if has_eq else 0
  max_send_bytes=max(max_send_bytes,send_b)
  max_ipc_slot_bytes=max(max_ipc_slot_bytes,_align512(w_size*row_b)+extra_b)
 ipc_slot_bytes=(max_ipc_slot_bytes+1024*1024-1)//(1024*1024)*(1024*1024)
 lora_sig=f'{lora_state.digest}:r{lora_state.r}:a{lora_state.alpha:.4f}:{lora_state.lora_scale:.6f}:{lora_state.scale:.6f}'if lora_state is not None else''
 cb_sig=get_w4_codebook()if use_w4 else'fp8'
 wave_sig=hashlib.sha256(json.dumps({'model':os.path.realpath(model_dir),'tp':tp_size,'cb':cb_sig,'eq':norm_eq_mode,'ep_c':bool(moe_ep_contiguous),'bf16':bool(keep_attn_bf16),'lora':lora_sig,'waves':[(ws.kind,ws.is_fc,[s[1]for s in ws.shards])for ws in wave_specs]},separators=(',',':')).encode()).hexdigest()[:16]
 def _sync_all_ok(local_ok):
  if tp_size>1 and dist.is_initialized():
   box=[None for _ in range(tp_size)]
   dist.all_gather_object(box,bool(local_ok))
   return all((bool(x)for x in box))
  return bool(local_ok)
 ipc_enabled,ipc_dir,ipc_inst_id=_should_use_ipc_mirror(device.type,len(wave_specs))
 ipc_mirror=None
 if ipc_enabled:
  ipc_mirror=_IpcWaveMirror(ipc_dir=ipc_dir,role='leader'if ipc_inst_id==0 else'follower',tp_rank=tp_rank,tp_size=tp_size,num_waves=len(wave_specs),slot_bytes=ipc_slot_bytes,wave_sig=wave_sig)
  if not ipc_mirror.setup(sync_all_ok=_sync_all_ok):
   if tp_rank==0:
    print(f'[LOADER] IPC mirror ({ipc_mirror.role}) unavailable -> fallback',flush=True)
   ipc_mirror.close(aborted=True)
   ipc_mirror=None
 if ipc_mirror is not None and ipc_mirror.role=='follower':
  aborted=False
  try:
   t_other0=time.perf_counter()
   _load_other_shards_parallel(model_dir,other_shards,model,layer_buf,slices,tp_rank,tp_size,device,n_threads,lora_state=lora_state,keep_attn_bf16=keep_attn_bf16)
   main_stream.synchronize()
   if tp_rank==0:
    print(f'[LOADER non-MoE] {len(other_shards)} shards in {time.perf_counter()-t_other0:.2f}s | MoE waves: {len(wave_specs)} (cudaIpc NVSwitch follower, slot={ipc_mirror.slot_bytes>>20}MB)',flush=True)
   t_pull0=time.perf_counter()
   for w_idx,ws in enumerate(wave_specs):
    row_b,q_shape,q_key,s_key,q_b,s_b=_wave_geom(ws,E,H,I_local,nb_i_local,w2_tp_kb,w2_tp_tile_b,E_local=E_local,I_full=I)
    recv_buf=torch.empty((len(ws.shards),row_b),device=device,dtype=torch.uint8)
    ipc_mirror.follower_pull_wave(w_idx,recv_buf,layer_buf,device,main_stream.synchronize)
    _assign_wave_views(ws,recv_buf,layer_buf,q_shape,q_key,s_key,q_b,s_b)
    del recv_buf
   main_stream.synchronize()
   if tp_rank==0:
    print(f'[LOADER ipc-mirror] Pulled {len(wave_specs)} MoE waves in {time.perf_counter()-t_pull0:.2f}s',flush=True)
   return
  except BaseException:
   aborted=True
   raise
  finally:
   ipc_mirror.close(aborted=aborted)
 cap_bytes=max(2450000000,(max_send_bytes+1024*1024-1)//(1024*1024)*(1024*1024))
 if use_w4:
  _get_wgmma_moe_w4a8_module()
 exchanger=P2PWeightExchanger(tp_rank,tp_size,device,cap_bytes=cap_bytes)if use_p2p_xchg else None
 peer_coord=_PeerWaveCoordinator(model_dir=model_dir,tp_rank=tp_rank,tp_size=tp_size,num_waves=len(wave_specs),enabled=False if ipc_mirror is not None else None)
 buf_bytes=buf_mb*1024*1024
 pinned_pair=(torch.empty((buf_bytes,),dtype=torch.uint8,pin_memory=True),torch.empty((buf_bytes,),dtype=torch.uint8,pin_memory=True))
 pinned_ptrs=(pinned_pair[0].data_ptr(),pinned_pair[1].data_ptr())
 h2d_stream=torch.cuda.Stream(device=device)
 gpu_stage_slots=tuple((torch.empty((max_shard_bytes,),device=device,dtype=torch.uint8)for _ in range(stage_slots)))
 staging_view=exchanger.staging_tensor()if exchanger is not None else None
 if staging_view is not None and staging_view.numel()>=max_send_bytes:
  send_pool,own_send_pool=(staging_view,False)
 else:
  send_pool,own_send_pool=(torch.empty((max_send_bytes,),device=device,dtype=torch.uint8),True)
 slot_released=[threading.Event()for _ in range(stage_slots)]
 for ev in slot_released:
  ev.set()
 stage_free_ev=[None]*stage_slots
 ready_q=queue.Queue()
 stop_ev,fadv_q=(threading.Event(),queue.Queue())
 willneed_adv=getattr(os,'POSIX_FADV_WILLNEED',None)
 def _fadvise_loop():
  while(item_f:=fadv_q.get())is not None and(not stop_ev.is_set()):
   try:
    fd_f=os.open(item_f[0],os.O_RDONLY)
    try:
     db_f,hdr_f=_get_safetensors_header(item_f[0],fd=fd_f)
     s0_f,s1_f=hdr_f[item_f[1]]['data_offsets']
     _fadvise_range(fd_f,db_f+int(s0_f),int(s1_f)-int(s0_f),willneed_adv)
    finally:
     os.close(fd_f)
   except Exception:
    pass
 fadv_thread=None
 if prefetch_waves>0 and willneed_adv is not None and(peer_coord.role!='follower'):
  fadv_thread=threading.Thread(target=_fadvise_loop,name='q1-moe-willneed',daemon=True)
  fadv_thread.start()
  for pw in range(min(prefetch_waves,len(wave_specs))):
   if tp_rank<len(wave_specs[pw].shards):
    fadv_q.put((os.path.join(model_dir,wave_specs[pw].shards[tp_rank][0]),wave_specs[pw].shards[tp_rank][2]))
 in_inf_mode=torch.is_inference_mode_enabled()
 def _producer_loop():
  try:
   with torch.inference_mode(in_inf_mode):
    torch.cuda.set_device(device)
    pinned_evs,pinned_used,pinned_ci,stage_slot=((torch.cuda.Event(),torch.cuda.Event()),[False,False],[0],0)
    with _ParallelPreadPool(n_threads,sub_chunk_bytes=sub_chunk_mb*1024*1024)as pread_pool:
     for w_idx,ws in enumerate(wave_specs):
      if stop_ev.is_set():
       return
      if fadv_thread is not None and(nxt:=(w_idx+prefetch_waves))<len(wave_specs)and(tp_rank<len(wave_specs[nxt].shards)):
       fadv_q.put((os.path.join(model_dir,wave_specs[nxt].shards[tp_rank][0]),wave_specs[nxt].shards[tp_rank][2]))
      if tp_rank>=len(ws.shards):
       peer_coord.mark_wave_io_done(w_idx)
       ready_q.put((w_idx,-1,None))
       continue
      slot_released[stage_slot].wait()
      if stop_ev.is_set():
       return
      slot_released[stage_slot].clear()
      peer_coord.wait_for_wave(w_idx)
      fn,_,key=ws.shards[tp_rank]
      res=_stream_bf16_tensor_into_stage(os.path.join(model_dir,fn),key,gpu_stage_slots[stage_slot],stage_free_ev[stage_slot],pinned_pair,pinned_ptrs,pinned_evs,pinned_used,pinned_ci,pread_pool,h2d_stream,drop_cache=peer_coord.should_drop_cache(drop_cache_env),on_io_done=lambda wi=w_idx:peer_coord.mark_wave_io_done(wi))
      ready_q.put((w_idx,stage_slot,res))
      stage_slot=(stage_slot+1)%stage_slots
  except BaseException as exc:
   ready_q.put((-1,-1,exc))
 producer=threading.Thread(target=_producer_loop,name='q1-moe-prefetch',daemon=True)
 producer.start()
 tag_stats={}
 tag_order=[]
 for ws in wave_specs:
  if ws.tag not in tag_stats:
   tag_stats[ws.tag]=[0.0,0.0,0.0,0.0]
   tag_order.append(ws.tag)
 aborted=False
 try:
  t_other0=time.perf_counter()
  _load_other_shards_parallel(model_dir,other_shards,model,layer_buf,slices,tp_rank,tp_size,device,n_threads,lora_state=lora_state,keep_attn_bf16=keep_attn_bf16)
  main_stream.synchronize()
  if tp_rank==0:
   n_fc=sum((len(w.shards)for w in wave_specs if w.is_fc))
   n_proj=sum((len(w.shards)for w in wave_specs if not w.is_fc))
   role_tag='ipc-leader'if ipc_mirror is not None else peer_coord.role
   print(f'[LOADER non-MoE] {len(other_shards)} shards in {time.perf_counter()-t_other0:.2f}s | MoE shards: fc={n_fc}, proj={n_proj} (fast_load=3, waves={len(wave_specs)}, buf={buf_mb}MB, thr={n_threads}, slots={stage_slots}, zero_copy_p2p={int(not own_send_pool)}, peer={role_tag})',flush=True)
  for w_idx,ws in enumerate(wave_specs):
   w_size,st=(len(ws.shards),tag_stats[ws.tag])
   r_idx,stage_slot,item=ready_q.get()
   if r_idx==-1:
    raise item
   assert r_idx==w_idx,f'Wave out of order: expected {w_idx}, got {r_idx}'
   def _release_stage_slot():
    if stage_slot>=0:
     ev=torch.cuda.Event()
     ev.record(main_stream)
     stage_free_ev[stage_slot]=ev
     slot_released[stage_slot].set()
   row_b,q_shape,q_key,s_key,q_b,s_b=_wave_geom(ws,E,H,I_local,nb_i_local,w2_tp_kb,w2_tp_tile_b,E_local=E_local,I_full=I)
   send_buf=send_pool[:tp_size*row_b].view(tp_size,row_b)
   use_eq=bool(ws.kind=='w4'and ws.is_fc and(norm_eq_mode!='off'))
   fold_eq=bool(use_eq and norm_eq_mode!='norm')
   meta_off=_eq_tail_offset(tp_size,row_b)if fold_eq else 0
   extras=[]
   if item is not None:
    t_gpu,done_ev,dt_io,dt_h2d=item
    st[0]+=dt_io
    st[1]+=dt_h2d
    tc=time.perf_counter()
    main_stream.wait_event(done_ev)
    my_l_idx=ws.shards[tp_rank][1]
    _merge_moe_lora_inplace(t_gpu,lora_state,my_l_idx,'experts.fc'if ws.is_fc else'experts.proj')
    if ws.kind=='w4':
     if ws.is_fc:
      if use_eq:
       my_eq_s=compute_channel_eq_scales(layer_buf[my_l_idx]['feed_forward_norm.weight'],t_gpu,mode=norm_eq_mode)
       scale_w13_bf16_inplace(t_gpu,my_eq_s)
       if fold_eq:
        _pack_eq_tail(send_pool,meta_off,my_eq_s)
       del my_eq_s
      assert quantize_pack_w13_fp4ex16_to_tp(t_gpu,send_buf.view(tp_size,*q_shape))
     else:
      assert quantize_pack_w2_fp4ex16_to_tp(t_gpu,send_buf.view(tp_size,*q_shape))
    elif ws.moe_ep:
     wq,ws_s=quantize_experts_fp8_per_expert(t_gpu)
     wq_u8=wq.view(torch.uint8)
     send_f32=send_buf.view(torch.float32)
     for dst in range(tp_size):
      if moe_ep_contiguous:
       ds,de=(dst*E_local,(dst+1)*E_local)
       send_buf[dst,:q_b].view(q_shape).copy_(wq_u8[ds:de])
       send_f32[dst,q_b//4:(q_b+s_b)//4].copy_(ws_s[ds:de])
      else:
       send_buf[dst,:q_b].view(q_shape).copy_(wq_u8[dst::tp_size])
       send_f32[dst,q_b//4:(q_b+s_b)//4].copy_(ws_s[dst::tp_size])
     del wq,wq_u8,ws_s
    else:
     send_f32=send_buf.view(torch.float32)
     for dst in range(tp_size):
      ms,me=(dst*I_local,(dst+1)*I_local)
      part=torch.cat([t_gpu[:,ms:me,:],t_gpu[:,I+ms:I+me,:]],dim=1)if ws.is_fc else t_gpu[:,:,ms:me].contiguous()
      wq,ws_s=quantize_experts_fp8_per_expert(part)
      send_buf[dst,:q_b].view(q_shape).copy_(wq.view(torch.uint8))
      send_f32[dst,q_b//4:(q_b+s_b)//4].copy_(ws_s)
      del part,wq,ws_s
    del t_gpu
    _release_stage_slot()
    st[2]+=time.perf_counter()-tc
   te=time.perf_counter()
   recv_buf=torch.empty((w_size,row_b),device=device,dtype=torch.uint8)
   recv_eq=torch.empty((w_size,H),device=device,dtype=torch.float32)if fold_eq else None
   _exchange_wave_fast(exchanger,send_buf,recv_buf,w_size,tp_rank,tp_size,main_stream,send_pool=send_pool if fold_eq else None,meta_src_off=meta_off,recv_meta=recv_eq)
   _assign_wave_views(ws,recv_buf,layer_buf,q_shape,q_key,s_key,q_b,s_b)
   if use_eq:
    for src,(_,l_idx,_)in enumerate(ws.shards):
     s_vec=compute_channel_eq_scales(layer_buf[l_idx]['feed_forward_norm.weight'],None,mode='norm')if norm_eq_mode=='norm'else recv_eq[src]
     g_new,rw_new=apply_eq_scale_to_norm_and_router(layer_buf[l_idx]['feed_forward_norm.weight'],layer_buf[l_idx]['mlp.router.weight'],s_vec)
     layer_buf[l_idx]['feed_forward_norm.weight'],layer_buf[l_idx]['mlp.router.weight']=(g_new,rw_new)
     extras.extend([(l_idx,'feed_forward_norm.weight',g_new),(l_idx,'mlp.router.weight',rw_new)])
    del recv_eq
   if ipc_mirror is not None and ipc_mirror.active:
    ipc_mirror.leader_publish_wave(w_idx,recv_buf,extras,main_stream.synchronize)
   del recv_buf
   st[3]+=time.perf_counter()-te
  main_stream.synchronize()
  if tp_rank==0:
   for tag in tag_order:
    t_io,t_h2d,t_quant,t_comm=tag_stats[tag]
    print(f'[LOADER {tag}] io={t_io:.2f}s h2d={t_h2d:.2f}s quant={t_quant:.2f}s nvlink={t_comm:.2f}s',flush=True)
 except BaseException:
  aborted=True
  raise
 finally:
  stop_ev.set()
  for ev in slot_released:
   ev.set()
  if fadv_thread is not None:
   fadv_q.put(None)
   fadv_thread.join(timeout=5.0)
  producer.join(timeout=10.0)
  peer_coord.close()
  h2d_stream.synchronize()
  if ipc_mirror is not None:
   ipc_mirror.close(aborted=aborted)
  del send_pool,staging_view,gpu_stage_slots,pinned_pair
  if exchanger is not None:
   exchanger.close()
def _resolve_fp8_moe_layers(cfg,moe_w4_fp8_edges,moe_w4_fp8_back):
 explicit=os.environ.get('Q1_MOE_W4_FP8_LAYERS','').strip()
 if explicit:
  low=explicit.lower()
  if low in('none','empty','-'):
   return(set(),'fp8_layers=none (0 FP8 MoE)')
  presets={'auto_e2m1_fast':(1,64),'auto_e2m1':(1,2,3,4,64),'auto_e2m1_max':(1,2,3,4,64,87)}
  if low in presets:
   layers={i for i in presets[low]if cfg.is_moe_layer(i)and 0<=i<cfg.num_hidden_layers}
   return(layers,f'fp8_layers={low}[{','.join((str(x)for x in sorted(layers)))}] ({len(layers)} FP8 MoE)')
  layers=set()
  for tok in(t.strip()for t in explicit.split(',')if t.strip()):
   lo,hi=(int(x)for x in tok.split('-',1))if'-'in tok else(int(tok),int(tok))
   layers.update((i for i in range(lo,hi+1)if cfg.is_moe_layer(i)and 0<=i<cfg.num_hidden_layers))
  return(layers,f'fp8_layers=[{','.join((str(x)for x in sorted(layers)))}] ({len(layers)} FP8 MoE)')
 ef,el=(os.environ.get('Q1_MOE_W4_FP8_FIRST','').strip(),os.environ.get('Q1_MOE_W4_FP8_LAST','').strip())
 n_front=max(0,int(ef))if ef else max(0,int(moe_w4_fp8_edges))
 n_back=max(0,int(el))if el else max(0,int(moe_w4_fp8_back))if int(moe_w4_fp8_back)>=0 else n_front
 last_l=cfg.num_hidden_layers-1
 layers={i for i in range(cfg.num_hidden_layers)if cfg.is_moe_layer(i)and(n_front>0 and i<=n_front or(n_back>0 and i>last_l-n_back))}
 return(layers,f'fp8_first={n_front}, fp8_last={n_back} ({len(layers)} FP8 MoE)')
def get_dev_cache_dir():
 return(os.environ.get('Q1_DEV_CACHE_DIR')or os.environ.get('Q1_WEIGHT_CACHE_DIR')or'').strip()
def _attach_dense_swiz(fw):
 if isinstance(fw,FP8Weight)and fw.weight_swiz is None and fw.weight.is_cuda and(os.environ.get('Q1_DENSE_SWIZ','1')!='0')and(fw.weight.shape[0]%64==0)and(fw.weight.shape[1]%128==0):
  fw.weight_swiz=repack_weight_fp8_swiz128(fw.weight)
 return fw
def _assemble_model_layers(model,layer_buf,cfg):
 for l_idx in range(cfg.num_hidden_layers):
  buf,is_moe=(layer_buf[l_idx],cfg.is_moe_layer(l_idx))
  model.layers.append(DecoderLayerWeights(layer_idx=l_idx,is_swa=cfg.is_swa_layer(l_idx),is_moe=is_moe,attn_scale=cfg.attn_scale_for_layer(l_idx),ffn_scale=cfg.ffn_scale_for_layer(l_idx),attention_norm=buf['attention_norm.weight'],attn_out_norm=buf['attn_out_norm.weight'],feed_forward_norm=buf['feed_forward_norm.weight'],ffn_out_norm=buf.get('ffn_out_norm.weight'),qkv_proj=_attach_dense_swiz(buf['qkv_proj']),o_proj=_attach_dense_swiz(buf['o_proj']),q_norm=buf['self_attn.q_norm.weight'],k_norm=buf['self_attn.k_norm.weight'],sink_k=buf['self_attn.sink_k'],dense_gate_up=_attach_dense_swiz(buf.get('dense_gate_up')),dense_down=_attach_dense_swiz(buf.get('dense_down')),moe=FP8MoEWeights(router_w=buf['mlp.router.weight'],**{f:buf.get(f)for f in('w13_fp8','w13_scale','w2_fp8','w2_scale','w13_fp8_tp','w13_scale_tp','w2_fp8_tp','w2_scale_tp','w13_w4_ep','w2_w4_ep','w13_w4_tp','w2_w4_tp')})if is_moe else None))
def load_iquest_q1_fp8(model_dir,tp_rank,tp_size,device,max_seq_len=32768,moe_ep=False,moe_ep_contiguous=False,moe_w4=False,moe_w4_hybrid=False,moe_w4_fp8_edges=4,moe_w4_fp8_back=-1,lora_dir=None,lora_scale=None,keep_attn_bf16=False):
 t0=time.perf_counter()
 cfg=IQuestQ1Config.from_dir(model_dir)
 lora_dir=(lora_dir if lora_dir is not None else os.environ.get('Q1_LORA_DIR','')).strip()or None
 lora_scale_val=float(lora_scale if lora_scale is not None else os.environ.get('Q1_LORA_SCALE','1.0'))
 use_ep=bool(moe_ep and tp_size==8)
 use_w4=bool(moe_w4 and tp_size in(4,8))
 model=IQuestQ1Model(cfg,tp_rank=tp_rank,tp_size=tp_size,device=device,max_seq_len=max_seq_len,moe_ep=use_ep,moe_ep_contiguous=moe_ep_contiguous,moe_w4=use_w4,moe_w4_hybrid=False)
 with open(os.path.join(model_dir,'model.safetensors.index.json'),'r')as fp:
  wmap=json.load(fp)['weight_map']
 shard_to_keys=defaultdict(list)
 for k,fn in wmap.items():
  shard_to_keys[fn].append(k)
 slices={name:(tp_rank*pr,(tp_rank+1)*pr)for name,pr in(('q',cfg.num_attention_heads//tp_size*cfg.head_dim),('kv',cfg.num_key_value_heads//tp_size*cfg.head_dim),('nk',cfg.num_key_value_heads//tp_size),('di',cfg.dense_intermediate_size//tp_size),('mi',cfg.intermediate_size//tp_size),('v',cfg.vocab_size//tp_size))}
 lora_state=_load_lora_state(lora_dir,cfg,slices,lora_scale=lora_scale_val)if lora_dir else None
 layer_buf=defaultdict(dict)
 fc_shards,proj_shards,other_shards=([],[],[])
 for fn in sorted(shard_to_keys.keys()):
  other_k=[]
  for k in shard_to_keys[fn]:
   if k.endswith('.mlp.experts.fc'):
    fc_shards.append((fn,int(k.split('.')[2]),k))
   elif k.endswith('.mlp.experts.proj'):
    proj_shards.append((fn,int(k.split('.')[2]),k))
   else:
    other_k.append(k)
  if other_k:
   other_shards.append((fn,other_k))
 wave_specs=[]
 def _add_waves(shards,kind,is_fc,tag,moe_ep=False):
  for b in range(0,len(shards),tp_size):
   wave_specs.append(_MoEWaveSpec(kind=kind,is_fc=is_fc,tag=tag,shards=shards[b:b+tp_size],moe_ep=moe_ep))
 if use_w4:
  fp8_moe_layers,edge_desc=_resolve_fp8_moe_layers(cfg,moe_w4_fp8_edges,moe_w4_fp8_back)
  _add_waves([x for x in fc_shards if x[1]in fp8_moe_layers],'fp8',True,'experts.fc')
  _add_waves([x for x in proj_shards if x[1]in fp8_moe_layers],'fp8',False,'experts.proj')
  _add_waves([x for x in fc_shards if x[1]not in fp8_moe_layers],'w4',True,'experts.fc(W4)')
  _add_waves([x for x in proj_shards if x[1]not in fp8_moe_layers],'w4',False,'experts.proj(W4)')
 elif use_ep:
  edge_desc=''
  _add_waves(fc_shards,'fp8',True,'experts.fc(EP)',moe_ep=True)
  _add_waves(proj_shards,'fp8',False,'experts.proj(EP)',moe_ep=True)
 else:
  edge_desc=''
  _add_waves(fc_shards,'fp8',True,'experts.fc')
  _add_waves(proj_shards,'fp8',False,'experts.proj')
 _load_all_fast_pipelined(model_dir,other_shards,wave_specs,model,layer_buf,cfg,slices,tp_rank,tp_size,device,use_w4=use_w4,use_p2p_xchg=tp_size>1 and os.environ.get('Q1_USE_NCCL_LOADER','0')!='1',moe_ep_contiguous=moe_ep_contiguous,lora_state=lora_state,keep_attn_bf16=keep_attn_bf16)
 if lora_state is not None:
  if lora_state.scale!=0.0 and lora_state.expected_attn>0:
   assert lora_state.merged_count>=lora_state.expected_attn and lora_state.merged_count>0 and(not lora_state.adapters),f'LoRA merge incomplete: merged={lora_state.merged_count}, expected_attn={lora_state.expected_attn}, unconsumed={len(lora_state.adapters)}'
  if lora_state.lora_scale!=0.0:
   assert not lora_state.router_deltas,f'Unconsumed router deltas: {len(lora_state.router_deltas)}'
  if tp_rank==0:
   print(f'[LOADER-LoRA] Merged {lora_state.merged_count} adapters + {lora_state.router_merged_count} router deltas (r={lora_state.r}, alpha={lora_state.alpha}, lora_scale={lora_state.lora_scale:.3f}, eff_scale={lora_state.scale:.4f}) from {lora_dir}',flush=True)
 _assemble_model_layers(model,layer_buf,cfg)
 lm_tag=''
 if model.lm_head_w is not None and(not keep_attn_bf16):
  if os.environ.get('Q1_TARGET_LM_INT4','0')=='1':
   model.lm_head_valid_v=int(model.lm_head_w.shape[0])
   model.lm_head_int4=quantize_weight_int4_asym_g128(model.lm_head_w)
   model.lm_head_w=None
   lm_tag=' + LM_INT4'
  elif os.environ.get('Q1_TARGET_LM_FP8','0')=='1':
   lm_q,lm_s=quantize_weight_fp8_per_channel(model.lm_head_w)
   vl=int(lm_q.shape[0])
   vp=(vl+63)//64*64
   if vp!=vl:
    lq=torch.zeros((vp,lm_q.shape[1]),device=device,dtype=torch.float8_e4m3fn)
    lq[:vl].copy_(lm_q)
    ls=torch.ones((1,vp),device=device,dtype=torch.float32)
    ls[:,:vl].copy_(lm_s)
    model.lm_head_fp8=FP8Weight(lq,ls)
    del lm_q,lm_s
   else:
    model.lm_head_fp8=FP8Weight(lm_q,lm_s)
   model.lm_head_valid_v=vl
   model.lm_head_w=None
   lm_tag=' + LM_FP8'
 mem_gib=0.0
 if device.type=='cuda':
  torch.cuda.synchronize(device)
  torch.cuda.empty_cache()
  mem_gib=torch.cuda.memory_allocated(device)/1024**3
 if tp_rank==0:
  cb_tag='E2M1-FP4'if use_w4 and get_w4_codebook()=='e2m1'else'FP4-EX16'
  eq_mode=get_w4_norm_eq_mode()if use_w4 else'off'
  eq_tag=f'+NormEQ({eq_mode})'if eq_mode!='off'else''
  par_s=f'TP={tp_size} W4A8 ({edge_desc})'if use_w4 else f'TP={tp_size}'
  prec_s=f'FP8 Attn/Edge + W4A8 {cb_tag}{eq_tag} MoE'if use_w4 else'FP8 W8A8'
  print(f'[LOADER] {cfg.num_hidden_layers}L ({prec_s}{lm_tag}, {par_s}) in {time.perf_counter()-t0:.2f}s | VRAM={mem_gib:.2f} GiB',flush=True)
 return model
