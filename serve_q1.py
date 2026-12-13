from __future__ import annotations
import argparse
from concurrent.futures import Future
from datetime import timedelta
import gc
import glob
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
import queue
import re
import secrets
import socket
import sys
import threading
import time
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import torch
import torch.distributed as dist
_THIS_DIR=os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
 sys.path.insert(0,_THIS_DIR)
from q1_engine.engine import Q1OfflineEngine,SeqState
from q1_engine.mtp import load_iquest_q1_mtp_fp8
from q1_engine.tokenizer import IQuestTokenizer
from q1_engine.weights import load_iquest_q1_fp8
MAX_NEW_TOKENS=32768
MAX_CONTEXT=65536
MAX_BODY_BYTES=16*1024*1024
DIST_TIMEOUT=timedelta(hours=3)
IDLE_HEARTBEAT_SECONDS=30.0
_BOXED_INT_RE=re.compile('\\\\boxed\\{\\s*([+-]?[0-9]+)\\s*\\}')
def _bind_numa_cpus(tp_rank,tp_size):
 try:
  dev_id=torch.cuda.current_device()
  props=torch.cuda.get_device_properties(dev_id)
  target_uuid=str(props.uuid)
  bdf=None
  for info_path in sorted(glob.glob('/proc/driver/nvidia/gpus/*/information')):
   with open(info_path,'r')as f:
    for line in f:
     if line.startswith('GPU UUID:')and target_uuid in line:
      bdf=os.path.basename(os.path.dirname(info_path))
      break
   if bdf is not None:
    break
  numa=-1
  if bdf is not None:
   with open(f'/sys/bus/pci/devices/{bdf}/numa_node','r')as f:
    numa=int(f.read().strip())
  all_numas=[None]*tp_size
  dist.all_gather_object(all_numas,numa)
  if numa<0:
   return
  with open(f'/sys/devices/system/node/node{numa}/cpulist','r')as f:
   cpulist_str=f.read().strip()
  avail=set(os.sched_getaffinity(0))
  all_cpus=[]
  for part in cpulist_str.split(','):
   if'-'in part:
    lo,hi=part.split('-',1)
    all_cpus.extend(range(int(lo),int(hi)+1))
   else:
    all_cpus.append(int(part))
  phys_cpus=[]
  seen_cores=set()
  for c in all_cpus:
   if c not in avail:
    continue
   sib_path=f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list'
   try:
    with open(sib_path,'r')as sf:
     key=sf.read().strip()
   except OSError:
    key=str(c)
   if key not in seen_cores:
    seen_cores.add(key)
    phys_cpus.append(c)
  pool=phys_cpus if phys_cpus else[c for c in all_cpus if c in avail]
  peers=[r for r,n in enumerate(all_numas)if n==numa]
  if len(pool)>=len(peers)and tp_rank in peers:
   idx=peers.index(tp_rank)
   n_peers=len(peers)
   base,rem=divmod(len(pool),n_peers)
   start=idx*base+min(idx,rem)
   end=start+base+(1 if idx<rem else 0)
   my_cpus=pool[start:end]
   if my_cpus:
    os.sched_setaffinity(0,set(my_cpus))
    if tp_rank==0:
     print(f'[SYS] NUMA CPU affinity bound: rank 0 (gpu={dev_id}) -> numa={numa}, cpus={my_cpus[0]}..{my_cpus[-1]} ({len(my_cpus)} cores)',flush=True)
 except Exception:
  pass
def parse_request(body,max_context=MAX_CONTEXT):
 request=json.loads(body)
 if not isinstance(request,dict):
  raise ValueError('Request must be a JSON object')
 prompt=request.get('prompt')
 if not isinstance(prompt,str):
  raise ValueError('Prompt must be a string')
 max_tokens=request.get('max_tokens')
 if max_tokens is None:
  max_tokens=min(MAX_NEW_TOKENS,max_context-1)
 if type(max_tokens)is not int or not 0<max_tokens<max_context:
  raise ValueError('max_tokens must be an integer between 1 and max_context - 1')
 return(prompt,max_tokens)
class Q1HTTPServer(ThreadingHTTPServer):
 daemon_threads=True
 allow_reuse_address=True
 def handle_error(self,request,client_address):
  exc=sys.exc_info()[1]
  if isinstance(exc,(BrokenPipeError,ConnectionResetError,ConnectionAbortedError)):
   return
  super().handle_error(request,client_address)
 def __init__(self,address,max_context=MAX_CONTEXT,api_key=None):
  self.address_family=socket.getaddrinfo(*address,type=socket.SOCK_STREAM)[0][0]
  super().__init__(address,Q1HTTPHandler)
  self.max_context=max_context
  self.api_key=api_key
  self.tokenizer=None
  self.pending=queue.Queue()
  self.lock=threading.Lock()
  self.active_generations=0
  self.next_req_id=1
  self.ready=False
  self.stats_snapshot={}
class Q1HTTPHandler(BaseHTTPRequestHandler):
 protocol_version='HTTP/1.1'
 disable_nagle_algorithm=True
 def log_message(self,format,*args):
  return
 def reply(self,status,value,headers=()):
  payload=json.dumps(value,ensure_ascii=False,allow_nan=False).encode('utf-8')
  try:
   self.send_response(status)
   self.send_header('Content-Type','application/json')
   self.send_header('Content-Length',str(len(payload)))
   for name,header_value in headers:
    self.send_header(name,header_value)
   self.end_headers()
   self.wfile.write(payload)
  except(BrokenPipeError,ConnectionResetError):
   pass
 def _authorized(self):
  if not self.server.api_key:
   return True
  return secrets.compare_digest(self.headers.get('Authorization','').encode('utf-8'),f'Bearer {self.server.api_key}'.encode('utf-8'))
 def _reply_error(self,status,msg,etype='error',close=False):
  if close:
   self.close_connection=True
  self.reply(status,{'error':{'message':msg,'type':etype}},headers=(('Connection','close'),)if close else())
 def do_HEAD(self):
  if self.path.split('?',1)[0]=='/health':
   with self.server.lock:
    ready=self.server.ready
    idle=ready and self.server.active_generations==0
   self.send_response(200 if ready else 503)
   self.send_header('Content-Type','application/json')
   self.send_header('Content-Length','0')
   self.send_header('X-Worker-Idle','1'if idle else'0')
   self.end_headers()
   return
  self.send_response(404)
  self.send_header('Content-Length','0')
  self.end_headers()
 def do_GET(self):
  path=self.path.split('?',1)[0]
  if path=='/health':
   with self.server.lock:
    ready=self.server.ready
    idle=ready and self.server.active_generations==0
   self.reply(200 if ready else 503,{'ready':ready},headers=(('X-Worker-Idle','1'if idle else'0'),))
   return
  if path=='/stats':
   if not self._authorized():
    self._reply_error(401,'Unauthorized','auth_error')
    return
   with self.server.lock:
    snap=dict(self.server.stats_snapshot)
    snap['active_generations']=self.server.active_generations
   self.reply(200,snap)
   return
  self._reply_error(404,'Not found','not_found')
 def do_POST(self):
  path=self.path.split('?',1)[0]
  if path!='/v1/completions':
   self._reply_error(404,'Not found','not_found',close=True)
   return
  if not self._authorized():
   self._reply_error(401,'Unauthorized','auth_error',close=True)
   return
  try:
   length=int(self.headers['Content-Length'])
   if not 0<=length<=MAX_BODY_BYTES:
    raise ValueError('Invalid request size')
   raw=self.rfile.read(length)
   if len(raw)!=length:
    raise ValueError('Incomplete request body')
   prompt,max_tokens=parse_request(raw,self.server.max_context)
  except(KeyError,TypeError,ValueError,RecursionError)as error:
   self._reply_error(400,str(error),'invalid_request_error',close=True)
   return
  with self.server.lock:
   if not self.server.ready:
    self._reply_error(503,'Service not ready','service_unavailable')
    return
   tok=self.server.tokenizer
  prompt_or_pids=prompt
  if tok is not None:
   pids=tok.encode(prompt)
   if len(pids)==0 or len(pids)>=self.server.max_context:
    self._reply_error(400,f'Prompt token length {len(pids)} out of range [1, {self.server.max_context-1}]','invalid_request_error')
    return
   prompt_or_pids=pids
  fut=Future()
  with self.server.lock:
   if not self.server.ready:
    self._reply_error(503,'Service not ready','service_unavailable')
    return
   req_id=self.server.next_req_id
   self.server.next_req_id+=1
   self.server.active_generations+=1
   self.server.pending.put((req_id,prompt_or_pids,max_tokens,fut))
  try:
   res=fut.result()
  except ValueError as error:
   self._reply_error(400,str(error),'invalid_request_error')
   return
  except Exception as error:
   self._reply_error(500,str(error),'server_error')
   return
  finally:
   with self.server.lock:
    self.server.active_generations-=1
  self.reply(200,{'id':f'cmpl-{req_id}','object':'text_completion','model':'IQuest-Q1','choices':[{'index':0,'text':res['text'],'finish_reason':res['finish_reason']}],'usage':{'prompt_tokens':res['prompt_tokens'],'completion_tokens':res['completion_tokens'],'total_tokens':res['prompt_tokens']+res['completion_tokens']}})
def _build_rbrace_token_ids(tok):
 try:
  vocab=tok._tok.get_vocab()
  return frozenset((tid for piece,tid in vocab.items()if'}'in piece or'<0x7d>'in piece.lower()))
 except Exception:
  return frozenset()
def _check_early_stop_boxed(engine,s,think_end_id,new_toks,rbrace_tok_ids=frozenset()):
 if not getattr(s,'seen_think_end',False):
  if think_end_id>=0 and think_end_id in new_toks:
   s.seen_think_end=True
   idx_in_new=new_toks.index(think_end_id)
   s.post_think_start=len(s.output_ids)-len(new_toks)+idx_in_new+1
  else:
   return False
 start=getattr(s,'post_think_start',0)
 if start>=len(s.output_ids):
  return False
 if rbrace_tok_ids and(not any((t in rbrace_tok_ids for t in new_toks))):
  return False
 tail_txt=engine.tok.decode(s.output_ids[start:],skip_special_tokens=False)
 return _BOXED_INT_RE.search(tail_txt)is not None
def _check_repetition_loop(output_ids,min_tokens,max_period,min_repeats):
 n=len(output_ids)
 if n<min_tokens:
  return False
 min_span=max(64,min_repeats)
 for p in range(1,max_period+1):
  span=p*min_repeats
  if span<min_span:
   reps=(min_span+p-1)//p
   span=p*reps
  if n<span:
   continue
  base=n-span
  matched=True
  for i in range(p,span):
   if output_ids[base+i]!=output_ids[base+i%p]:
    matched=False
    break
  if matched:
   return True
 return False
def _build_stats_snapshot(st,recent_requests):
 mean_acc=st['total_decode_tokens']/max(1,st['total_seq_steps'])
 avg_step_ms=1000.0*st['total_decode_s']/max(1,st['total_decode_steps'])
 return{'completed_requests':st['completed_requests'],'total_decode_steps':st['total_decode_steps'],'total_seq_steps':st['total_seq_steps'],'total_decode_tokens':st['total_decode_tokens'],'mean_accept_len':round(mean_acc,3),'avg_step_ms':round(avg_step_ms,3),'decode_tps':round(st['total_decode_tokens']/max(1e-06,st['total_decode_s']),1),'total_prefill_calls':st['total_prefill_calls'],'total_prefill_s':round(st['total_prefill_s'],3),'total_decode_s':round(st['total_decode_s'],3),'bucket_steps':dict(st['bucket_steps']),'dyn_k_counts':{k:dict(v)for k,v in st['dyn_k_counts'].items()},'suffix_steps':st['suffix_steps'],'suffix_tokens':st['suffix_tokens'],'hybrid_suf_seqs':st['hybrid_suf_seqs'],'hybrid_suf_tokens':st['hybrid_suf_tokens'],'early_stop_boxed_count':st['early_stop_boxed_count'],'rep_stop_count':st['rep_stop_count'],'recent_requests':list(recent_requests)}
class _Rank0Finalizer:
 def __init__(self,tok,server):
  self._tok=tok
  self._server=server
  self._q=queue.Queue()
  self._recent_requests=[]
  self._thread=threading.Thread(target=self._run,name='q1-finalizer',daemon=True)
  self._thread.start()
 def enqueue(self,req_id,output_ids,prompt_len,finish_reason,lat_s,stats_copy,fut):
  self._q.put((req_id,output_ids,prompt_len,finish_reason,lat_s,stats_copy,fut))
 def close(self):
  self._q.put(None)
  self._thread.join(timeout=5.0)
 def _run(self):
  while True:
   item=self._q.get()
   if item is None:
    return
   req_id,output_ids,prompt_len,finish_reason,lat_s,st,fut=item
   try:
    text=self._tok.decode(output_ids,skip_special_tokens=True)
    n_out=len(output_ids)
    rec={'req_id':req_id,'prompt_tokens':prompt_len,'completion_tokens':n_out,'finish_reason':finish_reason,'latency_s':round(lat_s,3),'tok_per_s':round(n_out/lat_s,1)}
    self._recent_requests.append(rec)
    if len(self._recent_requests)>30:
     self._recent_requests=self._recent_requests[-30:]
    if self._server is not None:
     snap=_build_stats_snapshot(st,self._recent_requests)
     with self._server.lock:
      self._server.stats_snapshot=snap
    print(f'[REQ #{req_id}] in={prompt_len} out={n_out} lat={lat_s:.2f}s ({n_out/lat_s:.1f} tok/s) reason={finish_reason}',flush=True)
    if fut is not None and(not fut.done()):
     fut.set_result({'text':text,'prompt_tokens':prompt_len,'completion_tokens':n_out,'finish_reason':finish_reason})
   except Exception as exc:
    if fut is not None and(not fut.done()):
     fut.set_exception(exc)
@torch.inference_mode()
def serve_loop(engine,server,rank,world_size,max_batch_size,max_context,early_stop_boxed=False,think_cap=0):
 free_slots=list(range(max_batch_size))
 active=[]
 futures={}
 req_max_tokens={}
 flag_t=torch.zeros((1,),dtype=torch.int32)
 async_flag_t=torch.zeros((1,),dtype=torch.int32)
 async_admit=bool(world_size>1 and os.environ.get('Q1_ASYNC_ADMIT_BCAST','1')=='1')
 pending_admit_work=None
 pending_admit_meta=[]
 deferred_admit_meta=[]
 deferred_n=0
 drain_for_suffix=False
 t_async_prev=0.0
 finalizer=_Rank0Finalizer(engine.tok,server)if rank==0 else None
 think_end_ids=engine.tok.encode('</think>')
 think_end_id=think_end_ids[0]if len(think_end_ids)==1 else-1
 rbrace_tok_ids=_build_rbrace_token_ids(engine.tok)if early_stop_boxed else frozenset()
 max_tokens_cap=int(os.environ.get('Q1_MAX_TOKENS_CAP','0'))
 rep_stop_enabled=os.environ.get('Q1_REP_STOP','0')=='1'
 rep_window=int(os.environ.get('Q1_REP_WINDOW','64'))
 rep_min_repeats=int(os.environ.get('Q1_REP_MIN_REPEATS','6'))
 rep_min_tokens=int(os.environ.get('Q1_REP_MIN_TOKENS','2048'))
 stats={'completed_requests':0,'total_decode_steps':0,'total_seq_steps':0,'total_decode_tokens':0,'total_prefill_calls':0,'total_prefill_s':0.0,'total_decode_s':0.0,'bucket_steps':{},'dyn_k_counts':{},'suffix_steps':0,'suffix_tokens':0,'hybrid_suf_seqs':0,'hybrid_suf_tokens':0,'early_stop_boxed_count':0,'rep_stop_count':0,'recent_requests':[]}
 hybrid_suf_stats=[0,0]
 gc_was_enabled=gc.isenabled()
 if gc_was_enabled:
  gc.collect()
  gc.disable()
 def _admit_meta_batch(to_admit_meta):
  if world_size>1:
   box=[to_admit_meta]if rank==0 else[None]
   dist.broadcast_object_list(box,src=0)
   to_admit_meta=box[0]
  admit_seqs=[]
  for req_id,pids,eff_max in to_admit_meta:
   slot_id=free_slots.pop(0)
   s=SeqState(req_idx=req_id,slot_id=slot_id,prompt_ids=pids,all_ids=list(pids),start_t=time.perf_counter())
   s.seen_think_end=False
   s.post_think_start=0
   req_max_tokens[req_id]=eff_max
   admit_seqs.append(s)
  t_pf0=time.perf_counter()
  engine._prefill_batch(admit_seqs)
  pf_dt=time.perf_counter()-t_pf0
  stats['total_prefill_calls']+=1
  stats['total_prefill_s']+=pf_dt
  for s in admit_seqs:
   if(think_cap or early_stop_boxed)and think_end_id>=0 and(think_end_id in s.output_ids):
    s.seen_think_end=True
    s.post_think_start=s.output_ids.index(think_end_id)+1
   eff_max=req_max_tokens[s.req_idx]
   if not s.finished and len(s.output_ids)>=eff_max:
    s.finished=True
    s.finish_reason='length'
    s.end_t=time.perf_counter()
   if s.finished:
    _finalize_seq(engine,s,futures,req_max_tokens,free_slots,stats,rank,server,finalizer=finalizer)
   else:
    active.append(s)
 def _poll_nonblocking_rank0(limit):
  assert server is not None
  out_meta=[]
  while len(out_meta)<limit:
   try:
    req_id,prompt_or_pids,max_toks,fut=server.pending.get_nowait()
   except queue.Empty:
    break
   pids=prompt_or_pids if isinstance(prompt_or_pids,list)else engine.tok.encode(prompt_or_pids)
   if len(pids)==0 or len(pids)>=max_context:
    fut.set_exception(ValueError(f'Prompt token length {len(pids)} out of range [1, {max_context-1}]'))
    continue
   eff_max=min(max_toks,max_context-len(pids))
   if max_tokens_cap>0:
    eff_max=min(eff_max,max_tokens_cap)
   futures[req_id]=fut
   out_meta.append((req_id,pids,eff_max))
  return out_meta
 def _can_speculate_next(s):
  eff_max=req_max_tokens[s.req_idx]
  if eff_max-len(s.output_ids)<=1:
   return False
  if think_cap and(not s.seen_think_end)and(think_cap-len(s.output_ids)<=1):
   return False
  if deferred_n>0:
   return False
  if len(free_slots)>0 and(not async_admit):
   return False
  return True
 try:
  while True:
   if pending_admit_work is not None:
    pending_admit_work.wait()
    pending_admit_work=None
    n_async_new=int(async_flag_t[0].item())
    if n_async_new>0:
     meta_ready=pending_admit_meta
     pending_admit_meta=[]
     if engine.is_async_inflight():
      deferred_admit_meta.extend(meta_ready)
      deferred_n+=n_async_new
     else:
      _admit_meta_batch(meta_ready)
    else:
     pending_admit_meta=[]
   if deferred_n>0 and(not engine.is_async_inflight()):
    meta_ready=deferred_admit_meta
    deferred_admit_meta=[]
    deferred_n=0
    _admit_meta_batch(meta_ready)
   if not engine.is_async_inflight()and len(free_slots)>0 and(not active or not async_admit):
    to_admit_meta=[]
    if rank==0:
     assert server is not None
     if not active:
      try:
       item=server.pending.get(timeout=IDLE_HEARTBEAT_SECONDS)
      except queue.Empty:
       item=None
      if item is not None:
       batch_items=[item]
       while len(batch_items)<len(free_slots):
        try:
         batch_items.append(server.pending.get_nowait())
        except queue.Empty:
         break
       for req_id,prompt_or_pids,max_toks,fut in batch_items:
        pids=prompt_or_pids if isinstance(prompt_or_pids,list)else engine.tok.encode(prompt_or_pids)
        if len(pids)==0 or len(pids)>=max_context:
         fut.set_exception(ValueError(f'Prompt token length {len(pids)} out of range [1, {max_context-1}]'))
         continue
        eff_max=min(max_toks,max_context-len(pids))
        if max_tokens_cap>0:
         eff_max=min(eff_max,max_tokens_cap)
        futures[req_id]=fut
        to_admit_meta.append((req_id,pids,eff_max))
     else:
      to_admit_meta=_poll_nonblocking_rank0(len(free_slots))
     flag_t[0]=len(to_admit_meta)
    if world_size>1:
     dist.broadcast(flag_t,src=0)
    n_new=int(flag_t[0].item())
    if n_new>0:
     _admit_meta_batch(to_admit_meta)
   if not active:
    continue
   if async_admit and len(free_slots)>0 and(pending_admit_work is None)and(deferred_n==0):
    if rank==0:
     pending_admit_meta=_poll_nonblocking_rank0(len(free_slots))
     async_flag_t[0]=len(pending_admit_meta)
    pending_admit_work=dist.broadcast(async_flag_t,src=0,async_op=True)
   t_dec0=time.perf_counter()
   n_act=len(active)
   cur_bucket=engine._pick_bucket(n_act)if engine.use_cuda_graph else n_act
   bkey=str(cur_bucket)
   stats['bucket_steps'][bkey]=stats['bucket_steps'].get(bkey,0)+1
   used_async=False
   if engine.mtp is not None:
    if engine.is_async_inflight():
     want_spec=not drain_for_suffix and _can_speculate_next(active[0])
     emitted_batch,step_toks=engine.decode_step_async_step(active,speculate_next=want_spec)
     used_async=True
    else:
     precomputed_matches=None
     if engine.suffix_v12 and engine.use_cuda_graph:
      need_v=bool(n_act<=4 and cur_bucket in engine.suffix_graphs)
      if cur_bucket in engine.tree_mtp_graphs:
       need_h=False
       k_mtp=engine.tree_mtp_graphs[cur_bucket].preset.max_depth
      elif cur_bucket in engine.dyn_mtp_graphs:
       dgb=engine.dyn_mtp_graphs[cur_bucket]
       need_h=bool(dgb.has_hybrid_suffix)
       k_mtp=dgb.max_spec
      else:
       ugb=engine.mtp_graphs[cur_bucket]
       need_h=bool(ugb.has_hybrid_suffix)
       k_mtp=ugb.num_spec
      if need_v or need_h:
       lookup_k=max(engine.suffix_k,k_mtp)if need_v else k_mtp
       precomputed_matches=[engine._lookup_suffix_draft(s,lookup_k)for s in active]
     suf_res=engine._try_decode_step_suffix(active,precomputed_matches=precomputed_matches)
     if suf_res is not None:
      emitted_batch,step_toks=suf_res
      stats['suffix_steps']+=1
      stats['suffix_tokens']+=step_toks
     elif engine.can_async_step(active):
      t_async_prev=time.perf_counter()
      engine.decode_step_async_start(active)
      want_spec=_can_speculate_next(active[0])
      emitted_batch,step_toks=engine.decode_step_async_step(active,speculate_next=want_spec)
      used_async=True
     else:
      emitted_batch,step_toks=engine._decode_step_mtp(active,precomputed_matches=precomputed_matches,hybrid_stats=hybrid_suf_stats)
      if engine._last_dyn_k is not None:
       dk_b,dk_k=engine._last_dyn_k
       km=stats['dyn_k_counts'].setdefault(str(dk_b),{})
       km[str(dk_k)]=km.get(str(dk_k),0)+1
    stats['total_decode_tokens']+=step_toks
   else:
    emitted_batch=engine._decode_step_plain(active)
    stats['total_decode_tokens']+=n_act
   now_dec=time.perf_counter()
   if used_async:
    dec_dt=now_dec-t_async_prev
    t_async_prev=now_dec
   else:
    dec_dt=now_dec-t_dec0
   stats['total_decode_s']+=dec_dt
   stats['total_decode_steps']+=1
   stats['total_seq_steps']+=n_act
   stats['hybrid_suf_seqs']=hybrid_suf_stats[0]
   stats['hybrid_suf_tokens']=hybrid_suf_stats[1]
   still_active=[]
   for s,new_toks in zip(active,emitted_batch):
    eff_max=req_max_tokens[s.req_idx]
    added_toks=[]
    for tid in new_toks:
     if tid==engine.tok.EOS_TOKEN_ID:
      s.finished=True
      s.finish_reason='stop'
      s.end_t=time.perf_counter()
      break
     s.output_ids.append(tid)
     s.all_ids.append(tid)
     added_toks.append(tid)
     if think_cap and(not s.seen_think_end):
      if tid==think_end_id:
       s.seen_think_end=True
       s.post_think_start=len(s.output_ids)
      elif len(s.output_ids)>=think_cap:
       s.finished=True
       s.finish_reason='length'
       s.end_t=time.perf_counter()
       break
     if len(s.output_ids)>=eff_max or s.seq_len+engine.max_num_spec+2>=engine.max_seq_len:
      s.finished=True
      s.finish_reason='length'
      s.end_t=time.perf_counter()
      break
    if not s.finished and early_stop_boxed and added_toks:
     if _check_early_stop_boxed(engine,s,think_end_id,added_toks,rbrace_tok_ids):
      s.finished=True
      s.finish_reason='stop'
      s.end_t=time.perf_counter()
      stats['early_stop_boxed_count']+=1
    if not s.finished and rep_stop_enabled and added_toks:
     if _check_repetition_loop(s.output_ids,rep_min_tokens,rep_window,rep_min_repeats):
      s.finished=True
      s.finish_reason='length'
      s.end_t=time.perf_counter()
      stats['rep_stop_count']+=1
    if s.finished:
     if engine.is_async_inflight():
      engine.decode_step_async_discard()
     _finalize_seq(engine,s,futures,req_max_tokens,free_slots,stats,rank,server,finalizer=finalizer)
    else:
     still_active.append(s)
   active=still_active
   if engine.is_async_inflight()and active:
    drain_for_suffix=engine.has_suffix_verify_ready(active)
   else:
    drain_for_suffix=False
 finally:
  engine.decode_step_async_discard(wait=True)
  if finalizer is not None:
   finalizer.close()
  if gc_was_enabled:
   gc.enable()
def _finalize_seq(engine,s,futures,req_max_tokens,free_slots,stats,rank,server,finalizer=None):
 s.suffix_maps=None
 s.suffix_roll_h=None
 engine.kv_cache.free_seq(s.slot_id)
 free_slots.append(s.slot_id)
 req_max_tokens.pop(s.req_idx,None)
 stats['completed_requests']+=1
 if rank==0:
  lat_s=max(1e-06,(s.end_t or time.perf_counter())-s.start_t)
  fut=futures.pop(s.req_idx,None)
  if finalizer is not None:
   stats_copy={'completed_requests':stats['completed_requests'],'total_decode_steps':stats['total_decode_steps'],'total_seq_steps':stats['total_seq_steps'],'total_decode_tokens':stats['total_decode_tokens'],'total_prefill_calls':stats['total_prefill_calls'],'total_prefill_s':stats['total_prefill_s'],'total_decode_s':stats['total_decode_s'],'bucket_steps':dict(stats['bucket_steps']),'dyn_k_counts':{k:dict(v)for k,v in stats['dyn_k_counts'].items()},'suffix_steps':stats['suffix_steps'],'suffix_tokens':stats['suffix_tokens'],'hybrid_suf_seqs':stats['hybrid_suf_seqs'],'hybrid_suf_tokens':stats['hybrid_suf_tokens'],'early_stop_boxed_count':stats['early_stop_boxed_count'],'rep_stop_count':stats['rep_stop_count']}
   finalizer.enqueue(s.req_idx,list(s.output_ids),len(s.prompt_ids),s.finish_reason,lat_s,stats_copy,fut)
   return
  text=engine.tok.decode(s.output_ids,skip_special_tokens=True)
  rec={'req_id':s.req_idx,'prompt_tokens':len(s.prompt_ids),'completion_tokens':len(s.output_ids),'finish_reason':s.finish_reason,'latency_s':round(lat_s,3),'tok_per_s':round(len(s.output_ids)/lat_s,1)}
  stats['recent_requests'].append(rec)
  if len(stats['recent_requests'])>30:
   stats['recent_requests']=stats['recent_requests'][-30:]
  if server is not None:
   snap=_build_stats_snapshot(stats,stats['recent_requests'])
   with server.lock:
    server.stats_snapshot=snap
  print(f'[REQ #{s.req_idx}] in={len(s.prompt_ids)} out={len(s.output_ids)} lat={lat_s:.2f}s ({len(s.output_ids)/lat_s:.1f} tok/s) reason={s.finish_reason}',flush=True)
  if fut is not None and(not fut.done()):
   fut.set_result({'text':text,'prompt_tokens':len(s.prompt_ids),'completion_tokens':len(s.output_ids),'finish_reason':s.finish_reason})
def main():
 ap=argparse.ArgumentParser(description='Q1Engine v32 OpenAI HTTP server (8xH200, B<=2)')
 ap.add_argument('--model',required=True,help='Original BF16 IQuest-Q1 checkpoint directory')
 ap.add_argument('--mtp',default=None,help='Optional official MTP directory (default: <model>/mtp)')
 ap.add_argument('--host',default='0.0.0.0')
 ap.add_argument('--port',default=8000,type=int)
 ap.add_argument('--api-key',default=os.environ.get('API_KEY'))
 ap.add_argument('--max-batch-size',default=2,type=int)
 ap.add_argument('--max-context',default=MAX_CONTEXT,type=int)
 ap.add_argument('--num-spec-tokens',default=int(os.environ.get('Q1_NUM_SPEC','5')),type=int)
 ap.add_argument('--no-mtp',action='store_true')
 ap.add_argument('--no-suffix-spec',action='store_true')
 ap.add_argument('--no-cudagraph',action='store_true')
 ap.add_argument('--no-moe-w4',action='store_true')
 ap.add_argument('--moe-ep',action='store_true',help='Enable EP shadow weights (default OFF for B<=2 pure TP=8, saves 20.7 GiB VRAM)')
 ap.add_argument('--moe-w4-fp8-edges',default=int(os.environ.get('Q1_MOE_W4_FP8_EDGES','4')),type=int,help='Front FP8 MoE edge layers (overridden by Q1_MOE_W4_FP8_FIRST)')
 ap.add_argument('--moe-w4-fp8-back',default=int(os.environ.get('Q1_MOE_W4_FP8_BACK','-1')),type=int,help='Back FP8 MoE edge layers (-1=mirror front; overridden by Q1_MOE_W4_FP8_LAST)')
 ap.add_argument('--kv-pool-gib',default=8.0,type=float)
 ap.add_argument('--gpu-offset',default=0,type=int,help='Local CUDA device offset (e.g. 0 or 4 for 2xTP4 without touching CUDA_VISIBLE_DEVICES)')
 ap.add_argument('--early-stop-boxed',action=argparse.BooleanOptionalAction,default=os.environ.get('Q1_EARLY_STOP_BOXED','0')=='1')
 ap.add_argument('--lora-dir',default=os.environ.get('Q1_LORA_DIR',''),help='Optional LoRA adapter dir to merge into BF16 weights before FP8 quant')
 ap.add_argument('--lora-scale',default=float(os.environ.get('Q1_LORA_SCALE','1.0')),type=float,help='Serving multiplier applied to merged LoRA delta')
 args=ap.parse_args()
 t_init0=time.perf_counter()
 rank=int(os.environ.get('RANK','0'))
 world=int(os.environ.get('WORLD_SIZE','1'))
 local_rank=int(os.environ.get('LOCAL_RANK','0'))
 dev_idx=local_rank+int(args.gpu_offset)
 torch.cuda.set_device(dev_idx)
 device=torch.device('cuda',dev_idx)
 server=None
 api_key=args.api_key or None
 if rank==0:
  server=Q1HTTPServer((args.host,args.port),max_context=args.max_context,api_key=api_key)
  threading.Thread(target=server.serve_forever,kwargs={'poll_interval':0.1},daemon=True).start()
  print(f'[SERVER] Bound {args.host}:{args.port} (initializing, /health -> 503)...',flush=True)
 backend=os.environ.get('Q1_DIST_BACKEND','gloo')
 dist.init_process_group(backend=backend,timeout=DIST_TIMEOUT)
 _bind_numa_cpus(rank,world)
 tok=IQuestTokenizer(args.model)
 if server is not None:
  server.tokenizer=tok
 think_cap=int(os.environ.get('Q1_THINK_CAP','0'))
 total_cap=int(os.environ.get('Q1_MAX_TOKENS_CAP','0'))
 limits=(think_cap,total_cap,tuple(tok.encode('</think>')))
 ranks=[None]*world
 dist.all_gather_object(ranks,limits)
 if any((x!=limits for x in ranks)):
  raise ValueError('Different generation limits or tokenizers across ranks')
 if think_cap and(not(2<=think_cap<=total_cap and len(limits[2])==1)):
  raise ValueError('Q1_THINK_CAP needs a single-token end marker and 2 <= think cap <= Q1_MAX_TOKENS_CAP')
 use_w4=not args.no_moe_w4
 use_ep=bool(args.moe_ep)
 model=load_iquest_q1_fp8(args.model,tp_rank=rank,tp_size=world,device=device,max_seq_len=args.max_context,moe_ep=use_ep,moe_w4=use_w4,moe_w4_hybrid=use_w4 and use_ep,moe_w4_fp8_edges=args.moe_w4_fp8_edges,moe_w4_fp8_back=args.moe_w4_fp8_back,lora_dir=args.lora_dir or None,lora_scale=args.lora_scale)
 mtp_model=None
 mtp_dir=args.mtp if args.mtp else os.path.join(args.model,'mtp')
 if not args.no_mtp and os.path.isdir(mtp_dir):
  mtp_model=load_iquest_q1_mtp_fp8(args.model,tp_rank=rank,tp_size=world,device=device,max_seq_len=args.max_context,comm=model.comm,use_bf16=os.environ.get('Q1_MTP_FP8','1')=='0',mtp_dir=mtp_dir,shared_embed_tokens=model.embed_tokens,shared_lm_head_w=model.lm_head_w if os.environ.get('Q1_MTP_SHARE_LM_HEAD','1')!='0'else None)
 elif rank==0 and(not args.no_mtp):
  print(f'[SERVER WARN] Official MTP dir not found at {mtp_dir}; running without MTP.',flush=True)
 if os.environ.get('Q1_EAGLE2_TREE','0')=='1'and args.max_batch_size==1 and(mtp_model is not None)and(not args.no_cudagraph):
  from q1_engine.eagle2_tree import Eagle2TreeEngineB1,serve_loop_eagle2
  e_q,e_s,e_as=(int(os.environ.get('Q1_EAGLE2_Q','7')),int(os.environ.get('Q1_EAGLE2_STEPS','5')),os.environ.get('Q1_ASYNC_TREE','1')!='0')
  engine=Eagle2TreeEngineB1(model=model,mtp=mtp_model,tok=tok,Q=e_q,n_draft_steps=e_s,include_r2_d3=os.environ.get('Q1_EAGLE2_R2D3','0')=='1',max_seq_len=args.max_context,kv_pool_gib=args.kv_pool_gib,async_pipeline=e_as)
  warm_prompt='<|iquest_user|>What is one plus one?\n\nPut your final answer as a single integer in \\boxed{}.<|iquest_end|><|iquest_assistant|><think>'
  engine.generate_one(tok.encode(warm_prompt),max_new_tokens=8)
  torch.cuda.synchronize(device)
  dist.barrier()
  init_s=time.perf_counter()-t_init0
  if rank==0:
   assert server is not None
   with server.lock:
    server.ready=True
   print(f'[SERVER READY v34+EAGLE2] {args.host}:{args.port} | TP={world} gpu_offset={args.gpu_offset} init+warmup={init_s:.2f}s | Q={e_q} steps={e_s} async={e_as} early_stop_boxed={args.early_stop_boxed}',flush=True)
  try:
   serve_loop_eagle2(engine=engine,server=server,rank=rank,world_size=world,max_context=args.max_context,early_stop_boxed=args.early_stop_boxed,think_cap=think_cap,boxed_re=_BOXED_INT_RE,rbrace_ids=_build_rbrace_token_ids(tok),rep_fn=_check_repetition_loop,finalizer_cls=_Rank0Finalizer,idle_hb_s=IDLE_HEARTBEAT_SECONDS)
  finally:
   if server is not None:
    server.shutdown()
    server.server_close()
   if dist.is_initialized():
    dist.destroy_process_group()
  return
 buckets=[b for b in(1,2,3,4)if b<=args.max_batch_size]
 if args.max_batch_size not in buckets:
  buckets.append(args.max_batch_size)
 engine=Q1OfflineEngine(model=model,tokenizer=tok,mtp_model=mtp_model,num_spec_tokens=args.num_spec_tokens,adaptive_k=True,max_batch_size=args.max_batch_size,max_seq_len=args.max_context,use_cuda_graph=not args.no_cudagraph,graph_buckets=buckets,kv_pool_gib=args.kv_pool_gib,use_suffix_spec=not args.no_suffix_spec)
 warm_prompt='<|iquest_user|>What is one plus one?\n\nPut your final answer as a single integer in \\boxed{}.<|iquest_end|><|iquest_assistant|><think>'
 _,_=engine.generate_batch([warm_prompt],max_new_tokens=8,sort_lpt=False,log_interval_s=9999.0)
 torch.cuda.synchronize(device)
 dist.barrier()
 init_s=time.perf_counter()-t_init0
 if rank==0:
  assert server is not None
  with server.lock:
   server.ready=True
  tp_obj=getattr(engine,'tree_preset',None)
  tree_tag=tp_obj.name if tp_obj is not None else'off'
  mtp_w4=bool(mtp_model is not None and mtp_model.moe is not None and(mtp_model.moe.w13_w4_tp is not None))
  print(f'[SERVER READY v33] {args.host}:{args.port} | TP={world} gpu_offset={args.gpu_offset} init+warmup={init_s:.2f}s | B_max={args.max_batch_size} L_max={args.max_context} MTP={mtp_model is not None}(w4={mtp_w4},tree={tree_tag},aux_ov={getattr(engine,'aux_overlap',False)},async={getattr(engine,'async_step',False)}) W4={use_w4} EP={use_ep} early_stop_boxed={args.early_stop_boxed}',flush=True)
 try:
  serve_loop(engine=engine,server=server,rank=rank,world_size=world,max_batch_size=args.max_batch_size,max_context=args.max_context,early_stop_boxed=args.early_stop_boxed,think_cap=think_cap)
 finally:
  if server is not None:
   server.shutdown()
   server.server_close()
  if dist.is_initialized():
   dist.destroy_process_group()
if __name__=='__main__':
 main()
