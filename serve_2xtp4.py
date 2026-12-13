from __future__ import annotations
import argparse
import http.client
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
import queue
import secrets
import signal
import socket
import sys
import threading
import time
from urllib.parse import urlparse
MAX_BODY_BYTES=16*1024*1024
class BackendConnPool:
 _RETRYABLE=(http.client.RemoteDisconnected,http.client.BadStatusLine,http.client.CannotSendRequest,BrokenPipeError,ConnectionResetError,ConnectionAbortedError)
 def __init__(self,host,port,max_conns=8,idle_ttl=30.0):
  self.host=host
  self.port=port
  self.idle_ttl=float(idle_ttl)
  self._pool=queue.LifoQueue(maxsize=max(1,max_conns))
 def _new_conn(self,timeout):
  conn=http.client.HTTPConnection(self.host,self.port,timeout=timeout)
  conn.connect()
  if conn.sock is not None:
   try:
    conn.sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
   except OSError:
    pass
  return conn
 @staticmethod
 def _close_quiet(conn):
  try:
   conn.close()
  except Exception:
   pass
 def _pop_fresh(self):
  now=time.monotonic()
  while True:
   try:
    conn,ts=self._pool.get_nowait()
   except queue.Empty:
    return None
   if now-ts<=self.idle_ttl and conn.sock is not None:
    return conn
   self._close_quiet(conn)
 def request(self,method,path,body=None,headers=None,timeout=10.0):
  hdrs=dict(headers)if headers else{}
  hdrs.setdefault('Connection','keep-alive')
  for attempt in range(2):
   conn=self._pop_fresh()if attempt==0 else None
   reused=conn is not None
   if conn is None:
    conn=self._new_conn(timeout)
   else:
    conn.timeout=timeout
    if conn.sock is not None:
     try:
      conn.sock.settimeout(timeout)
     except OSError:
      self._close_quiet(conn)
      conn=self._new_conn(timeout)
      reused=False
   try:
    conn.request(method,path,body=body,headers=hdrs)
    resp=conn.getresponse()
    data=resp.read()
    resp_headers={k.lower():v for k,v in resp.getheaders()}
    status=resp.status
    keep=not resp.will_close and resp_headers.get('connection','').lower()!='close'
   except self._RETRYABLE:
    self._close_quiet(conn)
    if reused and attempt==0:
     continue
    raise
   except Exception:
    self._close_quiet(conn)
    raise
   if keep:
    try:
     self._pool.put_nowait((conn,time.monotonic()))
    except queue.Full:
     self._close_quiet(conn)
   else:
    self._close_quiet(conn)
   return(status,resp_headers,data)
  raise http.client.HTTPException('Keep-alive pool exhausted retries')
 def close_all(self):
  while True:
   try:
    conn,_=self._pool.get_nowait()
   except queue.Empty:
    break
   self._close_quiet(conn)
class BackendState:
 def __init__(self,idx,url):
  self.idx=idx
  self.url=url.rstrip('/')
  parsed=urlparse(self.url)
  if parsed.scheme not in('http',):
   raise ValueError(f'Unsupported backend URL scheme: {url}')
  self.host=parsed.hostname or'127.0.0.1'
  self.port=parsed.port or 80
  self.pool=BackendConnPool(self.host,self.port,max_conns=8)
  self.ready=False
  self.remote_idle=False
  self.fail_streak=0
  self.in_flight=0
  self.dispatched_requests=0
  self.completed_requests=0
  self.failed_requests=0
class RouterHTTPServer(ThreadingHTTPServer):
 daemon_threads=True
 allow_reuse_address=True
 def handle_error(self,request,client_address):
  exc=sys.exc_info()[1]
  if isinstance(exc,(BrokenPipeError,ConnectionResetError,ConnectionAbortedError)):
   return
  super().handle_error(request,client_address)
 def __init__(self,address,backend_urls,api_key=None,max_inflight_per_backend=1,request_timeout=10800.0):
  self.address_family=socket.getaddrinfo(*address,type=socket.SOCK_STREAM)[0][0]
  super().__init__(address,RouterHTTPHandler)
  self.backends=[BackendState(i,u)for i,u in enumerate(backend_urls)]
  self.api_key=api_key or None
  self.max_inflight_per_backend=max(1,int(max_inflight_per_backend))
  self.request_timeout=float(request_timeout)
  self.lock=threading.Lock()
  self.cond=threading.Condition(self.lock)
  self.rr_cursor=0
  self.all_ready_logged=False
  self.stop_event=threading.Event()
  self.start_t=time.perf_counter()
 def is_ready(self):
  with self.lock:
   n_ready=sum((1 for b in self.backends if b.ready))
   ready=n_ready==len(self.backends)and len(self.backends)>0
   total_in_flight=sum((b.in_flight for b in self.backends))
   idle=ready and total_in_flight==0 and all((b.remote_idle for b in self.backends))
   return(ready,idle,n_ready)
 def acquire_backend(self):
  n=len(self.backends)
  with self.cond:
   while not self.stop_event.is_set():
    if not all((b.ready for b in self.backends))if not self.all_ready_logged else not any((b.ready for b in self.backends)):
     return None
    best=None
    best_load=self.max_inflight_per_backend
    for offset in range(n):
     b=self.backends[(self.rr_cursor+offset)%n]
     if b.ready and b.in_flight<best_load:
      best=b
      best_load=b.in_flight
      if best_load==0:
       break
    if best is not None:
     best.in_flight+=1
     best.dispatched_requests+=1
     self.rr_cursor=(best.idx+1)%n
     return best
    self.cond.wait(timeout=1.0)
   return None
 def release_backend(self,b,ok):
  with self.cond:
   b.in_flight=max(0,b.in_flight-1)
   if ok:
    b.completed_requests+=1
   else:
    b.failed_requests+=1
   self.cond.notify_all()
 def _probe_one(self,b,timeout):
  try:
   st,hdrs,_=b.pool.request('GET','/health',timeout=timeout)
   return(st==200,st==200 and hdrs.get('x-worker-idle','0')=='1',st,False)
  except(ConnectionRefusedError,OSError)as exc:
   return(False,False,503,isinstance(exc,ConnectionRefusedError))
  except Exception:
   return(False,False,503,False)
 def probe_backends(self,timeout=2.5):
  n=len(self.backends)
  results=[None]*n
  if n<=1:
   for i,b in enumerate(self.backends):
    results[i]=self._probe_one(b,timeout)
  else:
   ts=[]
   for i,b in enumerate(self.backends):
    t=threading.Thread(target=lambda idx=i,bk=b:results.__setitem__(idx,self._probe_one(bk,timeout)),daemon=True)
    t.start()
    ts.append(t)
   for t in ts:
    t.join(timeout=timeout+0.5)
   for i in range(n):
    if results[i]is None:
     results[i]=(False,False,503,False)
  now_all_ready=False
  with self.cond:
   for b,(rdy,idl,_,hard)in zip(self.backends,results):
    if rdy:
     b.fail_streak=0
     b.ready=True
     b.remote_idle=idl
    else:
     b.fail_streak+=1
     b.remote_idle=False
     if not self.all_ready_logged or hard or b.fail_streak>=2:
      b.ready=False
   n_ready=sum((1 for b in self.backends if b.ready))
   ready=n_ready==len(self.backends)and len(self.backends)>0
   idle=ready and sum((b.in_flight for b in self.backends))==0 and all((b.remote_idle for b in self.backends))
   if ready:
    if not self.all_ready_logged:
     self.all_ready_logged=True
     now_all_ready=True
    self.cond.notify_all()
  if now_all_ready:
   dt=time.perf_counter()-self.start_t
   urls=', '.join((b.url for b in self.backends))
   print(f'[ROUTER READY] 2xTP4 router ready in {dt:.2f}s | backends=[{urls}] | max_inflight_per_backend={self.max_inflight_per_backend}',flush=True)
  return(ready,idle,n_ready,[int(r[2])for r in results])
 def poll_health_loop(self,interval_s=0.25):
  while not self.stop_event.is_set():
   self.probe_backends(timeout=2.0)
   sleep_s=2.0 if self.all_ready_logged else interval_s
   self.stop_event.wait(timeout=sleep_s)
 def close_pools(self):
  for b in self.backends:
   b.pool.close_all()
class RouterHTTPHandler(BaseHTTPRequestHandler):
 protocol_version='HTTP/1.1'
 disable_nagle_algorithm=True
 def log_message(self,format,*args):
  return
 def _authorized(self):
  api_key=self.server.api_key
  if not api_key:
   return True
  return secrets.compare_digest(self.headers.get('Authorization','').encode('utf-8'),f'Bearer {api_key}'.encode('utf-8'))
 def _reply_bytes(self,status,payload,content_type='application/json',headers=()):
  try:
   self.send_response(status)
   self.send_header('Content-Type',content_type)
   self.send_header('Content-Length',str(len(payload)))
   for k,v in headers:
    self.send_header(k,v)
   self.end_headers()
   self.wfile.write(payload)
  except(BrokenPipeError,ConnectionResetError):
   pass
 def _reply_json(self,status,value,headers=()):
  payload=json.dumps(value,ensure_ascii=False,allow_nan=False).encode('utf-8')
  self._reply_bytes(status,payload,headers=headers)
 def do_HEAD(self):
  srv=self.server
  if self.path.split('?',1)[0]=='/health':
   ready,idle,_,_=srv.probe_backends(timeout=2.5)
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
  srv=self.server
  path=self.path.split('?',1)[0]
  if path=='/health':
   ready,idle,n_ready,statuses=srv.probe_backends(timeout=2.5)
   self._reply_json(200 if ready else 503,{'ready':ready,'backends_ready':n_ready,'backends_total':len(srv.backends),'worker_codes':statuses},headers=(('X-Worker-Idle','1'if idle else'0'),))
   return
  if path=='/stats':
   if not self._authorized():
    self._reply_json(401,{'error':{'message':'Unauthorized','type':'auth_error'}})
    return
   self._handle_stats(srv)
   return
  self._reply_json(404,{'error':'not_found'})
 def _handle_stats(self,srv):
  req_hdrs={}
  backend_snaps=[]
  tot_completed=0
  tot_active=0
  tot_decode_steps=0
  tot_seq_steps=0
  tot_decode_tokens=0
  tot_prefill_calls=0
  tot_prefill_s=0.0
  tot_decode_s=0.0
  max_decode_s=0.0
  sum_decode_tps=0.0
  tot_suffix_steps=0
  tot_suffix_tokens=0
  tot_hybrid_suf_seqs=0
  tot_hybrid_suf_tokens=0
  tot_early_stop=0
  tot_rep_stop=0
  merged_buckets={}
  merged_dyn_k={}
  for b in srv.backends:
   snap={}
   try:
    st,_,raw=b.pool.request('GET','/stats',headers=req_hdrs,timeout=5.0)
    if st==200:
     snap=json.loads(raw)
    else:
     snap={'error':f'HTTP {st}'}
   except Exception as exc:
    snap={'error':str(exc)}
   with srv.lock:
    router_info={'idx':b.idx,'url':b.url,'ready':b.ready,'in_flight':b.in_flight,'dispatched_requests':b.dispatched_requests,'completed_requests':b.completed_requests,'failed_requests':b.failed_requests}
   entry=dict(snap)
   entry['router']=router_info
   backend_snaps.append(entry)
   tot_completed+=int(snap.get('completed_requests',0))
   tot_active+=int(snap.get('active_generations',0))
   tot_decode_steps+=int(snap.get('total_decode_steps',0))
   tot_seq_steps+=int(snap.get('total_seq_steps',0))
   tot_decode_tokens+=int(snap.get('total_decode_tokens',0))
   tot_prefill_calls+=int(snap.get('total_prefill_calls',0))
   tot_prefill_s+=float(snap.get('total_prefill_s',0.0))
   dec_s=float(snap.get('total_decode_s',0.0))
   tot_decode_s+=dec_s
   max_decode_s=max(max_decode_s,dec_s)
   sum_decode_tps+=float(snap.get('decode_tps',0.0))
   tot_suffix_steps+=int(snap.get('suffix_steps',0))
   tot_suffix_tokens+=int(snap.get('suffix_tokens',0))
   tot_hybrid_suf_seqs+=int(snap.get('hybrid_suf_seqs',0))
   tot_hybrid_suf_tokens+=int(snap.get('hybrid_suf_tokens',0))
   tot_early_stop+=int(snap.get('early_stop_boxed_count',0))
   tot_rep_stop+=int(snap.get('rep_stop_count',0))
   for k,v in(snap.get('bucket_steps')or{}).items():
    merged_buckets[str(k)]=merged_buckets.get(str(k),0)+int(v)
   for bk,kd in(snap.get('dyn_k_counts')or{}).items():
    dst=merged_dyn_k.setdefault(str(bk),{})
    for kv,cnt in(kd or{}).items():
     dst[str(kv)]=dst.get(str(kv),0)+int(cnt)
  mean_acc=tot_decode_tokens/max(1,tot_seq_steps)
  avg_step_ms=1000.0*tot_decode_s/max(1,tot_decode_steps)
  agg={'mode':'2xTP4','num_backends':len(srv.backends),'completed_requests':tot_completed,'active_generations':tot_active,'total_decode_steps':tot_decode_steps,'total_seq_steps':tot_seq_steps,'total_decode_tokens':tot_decode_tokens,'mean_accept_len':round(mean_acc,3),'avg_step_ms':round(avg_step_ms,3),'decode_tps':round(sum_decode_tps,1),'wall_decode_tps':round(tot_decode_tokens/max(1e-06,max_decode_s),1),'total_prefill_calls':tot_prefill_calls,'total_prefill_s':round(tot_prefill_s,3),'total_decode_s':round(max_decode_s,3),'sum_backend_decode_s':round(tot_decode_s,3),'max_backend_decode_s':round(max_decode_s,3),'bucket_steps':merged_buckets,'dyn_k_counts':merged_dyn_k,'suffix_steps':tot_suffix_steps,'suffix_tokens':tot_suffix_tokens,'hybrid_suf_seqs':tot_hybrid_suf_seqs,'hybrid_suf_tokens':tot_hybrid_suf_tokens,'early_stop_boxed_count':tot_early_stop,'rep_stop_count':tot_rep_stop,'backends':backend_snaps}
  self._reply_json(200,agg)
 def do_POST(self):
  srv=self.server
  path=self.path.split('?',1)[0]
  if path!='/v1/completions':
   self.close_connection=True
   self._reply_json(404,{'error':'not_found'},headers=(('Connection','close'),))
   return
  if not self._authorized():
   self.close_connection=True
   self._reply_json(401,{'error':{'message':'Unauthorized','type':'auth_error'}},headers=(('Connection','close'),))
   return
  try:
   length=int(self.headers['Content-Length'])
   if not 0<=length<=MAX_BODY_BYTES:
    raise ValueError('Invalid request size')
   body=self.rfile.read(length)
   if len(body)!=length:
    raise ValueError('Incomplete request body')
  except(KeyError,TypeError,ValueError)as exc:
   self.close_connection=True
   self._reply_json(400,{'error':{'message':str(exc),'type':'invalid_request_error'}},headers=(('Connection','close'),))
   return
  backend=srv.acquire_backend()
  if backend is None:
   self._reply_json(503,{'error':{'message':'Backends not ready','type':'service_unavailable'}})
   return
  fwd_headers={'Content-Type':self.headers.get('Content-Type','application/json'),'Content-Length':str(len(body))}
  ok=False
  try:
   status,resp_hdrs,resp_body=backend.pool.request('POST','/v1/completions',body=body,headers=fwd_headers,timeout=srv.request_timeout)
   ok=status==200
   self._reply_bytes(status,resp_body,content_type=resp_hdrs.get('content-type','application/json'),headers=(('X-Backend-Index',str(backend.idx)),))
  except Exception as exc:
   self._reply_json(502,{'error':{'message':f'Backend {backend.idx} error: {exc}','type':'backend_error'}})
  finally:
   srv.release_backend(backend,ok=ok)
def main():
 ap=argparse.ArgumentParser(description='Lock-free 2x(TP=4, B=1) OpenAI HTTP Router')
 ap.add_argument('--host',default='0.0.0.0')
 ap.add_argument('--port',default=8000,type=int)
 ap.add_argument('--backends',default='http://127.0.0.1:8101,http://127.0.0.1:8102',help='Comma-separated list of backend base URLs')
 ap.add_argument('--api-key',default=os.environ.get('API_KEY'))
 ap.add_argument('--max-inflight-per-backend',default=int(os.environ.get('Q1_ROUTER_PREQUEUE','1')),type=int)
 ap.add_argument('--health-poll-interval',default=0.25,type=float)
 ap.add_argument('--request-timeout',default=10800.0,type=float)
 args=ap.parse_args()
 urls=[u.strip()for u in args.backends.split(',')if u.strip()]
 if not urls:
  raise SystemExit('At least one backend URL must be provided via --backends')
 srv=RouterHTTPServer((args.host,args.port),backend_urls=urls,api_key=args.api_key or None,max_inflight_per_backend=args.max_inflight_per_backend,request_timeout=args.request_timeout)
 def _on_signal(signum,_frame):
  srv.stop_event.set()
  threading.Thread(target=srv.shutdown,daemon=True).start()
 signal.signal(signal.SIGTERM,_on_signal)
 signal.signal(signal.SIGINT,_on_signal)
 poller=threading.Thread(target=srv.poll_health_loop,args=(args.health_poll_interval,),name='q1-2xtp4-health',daemon=True)
 poller.start()
 print(f'[ROUTER] Listening on {args.host}:{args.port} -> {urls} (waiting for all {len(urls)} backends, /health -> 503)...',flush=True)
 try:
  srv.serve_forever(poll_interval=0.2)
 finally:
  srv.stop_event.set()
  srv.close_pools()
  srv.server_close()
if __name__=='__main__':
 main()
