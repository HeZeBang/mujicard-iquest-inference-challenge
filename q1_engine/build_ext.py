from __future__ import annotations
import argparse
import concurrent.futures
import os
import subprocess
import sys
import time
from.ext_loader import get_ext_build_dir,load_q1_ext
EXTENSIONS=[('q1_p2p_allreduce','p2p_allreduce.cu',['-O3','-gencode=arch=compute_90a,code=sm_90a','--use_fast_math'],['-lcuda'],True),('q1_fused_ops','q1_fused_ops.cu',['-O3','-gencode=arch=compute_90a,code=sm_90a'],['-lcuda'],True),('q1_small_m_fp8_gemm','small_m_fp8_gemm.cu',['-O3','-gencode=arch=compute_90a,code=sm_90a'],['-lcuda'],True),('q1_hopper_sink_attn','hopper_sink_attn.cu',['-O3','-gencode=arch=compute_90a,code=sm_90a'],['-lcuda'],True),('q1_wgmma_moe_w4a8_e2m1','wgmma_moe_w4a8.cu',['-O3','-gencode=arch=compute_90a,code=sm_90a','-DQ1_W4_E2M1=1'],['-lcuda'],True),('q1_wgmma_moe','wgmma_moe.cu',['-O3','-gencode=arch=compute_90a,code=sm_90a'],['-lcuda'],True),('q1_wgmma_int4_u4s8','wgmma_int4_u4s8.cu',['-O3','-gencode=arch=compute_90a,code=sm_90a','--use_fast_math'],[],True),('q1_tree_spec_ops_tp4','tree_spec_ops_tp4.cu',['-O3','-gencode=arch=compute_90a,code=sm_90a'],[],True),('q1_mtp_w4_cluster_gemv','mtp_w4_cluster_gemv.cu',['-O3','-gencode=arch=compute_90a,code=sm_90a','-DQ1_W4_E2M1=1'],['-lcuda'],True)]
EXT_BY_NAME={e[0]:e for e in EXTENSIONS}
def _build_one_in_subproc(name,build_dir,force,verbose):
 t0=time.perf_counter()
 env=os.environ.copy()
 for k in('LD_PRELOAD','http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
  env.pop(k,None)
 env['Q1_EXT_BUILD_DIR']=build_dir
 env['TORCH_CUDA_ARCH_LIST']='9.0a'
 env.setdefault('MAX_JOBS','2')
 pkg_parent=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
 prev_pp=env.get('PYTHONPATH','')
 env['PYTHONPATH']=f'{pkg_parent}:{prev_pp}'if prev_pp else pkg_parent
 if force:
  env['Q1_FORCE_REBUILD_EXT']='1'
 cmd=[sys.executable,'-m','q1_engine.build_ext','--only',name,'--build-dir',build_dir]
 if force:
  cmd.append('--force')
 if verbose:
  cmd.append('--verbose')
 proc=subprocess.run(cmd,env=env,capture_output=True,text=True)
 dt=time.perf_counter()-t0
 out=(proc.stdout+proc.stderr).strip()
 return(name,dt,proc.returncode,out)
def main(argv=None):
 ap=argparse.ArgumentParser(description='Build Q1 Hopper sm_90a CUDA extensions ahead of time.')
 ap.add_argument('--build-dir',default='',help='Output directory for .so extensions (default: auto)')
 ap.add_argument('--jobs','-j',type=int,default=4,help='Parallel nvcc build workers (default: 4)')
 ap.add_argument('--force',action='store_true',help='Force full rebuild even if .so is up to date')
 ap.add_argument('--active-only',action='store_true',help='Build only the 7 extensions used in v12 default path')
 ap.add_argument('--only',default='',help='Build a single extension by name (internal/debug use)')
 ap.add_argument('--verbose',action='store_true',help='Show full ninja/nvcc compiler logs')
 args=ap.parse_args(argv)
 if args.build_dir:
  os.environ['Q1_EXT_BUILD_DIR']=args.build_dir
 build_dir=get_ext_build_dir()
 try:
  os.makedirs(build_dir,exist_ok=True)
 except OSError:
  os.environ.pop('Q1_EXT_BUILD_DIR',None)
  build_dir=get_ext_build_dir()
  os.makedirs(build_dir,exist_ok=True)
 if args.only:
  if args.only not in EXT_BY_NAME:
   print(f'[BUILD_EXT] Unknown extension: {args.only}',file=sys.stderr)
   return 2
  name,src,cflags,ldflags,_=EXT_BY_NAME[args.only]
  load_q1_ext(name=name,src_filename=src,extra_cuda_cflags=cflags,extra_ldflags=ldflags or None,tp_rank=0,force_rebuild=args.force,verbose=args.verbose)
  return 0
 targets=[e for e in EXTENSIONS if not args.active_only or e[4]]
 print(f'[BUILD_EXT] Building {len(targets)} Hopper sm_90a extensions -> {build_dir} (jobs={args.jobs}, force={args.force})',flush=True)
 t_all=time.perf_counter()
 failures=0
 if args.jobs<=1:
  for name,src,cflags,ldflags,_ in targets:
   t0=time.perf_counter()
   load_q1_ext(name=name,src_filename=src,extra_cuda_cflags=cflags,extra_ldflags=ldflags or None,tp_rank=0,force_rebuild=args.force,verbose=args.verbose)
   print(f'  [OK] {name:22s} ({time.perf_counter()-t0:.2f}s)',flush=True)
 else:
  with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs)as pool:
   futs=[pool.submit(_build_one_in_subproc,e[0],build_dir,args.force,args.verbose)for e in targets]
   for fut in concurrent.futures.as_completed(futs):
    name,dt,rc,out=fut.result()
    if rc==0:
     print(f'  [OK] {name:22s} ({dt:.2f}s)',flush=True)
    else:
     failures+=1
     print(f'  [FAIL] {name} (rc={rc}, {dt:.2f}s):\n{out}',file=sys.stderr,flush=True)
 if failures:
  print(f'[BUILD_EXT] FAILED: {failures} extension(s) failed to build.',file=sys.stderr)
  return 1
 print(f'[BUILD_EXT] All {len(targets)} extensions ready in {time.perf_counter()-t_all:.2f}s -> {build_dir}',flush=True)
 return 0
if __name__=='__main__':
 raise SystemExit(main())
