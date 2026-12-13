from __future__ import annotations
import fcntl,importlib.util,os,shutil,sys,tempfile
import torch
import torch.distributed as dist
from torch.utils.cpp_extension import load as load_cpp_ext
_PKG_DIR=os.path.dirname(os.path.abspath(__file__))
_CSRC_DIR=os.path.join(_PKG_DIR,'csrc')
_LOADED_CACHE={}
def _abi_tag():
 ver=torch.__version__.replace('+','_')
 return f'torch{ver}_py{sys.version_info.major}{sys.version_info.minor}'
def get_local_ext_build_dir():
 return os.path.join(_PKG_DIR,'_ext_build',_abi_tag())
def _dir_writable(p):
 try:
  os.makedirs(p,exist_ok=True)
  return os.access(p,os.W_OK|os.X_OK)
 except OSError:
  return False
def _fallback_ext_build_dir():
 return os.path.join(tempfile.gettempdir(),f'q1_ext_build_{(os.getuid()if hasattr(os,'getuid')else 0)}',_abi_tag())
def get_ext_build_dir():
 env_dir=os.environ.get('Q1_EXT_BUILD_DIR','').strip()
 if env_dir:
  return env_dir
 if os.path.isdir('/opt/q1_engine_ext'):
  return'/opt/q1_engine_ext'
 ld=get_local_ext_build_dir()
 return ld if _dir_writable(ld)else _fallback_ext_build_dir()
def _newest_src_mtime(src_path):
 mtime=os.path.getmtime(src_path)
 try:
  for fn in os.listdir(_CSRC_DIR):
   if fn.endswith(('.cuh','.h')):
    mtime=max(mtime,os.path.getmtime(os.path.join(_CSRC_DIR,fn)))
 except OSError:
  pdl_hdr=os.path.join(_CSRC_DIR,'pdl_utils.cuh')
  if os.path.exists(pdl_hdr):
   mtime=max(mtime,os.path.getmtime(pdl_hdr))
 return mtime
def _load_so_direct(name,so_path):
 spec=importlib.util.spec_from_file_location(name,so_path)
 if spec is None or spec.loader is None:
  raise ImportError(f'Failed to create module spec for {name} at {so_path}')
 mod=importlib.util.module_from_spec(spec)
 sys.modules[name]=mod
 spec.loader.exec_module(mod)
 return mod
def _compile_single(name,src_path,build_dir,extra_cuda_cflags,extra_ldflags=None,verbose=False,force=False,skip_mtime=False):
 os.environ['TORCH_CUDA_ARCH_LIST']='9.0a'
 os.makedirs(build_dir,exist_ok=True)
 target_so=os.path.join(build_dir,f'{name}.so')
 with open(os.path.join(build_dir,f'.{name}.build.lock'),'a+')as lf:
  fcntl.flock(lf.fileno(),fcntl.LOCK_EX)
  if not force and os.path.exists(target_so)and(skip_mtime or os.path.getmtime(target_so)>=_newest_src_mtime(src_path)):
   try:
    return _load_so_direct(name,target_so)
   except(ImportError,OSError):
    pass
  ninja_dir=os.path.join(build_dir,'_ninja',name)
  os.makedirs(ninja_dir,exist_ok=True)
  kwargs=dict(name=name,sources=[src_path],build_directory=ninja_dir,extra_cuda_cflags=list(extra_cuda_cflags),verbose=verbose)
  if extra_ldflags:
   kwargs['extra_ldflags']=list(extra_ldflags)
  mod=load_cpp_ext(**kwargs)
  built_so=os.path.join(ninja_dir,f'{name}.so')
  if os.path.exists(built_so):
   tmp_so=f'{target_so}.tmp.{os.getpid()}'
   try:
    shutil.copy2(built_so,tmp_so)
    os.replace(tmp_so,target_so)
   except BaseException:
    try:
     os.unlink(tmp_so)
    except OSError:
     pass
    raise
  return mod
def load_q1_ext(name,src_filename,extra_cuda_cflags,extra_ldflags=None,tp_rank=None,force_rebuild=False,verbose=False):
 if not force_rebuild and name in _LOADED_CACHE:
  return _LOADED_CACHE[name]
 src_path=os.path.join(_CSRC_DIR,src_filename)
 build_dir=get_ext_build_dir()
 so_path=os.path.join(build_dir,f'{name}.so')
 force=force_rebuild or os.environ.get('Q1_FORCE_REBUILD_EXT','0')=='1'
 skip_mtime=os.environ.get('Q1_TRUST_PREBUILT_EXT','0')=='1'
 if not force and os.path.exists(so_path)and(skip_mtime or os.path.getmtime(so_path)>=_newest_src_mtime(src_path)):
  try:
   mod=_load_so_direct(name,so_path)
   _LOADED_CACHE[name]=mod
   return mod
  except(ImportError,OSError):
   if build_dir=='/opt/q1_engine_ext'and(not os.environ.get('Q1_EXT_BUILD_DIR','').strip()):
    ld=get_local_ext_build_dir()
    build_dir=ld if _dir_writable(ld)else _fallback_ext_build_dir()
    so_path=os.path.join(build_dir,f'{name}.so')
    if os.path.exists(so_path)and(skip_mtime or os.path.getmtime(so_path)>=_newest_src_mtime(src_path)):
     try:
      mod=_load_so_direct(name,so_path)
      _LOADED_CACHE[name]=mod
      return mod
     except(ImportError,OSError):
      pass
 if not _dir_writable(build_dir):
  build_dir=_fallback_ext_build_dir()
  os.makedirs(build_dir,exist_ok=True)
  so_path=os.path.join(build_dir,f'{name}.so')
 rank=(dist.get_rank()if dist.is_initialized()else 0)if tp_rank is None else tp_rank
 if rank==0:
  mod=_compile_single(name=name,src_path=src_path,build_dir=build_dir,extra_cuda_cflags=extra_cuda_cflags,extra_ldflags=extra_ldflags,verbose=verbose,force=force,skip_mtime=skip_mtime)
 if dist.is_initialized():
  dist.barrier()
 if rank!=0:
  mod=_load_so_direct(name,so_path)
 _LOADED_CACHE[name]=mod
 return mod
