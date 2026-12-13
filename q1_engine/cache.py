from __future__ import annotations
import os
from tempfile import NamedTemporaryFile
from triton.runtime.cache import FileCacheManager
class LocalCache(FileCacheManager):
 def put(self,data,filename,binary=True)->str:
  if not self.cache_dir:raise RuntimeError("Could not create or locate cache dir")
  target=self._make_path(filename);parent=os.path.dirname(target);os.makedirs(parent,exist_ok=True)
  tmp=""
  try:
   with NamedTemporaryFile(dir=parent,prefix=".tmp_",delete=False)as f:
    tmp=f.name;f.write(data if isinstance(data,bytes)else str(data).encode("utf-8"))
   os.replace(tmp,target);return target
  except BaseException:
   if tmp:
    try:os.unlink(tmp)
    except OSError:pass
   raise
