from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
@dataclass(frozen=True)
class Eagle2Topology:
 n_draft_steps:int
 spine_max:int
 n_cand:int
 max_out:int
 parents:Tuple[int,...]
 depths:Tuple[int,...]
 branch_base:int
 include_r2_d3:bool=False
 def validate(self,q_len):
  assert 4<=self.n_draft_steps<=7,f'Unsupported n_draft_steps={self.n_draft_steps}'
  assert 6<=q_len<=10,f'Unsupported Q={q_len}'
  assert q_len<=self.n_cand<=32 and self.max_out==self.n_draft_steps+2<=12
  assert len(self.parents)==self.n_cand==len(self.depths)and self.parents[0]==-1 and(self.depths[0]==0)
  for c in range(1,self.n_cand):
   p=self.parents[c]
   assert 0<=p<c and self.depths[c]==self.depths[p]+1
def build_eagle2_topology(n_draft_steps,include_r2_d3=False):
 if n_draft_steps not in(4,5,6,7):
  raise ValueError(f'n_draft_steps must be in 4..7, got {n_draft_steps}')
 S=n_draft_steps
 b=S+1
 par=[-1]+list(range(S))+[0,0,1,1,b,b,2,b+4,b+2]
 dep=[0]+list(range(1,S+1))+[1,1,2,2,2,2,3,3,3]
 if include_r2_d3:
  par.append(3)
  dep.append(4)
 topo=Eagle2Topology(S,S,len(par),S+2,tuple(par),tuple(dep),b,include_r2_d3)
 topo.validate(min(10,len(par)))
 return topo
STAGE_C_PRESETS={'base_q7_d5':(7,5),'base_q8_d6':(8,6),'lora_q9_d6':(9,6),'lora_q9_d7':(9,7),'lora_q10_d6':(10,6),'lora_q10_d7':(10,7)}
