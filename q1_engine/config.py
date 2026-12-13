from __future__ import annotations
import json
import os
from dataclasses import dataclass,field
from typing import List
@dataclass
class IQuestQ1Config:
 hidden_size:int=3072
 num_hidden_layers:int=88
 num_attention_heads:int=48
 num_key_value_heads:int=8
 head_dim:int=128
 rotary_dim:int=32
 rope_theta:float=1000000.0
 swa_rope_theta:float=10000.0
 sliding_window:int=4096
 max_position_embeddings:int=524288
 vocab_size:int=160000
 eos_token_id:int=0
 rms_norm_eps:float=1e-06
 first_layers_types:List[str]=field(default_factory=lambda:['full_attention'])
 hybrid_layers_types_block:List[str]=field(default_factory=lambda:['full_attention','sliding_attention','sliding_attention','sliding_attention'])
 num_hybrid_layers_block:int=21
 last_layers_types:List[str]=field(default_factory=lambda:['full_attention','full_attention','full_attention'])
 enable_sink_attention:bool=True
 mlp_only_layers:List[int]=field(default_factory=lambda:[0])
 dense_intermediate_size:int=12288
 num_experts:int=256
 num_experts_per_tok:int=8
 intermediate_size:int=1536
 moe_router_dtype:str='fp32'
 enable_lm_head_fp32:bool=True
 first_layer_attn_out_scale:float=1.0
 first_layer_ffn_out_scale:float=1.0
 attn_out_scale:float=1.0
 ffn_out_scale:float=0.53881590608
 logit_scale:float=1.0
 @classmethod
 def from_dir(cls,model_dir):
  with open(os.path.join(model_dir,'config.json'),'r')as f:
   raw=json.load(f)
  valid_fields={k for k in cls.__dataclass_fields__}
  filtered={k:v for k,v in raw.items()if k in valid_fields}
  return cls(**filtered)
 def layer_attention_type(self,layer_idx):
  n_first=len(self.first_layers_types)
  block_len=len(self.hybrid_layers_types_block)
  n_hybrid=block_len*self.num_hybrid_layers_block
  if layer_idx<n_first:
   return self.first_layers_types[layer_idx]
  if layer_idx<n_first+n_hybrid:
   return self.hybrid_layers_types_block[(layer_idx-n_first)%block_len]
  return self.last_layers_types[layer_idx-n_first-n_hybrid]
 def is_swa_layer(self,layer_idx):
  return self.layer_attention_type(layer_idx)=='sliding_attention'
 def sliding_window_for_layer(self,layer_idx):
  return self.sliding_window if self.is_swa_layer(layer_idx)else None
 def rope_theta_for_layer(self,layer_idx):
  return self.swa_rope_theta if self.is_swa_layer(layer_idx)else self.rope_theta
 def is_moe_layer(self,layer_idx):
  return layer_idx not in self.mlp_only_layers
 def attn_scale_for_layer(self,layer_idx):
  return self.first_layer_attn_out_scale if layer_idx==0 else self.attn_out_scale
 def ffn_scale_for_layer(self,layer_idx):
  return self.first_layer_ffn_out_scale if layer_idx==0 else self.ffn_out_scale
@dataclass
class IQuestQ1MTPConfig:
 hidden_size:int=3072
 vocab_size:int=160000
 sliding_window:int=512
 swa_rope_theta:float=10000.0
 num_draft_slots:int=7
 fp32_residual_connection:bool=True
 num_attention_heads:int=48
 num_key_value_heads:int=8
 head_dim:int=128
 rotary_dim:int=32
 num_experts:int=256
 num_experts_per_tok:int=8
 intermediate_size:int=1536
 rms_norm_eps:float=1e-06
 enable_lm_head_fp32:bool=True
 attn_out_scale:float=1.0
 ffn_out_scale:float=1.0
 @classmethod
 def from_dir(cls,mtp_dir):
  with open(os.path.join(mtp_dir,'config.json'),'r')as f:
   raw=json.load(f)
  tc=raw.get('target_config',{})
  return cls(hidden_size=raw.get('hidden_size',tc.get('hidden_size',3072)),vocab_size=raw.get('vocab_size',tc.get('vocab_size',160000)),sliding_window=raw.get('sliding_window',512),swa_rope_theta=raw.get('swa_rope_theta',10000.0),num_draft_slots=raw.get('num_draft_slots',7),fp32_residual_connection=raw.get('fp32_residual_connection',True),num_attention_heads=tc.get('num_attention_heads',48),num_key_value_heads=tc.get('num_key_value_heads',8),head_dim=tc.get('head_dim',128),rotary_dim=tc.get('rotary_dim',32),num_experts=tc.get('num_experts',256),num_experts_per_tok=tc.get('num_experts_per_tok',8),intermediate_size=tc.get('intermediate_size',1536),rms_norm_eps=tc.get('rms_norm_eps',1e-06),enable_lm_head_fp32=tc.get('enable_lm_head_fp32',True),attn_out_scale=tc.get('first_layer_attn_out_scale',1.0),ffn_out_scale=tc.get('first_layer_ffn_out_scale',1.0))
