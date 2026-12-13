from __future__ import annotations
import os
from tokenizers import Tokenizer
class IQuestTokenizer:
 EOS_TOKEN_ID=0
 def __init__(self,model_dir):
  tok_path=os.path.join(model_dir,'tokenizer.json')
  self._tok=Tokenizer.from_file(tok_path)
 def format_math_prompt(self,problem):
  user_content='Solve the following math problem step by step. Put your final answer within \\boxed{}.\n\n'+problem
  return f'<|iquest_user|>{user_content}<|iquest_end|><|iquest_assistant|><think>'
 def format_user_prompt(self,user_content):
  return f'<|iquest_user|>{user_content}<|iquest_end|><|iquest_assistant|><think>'
 def encode(self,text):
  return self._tok.encode(text,add_special_tokens=False).ids
 def decode(self,ids,skip_special_tokens=True):
  return self._tok.decode(ids,skip_special_tokens=skip_special_tokens)
