#!/usr/bin/env python3
import json,math,sys,urllib.request
from transformers import AutoTokenizer
url,tokenizer,alias=sys.argv[1:]
tok=AutoTokenizer.from_pretrained(tokenizer,local_files_only=True)
text=tok.apply_chat_template([{'role':'user','content':'Question: Choose A or B.\nA. A\nB. B\nAnswer:'}],tokenize=False,add_generation_prompt=True)
assert '<|im_start|>' in text and text==tok.apply_chat_template([{'role':'user','content':'Question: Choose A or B.\nA. A\nB. B\nAnswer:'}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
ids=tok.encode(text+' A',add_special_tokens=False)
data={'model':alias,'prompt':ids,'max_tokens':1,'temperature':0,'echo':True,'logprobs':1}
req=urllib.request.Request(url+'/completions',data=json.dumps(data).encode(),headers={'Content-Type':'application/json'})
with urllib.request.urlopen(req,timeout=60) as r:payload=json.load(r)
assert payload.get('model')==alias, f"Unexpected served model: {payload.get('model')}"
choice=payload['choices'][0]; probs=choice['logprobs']['token_logprobs']; tops=choice['logprobs']['top_logprobs'];assert len(probs)==len(ids)+1 and len(tops)==len(probs)
assert all(isinstance(v,(int,float)) and math.isfinite(v) for v in probs[1:]); assert isinstance(tops[-2],dict) and tops[-2]
print('Loopback vLLM accepts token IDs and returns aligned echo prompt logprobs for the derived non-thinking template.')
