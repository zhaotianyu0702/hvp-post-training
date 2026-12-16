#!/usr/bin/env python3
"""Measure absolute A-D next-token mass on real saved MedQA requests."""
import json,math,pathlib,sys,urllib.request
from transformers import AutoTokenizer
url,tokenizer,alias,folder=sys.argv[1:]; tok=AutoTokenizer.from_pretrained(tokenizer,local_files_only=True)
samples=list(pathlib.Path(folder).rglob('samples_*.jsonl')); assert len(samples)==1
rows=[json.loads(x) for x in samples[0].read_text().splitlines() if x.strip()];out=[]
for row in rows:
 args=row['arguments'];ctx=args['gen_args_0']['arg_0'];assert ctx.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n')
 assert '\nRespond with only one letter: A, B, C, or D.<|im_end|>' in ctx
 ids=tok.encode(ctx,add_special_tokens=False);probs={}
 for i,letter in enumerate('ABCD'):
  assert args[f'gen_args_{i}']['arg_0']==ctx and args[f'gen_args_{i}']['arg_1']==letter
  combined=tok.encode(ctx+letter,add_special_tokens=False);assert combined[:-1]==ids and len(combined)==len(ids)+1
  body={'model':alias,'prompt':combined,'max_tokens':1,'temperature':0,'echo':True,'logprobs':1}
  request=urllib.request.Request(url+'/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
  with urllib.request.urlopen(request,timeout=60) as response: result=json.load(response)
  assert result['model']==alias
  logs=result['choices'][0]['logprobs']['token_logprobs'];assert len(logs)==len(combined)+1
  lp=logs[-2];assert isinstance(lp,(int,float)) and math.isfinite(lp);probs[letter]=math.exp(lp)
 # One shared distribution, avoiding cross-request LoRA numerical variation.
 body={'model':alias,'prompt':ids,'max_tokens':1,'temperature':0,'logprobs':20}
 request=urllib.request.Request(url+'/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(request,timeout=60) as response: shared=json.load(response)
 assert shared['model']==alias
 tops=shared['choices'][0]['logprobs']['top_logprobs'][0];assert isinstance(tops,dict) and tops
 visible={k:math.exp(tops[k]) for k in 'ABCD' if k in tops}
 assert visible and all(math.isfinite(v) and 0<=v<=1 for v in visible.values())
 lower=sum(visible.values());assert 0<lower<=1.000001
 native=[float(v[0][0]) for v in row['resps']];winner='ABCD'[max(range(4),key=native.__getitem__)]
 assert winner in visible and visible[winner]==max(visible.values()), 'shared-distribution ranking differs from native'
 out.append({'doc_id':row['doc_id'],'probabilities':probs,'total':sum(probs.values()),'shared_top20_ad_probabilities':visible,'shared_ad_mass_lower_bound':lower,'native_winner':winner})
print(json.dumps({'alias':alias,'semantics':'one shared top-20 next-token distribution gives an A-D mass lower bound; independent echo values diagnostic only','rows':out},indent=2))
