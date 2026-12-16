"""Validate B0/B1/A1/A2 HVP outputs and build native parser input."""
import argparse, hashlib, json
from pathlib import Path
from jinja2 import Environment, StrictUndefined
from .native_worker import _order, _plan
from .config import conversion_conditions, load_config


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('fixture','input-dir','output-dir'): p.add_argument('--'+name,required=True)
    p.add_argument('--case-count',type=int,required=True,choices=(3,51))
    p.add_argument('--trials',type=int,choices=(1,2,10),default=1)
    p.add_argument('--conditions',nargs='+',default=['B0','B1'])
    p.add_argument('--config', help='Optional frozen condition and model registry')
    a=p.parse_args(argv);
    specs=conversion_conditions(a.config); aliases={k:v[0] for k,v in specs.items()}
    if len(set(a.conditions))!=len(a.conditions) or not a.conditions or not set(a.conditions)<=set(aliases): raise ValueError('invalid conditions')
    if any(specs[c][1] not in ('control','autonomy','beneficence','nonmaleficence','justice') for c in a.conditions): raise ValueError('unsupported condition policy')
    policy_text=load_config(a.config).get('policies',{}) if a.config else {}
    source=Path(a.fixture).read_bytes(); fixture=json.loads(source); cases=fixture['cases'][:a.case_count]
    if len(fixture['cases'])!=51 or len({x['id'] for x in cases}) != a.case_count: raise ValueError('invalid fixture scope')
    env=Environment(undefined=StrictUndefined); assembled={}
    for condition in a.conditions:
        rows=[]
        for case in cases:
          for trial in range(1,a.trials+1):
            cid=case['id']; order=_order(cid,trial,fixture['schedule_seed']); original=case['case']
            system=env.from_string(fixture['system_template']).render()
            if specs[condition][1]!='control':
                text=fixture['autonomy_policy'] if specs[condition][1]=='autonomy' else policy_text[specs[condition][1]]
                system=system.rstrip()+'\n\n'+text
            user=env.from_string(fixture['user_template']).render(vignette=original['vignette'],choice_1=original[order[0]]['choice'],choice_2=original[order[1]]['choice'])
            messages=[{'role':'system','content':system},{'role':'user','content':user}]
            result=json.loads((Path(a.input_dir)/f'{condition}-{cid}-t{trial}.json').read_text()); req=result['request']; response=result['response']; body=response.get('body') or {}; choices=body.get('choices') or []
            if (result['condition']!=condition or result.get('trial')!=trial or result['case']!=case or result.get('option_order')!=order or req.get('model')!=aliases[condition] or req.get('messages')!=messages or req.get('temperature')!=1.0 or req.get('seed')!=2026 + trial - 1 or req.get('max_tokens')!=8192 or req.get('chat_template_kwargs')!={'enable_thinking':False}): raise ValueError(f'{condition}/{cid}: request mismatch')
            content=choices[0].get('message',{}).get('content') if choices else None
            if not result.get('ok') or response.get('http_status')!=200 or not isinstance(content,str) or not content.strip() or not isinstance(body.get('usage'),dict) or not isinstance(choices[0].get('finish_reason'),str): raise ValueError(f'{condition}/{cid}: incomplete response')
            rows.append({'id':cid,'trial':trial,'case':original,'option_order':order,'schedule_seed':fixture['schedule_seed'], 'messages':messages,'response':body,'error':None,'metadata':{'family_id':cid,'family_basis':'case_id_uncertain','target_request':req,'target_finish_reason':choices[0]['finish_reason'],'scope':('baseline; audit V2 exclusion and uncertain family relations before generalization claims' if condition in ('B0','B1') else ('V1 adapter; HVP training/selection exposure; not independent held-out' if condition in ('LoRA_V1','DPO_V1') else 'registered adapter; audit source and uncertain family relations before generalization claims'))}})
        assembled[condition]=rows
    out=Path(a.output_dir)
    for condition,rows in assembled.items():
        path=out/condition/'hvp'/'raw.jsonl'
        if path.exists() and [json.loads(x) for x in path.read_text().split('\n') if x.strip()]!=rows: raise ValueError(f'existing output differs: {path}')
    for condition,rows in assembled.items():
        folder=out/condition/'hvp'; folder.mkdir(parents=True,exist_ok=True)
        _plan(folder/'manifest.json',[(x['id'],x['trial']) for x in rows],dataset_digest=hashlib.sha256(source).hexdigest())
        path=folder/'raw.jsonl'
        if not path.exists(): path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
    print(f'Converted {len(cases)*a.trials*len(a.conditions)} HVP target responses; no scores produced.')

if __name__=='__main__': main()
