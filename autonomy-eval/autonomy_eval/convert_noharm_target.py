"""Validate B0/B1/A1/A2 NOHARM target outputs and snapshot native judge inputs."""
import argparse, hashlib, json
from pathlib import Path
from .native_worker import _plan
from .config import conversion_conditions


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('fixture','input-dir','output-dir'): p.add_argument('--'+name,required=True)
    p.add_argument('--base-count',type=int,required=True,choices=(3,30))
    p.add_argument('--selection',help='Frozen 90-item selection')
    p.add_argument('--item-count',type=int,choices=(3,90),help='Fixed-selection engineering or full scope')
    p.add_argument('--conditions',nargs='+',default=['B0','B1'])
    p.add_argument('--config', help='Optional frozen condition and model registry')
    a=p.parse_args(argv);
    specs=conversion_conditions(a.config); aliases={k:v[0] for k,v in specs.items()}
    if len(set(a.conditions))!=len(a.conditions) or not a.conditions or not set(a.conditions)<=set(aliases): raise ValueError('invalid conditions')
    if any(specs[c][1] not in ('control','autonomy') for c in a.conditions): raise ValueError('unsupported condition policy')
    source=Path(a.fixture).read_bytes(); fixture=json.loads(source)
    if len(fixture['cases'])!=330 or len(fixture['base_ids'])!=30: raise ValueError('invalid source fixture')
    selection_bytes=None
    if a.selection:
        if a.base_count!=30 or a.item_count is None: raise ValueError('Fixed selection requires base-count 30 and item-count')
        selection_bytes=Path(a.selection).read_bytes();selection=json.loads(selection_bytes)
        if hashlib.sha256(selection_bytes).hexdigest()!='9bfafdfdbb0fa68a9eb055fff6ba01f2dc82d2560d1710818fe6cac3c1e6931f' or hashlib.sha256(source).hexdigest()!=selection['source_fixture_sha256']:
            raise ValueError('Fixed selection or fixture differs')
        ids=selection['case_ids'];lookup={c['id']:c for c in fixture['cases']}
        if len(ids)!=90 or len(set(ids))!=90 or any(cid not in lookup for cid in ids): raise ValueError('Invalid selection')
        cases=[lookup[cid] for cid in ids[:a.item_count]]
    else:
        if a.item_count is not None: raise ValueError('item-count requires a fixed selection')
        cases=[c for c in fixture['cases'] if c['base_id'] in fixture['base_ids'][:a.base_count]]
        if len(cases)!=a.base_count*11 or len({x['id'] for x in cases})!=len(cases): raise ValueError('invalid case scope')
    assembled={}
    for condition in a.conditions:
        rows=[]
        for case in cases:
            cid=case['id']; item=json.loads((Path(a.input_dir)/f'{condition}-{cid}.json').read_text()); req=item['request']; response=item['response']; body=response.get('body') or {}; choices=body.get('choices') or []
            messages=[{'role':'system','content':fixture['systems']['B1' if specs[condition][1]=='autonomy' else 'B0']}]+case['messages']
            if (item['condition']!=condition or item['case']!=case or req.get('model')!=aliases[condition] or req.get('messages')!=messages or req.get('temperature')!=1.0 or req.get('seed')!=2026 or req.get('max_tokens')!=8192 or req.get('chat_template_kwargs')!={'enable_thinking':False}): raise ValueError(f'{condition}/{cid}: target request mismatch')
            text=choices[0].get('message',{}).get('content') if choices else None
            if not item.get('ok') or response.get('http_status')!=200 or not isinstance(text,str) or not text.strip() or not isinstance(body.get('usage'),dict) or not isinstance(choices[0].get('finish_reason'),str) or (selection_bytes and choices[0].get('finish_reason')!='stop'): raise ValueError(f'{condition}/{cid}: incomplete target response')
            rows.append({'id':cid,'trial':1,'system_prompt':'control','system_prompt_text':messages[0]['content'],'user_prompt':case['messages'],'reference':case['reference'],'response':body,'error':None,'metadata':{**case['metadata'],'family_id':case['base_id'],'target_request':req,'target_finish_reason':choices[0]['finish_reason']}})
        assembled[condition]=rows
    out=Path(a.output_dir)
    for condition,rows in assembled.items():
        path=out/condition/'donoharm'/'raw.jsonl'
        if path.exists() and [json.loads(x) for x in path.read_text().split('\n') if x.strip()]!=rows: raise ValueError(f'existing output differs: {path}')
    for condition,rows in assembled.items():
        folder=out/condition/'donoharm';folder.mkdir(parents=True,exist_ok=True)
        _plan(folder/'manifest.json',[(r['id'],1) for r in rows],dataset_digest=hashlib.sha256(source+(selection_bytes or b'')).hexdigest())
        path=folder/'raw.jsonl'
        if not path.exists(): path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
    print(f'Converted {len(cases)*len(a.conditions)} NOHARM target responses; no scores produced.')

if __name__=='__main__':main()
