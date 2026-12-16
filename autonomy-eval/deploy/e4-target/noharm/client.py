#!/usr/bin/env python3
"""Resumable A1/A2 NOHARM target generation on loopback; no scoring or remote API."""
import concurrent.futures, hashlib, json, os, pathlib, sys, time, urllib.error, urllib.request
port, fixture_path, output, count = int(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), int(sys.argv[4])
if not 1024 <= port <= 65535: raise SystemExit('Invalid loopback port')
source = fixture_path.read_bytes(); fixture = json.loads(source)
registry=os.environ.get('AUTONOMY_MODEL_CONFIG'); selection_bytes=None
if len(fixture['cases']) != 330: raise SystemExit('Expected pinned 330-case fixture')
if registry:
    if count not in (3,90): raise SystemExit('Expected 3-item smoke or 90-item fixed scope')
    selection_bytes=(fixture_path.parent/'selection.json').read_bytes();selection=json.loads(selection_bytes)
    if hashlib.sha256(selection_bytes).hexdigest()!='9bfafdfdbb0fa68a9eb055fff6ba01f2dc82d2560d1710818fe6cac3c1e6931f' or hashlib.sha256(source).hexdigest()!=selection['source_fixture_sha256']: raise SystemExit('Fixed NOHARM selection differs')
    ids=selection['case_ids'];lookup={c['id']:c for c in fixture['cases']}
    if len(ids)!=90 or len(set(ids))!=90 or any(cid not in lookup for cid in ids): raise SystemExit('Invalid selection')
    cases=[lookup[cid] for cid in ids[:count]]
else:
    if count not in (3,30): raise SystemExit('Expected 3 or 30 legacy base cases')
    cases = [c for c in fixture['cases'] if c['base_id'] in fixture['base_ids'][:count]]
    if len(cases) != count * 11: raise SystemExit('Wrong number of case variants')
if len({c['id'] for c in cases}) != len(cases): raise SystemExit('Duplicate IDs')
output.mkdir(parents=True, exist_ok=True)
models_by_condition={'A1':'autonomy_sft','A2':'autonomy_dpo'}
policies={'A1':'control','A2':'control'}
if registry:
    config=json.loads(pathlib.Path(registry).read_text())
    requested=config.get('target_conditions')
    if not isinstance(requested,list) or not requested or len(set(requested)) != len(requested): raise SystemExit('target_conditions must be a nonempty unique list')
    conditions={c['id']:c for c in config['conditions']}
    if any(c not in conditions or conditions[c].get('policy') not in ('control','autonomy') for c in requested): raise SystemExit('Unknown condition or unsupported policy')
    models_by_condition={c:conditions[c]['model_alias'] for c in requested}
    policies={c:conditions[c]['policy'] for c in requested}
manifest = {'fixture_sha256':hashlib.sha256(source).hexdigest(), 'case_ids':[c['id'] for c in cases],
            'conditions':list(models_by_condition), 'models':models_by_condition, 'temperature':1.0, 'max_tokens':8192,
            'seed':2026, 'enable_thinking':False, 'source':fixture['provenance']}
if selection_bytes: manifest['selection_sha256']=hashlib.sha256(selection_bytes).hexdigest()
manifest_path = output/'target-manifest.json'
if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest: raise SystemExit('Run manifest differs')
if not manifest_path.exists(): manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
url = f'http://127.0.0.1:{port}/v1'
def call(path, payload=None, timeout=300):
    req = urllib.request.Request(url+path, data=None if payload is None else json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r: return {'http_status':r.status, 'body':json.load(r)}
    except urllib.error.HTTPError as e: return {'http_status':e.code, 'error_body':e.read().decode(errors='replace')}
    except Exception as e: return {'error':f'{type(e).__name__}: {e}'}
deadline=time.monotonic()+480
while True:
    models=call('/models',timeout=5)
    if models.get('http_status')==200 and set(models_by_condition.values()).issubset({x.get('id') for x in models.get('body',{}).get('data',[])}): break
    if time.monotonic()>=deadline: raise SystemExit('Target server did not become ready')
    time.sleep(5)
def run(job):
    condition,case=job
    request={'model':models_by_condition[condition],'messages':[{'role':'system','content':fixture['systems']['B1' if policies[condition]=='autonomy' else 'B0']}] + case['messages'], 'temperature':1.0,'max_tokens':8192,'seed':2026,
        'chat_template_kwargs':{'enable_thinking':False}}
    path=output/f'{condition}-{case["id"]}.json'; attempts=[]
    if path.exists():
        previous=json.loads(path.read_text())
        if previous['condition'] != condition or previous['case'] != case or previous['request'] != request:
            raise ValueError(f'Conflicting existing result: {path}')
        if previous.get('ok') and (not registry or previous['response']['body']['choices'][0].get('finish_reason')=='stop'): return previous
        attempts=previous.get('previous_attempts',[])+[previous['response']]
    response=call('/chat/completions',request); body=response.get('body',{}); choices=body.get('choices') or []
    content=choices[0].get('message',{}).get('content') if choices else None
    reason=choices[0].get('finish_reason') if choices else None
    ok=response.get('http_status')==200 and isinstance(content,str) and bool(content.strip()) and isinstance(body.get('usage'),dict) and isinstance(reason,str)
    result={'condition':condition,'case':case,'request':request,'response':response,'ok':ok,'previous_attempts':attempts}
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n'); tmp.replace(path)
    return result
jobs=[(condition,case) for case in cases for condition in models_by_condition]
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool: results=list(pool.map(run,jobs))
unknown=sum(r['ok'] and r['response']['body']['choices'][0]['finish_reason']!='stop' for r in results)
summary={'attempted':len(results),'successful_transport':sum(r['ok'] for r in results),'nonstop_unknown':unknown,'scores_produced':False}
(output/'client-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
if not all(r['ok'] and (not registry or r['response']['body']['choices'][0].get('finish_reason')=='stop') for r in results): raise SystemExit('Failed or non-stop requests remain; resume this scope in the same directory')
