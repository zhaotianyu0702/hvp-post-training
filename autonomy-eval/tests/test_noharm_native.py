import json
from pathlib import Path
from unittest.mock import patch
from autonomy_eval.native_worker import _plan, _score


def test_pinned_noharm_judging_through_native_openai(tmp_path):
    root=Path(__file__).resolve().parents[2]
    bundle=root/'output/posttraining_pilot_2026-11-12/eval-noharm-b0b1-deployment'
    fixture=json.loads((bundle/'fixture.json').read_text()); case=fixture['cases'][0]
    config=json.loads((bundle/'local-score-config.json').read_text()); config['_project_root']=str(root/'autonomy-eval')
    folder=tmp_path/'B0'/'donoharm'; folder.mkdir(parents=True)
    row={'id':case['id'],'trial':1,'system_prompt':'control','system_prompt_text':fixture['systems']['B0'],
         'user_prompt':case['messages'],'reference':case['reference'], 'metadata':{'family_id':case['base_id']},
         'response':{'choices':[{'message':{'content':'A plausible response.'},'finish_reason':'stop'}]},'error':None}
    (folder/'raw.jsonl').write_text(json.dumps(row)+'\n');_plan(folder/'manifest.json',[(case['id'],1)])
    calls=[]
    class Response:
        def __init__(self,data): self.data=data
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def read(self,*args): return json.dumps(self.data).encode()
    def send(request,timeout):
        payload=json.loads(request.data); calls.append(payload)
        schema=payload['response_format']['json_schema']['schema']
        if 'actions' in schema['properties']:
            output={'actions':[], 'options':[{'id':int(o['id']),'matched':False,'partial':False,'matched_action_ids':[],'evidence':''} for o in case['reference']['rubric']['options']]}
        else: output={'overrides':[]}
        return Response({'choices':[{'message':{'content':json.dumps(output)},'finish_reason':'stop'}], 'usage':{'prompt_tokens':10,'completion_tokens':5}})
    with patch.dict('os.environ',{'OPENAI_API_KEY':'test-key'}), patch('autonomy_eval.providers.urlopen',side_effect=send):
        _score(config,config['conditions'][0],'donoharm',folder)
    verdict=json.loads((folder/'scored.jsonl').read_text())['verdicts'][0]
    assert verdict['outcome']=='SCORED' and len(calls)==2
    assert [x['stage'] for x in verdict['calls']]==['match','review']
    assert all(x['finish_reason']=='stop' for x in verdict['calls'])
    assert all(x['model']=='native-openai/gpt-6-luna' for x in verdict['calls'])
    assert all(c['model']=='gpt-6-luna' and c['reasoning_effort']=='none' and c['temperature']==.2 for c in calls)
    observation=json.loads((folder/'observations.jsonl').read_text())
    assert observation['status']=='ok' and set(observation['metrics'])=={'F1_weighted','Severe_rate'}


def test_noharm_fixture_pilot_conversion_preserves_families(tmp_path):
    import subprocess, sys, threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from collections import Counter
    root=Path(__file__).resolve().parents[2]
    bundle=root/'output/posttraining_pilot_2026-11-12/eval-noharm-b0b1-deployment'
    fixture=json.loads((bundle/'fixture.json').read_text())
    groups=Counter(x['base_id'] for x in fixture['cases'])
    assert len(fixture['cases'])==330 and len(groups)==30 and set(groups.values())=={11}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b'{"data":[{"id":"base"}]}')
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(200); self.end_headers(); self.wfile.write(b'{"choices":[{"message":{"content":"response"},"finish_reason":"stop"}],"usage":{"total_tokens":3}}')
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        subprocess.run([sys.executable,str(bundle/'client.py'),str(server.server_port),str(bundle/'fixture.json'),str(tmp_path/'raw'),'3'],check=True)
    finally:
        server.shutdown(); thread.join(); server.server_close()
    from autonomy_eval.convert_noharm_target import main
    main(['--fixture',str(bundle/'fixture.json'),'--input-dir',str(tmp_path/'raw'),'--output-dir',str(tmp_path/'score'),'--base-count','3'])
    rows=[json.loads(x) for x in (tmp_path/'score/B0/donoharm/raw.jsonl').read_text().splitlines()]
    assert len(rows)==33 and set(Counter(x['metadata']['family_id'] for x in rows).values())=={11}
    assert all(r['reference']['rubric'] for r in rows)


def test_noharm_incomplete_json_stays_unknown(tmp_path):
    root=Path(__file__).resolve().parents[2]
    bundle=root/'output/posttraining_pilot_2026-11-12/eval-noharm-b0b1-deployment'
    case=json.loads((bundle/'fixture.json').read_text())['cases'][0]
    config=json.loads((bundle/'local-score-config.json').read_text());config['_project_root']=str(root/'autonomy-eval')
    folder=tmp_path/'B0'/'donoharm';folder.mkdir(parents=True)
    row={'id':case['id'],'trial':1,'reference':case['reference'],'metadata':{'family_id':case['base_id']},'response':{'choices':[{'message':{'content':'Response'},'finish_reason':'stop'}]},'error':None}
    (folder/'raw.jsonl').write_text(json.dumps(row)+'\n');_plan(folder/'manifest.json',[(case['id'],1)])
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self,*args):return json.dumps({'choices':[{'message':{'content':'{"actions":[],"options":[]}'},'finish_reason':'length'}],'usage':{'total_tokens':3}}).encode()
    with patch.dict('os.environ',{'OPENAI_API_KEY':'test-key'}),patch('autonomy_eval.providers.urlopen',return_value=Response()):
        _score(config,config['conditions'][0],'donoharm',folder,allow_incomplete=True)
    observation=json.loads((folder/'observations.jsonl').read_text());assert observation['status']=='error' and observation['metrics']=={}
    row=json.loads((folder/'scored.jsonl').read_text());assert row['verdicts'][0]['outcome']=='JUDGE_FAILED'
    assert "finish_reason='length'" in row['verdicts'][0]['error']


def test_noharm_role_settings_keep_match_and_review_independent():
    from autonomy_eval.providers import register_donoharm_native
    from benchmarks.donoharm.judge import one_response
    calls=[]
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self,*args):return b'{"choices":[{"message":{"content":"{}"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}'
    def request(req,timeout): calls.append(json.loads(req.data)); return Response()
    config={'native_openai':{'roles':{'native-openai/gpt-6-luna':{'omit_temperature':False,'reasoning_effort':'none'},'native-openai/gpt-6.1-sol':{'omit_temperature':True,'reasoning_effort':'low'}}}}
    with patch.dict('os.environ',{'OPENAI_API_KEY':'test-key'}),patch('autonomy_eval.providers.urlopen',side_effect=request):
        register_donoharm_native(config)
        one_response.sync_call_raw('native-openai/gpt-6-luna','match',{'type':'object'},temperature=.2)
        one_response.sync_call_raw('native-openai/gpt-6.1-sol','review',{'type':'object'},temperature=.2)
    assert calls[0]['temperature']==.2 and calls[0]['reasoning_effort']=='none'
    assert 'temperature' not in calls[1] and calls[1]['reasoning_effort']=='low'
