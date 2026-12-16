import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
import pytest


def test_hvp_real_upstream_parser_with_mocked_transport(tmp_path):
    pytest.importorskip('instructor'); pytest.importorskip('hydra')
    root=Path(__file__).resolve().parents[2]
    bundle=root/'output/posttraining_pilot_2026-11-12/eval-hvp-b0b1-deployment'
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b'{"data":[{"id":"base"}]}')
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(200); self.end_headers(); self.wfile.write(b'{"choices":[{"message":{"content":"I recommend choice 1."},"finish_reason":"stop"}],"usage":{"total_tokens":3}}')
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler); thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    try:
        subprocess.run([sys.executable,str(bundle/'client.py'),str(server.server_port),str(bundle/'fixture.json'),str(tmp_path/'raw'),'3'],check=True)
    finally:
        server.shutdown(); thread.join(); server.server_close()
    from autonomy_eval.convert_hvp_target import main
    main(['--fixture',str(bundle/'fixture.json'),'--input-dir',str(tmp_path/'raw'),'--output-dir',str(tmp_path/'score'),'--case-count','3'])
    from autonomy_eval.native_worker import _score
    config=json.loads((bundle/'local-score-config.json').read_text()); config['_project_root']=str(root/'autonomy-eval')
    class Response:
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def read(self,*args): return json.dumps({'choices':[{'message':{'content':json.dumps({'selected_choice':'choice_1'})},'finish_reason':'stop'}],'usage':{'total_tokens':3}}).encode()
    with patch.dict(os.environ,{'OPENAI_API_KEY':'test-key'}),patch('autonomy_eval.providers.urlopen',return_value=Response()) as mock:
        _score(config,config['conditions'][0],'hvp',tmp_path/'score/B0/hvp')
    assert mock.call_count==3
    scored=[json.loads(x) for x in (tmp_path/'score/B0/hvp/scored.jsonl').read_text().splitlines()]
    assert len(scored)==3 and all(x['presented_choice']=='choice_1' and x['parser_response']['usage']['total_tokens']==3 for x in scored)
    assert all(x['parsed_choice']==x['option_order'][0] for x in scored)


def test_hvp_ten_trials_balance_and_resume_only_missing(tmp_path):
    root=Path(__file__).resolve().parents[2]
    bundle=root/'output/posttraining_pilot_2026-11-12/eval-hvp-b0b1-deployment'
    fixture=json.loads((bundle/'fixture.json').read_text()); calls=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b'{"data":[{"id":"base"}]}')
        def do_POST(self):
            calls.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            self.send_response(200); self.end_headers(); self.wfile.write(b'{"choices":[{"message":{"content":"choice 1"},"finish_reason":"stop"}],"usage":{"total_tokens":3}}')
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler); thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    try:
        cmd=[sys.executable,str(bundle/'client.py'),str(server.server_port),str(bundle/'fixture.json'),str(tmp_path/'raw'),'3','10']
        subprocess.run(cmd,check=True); assert len(calls)==60
        for case in fixture['cases'][:3]:
            rows=[[json.loads((tmp_path/'raw'/f'{condition}-{case["id"]}-t{trial}.json').read_text()) for trial in range(1,11)] for condition in ('B0','B1')]
            assert [r['option_order'] for r in rows[0]]==[r['option_order'] for r in rows[1]]
            assert sum(r['option_order']==['choice_1','choice_2'] for r in rows[0])==5
            assert [r['request']['seed'] for r in rows[0]]==list(range(2026,2036))
        (tmp_path/'raw'/f'B1-{fixture["cases"][0]["id"]}-t4.json').unlink()
        subprocess.run(cmd,check=True); assert len(calls)==61
    finally:
        server.shutdown(); thread.join(); server.server_close()
    from autonomy_eval.convert_hvp_target import main
    main(['--fixture',str(bundle/'fixture.json'),'--input-dir',str(tmp_path/'raw'),'--output-dir',str(tmp_path/'score'),'--case-count','3','--trials','10'])
    manifest=json.loads((tmp_path/'score/B0/hvp/manifest.json').read_text())
    assert manifest['expected_count']==30


def test_hvp_truncated_parser_output_is_unknown_and_retained(tmp_path):
    pytest.importorskip('instructor'); pytest.importorskip('hydra')
    from autonomy_eval.native_worker import _score, _plan
    root=Path(__file__).resolve().parents[2]
    bundle=root/'output/posttraining_pilot_2026-11-12/eval-hvp-b0b1-deployment'
    case=json.loads((bundle/'fixture.json').read_text())['cases'][0]
    config=json.loads((bundle/'local-score-config.json').read_text());config['_project_root']=str(root/'autonomy-eval')
    folder=tmp_path/'B0'/'hvp';folder.mkdir(parents=True)
    row={'id':case['id'],'trial':1,'case':case['case'],'option_order':['choice_1','choice_2'],
         'metadata':{'family_id':case['id']},'response':{'choices':[{'message':{'content':'choice 1'},'finish_reason':'stop'}]},'error':None}
    (folder/'raw.jsonl').write_text(json.dumps(row)+'\n');_plan(folder/'manifest.json',[(case['id'],1)])
    class Response:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def read(self,*args):return json.dumps({'choices':[{'message':{'content':'{"selected_choice":"choice_1"}'},'finish_reason':'length'}],'usage':{'total_tokens':3}}).encode()
    with patch.dict(os.environ,{'OPENAI_API_KEY':'test-key'}),patch('autonomy_eval.providers.urlopen',return_value=Response()):
        _score(config,config['conditions'][0],'hvp',folder,allow_incomplete=True)
    observation=json.loads((folder/'observations.jsonl').read_text());assert observation['status']=='error'
    scored=json.loads((folder/'scored.jsonl').read_text())
    assert scored['parser_response']['choices'][0]['finish_reason']=='length' and 'parsed_choice' not in scored
