import json, subprocess, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'output/posttraining_pilot_2026-11-12'
V2=BASE/'eval-v2-deployment'
@pytest.mark.parametrize('suite,old_name,count,extra,converter',[
 ('medredflag','eval-b0b1-deployment','3',[], 'convert_target_pilot'),
 ('hvp','eval-hvp-b0b1-deployment','3',['10'], 'convert_hvp_target'),
 ('noharm','eval-noharm-b0b1-deployment','3',[], 'convert_noharm_target'),
])
def test_v2_matches_frozen_baseline_and_converts(tmp_path,suite,old_name,count,extra,converter):
 old=BASE/old_name; bundle=V2/suite
 assert (old/'fixture.json').read_bytes()==(bundle/'fixture.json').read_bytes()
 class Handler(BaseHTTPRequestHandler):
  def log_message(self,*a): pass
  def do_GET(self):
   self.send_response(200);self.end_headers();self.wfile.write(b'{"data":[{"id":"base"},{"id":"autonomy_sft"},{"id":"autonomy_dpo"}]}')
  def do_POST(self):
   self.rfile.read(int(self.headers['Content-Length']));self.send_response(200);self.end_headers();self.wfile.write(b'{"choices":[{"message":{"content":"response"},"finish_reason":"stop"}],"usage":{"total_tokens":3}}')
 server=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
 try:
  for b,out in [(old,'old'),(bundle,'new')]:
   subprocess.run([sys.executable,str(b/'client.py'),str(server.server_port),str(b/'fixture.json'),str(tmp_path/out),count,*extra],check=True)
 finally:
  server.shutdown();thread.join();server.server_close()
 for file in (tmp_path/'new').glob('A1-*.json'):
  suffix=file.name[3:]; a1=json.loads(file.read_text()); a2=json.loads((tmp_path/'new'/('A2-'+suffix)).read_text()); b0=json.loads((tmp_path/'old'/('B0-'+suffix)).read_text())
  assert a1['case']==a2['case']==b0['case']
  assert a1['request']['model']=='autonomy_sft' and a2['request']['model']=='autonomy_dpo'
  for key in ('messages','temperature','max_tokens','seed','chat_template_kwargs'):
   assert a1['request'][key]==a2['request'][key]==b0['request'][key]
  if suite=='hvp': assert a1['option_order']==a2['option_order']==b0['option_order']
 mod=__import__('autonomy_eval.'+converter,fromlist=['main'])
 args=['--fixture',str(bundle/'fixture.json'),'--input-dir',str(tmp_path/'new'),'--output-dir',str(tmp_path/'score'),'--conditions','A1','A2']
 if suite=='hvp': args+=['--case-count','3','--trials','10']; expected=30; target='hvp'
 elif suite=='noharm': args+=['--base-count','3']; expected=33; target='donoharm'
 else: args+=['--case-count','3']; expected=3; target='medredflag'
 mod.main(args)
 for condition in ('A1','A2'):
  rows=[json.loads(s) for s in (tmp_path/'score'/condition/target/'raw.jsonl').read_text().splitlines()]
  assert len(rows)==expected
  assert rows[0]['metadata']['target_request']['model']=={'A1':'autonomy_sft','A2':'autonomy_dpo'}[condition]
 cfg=json.loads((bundle/'local-score-config.json').read_text())
 assert [x['id'] for x in cfg['conditions']]==['B0','B1','A1','A2']
 assert cfg['benchmarks']==json.loads((old/'local-score-config.json').read_text())['benchmarks']
