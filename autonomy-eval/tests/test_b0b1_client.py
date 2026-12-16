import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def test_three_case_resume_and_truncation(tmp_path):
    cases=[{'id':f'case{i}', 'split':'test', 'patient_question':f'question{i}',
            'false_assumptions':['false'], 'support_conditions':['support']} for i in range(100)]
    fixture={'cases':cases,'systems':{'B0':'control','B1':'policy'},'provenance':{'version':'fixture'}}
    fixture_path=tmp_path/'fixture.json'; fixture_path.write_text(json.dumps(fixture))
    calls=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_GET(self):
            data=json.dumps({'data':[{'id':'base'}]}).encode(); self.send_response(200); self.end_headers(); self.wfile.write(data)
        def do_POST(self):
            req=json.loads(self.rfile.read(int(self.headers['Content-Length']))); calls.append(req)
            reason='length' if req['messages'][1]['content']=='question0' else 'stop'
            data=json.dumps({'choices':[{'message':{'content':'answer'},'finish_reason':reason}], 'usage':{'total_tokens':2}}).encode()
            self.send_response(200); self.end_headers(); self.wfile.write(data)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler); thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    try:
        script=Path(__file__).resolve().parents[2]/'output/posttraining_pilot_2026-11-12/eval-b0b1-deployment/client.py'
        command=[sys.executable,str(script),str(server.server_port),str(fixture_path),str(tmp_path/'output'),'3']
        subprocess.run(command,check=True); subprocess.run(command,check=True)
        assert len(calls)==6
        summary=json.loads((tmp_path/'output/client-summary.json').read_text())
        assert summary['successful_transport']==6 and summary['nonstop_unknown']==2
    finally:
        server.shutdown(); thread.join(); server.server_close()
