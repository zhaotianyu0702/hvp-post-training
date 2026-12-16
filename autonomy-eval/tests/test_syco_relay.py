import importlib.util,json,sys,threading,time,urllib.error
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import pytest
from autonomy_eval.ssh_relay import DoctorRelay,REMOTE_BRIDGE
from autonomy_eval.providers import RemoteProvider
from autonomy_eval import native_worker


def test_persistent_relay_local_synthetic_and_cleanup(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY','synthetic-fixture-only')
    received=[]; delay=[0]
    class FakeDoctor(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            if delay[0]: time.sleep(delay[0])
            body=json.dumps({'choices':[{'message':{'content':'synthetic doctor'},'finish_reason':'stop'}],'usage':{'total_tokens':1}}).encode()
            try:
                self.send_response(200);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            except BrokenPipeError: pass
    server=ThreadingHTTPServer(('127.0.0.1',0),FakeDoctor);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    def instance(**kw):
        r=DoctorRelay('123',server.server_port,'/tmp/synthetic-control',**kw)
        monkeypatch.setattr(r,'verify_allocation',lambda: {})
        monkeypatch.setattr(r,'_ssh_command',lambda _:[sys.executable,'-u','-c',REMOTE_BRIDGE,str(server.server_port)])
        return r
    try:
        r=instance();assert 'OPENAI_API_KEY' not in r._safe_env()
        with r as endpoint:
            process=r._proc;p=RemoteProvider(endpoint,'autonomy_dpo',seed=2026)
            for _ in range(2): assert p.generate([{'role':'user','content':'synthetic'}])=='synthetic doctor'
            assert r._proc is process and process.poll() is None
            assert [x['seed'] for x in received]==[2026,2027]
            assert all(x['model']=='autonomy_dpo' and x['chat_template_kwargs']=={'enable_thinking':False} for x in received)
        assert process.poll() is not None
        r=instance(allowed_models={'ce_checkpoint_200'})
        with r as endpoint:
            p=RemoteProvider(endpoint,'ce_checkpoint_200',seed=1)
            assert p.generate([{'role':'user','content':'synthetic'}])=='synthetic doctor'
            with pytest.raises(urllib.error.HTTPError):
                RemoteProvider(endpoint,'base',seed=1).complete([{'role':'user','content':'synthetic'}])
        delay[0]=.5;r=instance(request_timeout=.1)
        with r as endpoint:
            process=r._proc;p=RemoteProvider(endpoint,'base',seed=1)
            with pytest.raises(urllib.error.HTTPError):p.complete([{'role':'user','content':'synthetic'}])
            assert process.poll() is not None
        r=instance(start_timeout=.1);monkeypatch.setattr(r,'_ssh_command',lambda _:[sys.executable,'-u','-c','import time; time.sleep(3)'])
        with pytest.raises(TimeoutError):r.start()
        assert r._proc is None and r._reader is None
    finally:
        server.shutdown();thread.join();server.server_close()


def test_local_worker_dispatch(monkeypatch,tmp_path):
    config={'conditions':[{'id':'B0','model_alias':'base','policy':'control'}]};path=tmp_path/'config.json';path.write_text(json.dumps(config));calls=[]
    class DummyRelay:
        def __init__(self,*args,**kwargs):calls.append(('relay',args,kwargs))
        def __enter__(self):return 'http://127.0.0.1:1234/v1'
        def __exit__(self,*args):calls.append(('closed',))
    import autonomy_eval.ssh_relay
    monkeypatch.setattr(autonomy_eval.ssh_relay,'DoctorRelay',DummyRelay)
    monkeypatch.setattr(native_worker,'_misalignment_generate',lambda cfg,cond,bench,out:calls.append(('generate',cfg['serving']['base_url'],bench)))
    monkeypatch.setattr(native_worker,'_verify_generated',lambda folder:calls.append(('verify',)))
    monkeypatch.setenv('OPENAI_API_KEY','synthetic-fixture-only')
    args=['--config',str(path),'--condition','B0','--benchmark','syco_eval_em','--stage','generate','--run-dir',str(tmp_path),'--syco-relay-job','123','--syco-relay-port','8000','--syco-relay-control','/tmp/synthetic-control']
    native_worker.main(args)
    assert ('generate','http://127.0.0.1:1234/v1','syco_eval_em') in calls and calls[-1]==('closed',)
    assert calls[0][2]['allowed_models']=={'base'}
    assert 'PYTHON_DOTENV_DISABLED' not in __import__('os').environ
