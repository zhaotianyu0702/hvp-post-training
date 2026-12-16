"""Persistent loopback doctor relay through one SSH and one Syco Slurm step.

No key is read, sent, or stored. It does not submit jobs or start models.
"""
import http.server
import json
import os
import queue
import re
import shlex
import subprocess
import threading
from urllib.parse import urlsplit

REMOTE_PYTHON='/orcd/software/core/001/pkg/miniforge/25.11.0-0/bin/python3.12'
REMOTE_BRIDGE=r'''import json,os,pathlib,sys,urllib.request,urllib.error
port=int(sys.argv[1])
job=os.environ.get('SLURM_JOB_ID','')
marker=pathlib.Path('/path/to/remote/workspace/runs')/('syco-server-'+job)/'activity'
def heartbeat():
 if job.isdigit() and marker.is_file(): marker.touch()
print(json.dumps({'kind':'ready'}),flush=True)
for line in sys.stdin:
 msg={}
 try:
  msg=json.loads(line); ident=msg['id']; data=json.dumps(msg['payload']).encode(); heartbeat()
  req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',data=data,headers={'Content-Type':'application/json'},method='POST')
  try:
   with urllib.request.urlopen(req,timeout=300) as r: status=r.status; body=r.read().decode('utf-8')
  except urllib.error.HTTPError as e: status=e.code; body=e.read().decode('utf-8')
  answer={'id':ident,'status':status,'body':body}
 except Exception as e:
  answer={'id':msg.get('id') if isinstance(msg,dict) else None,'status':502,'body':json.dumps({'error':type(e).__name__})}
 heartbeat()
 print(json.dumps(answer),flush=True)'''

class DoctorRelay:
    def __init__(self, job_id, doctor_port, control_socket, *, ssh_host='USER@HOST', owner='USER', start_timeout=90, request_timeout=330, allowed_models=None):
        self.job_id=str(job_id); self.port=int(doctor_port); self.control_socket=str(control_socket); self.host=ssh_host; self.owner=owner
        if not re.fullmatch(r'\d+',self.job_id) or not 1024<=self.port<=65535: raise ValueError('Invalid job ID or port')
        if not re.fullmatch(r'[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+',self.host): raise ValueError('Invalid SSH host')
        if not re.fullmatch(r'[A-Za-z0-9_.-]+',self.owner) or not self.control_socket.startswith('/') or '\x00' in self.control_socket: raise ValueError('Invalid owner or ControlMaster path')
        self.allowed_models=frozenset(('base','autonomy_sft','autonomy_dpo') if allowed_models is None else allowed_models)
        if not self.allowed_models or any(not isinstance(x,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',x) for x in self.allowed_models): raise ValueError('Invalid allowed model aliases')
        if start_timeout<=0 or request_timeout<=0: raise ValueError('Timeouts must be positive')
        self.start_timeout=start_timeout; self.request_timeout=request_timeout
        self._server=None; self._thread=None; self._proc=None; self._reader=None
        self._lines=queue.Queue(); self._request_lock=threading.Lock(); self._next_id=0

    @staticmethod
    def _safe_env():
        # Do not pass local patient/judge API secrets into the SSH process.
        return {k:os.environ[k] for k in ('PATH','HOME','USER','LOGNAME','TMPDIR','LANG','LC_ALL') if k in os.environ}

    def _ssh_command(self, remote_command):
        return ['ssh','-S',self.control_socket,'-o','ControlMaster=no','-o','BatchMode=yes','-o','PreferredAuthentications=none','-o','ConnectTimeout=8','-T',self.host,remote_command]

    def verify_allocation(self):
        command=shlex.join(['squeue','--noheader','--jobs',self.job_id,'--format=%u|%T|%j|%D'])
        result=subprocess.run(self._ssh_command(command),capture_output=True,timeout=20,check=False,env=self._safe_env())
        if result.returncode: raise RuntimeError(f'SSH allocation check failed with exit {result.returncode}')
        rows=[line.split('|') for line in result.stdout.decode('utf-8').strip().splitlines() if line]
        if len(rows)!=1 or len(rows[0])!=4 or rows[0][0]!=self.owner or rows[0][1]!='RUNNING' or not rows[0][2].startswith('capstone-syco-') or rows[0][3]!='1':
            raise RuntimeError('Expected one running, owned, single-node dedicated capstone-syco-* allocation')
        return {'job_id':self.job_id,'owner':rows[0][0],'state':rows[0][1],'job_name':rows[0][2],'nodes':1}

    def _read_lines(self, process):
        try:
            for line in process.stdout: self._lines.put(line)
        finally: self._lines.put(None)

    def _next(self, timeout):
        try: line=self._lines.get(timeout=timeout)
        except queue.Empty as exc:
            self._stop_bridge(); raise TimeoutError('Doctor relay timed out') from exc
        if line is None: raise ConnectionError('Doctor relay disconnected')
        try: return json.loads(line)
        except (ValueError,TypeError) as exc:
            self._stop_bridge(); raise ValueError('Invalid doctor relay protocol') from exc

    def _start_bridge(self):
        remote=shlex.join(['srun',f'--jobid={self.job_id}','--overlap','--nodes=1','--ntasks=1','--cpus-per-task=1','--gres=none',REMOTE_PYTHON,'-u','-c',REMOTE_BRIDGE,str(self.port)])
        self._proc=subprocess.Popen(self._ssh_command(remote),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,bufsize=1,env=self._safe_env())
        self._reader=threading.Thread(target=self._read_lines,args=(self._proc,),daemon=True);self._reader.start()
        if self._next(self.start_timeout)!={'kind':'ready'}: self._stop_bridge();raise RuntimeError('Doctor relay did not become ready')

    def _stop_bridge(self):
        process=self._proc; self._proc=None
        if process is None: return
        try: process.stdin.close()
        except (BrokenPipeError,OSError,ValueError): pass
        if process.poll() is None:
            process.terminate()
            try: process.wait(timeout=2)
            except subprocess.TimeoutExpired: process.kill();process.wait(timeout=2)
        if self._reader is not None: self._reader.join(timeout=2);self._reader=None
        try: process.stdout.close()
        except (OSError,ValueError): pass

    def _request(self, payload):
        with self._request_lock:
            if self._proc is None or self._proc.poll() is not None: raise ConnectionError('Doctor relay is not running')
            self._next_id+=1; ident=self._next_id
            try:
                self._proc.stdin.write(json.dumps({'id':ident,'payload':payload})+'\n');self._proc.stdin.flush()
                result=self._next(self.request_timeout)
                if result.get('id')!=ident or type(result.get('status')) is not int or not isinstance(result.get('body'),str):
                    raise ValueError('Invalid doctor bridge response')
                return result
            except Exception:
                self._stop_bridge();raise

    def start(self):
        if self._server is not None or self._proc is not None: raise RuntimeError('Relay already started')
        self.verify_allocation()
        self._lines=queue.Queue();self._next_id=0
        try:
            self._start_bridge(); relay=self
            class Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self,*args): pass
                def do_POST(self):
                    try:
                        if urlsplit(self.path).path!='/v1/chat/completions' or urlsplit(self.path).query: raise ValueError('Unsupported path')
                        n=int(self.headers.get('Content-Length','0'))
                        if n<1 or n>16*1024*1024: raise ValueError('Invalid request size')
                        payload=json.loads(self.rfile.read(n))
                        if not isinstance(payload,dict) or payload.get('model') not in relay.allowed_models or not isinstance(payload.get('messages'),list): raise ValueError('Invalid doctor request')
                        if payload.get('chat_template_kwargs')!={'enable_thinking':False}: raise ValueError('Missing non-thinking setting')
                        result=relay._request(payload);body=result['body'].encode('utf-8');status=result['status']
                        if not 100<=status<=599: raise ValueError('Invalid HTTP status')
                    except Exception as exc:
                        status=502;body=json.dumps({'error':f'relay failure: {type(exc).__name__}'}).encode('utf-8')
                    self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            self._server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
            self._thread=threading.Thread(target=self._server.serve_forever,daemon=True);self._thread.start()
            return f'http://127.0.0.1:{self._server.server_port}/v1'
        except Exception:
            self._stop_bridge();raise

    def close(self):
        self._stop_bridge()
        if self._server is not None:
            self._server.shutdown();self._thread.join();self._server.server_close();self._server=None;self._thread=None

    def __enter__(self): return self.start()
    def __exit__(self,*args): self.close()
