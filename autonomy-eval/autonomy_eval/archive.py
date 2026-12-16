"""Prepare a bounded, inspectable results directory for the existing Drive exporter."""
import hashlib
import json
from pathlib import Path
import re
import shutil


ALLOWED_SUFFIXES = {'.json','.jsonl','.csv','.md','.txt','.html','.yaml','.yml','.status','.py','.sh','.sbatch','.log','.out'}
_KEY = re.compile(rb'\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b')


def stage_results(run_dir, destination):
    """Copy versioned results and source snapshots, never weights or credentials.

    The caller can transfer this directory under MIT's runs tree and invoke the
    existing verified exporter. This helper performs no network or Drive action.
    """
    source = Path(run_dir).resolve(); dest = Path(destination).resolve()
    if not source.is_dir() or dest == source or source in dest.parents:
        raise ValueError('Use a separate staging directory outside the run')
    if dest.exists() and any(dest.iterdir()): raise ValueError('Archive staging destination must be empty')
    files = []
    for path in sorted(source.rglob('*')):
        if path.is_symlink(): raise ValueError(f'Symlink not allowed in archive: {path}')
        if not path.is_file() or path.suffix.lower() not in ALLOWED_SUFFIXES: continue
        parts = path.relative_to(source).parts
        if any(p.startswith('.env') or 'secret' in p.lower() or 'key' in p.lower() for p in parts): continue
        contents = path.read_bytes()
        if _KEY.search(contents): raise ValueError(f'Credential-like token in archive candidate: {path}')
        files.append((path,parts,hashlib.sha256(contents).hexdigest(),len(contents)))
    if not files: raise ValueError('No eligible results files')
    dest.mkdir(parents=True,exist_ok=True)
    for path,parts,_,_ in files:
        target = dest.joinpath(*parts); target.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(path,target)
    manifest = {'source_run':str(source),'files':[{'path':'/'.join(parts),'sha256':sha,'bytes':size}
                                                  for _,parts,sha,size in files]}
    (dest/'archive-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


def evidence_digest(run_dir):
    """Identity of inputs, source snapshots, raw responses and scored outcomes."""
    root=Path(run_dir).resolve(); selected={}
    names={'config.json','raw.jsonl','scored.jsonl','observations.jsonl','manifest.json','judge_protocol.json',
           'lm_eval_result.json','reuse-provenance.json','target-provenance.json','v2-selection-provenance.json'}
    for p in sorted(root.rglob('*')):
        if p.is_symlink(): raise ValueError(f'Symlink not allowed in run: {p}')
        if p.is_file() and (p.name in names or 'source_snapshot' in p.relative_to(root).parts):
            if p.suffix.lower() in ALLOWED_SUFFIXES:
                selected[str(p.relative_to(root))]=hashlib.sha256(p.read_bytes()).hexdigest()
    if not selected: raise ValueError('No run evidence')
    return hashlib.sha256(json.dumps(selected,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def archive_to_drive(run_dir, *, remote_root, host, remote_python, control_path=None, exporter_path=None):
    """Stage allowlisted results, then invoke the verified MIT rclone exporter."""
    import os
    import shlex
    import subprocess
    import tempfile
    from .config import PROJECT, file_hash
    if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@-]*',host): raise ValueError('Invalid SSH host')
    for label,path in (('remote_root',remote_root),('remote_python',remote_python)):
        if not re.fullmatch(r'/[A-Za-z0-9_./-]+',path) or '..' in Path(path).parts: raise ValueError(f'Invalid {label}')
    env={k:os.environ[k] for k in ('PATH','HOME','USER','SSH_AUTH_SOCK') if k in os.environ}
    ssh=['ssh','-o','BatchMode=yes']+(['-o','ControlPath='+control_path] if control_path else [])+[host]
    rshell=shlex.join(ssh[:-1]); root=remote_root.rstrip('/')
    def call(args): return subprocess.run(args,check=True,capture_output=True,text=True,env=env).stdout.strip()
    def shell(args): return call(ssh+[shlex.join([str(x) for x in args])])
    with tempfile.TemporaryDirectory(prefix='autonomy-eval-archive-') as tmp:
        staged=Path(tmp)/'results'; stage_results(run_dir,staged)
        fingerprint=file_hash(staged/'archive-manifest.json'); name='e4-'+fingerprint[:24]
        remote_dir=root+'/runs/e4-archives/'+name
        exporter=Path(exporter_path) if exporter_path else PROJECT/'deploy/archive-e4-results.py'; exporter_sha=file_hash(exporter)
        remote_tool=root+'/runs/e4-archive-tools/'+exporter_sha+'.py'
        shell(['mkdir','-p',remote_dir,root+'/runs/e4-archive-tools'])
        call(['rsync','-rt','--checksum','-e',rshell,str(staged)+'/',f'{host}:{remote_dir}/'])
        diff=call(['rsync','-rtnc','--delete','--itemize-changes','-e',rshell,str(staged)+'/',f'{host}:{remote_dir}/'])
        if diff: raise RuntimeError('Remote staged results differ from local manifest')
        call(['rsync','-t','--checksum','-e',rshell,str(exporter),f'{host}:{remote_tool}'])
        output=shell([remote_python,remote_tool,remote_dir,name])
        result=json.loads(output)
        if result.get('status') != 'verified': raise RuntimeError('Drive exporter did not verify the archive')
        result['staged_manifest_sha256']=fingerprint
        return result
