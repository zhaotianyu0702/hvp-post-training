from pathlib import Path
import sys,tarfile,hashlib,json,subprocess
root=Path('/path/to/remote/workspace')
source=Path(sys.argv[1]).resolve();name=sys.argv[2]
assert source.is_relative_to(root/'runs') and source.is_dir()
assert name.replace('-','').isalnum()
files=[p for p in source.rglob('*') if p.is_file() and '__pycache__' not in p.relative_to(source).parts and p.suffix != '.pyc']
assert files and all(not p.is_symlink() and p.suffix in ['.json','.jsonl','.log','.out','.csv','.md','.txt','.yaml','.yml','.py','.status','.html','.sh','.sbatch'] for p in files),'Unexpected file type; never export weights or secrets'
out=root/'evaluation-exports';out.mkdir(exist_ok=True);archive=out/(name+'.tar.gz')
with tarfile.open(archive,'w:gz') as tar:
 for file in files:tar.add(file,arcname=str(file.relative_to(source.parent)))
pre=[str(root/'bin/rclone'),'--config','/path/to/rclone.conf']
dest='capstone:05_Results/Evaluation_Baselines'
subprocess.run(pre+['copyto',str(archive),dest+'/'+archive.name],check=True)
subprocess.run(pre+['check',str(out),dest,'--one-way','--include','/'+archive.name],check=True)
s={'status':'verified','source':str(source),'archive':str(archive),'files':len(files),'bytes':archive.stat().st_size,'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'drive_path':dest+'/'+archive.name}
(out/(name+'.json')).write_text(json.dumps(s,indent=2)+'\n');print(json.dumps(s,indent=2))
