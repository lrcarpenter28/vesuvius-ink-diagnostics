"""Rehearse only the six bundled source patches in a disposable folder using local Git objects."""
import subprocess, tempfile, hashlib, json, re
from pathlib import Path
def git(*args,cwd=None):
    return subprocess.run(['git',*args],capture_output=True,cwd=cwd)
base='f182f60bde294c50583515b7a1e97e44386af848'
patches=[next(Path('patches').glob(f'{n:02d}_*.patch')).resolve() for n in [1,3,4,5,6,7]]
paths=sorted(set(k for p in patches for k in re.findall(r'^diff --git a/(\S+) b/',p.read_text(encoding='utf-8'),re.M)))
res={'base':base,'applied':[],'patch_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in patches}}
with tempfile.TemporaryDirectory() as d:
    root=Path(d).resolve()
    for k in paths:
        dst=(root/k).resolve()
        if not dst.is_relative_to(root) or not k.startswith('vesuvius/'):raise ValueError(k)
        blob=git('-C','external/villa','show',base+':'+k)
        if blob.returncode==0:
            dst.parent.mkdir(parents=True,exist_ok=True)
            dst.write_bytes(blob.stdout)
    for p in patches:
        run=git('apply',str(p),cwd=root)
        if run.returncode:
            print(run.stderr.decode(errors='replace')[:500])
            res['failed']=p.name
            break
        res['applied'].append(p.name)
    changed=[]
    for k in paths:
        dst=root/k
        blob=git('-C','external/villa','show','HEAD:'+k)
        if not dst.exists() or blob.returncode!=0 or dst.read_bytes().replace(b'\r\n',b'\n')!=blob.stdout.replace(b'\r\n',b'\n'):
            changed.append(k)
    res.update(touched=len(paths),different_from_villa_head=changed)
print(res['applied'],res['touched'],len(changed))
Path(__file__).with_name('stack.json').write_text(json.dumps(res,indent=2))

