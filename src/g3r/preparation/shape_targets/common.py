import hashlib
import json
import os
from pathlib import Path

SCHEMA='sage_centered_shared64_v1'
def read(p): return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def atomic_json(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+f'.{os.getpid()}.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def jsonl(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+f'.{os.getpid()}.tmp')
    with t.open('w') as f:
        for r in rows:f.write(json.dumps(r,sort_keys=True)+'\n')
    t.replace(p)
def lines(p):
    with Path(p).open() as f:
        for line in f:
            if line.strip():yield json.loads(line)
def existing(p):
    p=Path(p)
    if p.exists():return p.resolve()
    s=str(p)
    for a,b in [('/mnt/5pb01/5pb01/hkust_data/','/mnt/5pb01/hkust_data/'),('/mnt/5pb01/hkust_data/','/mnt/5pb01/5pb01/hkust_data/')]:
        if s.startswith(a):
            q=Path(b+s[len(a):])
            if q.exists():return q.resolve()
    raise FileNotFoundError(p)
def fingerprint(p):
    p=existing(p);s=p.stat();return dict(path=str(p),size=s.st_size,mtime_ns=s.st_mtime_ns)
def safe_id(s):
    if not isinstance(s,str) or not s or s in ('.','..') or '/' in s or '\\' in s:raise ValueError('Unsafe ID')
    return s
def shard(s,n):return int(hashlib.sha256(s.encode()).hexdigest(),16)%n
def validate_pools(train,test):
    pools={};seen={}
    for name,paths in [('trainval',train),('test',test)]:
        for path in paths:
            path=existing(path)
            for r in lines(path):
                sid=safe_id(r['sample_id']);scene=safe_id(r['scene_id'])
                if r.get('split') not in (('train','val') if name=='trainval' else ('test',)):
                    raise ValueError(f'{name} contains wrong split: {sid}')
                if r.get('kind') not in ('object','chunk'):raise ValueError('Unsupported sample kind')
                r=dict(r,pool=name)
                for k in ('precomputed','image'):
                    q=Path(r[k]);r[k]=str(q if q.is_absolute() else path.parent/q)
                if sid in seen:
                    if seen[sid]!=r:raise ValueError('Conflicting sample or train/test overlap: '+sid)
                    continue
                seen[sid]=r;pools.setdefault(scene,[]).append(r)
    if not any(r['pool']=='test' for r in seen.values()):raise ValueError('Empty test pool')
    return pools
