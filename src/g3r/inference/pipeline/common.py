"""Shared contracts and durable, CUDA-synchronized stage timing."""
import csv, hashlib, io, json, os, tempfile, threading, time
from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from g3r.data.cameras import normalize_camera, depth, uniform
ROOT=Path(os.environ.get('G3R_PROJECT_ROOT',Path.cwd()))
WORK=ROOT
PACKAGE=Path(__file__).resolve().parent
OUT=Path(os.environ.get('GENRECON_PIPELINE_OUT',str(ROOT/'results/inference_pipeline')))
PYTHON=Path(__import__('sys').executable)
VGGT=WORK/'projects/vggt-omega'
VGGT_PYTHON=WORK/'envs/miniconda3/envs/vggt_omega/bin/python'
def read(p):
 if os.environ.get('REVIEW54_AOSS_ONLY')=='1':
  from g3r.storage.references import resolve
  p=resolve(p)
 from g3r.inference.settings import read_config
 return read_config(p)
def write(p,v):
 # A process/thread must own its temporary name: workers can publish metadata
 # to the same destination concurrently. The destination is last-writer-wins.
 payload=json.dumps(v,indent=2,allow_nan=False)+'\n'
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=p.parent,
                                 prefix='.'+p.name+'.',suffix='.tmp',delete=False) as f:
  q=Path(f.name)
  try:
   f.write(payload);f.close()
   # Opt-in for a user-authorized shared output tree. NamedTemporaryFile
   # otherwise retains mode 0600 even when the job's umask permits sharing.
   shared=os.environ.get('GENRECON_SHARED_OUTPUT_ROOT')
   if shared and p.resolve().is_relative_to(Path(shared).resolve()):q.chmod(0o666)
   q.replace(p)
  finally:
   q.unlink(missing_ok=True)
def sha(p):
 if os.environ.get('REVIEW54_AOSS_ONLY')=='1':
  from g3r.storage.references import resolve
  p=resolve(p)
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def seed(*parts):return int(hashlib.sha256((':'.join(map(str,parts))).encode()).hexdigest()[:8],16)%(2**31)
def case_dir(case):return OUT/'cases'/case['id']
def manifest():return read(OUT/'manifest.json')
def config():return read(OUT/'resolved_config.json')
_METHOD_OVERRIDE=ContextVar('inference_method_override',default=None)
@contextmanager
def method_scope(methods=None):
 if methods is not None and (not methods or not set(methods)<=set(METHODS)):raise ValueError('Invalid inference methods')
 token=_METHOD_OVERRIDE.set(methods)
 try:yield
 finally:_METHOD_OVERRIDE.reset(token)
def selected_methods():
 override=_METHOD_OVERRIDE.get()
 return list(override) if override is not None else (['direct','inverse_exponential'] if config()['method']=='both' else [dict(direct='direct',inverse='inverse_exponential')[config()['method']]])
BLEND=dict(read(PACKAGE/'defaults.json')['blend'],near='max_pool_(condition_resolution/16)(observed * exp(-abs(tsdf)/0.25))',latent_resolution=16)
METHODS=['direct','inverse_exponential']
_TIMING_SCOPE=ContextVar('genrecon_timing_scope',default=None)
_TIMING_LOCK=threading.RLock()
_TIMING_RECORDS={}

def record_timing_legacy(folder,record):
 """Keep an authoritative local journal; remote snapshots are not a database.

 Each worker owns its timing folder. Threads in that worker serialize updates.
 A damaged object-store snapshot must not interrupt model execution or hide its
 original exception. The local journal is retained and its path printed.
 """
 with _TIMING_LOCK:
  key=(os.getpid(),str(folder))
  if key not in _TIMING_RECORDS:
   backup=Path(tempfile.mkdtemp(prefix=f'genrecon-timing-{os.getpid()}-'))
   path=folder/'timings.json'
   rows=[]
   if path.exists():
    try:
     rows=read(path)
     if not isinstance(rows,list):raise ValueError('Expected a timing list')
    except (OSError,ValueError) as error:
     try:(backup/'damaged_remote.json').write_bytes(path.read_bytes())
     except OSError:pass
     rows=[]
     print('[TIMING WARNING] Cannot recover prior snapshot:',path,repr(error),flush=True)
   _TIMING_RECORDS[key]=(rows,backup)
   print('[TIMING JOURNAL]',backup,'->',folder,flush=True)
  rows,backup=_TIMING_RECORDS[key]
  rows.append(record)
  write(backup/'timings.json',rows)
  stream=io.StringIO(newline='')
  fields=['stage','start_utc','seconds','status']
  writer=csv.DictWriter(stream,fieldnames=fields+['details']);writer.writeheader()
  for row in rows:
   writer.writerow({**{k:row[k] for k in fields},'details':json.dumps({k:v for k,v in row.items() if k not in fields})})
  (backup/'timings.csv').write_text(stream.getvalue())
  for attempt in range(3):
   try:
    write(folder/'timings.json',rows)
    if read(folder/'timings.json')!=rows:raise ValueError('Timing snapshot readback mismatch')
    with tempfile.NamedTemporaryFile(mode='w',dir=folder,prefix='.timings-',delete=False) as f:
     temporary=Path(f.name)
     try:
      f.write(stream.getvalue());f.close();temporary.replace(folder/'timings.csv')
     finally:temporary.unlink(missing_ok=True)
    return
   except (OSError,ValueError) as error:
    if attempt==2:
     print('[TIMING WARNING] Snapshot publication failed; complete records retained at',backup,repr(error),flush=True)
def record_timing(folder,record):
 if os.environ.get('REVIEW54_THROUGHPUT')!='1':return record_timing_legacy(folder,record)
 from .throughput_cache import TIMINGS
 TIMINGS.append(folder,record)

def flush_timings():
 from .throughput_cache import TIMINGS
 TIMINGS.flush()

@contextmanager
def timing_scope(tag):
 token=_TIMING_SCOPE.set(tag)
 try:yield
 finally:_TIMING_SCOPE.reset(token)
def sync():
 import sys
 t=sys.modules.get('torch')
 if t is not None and t.cuda.is_initialized():t.cuda.synchronize()
@contextmanager
def timed(stage,**details):
 tag=_TIMING_SCOPE.get() or os.environ.get('GENRECON_TIMING_TAG')
 folder=OUT/'worker_timings'/tag if tag else OUT
 sync();start=time.perf_counter();record=dict(stage=stage,start_utc=datetime.now(timezone.utc).isoformat(),**details)
 print('[START]',stage,details,flush=True)
 try:
  yield
  sync();record['status']='complete'
 except BaseException as e:
  record.update(status='failed',error=repr(e));raise
 finally:
  record['seconds']=time.perf_counter()-start
  try:record_timing(folder,record)
  except Exception as error:
   print('[TIMING WARNING] Failed to persist record:',repr(error),json.dumps(record),flush=True)
  print('[END]',stage,record['status'],round(record['seconds'],3),'s',flush=True)
