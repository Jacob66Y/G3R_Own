"""Bounded, lossless process caches and append-only timing publication."""
import atexit
import csv
import io
import json
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path


class ByteCache:
    def __init__(self, limit):
        self.limit=limit;self.bytes=0;self.items=OrderedDict()
        self.hits=0;self.misses=0

    def get(self,key,compute,size=None):
        if key in self.items:
            self.hits+=1;value,n=self.items.pop(key);self.items[key]=(value,n);return value
        self.misses+=1;value=compute()
        n=size(value) if size else value.numel()*value.element_size()
        if n<=self.limit:
            while self.bytes+n>self.limit:
                _,(_,removed)=self.items.popitem(last=False);self.bytes-=removed
            self.items[key]=(value,n);self.bytes+=n
        return value


def condition_key(path,row,resolution):
    if os.environ.get('REVIEW54_AOSS_ONLY')=='1':
        from g3r.storage.references import resolve
        path=resolve(path)
    path=Path(path).resolve();stat=path.stat()
    return (str(path),stat.st_size,stat.st_mtime_ns,resolution,
            json.dumps(row['bbox_to_world'],separators=(',',':')))


# RAM only. Fields from different view/depth/layout caches cannot collide.
SHAPE_CONDITIONS=ByteCache(12*1024**3)


class PreparedReads:
    names={'local_image_features.pt','ss_condition.pt','spatial_condition_32.pt','spatial_condition_64.pt'}
    def __init__(self):
        from concurrent.futures import ThreadPoolExecutor
        self.cache=ByteCache(512*1024**2);self.lock=threading.RLock()
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='condition-prefetch');self.pending=None

    def load(self,path):
        import torch
        if os.environ.get('REVIEW54_AOSS_ONLY')=='1':
            from g3r.storage.references import resolve
            path=resolve(path)
        p=Path(path).resolve();s=p.stat();key=(str(p),s.st_size,s.st_mtime_ns)
        def size(v):
            if isinstance(v,torch.Tensor):return v.numel()*v.element_size()
            if isinstance(v,dict):return sum(size(x) for x in v.values())
            if isinstance(v,(tuple,list)):return sum(size(x) for x in v)
            return 0
        with self.lock:
            return self.cache.get(key,lambda:torch.load(p,map_location='cpu',weights_only=False,mmap=False),size)

    def prefetch(self,folder):
        if self.pending is not None and not self.pending.done():return
        # One next component only; no unbounded read queue or global-field copy.
        def read_next():
            for name in sorted(self.names):
                p=Path(folder)/name
                if p.is_file():self.load(p)
        self.pending=self.pool.submit(read_next)


PREPARED_READS=PreparedReads()


class TimingJournal:
    def __init__(self,interval=30):
        self.interval=interval;self.records={};self.published={};self.dirty=set()
        self.lock=threading.RLock()

    def append(self,folder,record):
        folder=Path(folder)
        with self.lock:
            folder.mkdir(parents=True,exist_ok=True)
            journal=folder/'events.jsonl'
            if folder not in self.records:
                rows=[]
                if journal.exists():
                    # A killed final append can be incomplete; preceding lines
                    # remain independently recoverable.
                    damaged=False
                    for line in journal.read_text().splitlines():
                        try:rows.append(json.loads(line))
                        except json.JSONDecodeError:damaged=True
                    if damaged:
                        with journal.open('w') as f:
                            for row in rows:f.write(json.dumps(row)+'\n')
                elif (folder/'timings.json').exists():
                    rows=json.loads((folder/'timings.json').read_text())
                    with journal.open('w') as f:
                        for row in rows:f.write(json.dumps(row)+'\n')
                self.records[folder]=rows
            # One small shared append instead of full JSON/CSV write/readback.
            with journal.open('a') as f:f.write(json.dumps(record)+'\n')
            journal.chmod(0o666)
            self.records[folder].append(record);self.dirty.add(folder)
            if time.monotonic()-self.published.get(folder,0)>=self.interval:
                self._publish(folder)

    def _publish(self,folder):
        from .common import write
        rows=self.records[folder];write(folder/'timings.json',rows)
        stream=io.StringIO();fields=['stage','start_utc','seconds','status']
        writer=csv.DictWriter(stream,fieldnames=fields+['details']);writer.writeheader()
        for row in rows:
            writer.writerow({**{k:row[k] for k in fields},'details':json.dumps({k:v for k,v in row.items() if k not in fields})})
        tmp=folder/f'.timings.{os.getpid()}.csv.tmp';tmp.write_text(stream.getvalue());tmp.chmod(0o666);tmp.replace(folder/'timings.csv')
        self.published[folder]=time.monotonic();self.dirty.discard(folder)

    def flush(self):
        with self.lock:
            for folder in list(self.dirty):self._publish(folder)


TIMINGS=TimingJournal()
atexit.register(TIMINGS.flush)
