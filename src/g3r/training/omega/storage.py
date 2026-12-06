"""Approved SSD paths, incremental staging, and immutable training index."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import time
from g3r.preparation.omega.common import read, digest, sha, stamp, check_stamp, lines, atomic_json, lock

DEFAULT_SOURCE=str(Path(os.environ.get('G3R_WRITE_ROOT','outputs'))/'omega-features')
DEFAULT_SSD='/opt/ssd/g3r/omega'
RECENT=str(Path(os.environ.get('G3R_WRITE_ROOT','outputs'))/'shape-targets')
# User-confirmed SSD share. Do not infer SSD backing from arbitrary NFS names.
SSD_NFS_SOURCE='10.138.121.61:/nvmenfs200T'
SSD_NFS_TARGET='/opt/ssd'


def mount_info(path):
    p=Path(path).resolve()
    while not p.exists():p=p.parent
    result=subprocess.run(['findmnt','-J','-T',str(p),'-o','TARGET,SOURCE,FSTYPE,MAJ:MIN'],capture_output=True,text=True,check=True)
    m=json.loads(result.stdout)['filesystems'][0]
    device=Path('/sys/dev/block')/m['maj:min']
    rotational=[]
    def scan(dev):
        dev=dev.resolve()
        slaves=list((dev/'slaves').glob('*'))
        if slaves:
            for slave in slaves:scan(slave)
        else:
            for parent in (dev,*dev.parents):
                f=parent/'queue/rotational'
                if f.is_file():rotational.append(int(f.read_text()));break
    if device.exists():scan(device)
    m['rotational']=rotational;m['path']=str(Path(path).resolve())
    return m


def require_ssd(path):
    m=mount_info(path)
    if m['fstype'] in ('nfs','nfs4'):
        if (m.get('source')==SSD_NFS_SOURCE and m.get('target')==SSD_NFS_TARGET
                and Path(path).resolve().is_relative_to(Path(SSD_NFS_TARGET))):
            return m
        raise ValueError('Not the approved SSD NFS export: '+json.dumps(m))
    # Other paths must be demonstrably local non-rotating storage.
    if m['fstype'] not in ('ext4','xfs','btrfs','f2fs','zfs'):
        raise ValueError('Not a local SSD filesystem: '+json.dumps(m))
    if not m['rotational'] or any(m['rotational']):
        raise ValueError('Cannot verify non-rotating backing devices: '+json.dumps(m))
    return m


def connect(path,readonly=False):
    # Production writers hold stage.lock.d for their entire lifetime. Readers
    # open only committed, immutable indices. Avoid NFS advisory locks; keep
    # SQLite's rollback journal and fsync durability (never WAL/shared memory).
    uri=Path(path).resolve().as_uri()
    return sqlite3.connect(uri+('?mode=ro&immutable=1' if readonly else '?nolock=1'),uri=True)


def new_tables(db):
    db.executescript('''CREATE TABLE IF NOT EXISTS files(source TEXT PRIMARY KEY,dest TEXT UNIQUE,original TEXT,local TEXT,checksum TEXT,copied INTEGER);
    CREATE TABLE IF NOT EXISTS samples(id INTEGER PRIMARY KEY,sample_id TEXT UNIQUE,kind TEXT,record TEXT);
    CREATE TABLE IF NOT EXISTS scenes(scene_id TEXT PRIMARY KEY,path TEXT,checksum TEXT);
    CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT);''')


def verify_ready(root,name='ready.json'):
    root=Path(root);require_ssd(root);done=read(root/name)
    if sha(root/'stage.sqlite')!=done['index_sha256']:raise ValueError('Staged index changed')
    db=connect(root/'stage.sqlite',True);devices=set();last=time.monotonic();count=0
    for dest,local in db.execute('SELECT dest,local FROM files'):
        if local is None:raise ValueError('Incomplete staged file')
        check_stamp(json.loads(local));device=Path(dest).stat().st_dev
        if device not in devices:require_ssd(dest);devices.add(device)
        count+=1
        if time.monotonic()-last>=15:print('[verify SSD]',count,'files',flush=True);last=time.monotonic()
    db.close();return done


class Stager:
    def __init__(self,root,allowed,mappings=()):
        self.root=Path(root).resolve();require_ssd(self.root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.db=connect(self.root/'stage.sqlite');new_tables(self.db)
        self.allowed=[Path(p).resolve() for p in allowed]
        self.mappings=[(Path(a).absolute(),Path(b).resolve()) for a,b in mappings]
        self.mounts={};self.seen=set();self.next_report=time.monotonic()

    def local(self,p):
        p=Path(p).resolve(); dev=p.stat().st_dev
        if dev not in self.mounts:
            try:require_ssd(p);self.mounts[dev]=True
            except ValueError:self.mounts[dev]=False
        return self.mounts[dev]

    def add(self,record,checksum=None):
        source=str(Path(record['path']).resolve())
        if source in self.seen:
            previous=self.db.execute('SELECT original FROM files WHERE source=?',(source,)).fetchone()
            if previous and json.loads(previous[0])!=record:raise ValueError('Conflicting dependency stamps: '+source)
            return
        self.seen.add(source);check_stamp(record)
        dest=Path(source);copied=False
        if not self.local(source):
            for a,b in self.mappings:
                if Path(source).is_relative_to(a):
                    dest=b/Path(source).relative_to(a)
                    require_ssd(dest)
                    if not dest.is_file() or dest.stat().st_size!=record['size'] or sha(dest)!=sha(source):
                        raise ValueError('Existing SSD mapping is not byte-identical: '+str(dest))
                    break
            else:
                if not any(Path(source).is_relative_to(p) for p in self.allowed):
                    raise ValueError('Old input is not on SSD. Mount its existing SSD copy, or add --map SOURCE_PREFIX=EXISTING_SSD_PREFIX; will not recopy old datasets: '+source)
                key=hashlib.sha256(source.encode()).hexdigest()
                dest=self.root/'new_files'/key[:2]/(key+Path(source).suffix);copied=True
        previous=self.db.execute('SELECT original,dest,checksum FROM files WHERE source=?',(source,)).fetchone()
        if previous and (json.loads(previous[0])!=record or previous[1]!=str(dest) or (checksum and previous[2] not in (None,checksum))):
            raise ValueError('Staging source/mapping changed: '+source)
        if not previous:
            self.db.execute('INSERT INTO files VALUES(?,?,?,?,?,?)',(source,str(dest),json.dumps(record),None,checksum,int(copied)))
        if time.monotonic()>=self.next_report:
            self.db.commit();print('[index]',len(self.seen),'unique dependencies',flush=True);self.next_report=time.monotonic()+15

    def copy(self):
        total=self.db.execute('SELECT SUM(json_extract(original,"$.size")) FROM files WHERE copied=1 AND local IS NULL').fetchone()[0] or 0
        free=shutil.disk_usage(self.root).free
        print('[storage plan]',json.dumps(dict(new_bytes_pending=total,free_bytes=free,files=len(self.seen))),flush=True)
        if total+10*2**30>free:raise ValueError('Insufficient SSD space (including 10 GiB reserve)')
        copied_bytes=0;last=time.monotonic()
        for source,destination,original,local,expected,copied in self.db.execute('SELECT * FROM files').fetchall():
            original=json.loads(original);check_stamp(original);dest=Path(destination)
            if local:
                check_stamp(json.loads(local));continue
            if copied:
                dest.parent.mkdir(parents=True,exist_ok=True);temp=dest.with_suffix(dest.suffix+'.partial')
                h=hashlib.sha256()
                try:
                    with open(source,'rb') as inp,open(temp,'wb') as out:
                        while block:=inp.read(16<<20):
                            out.write(block);h.update(block);copied_bytes+=len(block)
                            if time.monotonic()-last>=15:
                                print('[copy]',copied_bytes,'bytes this run;',source,flush=True);last=time.monotonic()
                        out.flush();os.fsync(out.fileno())
                    check_stamp(original)
                    if expected and h.hexdigest()!=expected:raise ValueError('Feature SHA256 mismatch: '+source)
                    os.utime(temp,ns=(Path(source).stat().st_atime_ns,original['mtime_ns']))
                    temp.replace(dest);expected=h.hexdigest()
                finally:temp.unlink(missing_ok=True)
            elif expected and sha(dest)!=expected:
                raise ValueError('Existing feature SHA256 mismatch: '+str(dest))
            self.db.execute('UPDATE files SET local=?,checksum=? WHERE source=?',(json.dumps(stamp(dest)),expected,source));self.db.commit()
        print('[copy complete] All training file references resolve to approved SSD storage',flush=True)


def stage(a):
    root=Path(a.source).resolve();contract=read(root/'contract.json');done=read(root/'complete.json')
    from g3r.preparation.omega.common import SCHEMA
    if not done.get('complete') or done.get('schema')!=SCHEMA or done['contract_hash']!=digest(contract):raise ValueError('Finalize preparation first')
    if contract.get('channels')!=9216 or contract.get('layers')!=[4,11,17,23] or contract.get('hidden')!=1024:
        raise ValueError('Wrong feature/aggregation contract')
    identity=dict(source=str(root),complete_sha256=sha(root/'complete.json'),contract_hash=done['contract_hash'],mappings=a.map)
    destination=Path(a.ssd).resolve();print('[SSD destination]',json.dumps(require_ssd(destination)),flush=True)
    with lock(destination/'stage.lock.d'):
        if (destination/'ready.json').exists():
            ready=verify_ready(destination)
            if ready['source']!=identity:raise ValueError('SSD staging identity changed')
            print('[SSD READY] Already staged and verified:',destination,flush=True);return
        s=Stager(destination,[root,a.recent_shape],[x.split('=',1) for x in a.map])
        previous=s.db.execute('SELECT value FROM meta WHERE key="source"').fetchone()
        if previous and json.loads(previous[0])!=identity:raise ValueError('SSD staging identity changed; use another destination')
        s.db.execute('INSERT OR IGNORE INTO meta VALUES("source",?)',(json.dumps(identity),))
        # Both manifests must describe exactly the same samples except for stage.
        for stage_name in ('ss','shape'):
            info=done['manifests'][stage_name]
            if sha(info['path'])!=info['sha256']:raise ValueError('Prepared manifest hash changed')
        from itertools import zip_longest
        count=0;scene_seen=set()
        for ss,shape_row in zip_longest(lines(done['manifests']['ss']['path']),lines(done['manifests']['shape']['path'])):
            if ss is None or shape_row is None:raise ValueError('Stage coverage differs')
            row=dict(ss);row.pop('stage');other=dict(shape_row);other.pop('stage')
            if row!=other or row['split'] not in ('train','val') or row['kind'] not in ('object','chunk') or row['pool']!='trainval' or row['schema']!=SCHEMA:raise ValueError('Stage manifests differ or invalid pool')
            count+=1
            for key in ('bbox_fingerprint','image_fingerprint'):s.add(row[key])
            for key in ('ss_target','shape_target'):s.add(row[key]['fingerprint'])
            sid=row['scene_id']
            if sid not in scene_seen:
                feature=Path(row['scene_features']);receipt=read(feature.with_name('features.receipt.json'))
                if not receipt.get('complete') or receipt['contract_hash']!=done['contract_hash']:raise ValueError('Feature receipt mismatch')
                matching=[x for x in receipt['outputs'] if Path(x['path']).resolve()==feature.resolve()]
                if len(matching)!=1:raise ValueError('Missing feature output stamp')
                s.add(matching[0],receipt['sha256']);scene_seen.add(sid)
                s.db.execute('INSERT OR REPLACE INTO scenes VALUES(?,?,?)',(sid,str(feature.resolve()),receipt['sha256']))
            encoded=json.dumps(row,sort_keys=True)
            prior=s.db.execute('SELECT record FROM samples WHERE id=?',(count,)).fetchone()
            if prior and prior[0]!=encoded:raise ValueError('Sample order/content changed')
            s.db.execute('INSERT OR IGNORE INTO samples VALUES(?,?,?,?)',(count,row['sample_id'],row['kind'],encoded))
        if count!=done['samples'] or len(scene_seen)!=done['scenes'] or s.db.execute('SELECT COUNT(*) FROM samples').fetchone()[0]!=count:raise ValueError('Incomplete/duplicate preparation coverage')
        s.db.commit()
        if a.plan_only:
            print('[plan only]',count,'samples;',len(scene_seen),'scenes;',s.db.execute('SELECT SUM(json_extract(original,"$.size")) FROM files WHERE copied=1').fetchone()[0],'new bytes',flush=True);return
        s.copy();s.db.close()
        if sha(root/'complete.json')!=identity['complete_sha256']:raise ValueError('Preparation changed during staging')
        dino=[dict(name=str(Path(r['fingerprint']['path']).relative_to(contract['dino_root'])),sha256=r['sha256']) for r in contract['models']['dino']]
        atomic_json(destination/'ready.json',dict(format=1,source=identity,samples=count,scenes=len(scene_seen),dino=dino,index_sha256=sha(destination/'stage.sqlite')))
        print('[SSD READY]',destination,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',default=DEFAULT_SOURCE);p.add_argument('--ssd',default=DEFAULT_SSD)
    p.add_argument('--recent-shape',default=RECENT);p.add_argument('--map',action='append',default=[])
    p.add_argument('--plan-only',action='store_true');a=p.parse_args();stage(a)

if __name__=='__main__':main()
