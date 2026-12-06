"""Prepare missing stage-specific shape targets, reusing the finalized bbox14 cache."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import subprocess
import sys
import time
from g3r.preparation.shape_targets.common import read,digest,sha,atomic_json,jsonl,lines,fingerprint,existing
from g3r.preparation.shape_targets.directory_lock import directory_lock

HERE=Path(__file__).resolve().parent


def initialize(pool,cache,output,checkpoint,models_root,reuse_cache=None,dino=None):
    c=read(Path(cache)/'dataset_contract.json');target=read(Path(c['target_cache'])/'dataset_contract.json')
    pooldata=read(pool)
    contract=dict(schema='bbox14_shape_targets_v1',bbox_contract=digest(c),pool=pooldata,
                  shape_checkpoint=fingerprint(checkpoint),models_root=str(models_root),
                  dino_root=str(dino or Path(models_root)/'genrecon/facebook/dinov3-vitl16-pretrain-lvd1689m'),
                  clean_root=target['clean_root'],original_control=target['base_control'],
                  target_policy='structure_only_chunks_unchanged_objects',resolution=32,geometry_resolution=512,
                  global_policy='released_shape_aggregator_native32_floor0_fp32',
                  code_sha256=sha(HERE/'SHA256SUMS'),reuse_cache=None)
    candidates={};groups=defaultdict(list)
    if reuse_cache and (Path(reuse_cache)/'complete.json').exists():
        root=Path(reuse_cache);rc=read(root/'dataset_contract.json');done=read(root/'complete.json')
        if not done['complete'] or done['contract_hash']!=digest(rc):raise ValueError('Invalid reuse cache receipt')
        if rc['global_policy']!=contract['global_policy'] or rc['shape_output_resolution']!=512 or rc['shape_latent_resolution']!=32:
            raise ValueError('Incompatible shape reuse cache')
        old_ckpt=existing(rc['shape_checkpoint']['path'])
        if not os.path.samefile(old_ckpt,existing(checkpoint)):
            if sha(old_ckpt)!=sha(checkpoint):raise ValueError('Reuse cache uses a different shape aggregator')
        contract['reuse_cache']=dict(path=str(root),contract=digest(rc),manifests={})
        for kind in ('objects','chunks'):
            path=root/'splits'/kind/'trainval.jsonl'
            print('[shape reuse inventory]',path,'metadata only',flush=True)
            contract['reuse_cache']['manifests'][kind]=fingerprint(path)
            for r in lines(path):
                if r['pool']!='trainval' or r['split'] not in ('train','val'):raise ValueError('Test contamination in reuse manifest')
                if r['sample_id'] in candidates:raise ValueError('Duplicate reuse candidate')
                candidates[r['sample_id']]=dict(r,shape_contract_hash=digest(rc))
                if len(candidates)%50000==0:print('[shape reuse inventory]',len(candidates),'rows',flush=True)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    marker=output/'contract.json'
    if marker.exists():
        if read(marker)!=contract:raise ValueError('Shape preparation contract changed; use new output')
        print('[shape init] existing frozen plan',output,flush=True)
        return contract
    seen=set()
    for part in pooldata['parts']:
        for r in lines(part['manifest']):
            if r['sample_id'] in seen or r['pool']!='trainval' or r['split'] not in ('train','val'):raise ValueError('Duplicate/test sample')
            seen.add(r['sample_id'])
            r=dict(r,reuse_shape=candidates.get(r['sample_id']))
            groups[r['scene_id']].append(r)
    for i,(scene,rows) in enumerate(sorted(groups.items()),1):
        atomic_json(output/'jobs'/f'{scene}.json',rows)
        if i%100==0:print('[shape jobs]',i,'/',len(groups),flush=True)
    atomic_json(output/'inventory.json',dict(scenes=sorted(groups),samples=len(seen)))
    atomic_json(marker,contract)
    print('[shape initialized]',len(groups),'scenes',len(seen),'samples; candidate metadata only',flush=True)
    return contract


def finalize(output):
    output=Path(output);c=read(output/'contract.json');inv=read(output/'inventory.json');allrows=[];seen=set()
    for scene in inv['scenes']:
        receipt=read(output/'receipts'/f'{scene}.json')
        if not receipt['complete'] or receipt['contract_hash']!=digest(c):raise ValueError('Incomplete shape scene')
        path=Path(receipt['manifest'])
        if sha(path)!=receipt['manifest_sha256']:raise ValueError('Shape scene manifest changed')
        expected={r['sample_id'] for r in read(output/'jobs'/f'{scene}.json')};actual=set()
        for r in lines(path):
            if r['sample_id'] in seen or r['split'] not in ('train','val'):raise ValueError('Duplicate/test shape')
            if fingerprint(r['path'])!=r['fingerprint']:raise ValueError('Missing/changed prepared shape')
            seen.add(r['sample_id']);actual.add(r['sample_id']);allrows.append(r)
        if actual!=expected:raise ValueError('Shape scene coverage mismatch')
    if len(seen)!=inv['samples']:raise ValueError('Shape coverage mismatch')
    path=output/'trainval.jsonl';jsonl(path,allrows)
    atomic_json(output/'complete.json',dict(complete=True,contract_hash=digest(c),samples=len(seen),manifest_sha256=sha(path)))
    print('[SHAPE DATA READY]',path,len(seen),flush=True)


def run(a):
    output=Path(a.output)
    with directory_lock(output/'prepare.lock.d'):
        initialize(a.pool,a.cache,output,a.checkpoint,a.models_root,a.reuse_cache,a.dino)
        if (output/'complete.json').exists():
            done=read(output/'complete.json')
            if done['complete'] and done['contract_hash']==digest(read(output/'contract.json')) and sha(output/'trainval.jsonl')==done['manifest_sha256']:
                print('[SHAPE DATA READY] completed receipts reused',flush=True);return
            raise ValueError('Invalid completed shape cache')
        devices=os.environ.get('CUDA_VISIBLE_DEVICES','0,1,2,3,4,5,6,7').split(',')
        if len(devices)!=8:raise ValueError('Shape preparation expects eight GPUs')
        scenes=read(output/'inventory.json')['scenes'];processes=[];streams=[]
        try:
            for i,gpu in enumerate(devices):
                jobs=scenes[i::8]
                if not jobs:continue
                path=output/f'worker_{i}_jobs.json';atomic_json(path,jobs)
                logfile=output/f'worker_{i}.log';stream=logfile.open('a');streams.append(stream)
                processes.append(subprocess.Popen([sys.executable,'-u','-m','g3r.preparation.shape_targets.worker','--output',str(output),'--jobs',str(path)],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=stream,stderr=subprocess.STDOUT))
                print('[shape worker]',i,logfile,flush=True)
            tick=0
            while any(p.poll() is None for p in processes):
                if any(p.poll() not in (None,0) for p in processes):raise RuntimeError('Shape worker failed; inspect worker logs; rerun resumes completed scenes')
                if tick%15==0:print('[shape progress]',len(list((output/'receipts').glob('*.json'))),'/',len(scenes),'scenes',flush=True)
                time.sleep(2);tick+=1
            if any(p.returncode for p in processes):raise RuntimeError('Shape preparation failed')
        finally:
            for p in processes:
                if p.poll() is None:p.terminate()
            for p in processes:p.wait()
            for stream in streams:stream.close()
        finalize(output)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pool',required=True);p.add_argument('--cache',required=True)
    p.add_argument('--output',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--models-root',default='/app/models');p.add_argument('--dino');p.add_argument('--reuse-cache');a=p.parse_args()
    Path(a.output).mkdir(parents=True,exist_ok=True)
    run(a)
