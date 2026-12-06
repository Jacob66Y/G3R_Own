#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
import subprocess
import sys
from g3r.training.omega.storage import DEFAULT_SSD,require_ssd
from g3r.preparation.omega.common import read,sha,atomic_json,lock,stamp,check_stamp

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('ss','shape'));p.add_argument('--data',default=DEFAULT_SSD)
    p.add_argument('--output',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--dino',default='/app/models/genrecon/facebook/dinov3-vitl16-pretrain-lvd1689m')
    p.add_argument('--smoke',action='store_true');p.add_argument('--omega-probability',type=float,default=.5);p.add_argument('--aggregation-block',type=int,default=128)
    p.add_argument('--learning-rate',type=float);p.add_argument('--max-steps',type=int);p.add_argument('--save-every',type=int)
    p.add_argument('--master-port',type=int);a=p.parse_args()
    if not 0<=a.omega_probability<=1 or a.aggregation_block<1:raise ValueError('Invalid camera probability/aggregation block')
    import math
    if a.learning_rate is not None and (not math.isfinite(a.learning_rate) or a.learning_rate<=0):raise ValueError('Invalid learning rate')
    if any(x is not None and x<1 for x in (a.max_steps,a.save_every)):raise ValueError('Steps/save interval must be positive')
    require_ssd(a.data);ready=read(Path(a.data)/'ready.json')
    if sha(Path(a.data)/'stage.sqlite')!=ready['index_sha256']:raise ValueError('Staged index changed')
    out=Path(a.output).absolute()
    checkpoint=Path(a.checkpoint)
    if not checkpoint.is_file() or not (Path(a.dino)/'config.json').is_file():raise FileNotFoundError('Released checkpoint or local DINO not found')
    config=dict(stage=a.stage,data=str(Path(a.data).resolve()),output=str(out),checkpoint=str(checkpoint),dino=a.dino,
        steps=2 if a.smoke else 1000000,save_every=2 if a.smoke else 20000,lr=5e-5 if a.stage=='ss' else 3e-5,
        seed=20261027,omega_probability=a.omega_probability,aggregation_block=a.aggregation_block,code_sha256=sha(HERE/'SHA256SUMS'),data_index_sha256=ready['index_sha256'])
    if a.learning_rate is not None:config['lr']=a.learning_rate
    if not a.smoke:
        if a.max_steps is not None:config['steps']=a.max_steps
        if a.save_every is not None:config['save_every']=a.save_every
    with lock(out/'launch.lock.d'):
        provenance=out/'initializer.json'
        if provenance.exists():
            inputs=read(provenance)
            for record in inputs['files']:check_stamp(record['fingerprint'])
            if inputs['checkpoint']!=str(checkpoint) or inputs['dino']!=a.dino:raise ValueError('Initializer locations changed')
        else:
            files=[checkpoint,*[Path(a.dino)/r['name'] for r in ready['dino']]]
            if not any(p.suffix=='.safetensors' for p in files):raise FileNotFoundError('Local DINO weights missing')
            records=[]
            for path in files:
                print('[initializer hash]',path,flush=True);records.append(dict(fingerprint=stamp(path),sha256=sha(path)))
            expected={str((Path(a.dino)/r['name']).resolve()):r['sha256'] for r in ready['dino']}
            for record in records:
                path=record['fingerprint']['path']
                if path in expected and record['sha256']!=expected[path]:raise ValueError('DINO differs from prepared cached features: '+path)
            inputs=dict(checkpoint=str(checkpoint),dino=a.dino,files=records);atomic_json(provenance,inputs)
        config['initializer_sha256']=sha(provenance)
        recipe=out/'recipe.json'
        if recipe.exists() and read(recipe)!=config:raise ValueError('Run configuration changed; use a new output')
        if not recipe.exists() and (out/'latest.json').exists():raise ValueError('Untracked checkpoint')
        atomic_json(recipe,config)
        committed=sorted((out/'ckpts').glob('step[0-9]*/complete.json'))
        if committed:
            newest=committed[-1];record=read(newest)
            if newest.parent.name!=f"step{record['step']:07d}":raise ValueError('Checkpoint directory/step mismatch')
            # Recover a commit written just before a crash updating latest.json.
            # Rank zero verifies all member hashes before loading any tensors.
            atomic_json(out/'latest.json',dict(step=record['step'],folder=str(newest.parent)))
        (out/'pause.request').unlink(missing_ok=True)
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count()!=8:raise ValueError('Expose exactly eight GPUs for this stage')
        print('[launch]',config,flush=True)
        subprocess.run([sys.executable,'-u','-m','torch.distributed.run','--nnodes=1','--nproc_per_node=8','--master_addr=127.0.0.1',
            '--master_port='+str(a.master_port or (29941 if a.stage=='ss' else 29942)),'--module','g3r.training.omega.train','--config',str(recipe)],check=True)

if __name__=='__main__':main()
