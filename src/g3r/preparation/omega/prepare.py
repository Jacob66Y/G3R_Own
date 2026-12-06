#!/usr/bin/env python3
"""Prepare shared DINO+Omega input features and reusable SS/shape supervision."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from g3r.preparation.omega.common import *

DEFAULT_OUTPUT=WRITE/'data/bbox12_dino_omega_icp_r3_20261118'
DEFAULT_CACHE='/opt/ssd/datasets/SAGE-10k/reverse_training_cache/sage_bbox12_signed64_dual_cache_20261031_r2'


def check_env(omega_python=None):
    import torch
    from g3r.preparation.omega.features import runtime_paths
    runtime_paths()
    from transformers import DINOv3ViTModel
    from g3r.data.scene_images.get_images import SageImageSelecter
    from g3r.data.scene_images.get_chunks import SageGtChunker
    import cv2, trimesh, scipy
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 GPU required')
    print('[environment]',sys.version,'torch',torch.__version__,flush=True)
    for i in range(torch.cuda.device_count()):print('[GPU]',i,torch.cuda.get_device_name(i),flush=True)
    omega_python=omega_python or os.environ.get('VGGT_NOISE_PYTHON')
    if not omega_python:raise ValueError('Source existing ICP remote.env and addon runtime.env first')
    env=dict(os.environ,PYTHONPATH=os.environ.get('PYTHONPATH','')+':'+str(Path(__file__).resolve().parents[2]/'features/omega_vendor'));env.pop('PYTHONHOME',None)
    subprocess.run([omega_python,'-c',
        'import torch; from vggt_omega.models.vggt_omega import VGGTOmega; from vggt_omega.utils.load_fn import load_and_preprocess_images; '
        'assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print("[existing Omega runtime OK]",torch.__version__)'],env=env,check=True)
    print('[environment OK] frozen image extraction imports available; --encode-missing additionally requires the existing o_voxel/shape encoder stack',flush=True)


def run(a):
    verify_code()
    from g3r.preparation.omega.worker import verify_inputs
    out=write_path(a.output);c=read(out/'contract.json'); verify_inputs(c)
    inventory=read(out/'inventory.json')
    if sha(out/'inventory.json')!=c['inventory_sha256']:raise ValueError('Inventory changed')
    node=a.node_rank; scenes=inventory['assignments'][str(node)]
    if not a.audit:
        check_env(c['omega_python'])
        import torch
        if torch.cuda.device_count()<c['workers_per_node']:raise ValueError('Not enough CUDA devices for requested workers')
    devices=os.environ.get('CUDA_VISIBLE_DEVICES','0,1,2,3,4,5,6,7').split(',')
    if not a.audit and len(devices)<c['workers_per_node']:raise ValueError('Not enough visible GPUs')
    processes=[];streams=[]
    def interrupted(signum,frame):raise KeyboardInterrupt(f'Signal {signum}')
    previous={s:signal.signal(s,interrupted) for s in (signal.SIGTERM,signal.SIGINT)}
    with lock(out/f'node_{node}.lock.d') as lease:
        try:
            for worker in range(c['workers_per_node']):
                jobs=scenes[worker::c['workers_per_node']]
                if not jobs:continue
                name=f'node{node}_worker{worker}'+('_audit' if a.audit else '')
                path=out/'assignments'/f'{name}.json';atomic_json(path,jobs)
                log=out/'logs'/f'{name}.log';log.parent.mkdir(parents=True,exist_ok=True)
                stream=log.open('a');streams.append(stream)
                runtime=write_path(out/'runtime'/name);runtime.mkdir(parents=True,exist_ok=True)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[worker%len(devices)],CUDA_CACHE_DISABLE='1')
                for key,sub in [('TMPDIR','tmp'),('TMP','tmp'),('TEMP','tmp'),('XDG_CACHE_HOME','cache'),
                    ('TORCH_EXTENSIONS_DIR','torch_extensions'),('TRITON_CACHE_DIR','triton'),
                    ('TORCHINDUCTOR_CACHE_DIR','inductor'),('MPLCONFIGDIR','matplotlib'),('NUMBA_CACHE_DIR','numba')]:
                    p=runtime/sub;p.mkdir(parents=True,exist_ok=True);env[key]=str(p)
                command=[sys.executable,'-u','-m','g3r.preparation.omega.worker','--output',str(out),'--jobs',str(path),'--worker',name]
                if a.audit:command.append('--audit')
                processes.append(subprocess.Popen(command,cwd=HERE,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True))
                print('[worker]',name,'pid',processes[-1].pid,'log',log,flush=True)
            tick=0
            while any(p.poll() is None for p in processes):
                if any(p.poll() not in (None,0) for p in processes):raise RuntimeError('Worker failed; inspect node logs/errors. Re-running resumes verified outputs.')
                if tick%15==0:
                    print('[progress]',time.strftime('%Y-%m-%d %H:%M:%S'),'node',node,
                          'live workers',sum(p.poll() is None for p in processes),flush=True)
                time.sleep(2);tick+=1
            if any(p.returncode for p in processes):raise RuntimeError('Worker failed; see logs')
        finally:
            active=[p for p in processes if p.poll() is None]
            lease['preserve']=bool(active)
            for p in active:
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass
            deadline=time.monotonic()+15
            while any(p.poll() is None for p in active) and time.monotonic()<deadline:time.sleep(.2)
            for p in active:
                if p.poll() is None:
                    try:os.killpg(p.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
            for p in active:
                try:p.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    lease['preserve']=True
                    raise RuntimeError('Worker did not exit (possible storage wait). Preserve node/scene locks and inspect before restarting.')
            lease['preserve']=False
            for stream in streams:stream.close()
            for s,handler in previous.items():signal.signal(s,handler)
    print('[NODE DONE]',node,'audit' if a.audit else 'preparation','; run status, then finalize after BOTH nodes finish',flush=True)


def status(out):
    c=read(out/'contract.json');inventory=read(out/'inventory.json');missing=[];audited=0;reused=0;finished=0
    for sid in inventory['scenes']:
        finished+=int((out/'receipts'/f'{sid}.json').exists())
        path=out/'audits'/f'{sid}.json'
        if path.exists():
            report=read(path)
            if report['contract_hash']!=digest(c):raise ValueError('Wrong audit contract')
            audited+=1;reused+=report['shape_reused'];missing+=report['missing']
    print(json.dumps(dict(scenes_total=len(inventory['scenes']),scenes_complete=finished,scenes_target_audited=audited,
        shape_reused=reused,shape_missing_at_audit=len(missing),missing_examples=missing[:12]),indent=2),flush=True)
    atomic_json(out/'target_audit_summary.json',dict(scenes_audited=audited,shape_reused=reused,missing=missing))


def finalize(out,deep=False):
    verify_code()
    from g3r.preparation.omega.worker import verify_inputs,verify_receipt
    c=read(out/'contract.json');verify_inputs(c);inv=read(out/'inventory.json')
    if sha(out/'inventory.json')!=c['inventory_sha256']:raise ValueError('Inventory changed')
    rows=[];seen=set()
    with lock(out/'finalize.lock.d'):
        for sid in inv['scenes']:
            if sha(out/'jobs'/f'{sid}.json')!=c['jobs_sha256'][sid]:raise ValueError('Changed scene jobs')
            receipt=verify_receipt(out/'receipts'/f'{sid}.json',c)
            if sha(receipt['manifest'])!=receipt['manifest_sha256']:raise ValueError('Changed scene manifest')
            feature_receipt=verify_receipt(out/'scenes'/sid/'features.receipt.json',c)
            if deep and sha(feature_receipt['outputs'][0]['path'])!=feature_receipt['sha256']:
                raise ValueError('Corrupt feature payload')
            expected={r['sample_id'] for r in read(out/'jobs'/f'{sid}.json')}; actual=set()
            for row in lines(receipt['manifest']):
                identity=row['sample_id']
                if identity in seen or row['scene_id']!=sid or row['split'] not in ('train','val') or row['pool']!='trainval':
                    raise ValueError('Duplicate sample, wrong scene, or test leakage')
                sr=verify_receipt(out/'scenes'/sid/'samples'/identity/'receipt.json',c)
                if sr['record']!=row:raise ValueError('Sample/manifest mismatch')
                seen.add(identity);actual.add(identity);rows.append(row)
            if actual!=expected:raise ValueError('Incomplete scene coverage')
        if len(seen)!=inv['samples']:raise ValueError('Incomplete sample coverage')
        manifests={}
        for stage in ('ss','shape'):
            path=out/f'{stage}_trainval.jsonl'
            atomic_bytes(path,(''.join(json.dumps(dict(r,stage=stage),sort_keys=True)+'\n' for r in rows)).encode())
            manifests[stage]=dict(path=str(path),sha256=sha(path))
        atomic_json(out/'complete.json',dict(complete=True,schema=SCHEMA,contract_hash=digest(c),samples=len(rows),
            scenes=len(inv['scenes']),manifests=manifests))
    print('[DATA READY]',len(rows),'paired SS/shape targets; shared per-view features',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    init=sub.add_parser('init');init.add_argument('--output',default=str(DEFAULT_OUTPUT));init.add_argument('--cache',default=DEFAULT_CACHE)
    init.add_argument('--omega-checkpoint',default=os.environ.get('VGGT_NOISE_CHECKPOINT'))
    init.add_argument('--omega-python',default=os.environ.get('VGGT_NOISE_PYTHON'))
    from g3r.preparation.omega.icp import DEFAULT_SIDECAR
    init.add_argument('--icp-root',default=os.environ.get('OMEGA_ICP_ROOT'),required=not bool(os.environ.get('OMEGA_ICP_ROOT')))
    init.add_argument('--camera-qc',choices=('exclude','keep'),default='exclude',help='Exclude flagged/unchecked final ICP camera views from lifting, or explicitly retain them')
    init.add_argument('--dino',default='/app/models/genrecon/facebook/dinov3-vitl16-pretrain-lvd1689m')
    init.add_argument('--models-root',default='/app/models');init.add_argument('--workers',type=int,choices=range(1,9),default=8)
    init.add_argument('--reuse-shape',default='/opt/ssd/datasets/SAGE-10k/reverse_training_cache/sage_shape64_retain100_20261024')
    init.add_argument('--recent-shape',default=str(WRITE/'data/bbox14_shape_drop100_gb64_c40_20261118'))
    init.add_argument('--encode-missing',action='store_true',help='Allow exact old mesh->encoder path only for missing/incompatible shape targets; default reuse only')
    init.add_argument('--limit-scenes',type=int)
    runp=sub.add_parser('run');runp.add_argument('--output',default=str(DEFAULT_OUTPUT));runp.add_argument('--node-rank',type=int,choices=(0,1),required=True)
    runp.add_argument('--audit',action='store_true',help='Validate target reuse and ICP/RGB identities; no GPU feature extraction or latent encoding')
    for name in ('status','finalize','validate-reader'):
        parser=sub.add_parser(name);parser.add_argument('--output',default=str(DEFAULT_OUTPUT))
        if name=='finalize':parser.add_argument('--deep',action='store_true',help='Also re-read and hash all feature payloads')
    sub.add_parser('check-env')
    a=p.parse_args()
    if a.command=='init':
        from g3r.preparation.omega.plan import initialize
        if a.limit_scenes is not None and a.limit_scenes<1:p.error('--limit-scenes must be positive')
        if not a.omega_python or not a.omega_checkpoint:p.error('Existing VGGT_NOISE_PYTHON and VGGT_NOISE_CHECKPOINT are required')
        initialize(a)
    elif a.command=='run':run(a)
    elif a.command=='status':status(write_path(a.output))
    elif a.command=='finalize':finalize(write_path(a.output),a.deep)
    elif a.command=='validate-reader':
        from g3r.preparation.omega.reader import PreparedDataset
        for stage in ('ss','shape'):
            dataset=PreparedDataset(write_path(a.output),stage);sample=dataset[0]
            print('[reader OK]',stage,'samples',len(dataset),'first',sample['sample_id'],
                'target',tuple(sample['x_0'].shape),'queries',tuple(sample['query_world'].shape),
                'features',tuple(sample['per_view_features'].shape),flush=True)
    else:check_env()


if __name__=='__main__':main()
