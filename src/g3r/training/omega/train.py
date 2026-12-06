#!/usr/bin/env python3
"""Eight-rank full training; exact saved sampler/RNG; atomic pause checkpoints."""
import argparse
from contextlib import nullcontext
import datetime
import json
import os
from pathlib import Path
import random
import signal
import sys
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from g3r.preparation.omega.common import read,digest,sha,atomic_json,atomic_pt
from g3r.training.omega.data import Dataset,Sampler,to_device
from g3r.training.omega.model import build,initialize
from g3r.utils.grad_clip_utils import AdaptiveGradClipper


def rng_state():
    return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())


def restore_rng(s):
    torch.set_rng_state(s['torch']);torch.cuda.set_rng_state(s['cuda']);np.random.set_state(s['numpy']);random.setstate(s['python'])


def cpu(v):
    if torch.is_tensor(v):return v.detach().cpu()
    if isinstance(v,dict):return {k:cpu(x) for k,x in v.items()}
    if isinstance(v,list):return [cpu(x) for x in v]
    if isinstance(v,tuple):return tuple(cpu(x) for x in v)
    return v


def verify_checkpoint(folder):
    manifest=read(folder/'complete.json')
    for name,record in manifest['files'].items():
        if Path(name).name!=name:raise ValueError('Unsafe checkpoint filename')
        p=folder/name
        print('[checkpoint verify]',p,flush=True)
        if p.stat().st_size!=record['size'] or sha(p)!=record['sha256']:raise ValueError('Checkpoint corruption: '+str(p))
    return manifest


def save(out,step,model,optimizer,ema,sampler,clipper,identity):
    rank=dist.get_rank();states=[None]*dist.get_world_size() if rank==0 else None
    dist.gather_object(rng_state(),states,dst=0)
    if rank==0:
        folder=out/'ckpts'/f'step{step:07d}';folder.mkdir(parents=True,exist_ok=True)
        if (folder/'complete.json').exists():raise ValueError('Refusing to overwrite committed checkpoint')
        print('[checkpoint save]',step,flush=True)
        atomic_pt(folder/'model.pt',cpu(model.state_dict()))
        atomic_pt(folder/'ema.pt',cpu(ema))
        atomic_pt(folder/'training.pt',dict(step=step,optimizer=cpu(optimizer.state_dict()),sampler=sampler.state_dict(),clipper=clipper.state_dict(),rng=states,identity=identity))
        files={}
        for name in ('model.pt','ema.pt','training.pt'):
            p=folder/name;print('[checkpoint hash]',name,flush=True);files[name]=dict(size=p.stat().st_size,sha256=sha(p))
        atomic_json(folder/'complete.json',dict(step=step,identity=identity,files=files))
        atomic_json(out/'latest.json',dict(step=step,folder=str(folder)))
        print('[checkpoint committed]',folder,flush=True)
    dist.barrier()


def main():
    from g3r.modules.image_feature_extractor import DinoV3FeatureExtractor
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();c=read(a.config)
    rank=int(os.environ['RANK']);local_rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(local_rank)
    dist.init_process_group('nccl',timeout=datetime.timedelta(hours=2))
    if dist.get_world_size()!=8:raise ValueError('Exactly eight GPUs required')
    device=torch.device('cuda',local_rank);out=Path(c['output']);seed=c['seed']+rank
    torch.manual_seed(seed);torch.cuda.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    stop=[False]
    def stop_signal(*_):stop[0]=True
    signal.signal(signal.SIGTERM,stop_signal);signal.signal(signal.SIGINT,stop_signal)
    dataset=Dataset(c['data'],c['stage']);sampler=Sampler(dataset.kinds,c['seed'])
    identity=digest(dict(config=c,data=dataset.ready))
    print('[rank]',rank,'building full model',flush=True)
    model=build(c['stage'],read(Path(__file__).parent/'ss_recipe_base.json'),c['aggregation_block'])
    start=0;resume=None
    if (out/'latest.json').exists():
        resume=Path(read(out/'latest.json')['folder'])
        if rank==0:
            manifest=verify_checkpoint(resume)
            if manifest['identity']!=identity:raise ValueError('Checkpoint run/data contract changed')
        dist.barrier()
        model.load_state_dict(torch.load(resume/'model.pt',map_location='cpu',mmap=True,weights_only=True),strict=True)
    else:initialize(model,c['checkpoint'])
    model=model.to(device).train()
    if any(not p.requires_grad or p.dtype!=torch.float32 for p in model.parameters()):raise ValueError('Full train requires FP32 masters for every model parameter')
    optimizer=torch.optim.AdamW(model.parameters(),lr=c['lr'],betas=(.9,.95),eps=1e-8,weight_decay=.01,foreach=False)
    clipper=AdaptiveGradClipper(max_norm=1,clip_percentile=95)
    ema={k:v.detach().clone() for k,v in model.state_dict().items()} if rank==0 else None
    if resume:
        misc=torch.load(resume/'training.pt',map_location='cpu',mmap=True,weights_only=False)
        if misc['identity']!=identity:raise ValueError('Wrong training state')
        start=misc['step'];optimizer.load_state_dict(misc['optimizer']);sampler.load_state_dict(misc['sampler']);clipper.load_state_dict(misc['clipper'])
        if rank==0:
            loaded=torch.load(resume/'ema.pt',map_location='cpu',mmap=True,weights_only=True)
            for k,v in ema.items():v.copy_(loaded[k])
            del loaded
        saved_rng=misc['rng'][rank];del misc
    ddp=DDP(model,device_ids=[local_rank],broadcast_buffers=False,gradient_as_bucket_view=True)
    image_model=DinoV3FeatureExtractor(c['dino']);image_model.model.requires_grad_(False).eval();image_model.to(device)
    if resume:restore_rng(saved_rng)
    if rank==0:print('[TRAIN READY]',c['stage'],'full trainable parameters',sum(p.numel() for p in model.parameters()),'start',start,'global64 micro1',flush=True)
    last_saved=start if resume else -1
    for step in range(start,c['steps']):
        tic=time.monotonic();tickets=sampler.batch(step)[rank*8:(rank+1)*8];optimizer.zero_grad(set_to_none=True)
        # Warmup is a pure function of the restored completed-update count.
        lr=c['lr']*min((step+1)/2000,1.)
        for group in optimizer.param_groups:group['lr']=lr
        loss_sum=torch.zeros((),device=device);omega_count=torch.zeros((),device=device)
        for micro,index in enumerate(tickets):
            if rank==0 and step==start:print('[first update] loading microbatch',micro+1,flush=True)
            branch='omega' if torch.rand(()).item()<c['omega_probability'] else 'gt';omega_count+=int(branch=='omega')
            sample=to_device(dataset.sample(index),device,branch)
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):image=image_model(sample['rgb'][None,None])[:,0]
            x0=sample['x'][None] if c['stage']=='ss' else sample['x'];noise=torch.randn_like(x0)
            t=torch.sigmoid(torch.randn(1,device=device)+1);xt=(1-t)*x0+(1e-5+(1-1e-5)*t)*noise;target=(1-1e-5)*noise-x0
            keep=(torch.rand((),device=device)>=.1).float()
            if c['stage']=='shape':
                from g3r.modules.sparse import SparseTensor
                coords=torch.cat((torch.zeros(len(sample['coords']),1,device=device,dtype=torch.int32),sample['coords'].int()),1)
                xt=SparseTensor(feats=xt,coords=coords)
            with ddp.no_sync() if micro<7 else nullcontext():
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    prediction=ddp(xt,t*1000,image,sample,keep);loss=(prediction.float()-target).square().mean()
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
                (loss/8).backward()
            loss_sum+=loss.detach()/8
            del sample,x0,noise,xt,target,prediction,loss,image
        grad=clipper(model.parameters(),error_if_nonfinite=True,foreach=False);optimizer.step()
        if rank==0:
            with torch.no_grad():
                for k,v in model.state_dict().items():
                    if v.is_floating_point():ema[k].lerp_(v,1-.9999)
                    else:ema[k].copy_(v)
        dist.all_reduce(loss_sum);dist.all_reduce(omega_count)
        request=torch.tensor(int(stop[0] or (rank==0 and (out/'pause.request').exists())),device=device);dist.all_reduce(request,op=dist.ReduceOp.MAX)
        completed=step+1
        if rank==0 and (completed<=5 or completed%100==0 or request.item()):
            print('[update]',json.dumps(dict(step=completed,loss=loss_sum.item()/8,lr=lr,grad_norm=float(grad),omega=int(omega_count),seconds=round(time.monotonic()-tic,2),gpu_peak_gib=round(torch.cuda.max_memory_allocated()/2**30,2))),flush=True)
        if completed%c['save_every']==0 or request.item() or completed==c['steps']:
            save(out,completed,model,optimizer,ema,sampler,clipper,identity);last_saved=completed
        if request.item():
            if rank==0:print('[PAUSED] checkpoint committed at',completed,'; rerun the same launch command to resume',flush=True)
            break
    dist.destroy_process_group()

if __name__=='__main__':main()
