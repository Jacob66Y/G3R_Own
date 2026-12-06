#!/usr/bin/env python3
"""One eight-H100 machine per stage: released merged GenRecon -> full training."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from g3r.training.bbox14.directory_lock import directory_lock
from g3r.training.bbox14.legacy_ss_contract import composition,read,atomic,stamp,digest

HERE=Path(__file__).resolve().parent
WRITE=Path(os.environ.get('G3R_WRITE_ROOT','outputs')).absolute()
CACHE=Path('/opt/ssd/datasets/SAGE-10k/reverse_training_cache/sage_bbox12_signed64_dual_cache_20261031_r2')
CHECK=Path('/mnt/5pb01/hkust_data/checkpoints/pretrained/G3R')


def write_path(path):
    path=Path(path).absolute()
    if not path.is_relative_to(WRITE) or not path.resolve().is_relative_to(WRITE.resolve()):
        raise ValueError('Writes must be under G3R_WRITE_ROOT: '+str(path))
    return path


def recipe(stage,pool,checkpoint,dino,shape_cache=None,smoke=False,learning_rate=None,max_steps=None,save_every=None):
    if learning_rate is not None and (not math.isfinite(learning_rate) or learning_rate<=0):raise ValueError('Invalid learning rate')
    if any(x is not None and x<1 for x in (max_steps,save_every)):raise ValueError('Steps/save interval must be positive')
    cfg=read(HERE/'ss_recipe_base.json')
    m=cfg['models']['denoiser'];m.pop('lora');m['name']='FullSSBBox14Concat' if stage=='ss' else 'FullShapeBBox14Concat'
    m['args']['use_checkpoint']=True
    m['projection']['freeze_projection_backbone']=False
    cfg['dataset']['name']='FullSSBBox14Dataset' if stage=='ss' else 'FullShapeBBox14Dataset'
    cfg['dataset']['args'].update(condition_channels=14,mesh_drop_probability=.05)
    t=cfg['trainer']['args'];cfg['trainer']['name']='FullSSBBox14Trainer' if stage=='ss' else 'FullShapeBBox14Trainer'
    t.update(max_steps=2 if smoke else 1000000,batch_size_per_gpu=8,batch_split=8,num_workers_per_gpu=4,
        i_save=2 if smoke else 20000,i_val=1000000000,i_sample=1000000000,i_print=1 if smoke else 100,
        i_log=1 if smoke else 100,i_ddpcheck=1000000000,ema_rate=[.9999],keep_last_checkpoints=None,keep_every_n_steps=None)
    t['optimizer']={'name':'AdamW','args':{'lr':5e-5 if stage=='ss' else 3e-5,'weight_decay':.01,'betas':[.9,.95],'eps':1e-8,'foreach':False}}
    t['lr_scheduler']={'name':'LinearWarmupLRScheduler','args':{'warmup_steps':2000}}
    t['finetune_ckpt']={'denoiser':str(checkpoint)}
    t['image_cond_model']['args']['model_name']=str(dino)
    t['t_schedule']={'name':'logitNormal','args':{'mean':1,'std':1}}
    t['condition_channels']=14
    if learning_rate is not None:t['optimizer']['args']['lr']=learning_rate
    if not smoke:
        if max_steps is not None:t['max_steps']=max_steps
        if save_every is not None:t['i_save']=save_every
    cfg['data_dir']=str(pool);cfg['val_data_dir']=None
    if stage=='shape':
        m['args'].update(resolution=32,in_channels=32,out_channels=32)
        cfg['dataset']['args'].update(shape_cache=str(shape_cache),normalization=read(HERE/'shape_recipe_base.json')['dataset']['args']['normalization'])
        t.pop('condition_channels');t.pop('lineage_step_offset')
    return cfg


def preflight(cfg,pool):
    import torch
    from g3r import datasets
    dataset=getattr(datasets,cfg['dataset']['name'])(pool,**cfg['dataset']['args'])
    for indices in dataset.kind_indices:
        for source in range(3):
            sample=dataset[(indices[0],source,False)]
            if tuple(sample['bbox_tsdf'].shape)!=(14,64,64,64):raise ValueError('Bad condition input')
            if not torch.isfinite(sample['bbox_tsdf']).all():raise ValueError('Nonfinite condition')
            dropped=dataset[(indices[0],source,True)]
            if not torch.equal(sample['bbox_tsdf'][:12],dropped['bbox_tsdf'][:12]) or not (dropped['bbox_tsdf'][12:]==1).all():
                raise ValueError('Mesh dropout changed bbox or failed to clear observations')
            print('[preflight sample]',dataset.rows[indices[0]]['sample_id'],('vggt','arkit','gt')[source],flush=True)
    print('[preflight] six real samples and mesh-drop semantics passed',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('ss','shape'))
    p.add_argument('--cache',type=Path,default=CACHE);p.add_argument('--output',type=Path)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--dino',type=Path,default=Path('/app/models/genrecon/facebook/dinov3-vitl16-pretrain-lvd1689m'))
    p.add_argument('--shape-cache',type=Path,default=WRITE/'data/bbox14_shape_drop100_gb64_c40_20261118')
    p.add_argument('--reuse-shape-cache',type=Path,default=Path('/opt/ssd/datasets/SAGE-10k/reverse_training_cache/sage_shape64_retain100_20261024'))
    p.add_argument('--models-root',type=Path,default=Path('/app/models'))
    p.add_argument('--check-env',action='store_true',help='Check deployed imports, GPUs, model/input paths; no preparation or training')
    p.add_argument('--preflight-only',action='store_true',help='Check data and recipes without training; shape data must already be finalized')
    p.add_argument('--prepare-only',action='store_true',help='Prepare missing shape data and preflight, without training')
    p.add_argument('--smoke',action='store_true',help='Two updates, full model/global64, separate smoke output; rerun tests resume')
    p.add_argument('--learning-rate',type=float);p.add_argument('--max-steps',type=int);p.add_argument('--save-every',type=int)
    p.add_argument('--master-port',type=int);a=p.parse_args()
    for key in ('cache','dino','models_root','reuse_shape_cache'):
        setattr(a,key,getattr(a,key).absolute())
    checkpoint=(a.checkpoint or CHECK/('sparse_structure.pt' if a.stage=='ss' else 'shape_slat.pt')).absolute()
    if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
    if not (a.dino/'config.json').is_file() or not any(a.dino.glob('*.safetensors')):raise FileNotFoundError(a.dino)
    if a.check_env:
        from g3r.training.bbox14.environment_check import check_environment
        check_environment(a,checkpoint)
        return
    name=f'{a.stage}_bbox14_concat_fullft_1m_gb64_c40_20261118'+('_smoke' if a.smoke else '')
    out=write_path(a.output or WRITE/'checkpoints'/name);out.mkdir(parents=True,exist_ok=True)
    shape_cache=write_path(a.shape_cache)
    with directory_lock(out/'launch.lock.d'):
        print('[data] verifying finalized bbox14 receipts and manifests',flush=True)
        mix=composition(a.cache);mix.update(kind_ratio_chunks_objects=[4,6],kind_schedule_objects_chunks=[[38,26],[38,26],[40,24],[38,26],[38,26]],source_quota=[36,12,16])
        pool=out/'pool.json';cfg=recipe(a.stage,pool,checkpoint,a.dino,shape_cache,a.smoke,a.learning_rate,a.max_steps,a.save_every)
        contract=dict(config=cfg,pool=mix,checkpoint=stamp(checkpoint),code_sha256=hashlib.sha256((HERE/'SHA256SUMS').read_bytes()).hexdigest())
        frozen=out/'run_contract.json'
        if frozen.exists() and read(frozen)!=contract:raise ValueError('Run contract changed; use a fresh output')
        if not frozen.exists() and any((out/'ckpts').glob('*')):raise ValueError('Untracked checkpoint output')
        atomic(pool,mix);atomic(out/'recipe.json',cfg);atomic(frozen,contract)
        if not a.preflight_only:
            import torch
            if not torch.cuda.is_available() or torch.cuda.device_count()!=8:raise RuntimeError('Exactly eight visible CUDA GPUs required')
            for i in range(8):print('[GPU]',i,torch.cuda.get_device_name(i),round(torch.cuda.get_device_properties(i).total_memory/2**30,1),'GiB',flush=True)
        if a.stage=='shape' and not a.preflight_only:
            command=[sys.executable,'-u','-m','g3r.preparation.shape_targets.prepare','--pool',str(pool),'--cache',str(a.cache),
                '--output',str(shape_cache),'--checkpoint',str(checkpoint),'--models-root',str(a.models_root),'--dino',str(a.dino),'--reuse-cache',str(a.reuse_shape_cache)]
            subprocess.run(command,check=True,cwd=HERE)
        preflight(cfg,pool)
        print('[recipe]',a.stage,'FULL parameters; global64=8x8; microbatch1; chunks40%/objects60% over5 updates; VGGT36/ARKit12/GT16; meshdrop5%; EMA0.9999',flush=True)
        print('[output]',out,flush=True)
        if a.preflight_only or a.prepare_only:return
        command=[sys.executable,'-u','-m','g3r.training.runner','--config',str(out/'recipe.json'),
            '--output_dir',str(out),'--data_dir',str(pool),'--num_gpus','8','--master_addr','127.0.0.1',
            '--master_port',str(a.master_port or (29931 if a.stage=='ss' else 29932)),'--auto_retry','0']
        subprocess.run(command,cwd=HERE,check=True)


if __name__=='__main__':main()
