#!/usr/bin/env python3
"""Exact saved target geometry -> shape SLat; share the finalized 64³ conditions."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gc
import io
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
import numpy as np
import torch
import trimesh
from g3r.preparation.shape_targets.common import *
from g3r.preparation.shape_targets.directory_lock import directory_lock
from g3r.preparation.shape_targets.geometry import MeshSource, clip_mesh, object_world_mesh
from g3r.preparation.shape_targets.shape_global import shape_global_field, interpolation_plan

def load(p):return torch.load(existing(p),map_location='cpu',weights_only=False,mmap=True)

def atomic_pt(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    try:
        with tmp.open('wb') as f:torch.save(value,f);f.flush();os.fsync(f.fileno())
        tmp.replace(p)
    finally:tmp.unlink(missing_ok=True)

def encoder_prefix(root):
    name='shape_enc_next_dc_f16c32_fp16'
    for p in (Path(root)/'trellis'/name/name,Path(root)/'trellis'/name/'ckpts'/name):
        if p.with_suffix('.json').is_file() and p.with_suffix('.safetensors').is_file():return p
    raise FileNotFoundError('Missing shape encoder JSON+safetensors under '+str(root))

def load_models(c):
    from g3r import models
    from safetensors.torch import load_file
    from g3r.modules.cond_3D.sparse_aggregation_net import MultiViewFeatAggregator
    from g3r.trainers.flow_matching.mixins.image_conditioned import DinoV3FeatureExtractor
    prefix=encoder_prefix(c['models_root']);cfg=read(prefix.with_suffix('.json'))
    if cfg['name']!='FlexiDualGridVaeEncoder' or len(cfg['args']['model_channels'])!=5:raise ValueError('Wrong shape encoder')
    enc=getattr(models,cfg['name'])(**cfg['args']);enc.load_state_dict(load_file(str(prefix)+'.safetensors'),strict=True)
    enc.eval().cuda()
    checkpoint=c['shape_checkpoint']['path']
    if fingerprint(checkpoint)!=c['shape_checkpoint']:raise ValueError('Changed released shape checkpoint')
    weights=load(checkpoint);agg=MultiViewFeatAggregator(1024)
    agg.load_state_dict({k[len('aggregator.'):]:v for k,v in weights.items() if k.startswith('aggregator.')},strict=True)
    agg.eval().cuda();del weights
    dino_root=existing(c.get('dino_root') or Path(c['models_root'])/'genrecon/facebook/dinov3-vitl16-pretrain-lvd1689m')
    dino=DinoV3FeatureExtractor(str(dino_root),512);dino.cuda()
    refs=[prefix.with_suffix('.json'),prefix.with_suffix('.safetensors'),Path(checkpoint)]
    refs.extend(p for p in dino_root.rglob('*') if p.is_file())
    return enc,agg,dino,refs

def assemble_target(row,meta,meshes,structure):
    """Use saved GT object IDs; never draw a new retained-object subset."""
    matrix=np.asarray(meta['bbox_local_to_world'],dtype=np.float64)
    ids=meta['retained_object_ids'] if row['kind']=='chunk' else [meta['bbox']['node_id']]
    pieces=[]
    if row['kind']=='chunk':pieces.append(clip_mesh(structure,matrix,100000)[0])
    for node in ids:
        part,_=clip_mesh(meshes[node],matrix,100000)
        if not len(part.faces):raise ValueError('Saved retained/target object no longer intersects: '+node)
        pieces.append(part)
    mesh=trimesh.util.concatenate(pieces)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all() or np.abs(mesh.vertices).max()>.50001:raise ValueError('Invalid target geometry')
    # Match SS preparation's PLY float32 serialization before native voxelization.
    mesh=trimesh.load(io.BytesIO(mesh.export(file_type='ply')),file_type='ply',force='mesh',process=False)
    return mesh

def metadata_for(row,shared):
    if row['kind']=='chunk':
        p=existing(Path(row['shared']).parent/'metadata.json');m=read(p)
        if m['retention']['policy']!='uniform_count_0_to_N_v1':raise ValueError('Old chunk retention is not allowed')
        if m['retained_object_ids']!=shared['retained_object_ids']:raise ValueError('Retained IDs mismatch')
        if set(m['retained_object_ids']) & {b['node_id'] for b in shared['negative_bboxes']}:raise ValueError('Retained object also negative')
        if m['sample_id']!=row['sample_id'] or m['scene_id']!=row['scene_id']:raise ValueError('Wrong target metadata')
        return m,[p]
    # Original object meshes are recreated from the same raw placement and saved crop.
    return dict(bbox=shared['bbox'],bbox_local_to_world=shared['bbox_to_world'].double().tolist(),retained_object_ids=[]),[]

def cpu_prepare(item,resolution,meshes,structure):
    from g3r.preparation.voxelize import mesh_to_o_voxel
    row,meta=item;t=time.perf_counter();mesh=assemble_target(row,meta,meshes,structure)
    vertices,flags,_=mesh_to_o_voxel(mesh,resolution)
    return vertices,flags,time.perf_counter()-t

def bounded(pool,items,fn,limit):
    it=iter(items);pending=deque()
    for _ in range(limit):
        try:item=next(it)
        except StopIteration:break
        pending.append((item,pool.submit(fn,item)))
    while pending:
        item,future=pending.popleft();value=future.result()
        yield item,value
        try:item=next(it)
        except StopIteration:continue
        pending.append((item,pool.submit(fn,item)))

@torch.inference_mode()
def process_scene(sid,a,c,encoder,aggregator,dino,model_refs):
    started=time.perf_counter();contract_hash=digest(c);jobpath=a.control/'jobs'/f'{sid}.json';job=read(jobpath)
    out=Path(c['output'])/f'node_{a.node_rank}'/'scenes'/sid;out.mkdir(parents=True,exist_ok=True)
    rp=a.control/'receipts'/f'{sid}.json'
    with directory_lock(out/'write.lock.d'):
        if rp.exists():
            r=read(rp)
            if r['contract_hash']!=contract_hash:raise ValueError('Changed resume recipe')
            for entry in r['sources']+r['outputs']:
                if fingerprint(entry['path'])!=entry:raise ValueError('Changed completed dependency: '+entry['path'])
            (a.control/'errors'/f'{sid}.json').unlink(missing_ok=True);print('[resume]',sid,flush=True);return
        rows=job['rows'];refs=list(model_refs)+[jobpath];prepared=[];shareds={};needed=set();timings={};sample_times=[]
        layout=existing(Path(c['clean_root'])/'rooms_raw'/sid/f'layout_{sid}.json');refs.append(layout)
        room=read(layout)['rooms'][0];entries={e['id']:e for e in room['objects']}
        render=existing(Path(c['clean_root'])/'renders_room'/sid)
        refs.extend(p for p in render.iterdir() if p.is_file() and p.suffix.lower() in ('.json','.png','.jpg','.jpeg'))
        for row in rows:
            shared=load(row['shared']);shareds[row['sample_id']]=shared
            if shared['sample_id']!=row['sample_id'] or shared['scene_id']!=sid or tuple(shared['bbox7'].shape)!=(7,64,64,64):raise ValueError('Wrong shared condition')
            if row['kind']=='chunk' and shared['contract_hash']!=c['base_contract_hash']:raise ValueError('Wrong retention cache')
            meta,extra=metadata_for(row,shared);refs.extend(extra)
            # Use the original double precision object crop rather than the serialized FP32 transform.
            if row['kind']=='object':
                from g3r.preparation.shape_targets.geometry import crop_matrix
                meta['bbox_local_to_world']=crop_matrix(shared['bbox']).tolist()
            if not torch.equal(torch.tensor(meta['bbox_local_to_world'],dtype=torch.float32),shared['bbox_to_world']):raise ValueError('Crop mismatch')
            prepared.append((row,meta));needed.update(meta['retained_object_ids'] if row['kind']=='chunk' else [meta['bbox']['node_id']])
            refs.extend(existing(row[k]) for k in ('shared','image'));refs.extend(existing(p) for p in row['sources'].values())
            for source,p in row['sources'].items():
                depth=load(p)
                if depth['sample_id']!=row['sample_id'] or depth['source']!=source or depth['contract_hash']!=shared['contract_hash']:raise ValueError('Mismatched depth condition')
            if row['kind']=='chunk':refs.append(existing(row['target']))
        structure=None
        if any(r['kind']=='chunk' for r in rows):
            first=next(r for r in rows if r['kind']=='chunk')
            origin=job['original_chunks'][first['sample_id']];p=existing(origin['precomputed']);refs.append(p)
            archive=load(p);mp=existing(archive['provenance']['source_training_metadata']);refs.append(mp)
            sp=existing(read(mp)['source_structure_mesh']);refs.append(sp);structure=MeshSource(sp)
        refs.extend(existing(Path(c['clean_root'])/'rooms_raw'/sid/'objects'/(entries[n]['source_id']+'.ply')) for n in sorted(needed))
        initial=[fingerprint(p) for p in dict.fromkeys(map(str,refs))]
        t=time.perf_counter();meshes={n:object_world_mesh(c['clean_root'],sid,entries[n]) for n in sorted(needed)}
        timings['load_geometry']=time.perf_counter()-t
        print('[scene]',sid,'objects',sum(r['kind']=='object' for r in rows),'chunks',sum(r['kind']=='chunk' for r in rows),flush=True)
        # All preview/helper files are temporary; only training payloads persist.
        with tempfile.TemporaryDirectory(prefix='sage_shape_') as temp:
            t=time.perf_counter();cache=shape_global_field(sid,Path(c['clean_root']),Path(temp),dino,aggregator)
            torch.cuda.synchronize();timings['shape_global']=time.perf_counter()-t
        output_rows=[];outputs=[];t=time.perf_counter()
        with ThreadPoolExecutor(a.voxel_workers) as pool:
            fn=lambda item:cpu_prepare(item,c['shape_output_resolution'],meshes,structure)
            for (row,meta),(vertices,flags,cpu_seconds) in bounded(pool,prepared,fn,a.voxel_workers):
                tick=time.perf_counter();print('[encode]',row['sample_id'],'native voxels',len(vertices.feats),flush=True)
                z=encoder(vertices.cuda(),flags.cuda(),sample_posterior=False)
                coords=z.coords[:,1:].int().cpu();feats=z.feats.cpu();res=c['shape_latent_resolution']
                if coords.shape[1]!=3 or not len(coords) or feats.shape!=(len(coords),32) or not torch.isfinite(feats).all() or coords.min()<0 or coords.max()>=res:raise ValueError('Invalid shape latent')
                shared=shareds[row['sample_id']];matrix=shared['bbox_to_world'].float()
                world=((coords.float()+.5)/res-.5)@matrix[:3,:3].T+matrix[:3,3]
                keys,weights,valid=interpolation_plan(cache,world,room['dimensions'])
                glob=torch.zeros(len(coords),1024,dtype=torch.float32)
                for start in range(0,len(coords),512):
                    for corner in range(8):glob[start:start+512]+=cache['field'][keys[corner,start:start+512]].float()*weights[corner,start:start+512,None]
                if not torch.isfinite(glob).all() or torch.any(glob[~valid]!=0):raise ValueError('Invalid global features')
                dest=out/'samples'/row['sample_id']/'shape.pt'
                result=dict(schema='sage_shape_shared64_v1',contract_hash=contract_hash,sample_id=row['sample_id'],scene_id=sid,
                    resolution=res,geometry_resolution=c['shape_output_resolution'],condition_resolution=64,
                    coords=coords,feats=feats,global_features=glob,global_valid=valid,bbox_to_world=matrix,
                    retained_object_ids=meta['retained_object_ids'],source_condition_contract=shared['contract_hash'],
                    provenance=dict(source_row=row,shape_global_policy=c['global_policy'],no_target_room_mask=True,
                        crop_and_retention='Exact saved source crop and retained IDs; no random draw',
                        ss_latent_is_not_a_shape_target=True))
                atomic_pt(dest,result);outputs.append(dest)
                output_rows.append(dict(row,schema='sage_shape_shared64_v1',shape=str(dest),shape_tokens=len(coords),
                    shape_latent_resolution=res,geometry_resolution=c['shape_output_resolution'],condition_resolution=64))
                sample_times.append(dict(sample_id=row['sample_id'],kind=row['kind'],tokens=len(coords),
                    cpu_mesh_and_voxel_seconds=cpu_seconds,encode_interpolate_save_seconds=time.perf_counter()-tick))
                print('[sample complete]',row['sample_id'],len(coords),'tokens',sample_times[-1],flush=True)
                del vertices,flags,z,result,glob
        timings['encode_pipeline']=time.perf_counter()-t
        for entry in initial:
            if fingerprint(entry['path'])!=entry:raise ValueError('Input changed during processing')
        manifest=out/'manifest.jsonl';jsonl(manifest,sorted(output_rows,key=lambda r:r['sample_id']));outputs.append(manifest)
        atomic_json(rp,dict(complete=True,scene_id=sid,contract_hash=contract_hash,manifest=str(manifest),manifest_sha256=sha(manifest),
            samples=len(rows),stage_seconds=timings,sample_timings=sample_times,seconds=time.perf_counter()-started,
            sources=initial,outputs=[fingerprint(p) for p in outputs]))
        (a.control/'errors'/f'{sid}.json').unlink(missing_ok=True)
        print('[complete scene]',sid,timings,'total seconds',time.perf_counter()-started,flush=True)
    gc.collect();torch.cuda.empty_cache()

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--control',type=Path,required=True);p.add_argument('--jobs',type=Path)
    p.add_argument('--node-rank',type=int,default=0);p.add_argument('--voxel-workers',type=int,default=2)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    c=read(a.control/'contract.json');torch.set_num_threads(a.threads);torch.backends.cuda.matmul.allow_tf32=False
    import o_voxel
    encoder,aggregator,dino,refs=load_models(c)
    if a.preflight:
        from g3r.preparation.voxelize import mesh_to_o_voxel
        v,f,_=mesh_to_o_voxel(trimesh.creation.box(extents=[.1,.1,.1]),128)
        z=encoder(v.cuda(),f.cuda(),sample_posterior=False)
        if not torch.isfinite(z.feats).all() or z.feats.shape[1]!=32:raise ValueError('Encoder smoke failed')
        print('[preflight OK]',torch.cuda.get_device_name(),'shape encoder, released aggregator, DINO, O-Voxel',o_voxel.__file__,flush=True);return
    failed=[]
    for sid in read(a.jobs):
        try:process_scene(sid,a,c,encoder,aggregator,dino,refs)
        except Exception as exc:
            failed.append(sid);atomic_json(a.control/'errors'/f'{sid}.json',dict(scene_id=sid,error=str(exc),traceback=traceback.format_exc()))
            print('[scene failed]',sid,traceback.format_exc(),flush=True)
    if failed:raise RuntimeError(f'{len(failed)} scenes failed; successful scenes resume; inspect errors/')
if __name__=='__main__':main()
