"""Exact structure-only shape targets and released shape global features."""
import argparse
import io
import os
from pathlib import Path
import sys
import tempfile
import traceback
import numpy as np
import torch
import trimesh
from g3r.preparation.shape_targets.common import read,digest,sha,atomic_json,jsonl,fingerprint,existing
from g3r.preparation.shape_targets.geometry import MeshSource,clip_mesh
from g3r.preparation.shape_targets.shape_global import shape_global_field,interpolation_plan
from g3r.preparation.shape_targets.legacy_worker import load_models,atomic_pt


def load(path):return torch.load(existing(path),map_location='cpu',weights_only=False,mmap=True)


def reusable(row,shared):
    r=row.get('reuse_shape')
    if not r:return None
    if any(r[k]!=row[k] for k in ('sample_id','scene_id','kind','split')):raise ValueError('Reuse identity mismatch')
    a=load(r['shape'])
    if a['contract_hash']!=r['shape_contract_hash'] or a['schema']!='sage_shape_shared64_v1':raise ValueError('Wrong reuse payload')
    if (a['sample_id']!=row['sample_id'] or a['scene_id']!=row['scene_id'] or a['resolution']!=32 or a['geometry_resolution']!=512):
        raise ValueError('Wrong reused target identity/resolution')
    if a.get('provenance',{}).get('shape_global_policy')!='released_shape_aggregator_native32_floor0_fp32':
        return None
    if not torch.equal(a['bbox_to_world'].float(),shared['bbox_to_world'].float()):return None
    if row['kind']=='chunk' and a['retained_object_ids']:return None
    if a['feats'].shape!=(len(a['coords']),32) or a['global_features'].shape!=(len(a['coords']),1024):raise ValueError('Bad reuse feature dimensions')
    return existing(r['shape'])


def target_mesh(row,shared,contract,scene_job,refs):
    if row['kind']=='object':
        basepath=existing(row['reused_base']['path']);base=load(basepath)
        if base['identity']['sample_id']!=row['sample_id'] or not base['summary']['accepted']:raise ValueError('Object archive mismatch')
        if not torch.equal(base['coordinates']['bbox_to_world'].float(),shared['bbox_to_world'].float()):raise ValueError('Object crop mismatch')
        path=existing(base['provenance']['target_gt_mesh_bbox_normalized']);refs.extend([basepath,path])
        mesh=trimesh.load(path,force='mesh',process=False)
    else:
        meta_path=existing(Path(row['target_shared']).with_name('metadata.json'));meta=read(meta_path)
        target=load(row['target']);refs.extend([meta_path,existing(row['target'])])
        if target['target_policy']!='structure_only' or target['retained_object_ids'] or meta['retained_object_ids']:
            raise ValueError('Shape chunks must match all-objects-removed SS supervision')
        if target['sample_id']!=row['sample_id'] or target['contract_hash']!=row['target_contract_hash']:
            raise ValueError('Wrong chunk target contract')
        if not torch.equal(torch.tensor(meta['bbox_local_to_world'],dtype=torch.float32),shared['bbox_to_world'].float()):
            raise ValueError('Chunk crop mismatch')
        originals={r['sample_id']:r for r in scene_job['rows']}
        original=originals[row['source_sample_id']]
        basepath=existing(original['precomputed']);base=load(basepath)
        oldmeta=existing(base['provenance']['source_training_metadata'])
        structure=existing(read(oldmeta)['source_structure_mesh']);refs.extend([basepath,oldmeta,structure])
        mesh,_=clip_mesh(MeshSource(structure),np.asarray(meta['bbox_local_to_world'],dtype=np.float64),100000)
        # Same float32 PLY serialization as the existing corrected SS targets.
        mesh=trimesh.load(io.BytesIO(mesh.export(file_type='ply')),file_type='ply',force='mesh',process=False)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all() or np.abs(mesh.vertices).max()>.5001:
        raise ValueError('Invalid normalized target geometry')
    return mesh


@torch.inference_mode()
def scene(sid,out,c,models):
    receipt=out/'receipts'/f'{sid}.json'
    if receipt.exists():
        r=read(receipt)
        if r['contract_hash']!=digest(c):raise ValueError('Changed scene contract')
        for dep in r['dependencies']+r['outputs']:
            if fingerprint(dep['path'])!=dep:raise ValueError('Changed completed dependency '+dep['path'])
        print('[shape resume]',sid,flush=True);return
    rows=read(out/'jobs'/f'{sid}.json');refs=[out/'jobs'/f'{sid}.json'];records=[];missing=[];shareds={}
    for row in rows:
        shared=load(row['target_shared']);shareds[row['sample_id']]=shared;refs.append(existing(row['target_shared']))
        if shared['sample_id']!=row['sample_id'] or shared['scene_id']!=sid or shared['contract_hash']!=row['target_contract_hash']:
            raise ValueError('Wrong shared cache')
        reused=reusable(row,shared)
        if reused:
            refs.append(reused);records.append(record(row,reused,True));print('[shape reused]',row['sample_id'],flush=True)
        else:missing.append(row)
    directory=out/'scenes'/sid;directory.mkdir(parents=True,exist_ok=True)
    if missing:
        if not models:models.extend(load_models(c))
        encoder,aggregator,dino,modelrefs=models;refs.extend(modelrefs)
        layout=existing(Path(c['clean_root'])/'rooms_raw'/sid/f'layout_{sid}.json');refs.append(layout)
        dimensions=read(layout)['rooms'][0]['dimensions']
        jobpath=existing(Path(c['original_control'])/'jobs'/f'{sid}.json');job=read(jobpath);refs.append(jobpath)
        render=existing(Path(c['clean_root'])/'renders_room'/sid)
        refs.extend(p for p in render.iterdir() if p.is_file() and p.suffix.lower() in ('.json','.png','.jpg','.jpeg'))
        with tempfile.TemporaryDirectory(prefix='shape_global_',dir=directory) as scratch:
            cache=shape_global_field(sid,Path(c['clean_root']),Path(scratch),dino,aggregator)
        from g3r.preparation.voxelize import mesh_to_o_voxel
        for row in missing:
            shared=shareds[row['sample_id']];mesh=target_mesh(row,shared,c,job,refs)
            vertices,flags,_=mesh_to_o_voxel(mesh,512)
            z=encoder(vertices.cuda(),flags.cuda(),sample_posterior=False)
            coords=z.coords[:,1:].int().cpu();feats=z.feats.float().cpu();n=len(coords)
            if not n or coords.min()<0 or coords.max()>=32 or feats.shape!=(n,32) or not torch.isfinite(feats).all():raise ValueError('Invalid encoded shape')
            matrix=shared['bbox_to_world'].float();world=((coords.float()+.5)/32-.5)@matrix[:3,:3].T+matrix[:3,3]
            keys,weights,valid=interpolation_plan(cache,world,dimensions);glob=torch.zeros(n,1024)
            for start in range(0,n,512):
                for corner in range(8):glob[start:start+512]+=cache['field'][keys[corner,start:start+512]].float()*weights[corner,start:start+512,None]
            if not torch.isfinite(glob).all() or torch.any(glob[~valid]!=0):raise ValueError('Invalid shape global')
            path=directory/row['sample_id']/'shape.pt'
            atomic_pt(path,dict(schema='bbox14_shape_targets_v1',sample_id=row['sample_id'],scene_id=sid,
                contract_hash=digest(c),resolution=32,geometry_resolution=512,coords=coords,feats=feats,
                global_features=glob,bbox_to_world=matrix,retained_object_ids=[],global_policy=c['global_policy']))
            records.append(record(row,path,False));print('[shape encoded]',row['sample_id'],n,'tokens',flush=True)
            del z,vertices,flags,glob,mesh
    manifest=directory/'manifest.jsonl';jsonl(manifest,records)
    atomic_json(receipt,dict(complete=True,contract_hash=digest(c),manifest=str(manifest),manifest_sha256=sha(manifest),
        dependencies=[fingerprint(p) for p in dict.fromkeys(map(str,refs))],outputs=[r['fingerprint'] for r in records]+[fingerprint(manifest)]))
    print('[shape scene complete]',sid,len(records),flush=True)


def record(row,path,reused):
    path=existing(path)
    return dict(**{k:row[k] for k in ('sample_id','scene_id','kind','split')},path=str(path),fingerprint=fingerprint(path),reused=reused)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--jobs',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    c=read(a.output/'contract.json');models=[]
    for sid in read(a.jobs):
        try:scene(sid,a.output,c,models)
        except Exception:
            atomic_json(a.output/'errors'/f'{sid}.json',dict(traceback=traceback.format_exc()));raise
