import copy,gc,hashlib,os,sys,time
from pathlib import Path
import numpy as np
import torch
from .context import *
from .negative_condition import resample
from .voxel_condition import fields
from g3r.inference.pipeline.features import load,save


def tensor_sha(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def occupancy(scene,row):return load(predictions(scene)/(row['sample_id']+'.pt'))['occupancy'][METHOD].numpy().astype(bool)

def plan(scene,stage='ss'):return read(root(scene,stage)/'cases/scene/plan.json')

def receipt(scene,stage,**extra):
    write(OUT/'receipts'/scene/(stage+'.json'),dict(complete=True,updated_unix=time.time(),**extra))

def ss(scene,kind):
    from .context import setup
    from g3r.inference.pipeline import common,ss as engine
    setup(root(scene,'ss'),'guided_'+kind)
    selected=[r for r in plan(scene)['rows'] if (r['kind']=='structure_chunk')==(kind=='chunks')]
    assert selected
    # Outputs use the unchanged source assets; only SS condition fields live
    # in the new input directory. Never duplicate large immutable crop meshes.
    original_publish=engine.publish_ss_row
    original_positive=engine.run.positive
    def positive(row):
        result=original_positive(row)
        expected=load(row['spatial_condition'])['bbox_tsdf']
        assert tensor_sha(result['bbox_tsdf'][0])==tensor_sha(expected)
        write(OUT/'forward_audits'/scene/('ss_'+kind)/(row['sample_id']+'.json'),dict(
            spatial_sha256=tensor_sha(expected),condition_2D_sha256=tensor_sha(result['cond_2D']),
            condition_3D_sha256=tensor_sha(result['cond_3D']),stage='ss',phase=kind))
        return result
    def publish(dest,out,row,methods,payload):
        return original_publish(dest,out,dict(row,preparation=row['original_preparation']),methods,payload)
    engine.publish_ss_row=publish
    engine.run.positive=positive
    try:
        with common.method_scope([METHOD]):
            engine.main(common.manifest()['cases'][0],rows_override=selected,finalize=False,
                baseline_spatial_by_sample={r['sample_id']:Path(r['original_preparation'])/'spatial_condition_64.pt' for r in selected})
    finally:
        engine.publish_ss_row=original_publish
        engine.run.positive=original_positive
    receipt(scene,'ss_'+kind,rows=len(selected),predictions=[str(predictions(scene)/(r['sample_id']+'.pt')) for r in selected])

def negative_union(scene,chunks,row):
    union=np.zeros((64,64,64),bool);contributors=[]
    for other in chunks:
        path=predictions(scene)/(other['sample_id']+'.pt')
        overlap=resample(occupancy(scene,other),other['bbox_to_world'],row['bbox_to_world'])
        union|=overlap
        contributors.append(dict(sample_id=other['sample_id'],prediction=str(path),prediction_sha256=sha(path),overlap_voxels=int(overlap.sum())))
    return union,contributors

def object_conditions(scene):
    p=plan(scene);chunks=[r for r in p['rows'] if r['kind']=='structure_chunk']
    from g3r.inference.pipeline.ss import blend_fraction
    for row in p['rows']:
        if row['kind']!='object':continue
        sid=row['sample_id'];original=Path(row['original_preparation'])
        native=load(original/'spatial_condition_64.pt');spatial=copy.deepcopy(native)
        spatial['bbox_tsdf']=native['bbox_tsdf'].clone()
        union,contributors=negative_union(scene,chunks,row)
        sdf,soft=fields(union)[64];s=spatial['bbox_tsdf'];baseline=native['bbox_tsdf']
        s[5]=torch.minimum(s[5],torch.from_numpy(sdf));s[6]=torch.maximum(s[6],torch.from_numpy(soft))
        assert torch.equal(s[[0,1,2,3,4,7,8]],baseline[[0,1,2,3,4,7,8]])
        assert torch.equal(blend_fraction(s),blend_fraction(baseline))
        assert (s[5]<=baseline[5]).all() and (s[6]>=baseline[6]).all() and torch.isfinite(s).all()
        dest=root(scene,'ss')/'conditions'/sid
        save(dest/'spatial_condition_64.pt',spatial)
        cond=load(original/'ss_condition.pt');cond=dict(cond,bbox_tsdf=s);save(dest/'ss_condition.pt',cond)
        dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/'chunk_negative.npz',occupancy=union,sdf=sdf,membership=soft)
        row.update(preparation=str(dest),spatial_condition=str(dest/'spatial_condition_64.pt'))
        write(OUT/'audits'/scene/'object_ss'/(sid+'.json'),dict(contributors=contributors,chunk_negative_voxels=int(union.sum()),
            original_spatial_sha256=tensor_sha(baseline),spatial_sha256=tensor_sha(s),unchanged_channels=[0,1,2,3,4,7,8],
            added_negative_voxels=int(((s[5]<0)&(baseline[5]>=0)).sum()),blend_unchanged=True))
    write(root(scene,'ss')/'cases/scene/plan.json',p)
    receipt(scene,'object_conditions')

def shape_conditions(scene):
    p=copy.deepcopy(plan(scene));objects=[r for r in p['rows'] if r['kind']=='object']
    occs={r['sample_id']:occupancy(scene,r) for r in objects}
    for row in p['rows']:
        if row['kind']!='object':continue
        sid=row['sample_id'];native=load(Path(row['original_preparation'])/'spatial_condition_64.pt')
        positive=fields(occs[sid])[64]
        neg=np.zeros((64,64,64),bool);contributors=[]
        for other in objects:
            oid=other['sample_id']
            if oid==sid:continue
            overlap=resample(occs[oid],other['bbox_to_world'],row['bbox_to_world']);neg|=overlap
            contributors.append(dict(sample_id=oid,overlap_voxels=int(overlap.sum()),prediction_sha256=sha(predictions(scene)/(oid+'.pt'))))
        negative=fields(neg)[64];chunk=np.load(Path(row['preparation'])/'chunk_negative.npz') if CHUNK_SHAPE_NEGATIVE else {'sdf':np.ones((64,64,64),np.float32),'membership':np.zeros((64,64,64),np.float32),'occupancy':np.zeros((64,64,64),bool)}
        spatial=copy.deepcopy(native);s=native['bbox_tsdf'].clone()
        s[3]=torch.from_numpy(positive[0]);s[4]=torch.from_numpy(positive[1])
        s[5]=torch.minimum(torch.from_numpy(negative[0]),torch.from_numpy(chunk['sdf']))
        s[6]=torch.maximum(torch.from_numpy(negative[1]),torch.from_numpy(chunk['membership']))
        assert torch.equal(s[[0,1,2,7,8]],native['bbox_tsdf'][[0,1,2,7,8]]) and torch.isfinite(s).all()
        spatial['bbox_tsdf']=s
        path=root(scene,'shape')/'conditions'/(sid+'.pt');save(path,spatial)
        row.update(preparation=row['original_preparation'],spatial_condition=str(path))
        write(OUT/'audits'/scene/'object_shape'/(sid+'.json'),dict(spatial_sha256=tensor_sha(s),positive_occupied=int(occs[sid].sum()),
            support_sha256=sha(predictions(scene)/(sid+'.pt')),unchanged_channels=[0,1,2,7,8],negative_objects=contributors,
            chunk_negative_voxels=int(chunk['occupancy'].sum()),positive_SS_bbox_intersection=False))
    initialize(scene,'shape',p)
    receipt(scene,'shape_conditions')
