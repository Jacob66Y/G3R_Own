"""Reuse unchanged target latents. Encode ONLY missing compatible shape targets."""
import importlib.util
import json
from pathlib import Path
import numpy as np
import torch
from .common import HERE, SCHEMA, digest, existing, read, stamp, check_stamp, load_pt, atomic_pt


def file_module(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def check_old_stamp(record):
    actual = stamp(record['path'])
    if any(actual[k] != record[k] for k in ('size','mtime_ns')):
        raise ValueError('Old dependency changed: '+record['path'])


def shared_and_ss(row):
    shared = load_pt(row['target_shared'])
    if (shared['schema'] != 'sage_global_token_shared32_v1' or shared['resolution'] != 32
        or shared['contract_hash'] != row['target_contract_hash']
        or shared['sample_id'] != row['sample_id'] or shared['scene_id'] != row['scene_id']):
        raise ValueError('Shared target identity/contract mismatch')
    matrix = shared['bbox_to_world'].float().clone()
    del shared
    if row['kind'] == 'chunk':
        path = existing(row['target']); target = load_pt(path); key = ['ss_latent']
        if (target['schema'] != 'sage_global_token_shared32_v1' or target['sample_id'] != row['sample_id']
            or target['contract_hash'] != row['target_contract_hash']
            or target['target_policy'] != 'structure_only' or target['retained_object_ids']):
            raise ValueError('Chunk SS target must remove all objects')
        latent = target['ss_latent']
    elif row['kind'] == 'object':
        check_old_stamp(row['reused_base']); path = existing(row['reused_base']['path']); target = load_pt(path)
        if (target['version'] != 6 or not target['summary']['accepted']
            or any(target['identity'][k] != row[k] for k in ('sample_id','scene_id'))
            or not torch.equal(target['coordinates']['bbox_to_world'].float(),matrix)):
            raise ValueError('Object SS target identity/crop mismatch')
        latent = target['targets']['ss_latent_unmasked']; key = ['targets','ss_latent_unmasked']
    else:raise ValueError('Unknown target kind')
    if latent.shape != (8,16,16,16) or not torch.isfinite(latent).all():
        raise ValueError('Invalid SS latent')
    return matrix,dict(path=str(path),key=key,fingerprint=stamp(path))


def check_bbox(row,matrix):
    check_old_stamp(row['geometry_fingerprint'])
    with np.load(existing(row['geometry']),allow_pickle=False) as payload:
        meta = json.loads(str(payload['metadata'].item()))
        if meta['schema'] != 'sage_bbox12_signed64_v1' or any(meta[k] != row[k] for k in ('sample_id','scene_id','contract_hash')):
            raise ValueError('BBox identity/contract mismatch')
        if not np.array_equal(payload['bbox_to_world'],matrix.numpy()):
            raise ValueError('BBox/target crop mismatch')
        from g3r.datasets.bbox12_io import geometry
        bbox = payload['bbox12']
        if bbox.shape != (12,64,64,64):raise ValueError('Wrong bbox shape')
        geometry.validate_features(bbox,payload['positive_occupancy'],payload['negative_occupancy'])


def validate_shape(value,row,matrix,contract_hash):
    if (value['schema'] not in ('sage_shape_shared64_v1','bbox14_shape_targets_v1',SCHEMA+'_shape')
        or value['contract_hash'] != contract_hash
        or any(value[k] != row[k] for k in ('sample_id','scene_id'))
        or value['resolution'] != 32 or value['geometry_resolution'] != 512):
        raise ValueError('Shape identity/contract/resolution mismatch')
    if not torch.equal(value['bbox_to_world'].float(),matrix):return False
    if row['kind'] == 'chunk' and value['retained_object_ids']:return False
    coords,feats = value['coords'],value['feats']
    if (coords.ndim != 2 or coords.shape[1] != 3 or not len(coords) or coords.min()<0 or coords.max()>=32
        or coords.is_floating_point() or feats.shape != (len(coords),32) or not torch.isfinite(feats).all()
        or len(torch.unique(coords,dim=0)) != len(coords)):
        raise ValueError('Invalid sparse shape target')
    return True


def reused_shape(row,matrix,c):
    reasons=[]
    for candidate in row.get('shape_candidates',[]):
        path = existing(candidate['path'])
        value = load_pt(path)
        if validate_shape(value,row,matrix,candidate['contract_hash']):
            return dict(path=str(path),coords_key='coords',feats_key='feats',fingerprint=stamp(path),
                        reused=True,source_contract=candidate['contract_hash']), reasons
        reasons.append(str(path)+': different crop or retained objects')
    # The recent preparation may be incomplete. A complete atomic per-sample
    # payload still provides reusable supervision after validation; never trust
    # its obsolete global_features, and never require a finished scene for reuse.
    partial = c.get('recent_shape')
    if partial:
        path = Path(partial['root'])/'scenes'/row['scene_id']/row['sample_id']/'shape.pt'
        if path.exists():
            value = load_pt(path)
            if validate_shape(value,row,matrix,partial['contract_hash']):
                return dict(path=str(existing(path)),coords_key='coords',feats_key='feats',fingerprint=stamp(path),
                            reused=True,source_contract=partial['contract_hash']), reasons
            reasons.append(str(path)+': different crop or retained objects')
    return None,reasons


def encoder_prefix(models_root):
    name='shape_enc_next_dc_f16c32_fp16'
    for p in (Path(models_root)/'trellis'/name/name,Path(models_root)/'trellis'/name/'ckpts'/name):
        if p.with_suffix('.json').is_file() and p.with_suffix('.safetensors').is_file():return p
    raise FileNotFoundError('Shape encoder JSON+safetensors not found: '+str(models_root))


class MissingShapeEncoder:
    def __init__(self,c):
        from .features import runtime_paths
        runtime_paths()
        from g3r import models
        from safetensors.torch import load_file
        prefix = encoder_prefix(c['models_root']); cfg = read(prefix.with_suffix('.json'))
        if cfg['name'] != 'FlexiDualGridVaeEncoder' or len(cfg['args']['model_channels']) != 5:
            raise ValueError('Wrong shape encoder')
        self.encoder = getattr(models,cfg['name'])(**cfg['args'])
        self.encoder.load_state_dict(load_file(str(prefix)+'.safetensors'),strict=True)
        self.encoder.eval().requires_grad_(False).cuda()
        # Use the exact previous structure clipping + PLY roundtrip implementation.
        from g3r.preparation.shape_targets import worker as old
        self.old = old
        self.c = c

    @torch.inference_mode()
    def encode(self,row,matrix,path):
        from g3r.preparation.voxelize import mesh_to_o_voxel
        jobpath = existing(Path(self.c['original_control'])/'jobs'/f"{row['scene_id']}.json")
        refs = [jobpath]
        mesh = self.old.target_mesh(row,dict(bbox_to_world=matrix),self.c,read(jobpath),refs)
        vertices,flags,_ = mesh_to_o_voxel(mesh,512)
        z = self.encoder(vertices.cuda(),flags.cuda(),sample_posterior=False)
        result = dict(schema=SCHEMA+'_shape',contract_hash=digest(self.c),
            sample_id=row['sample_id'],scene_id=row['scene_id'],resolution=32,geometry_resolution=512,
            coords=z.coords[:,1:].int().cpu(),feats=z.feats.float().cpu(),bbox_to_world=matrix,
            retained_object_ids=[],target_policy='structure_only' if row['kind']=='chunk' else 'unchanged_object')
        if not validate_shape(result,row,matrix,digest(self.c)):raise ValueError('Encoded target mismatch')
        atomic_pt(path,result)
        return dict(path=str(path),coords_key='coords',feats_key='feats',fingerprint=stamp(path),reused=False,
                    source_contract=digest(self.c)),[stamp(p) for p in dict.fromkeys(map(str,refs))]
