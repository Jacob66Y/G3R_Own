"""Reference reader for signed bbox12 + unchanged native64 observations.

The old nine-channel training loader/model MUST NOT be used for this schema.
This reader applies no sampling, augmentation, CFG or mesh-condition dropout.
"""
from pathlib import Path
import json
import numpy as np
import torch
from PIL import Image
from g3r.preparation.bbox12.common import TARGET_SCHEMA, NATIVE_SCHEMA, SOURCES, load_pt, check_depth, fingerprint
from g3r.preparation.bbox12.geometry import SCHEMA, validate_features, TSDF_INDEX, OBSERVATION_INDEX


def load_sample(row, source='gt', allow_test=False):
    if row['schema'] != SCHEMA or source not in SOURCES:
        raise ValueError('Wrong schema/source')
    if not allow_test and (row['pool'] != 'trainval' or row['split'] not in ('train', 'val')):
        raise ValueError('Test rows cannot enter training')
    with np.load(row['geometry'], allow_pickle=False) as payload:
        metadata = json.loads(str(payload['metadata'].item()))
        if (metadata['schema'] != SCHEMA or metadata['sample_id'] != row['sample_id']
                or metadata['scene_id'] != row['scene_id'] or metadata['contract_hash'] != row['contract_hash']):
            raise ValueError('Wrong geometry identity/contract')
        bbox = payload['bbox12']
        positive, negative = payload['positive_occupancy'], payload['negative_occupancy']
        if bbox.shape != (12, 64, 64, 64):
            raise ValueError('Expected bbox12 at native64')
        validate_features(bbox, positive, negative)
        matrix = payload['bbox_to_world']
    shared, native = load_pt(row['target_shared']), load_pt(row['native_shared'])
    for value, schema, resolution, contract in (
        (shared, TARGET_SCHEMA, 32, row['target_contract_hash']),
        (native, NATIVE_SCHEMA, 64, row['native_contract_hash'])):
        if (value['schema'] != schema or value['resolution'] != resolution
                or value['contract_hash'] != contract or value['sample_id'] != row['sample_id']
                or value['scene_id'] != row['scene_id']):
            raise ValueError('Wrong shared-cache identity/contract')
        if not np.array_equal(np.asarray(value['bbox_to_world']), matrix):
            raise ValueError('Crop changed')
    field = load_pt(row['sources'][source])
    if field['source'] != source:
        raise ValueError('Wrong depth source')
    depth, observation = check_depth(field, row, row['native_contract_hash'])
    if row['kind'] == 'chunk':
        target = load_pt(row['target'])
        if (target['schema'] != TARGET_SCHEMA or target['sample_id'] != row['sample_id']
                or target['contract_hash'] != row['target_contract_hash']
                or target['target_policy'] != 'structure_only' or target['retained_object_ids']):
            raise ValueError('Wrong structure-only target')
        latent, global_features = target['ss_latent'], target['global_features']
    elif row['kind'] == 'object':
        if fingerprint(row['reused_base']['path']) != row['reused_base']:
            raise ValueError('Object archive changed')
        target = load_pt(row['reused_base']['path'])
        if (target['version'] != 6 or not target['summary']['accepted']
                or target['identity']['sample_id'] != row['sample_id']
                or target['identity']['scene_id'] != row['scene_id']):
            raise ValueError('Wrong object target')
        latent = target['targets']['ss_latent_unmasked']
        global_features = target['conditioning']['global_ss_condition_16_flat']
    else:
        raise ValueError('Wrong sample kind')
    for tensor, shape in ((latent, (8, 16, 16, 16)), (global_features, (4096, 1024))):
        if tuple(tensor.shape) != shape or not torch.isfinite(tensor).all():
            raise ValueError('Invalid reused target/global tensor')
    with Image.open(row['image']) as image:
        rgb = np.array(image.convert('RGB').resize((512, 512), Image.Resampling.LANCZOS), copy=True)
    spatial = np.concatenate([bbox, depth[None].astype(np.float32), observation[None].astype(np.float32)])
    assert TSDF_INDEX == 12 and OBSERVATION_INDEX == 13
    return dict(x_0=latent.float().contiguous(),
                cond=torch.from_numpy(rgb).permute(2, 0, 1).float()/255,
                cond_3D=global_features.float().contiguous(),
                bbox_tsdf=torch.from_numpy(spatial))
