"""Native64 depth plus analytically evaluated bbox fields; unchanged supervision.

No resampling of the old 32-cubed tensor occurs. Only its box geometry and
structure-only target references are reused. All depth sources come from the
matching original native64 cache on the same accepted crop.
"""
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from ..utils.bbox_features_native import build_bbox_features

SCHEMA = 'sage_global_token_shared32_v1'  # Target/box-metadata cache identity.
NATIVE_SCHEMA = 'sage_centered_shared64_v1'


def bbox_at_resolution(shared, resolution=64):
    axis = (torch.arange(resolution, dtype=torch.float32)+.5)/resolution-.5
    local = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)
    matrix = shared['bbox_to_world'].float()
    world = local @ matrix[:3, :3].T + matrix[:3, 3]
    bbox = shared['bbox']
    features, _ = build_bbox_features(
        dict(identity={'sample_id': shared['sample_id']}, provenance={'bbox': bbox}),
        [bbox]+shared['negative_bboxes'], local, world,
        torch.ones(len(world), dtype=torch.bool), .5/16)
    return features.T.reshape(7, resolution, resolution, resolution).contiguous()


def load_sample(row, source='gt', allow_test=False):
    if row['schema'] != SCHEMA or source not in ('gt', 'arkit', 'vggt'):
        raise ValueError('Wrong target schema/source')
    if not allow_test and (row['pool'] != 'trainval' or row['split'] not in ('train', 'val')):
        raise ValueError('Test rows cannot enter training')
    def load(path):
        return torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    shared = load(row['shared'])
    native = load(row['native_shared'])
    field = load(row['sources'][source])
    if shared['schema'] != SCHEMA or shared['resolution'] != 32 or shared['contract_hash'] != row['target_contract_hash']:
        raise ValueError('Wrong target-cache geometry provenance')
    if shared['sample_id'] != row['sample_id'] or shared['scene_id'] != row['scene_id']:
        raise ValueError('Wrong target geometry identity')
    for value in (native, field):
        if value['schema'] != NATIVE_SCHEMA or value['sample_id'] != row['sample_id'] or value['resolution'] != 64:
            raise ValueError('Expected native64 payload for this exact sample')
        if value['contract_hash'] != row['native_contract_hash'] or abs(value['truncation_m']-.025) > 1e-8:
            raise ValueError('Native64 contract/truncation mismatch')
    if native['scene_id'] != row['scene_id'] or field['source'] != source:
        raise ValueError('Native64 scene/source mismatch')
    if not torch.equal(native['bbox_to_world'], shared['bbox_to_world']):
        raise ValueError('Native64 depth and target use different crops')
    if row['kind'] == 'chunk':
        target = load(row['target'])
        if (target['schema'] != SCHEMA or target['sample_id'] != row['sample_id']
                or target['contract_hash'] != shared['contract_hash']
                or target['retained_object_ids'] or target['target_policy'] != 'structure_only'):
            raise ValueError('Wrong structure-only target')
        z, g = target['ss_latent'], target['global_features']
    elif row['kind'] == 'object':
        ref = row['reused_base']; stat = Path(ref['path']).stat()
        if (stat.st_size, stat.st_mtime_ns) != (ref['size'], ref['mtime_ns']):
            raise ValueError('Changed object base')
        target = load(ref['path'])
        if (target['version'] != 6 or not target['summary']['accepted']
                or target['identity']['sample_id'] != row['sample_id']
                or target['identity']['scene_id'] != row['scene_id']):
            raise ValueError('Wrong object target')
        z = target['targets']['ss_latent_unmasked']
        g = target['conditioning']['global_ss_condition_16_flat']
    else:
        raise ValueError('Unknown sample kind')
    bbox = bbox_at_resolution(shared, 64)
    depth, observation = field['tsdf'], field['observation']
    for tensor, shape in ((bbox, (7, 64, 64, 64)), (depth, (64, 64, 64)),
                          (observation, (64, 64, 64)), (z, (8, 16, 16, 16)), (g, (4096, 1024))):
        if tuple(tensor.shape) != shape or not torch.isfinite(tensor).all():
            raise ValueError('Invalid native64 training tensor')
    if (observation.dtype != torch.uint8 or (observation > 1).any()
            or (depth.abs() > 1.00001).any() or (depth[observation == 0] != 0).any()):
        raise ValueError('Wrong distance/observation semantics')
    with Image.open(row['image']) as image:
        image = np.array(image.convert('RGB').resize((512, 512), Image.Resampling.LANCZOS), copy=True)
    return dict(x_0=z.float().contiguous(), cond=torch.from_numpy(image).permute(2, 0, 1).float()/255,
                cond_3D=g.float().contiguous(),
                bbox_tsdf=torch.cat([bbox, depth[None].float(), observation[None].float()]))
