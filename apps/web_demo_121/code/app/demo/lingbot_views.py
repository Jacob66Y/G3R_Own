"""Select depth-supported LingBot views and build native per-object conditioning."""

from pathlib import Path
from unittest.mock import patch

import numpy as np

from .geometry import read, write

VIEW_LIMIT = 32


def _image_crop(camera):
    """Match the rectangular input that the native image selector crops to a square."""
    width, height = camera['width'], camera['height']
    if width == height:
        return 0, 0, width, height
    intrinsics = camera['intrinsics_normalized']
    cx, cy = intrinsics[0][2] * width, intrinsics[1][2] * height
    side = int(2 * min(cx, width - cx, cy, height - cy))
    left = max(0, min(round(cx - side / 2), width - side))
    top = max(0, min(round(cy - side / 2), height - side))
    return left, top, left + side, top + side


def select_views(records, objects):
    """Require recorded object surfaces inside the physical OBB and prefer angular coverage."""
    if not objects:
        return {}
    centers = np.asarray([box['perturbed_center_xyz_m'] for box in objects])
    radii = np.asarray([box['perturbed_size_local_xyz_m'] for box in objects]) / 2
    rotations = np.asarray([box['perturbed_rotation_matrix_local_to_world'] for box in objects])
    candidates = [[] for _ in objects]
    for record in records:
        index = record['index']
        depth = np.load(record['depth'], allow_pickle=False)[::4, ::4] * record['depth_scale']
        height, width = record['depth_height'], record['depth_width']
        if depth.shape != ((height + 3) // 4, (width + 3) // 4):
            raise ValueError(f'Depth dimensions differ from camera {index}.')
        left, top, right, bottom = _image_crop(record)
        x = np.arange(depth.shape[1]) * 4 + .5
        y = np.arange(depth.shape[0]) * 4 + .5
        rgb_x, rgb_y = x * record['width'] / width, y * record['height'] / height
        inside_image = (rgb_y[:, None] >= top) & (rgb_y[:, None] < bottom)
        inside_image = inside_image & (rgb_x >= left) & (rgb_x < right)
        iy, ix = np.where(inside_image & np.isfinite(depth) & (depth > 0))
        if not len(iy):
            continue
        k = np.asarray(record['intrinsics_depth_pixels'])
        z = depth[iy, ix]
        camera_xyz = np.column_stack(((x[ix] - k[0, 2]) / k[0, 0] * z,
                                      (y[iy] - k[1, 2]) / k[1, 1] * z, z))
        pose = np.asarray(record['camera_to_world'])
        world = camera_xyz @ pose[:3, :3].T + pose[:3, 3]
        margin = np.clip(z * .015, .01, .035)
        for j, (center, half, rotation) in enumerate(zip(centers, radii, rotations)):
            direction = pose[:3, 3] - center
            distance = np.linalg.norm(direction)
            if distance == 0 or distance < np.min(half):
                continue
            # Limit expensive oriented box checks to points inside its enclosing sphere.
            displacement = world - center
            near = np.einsum('ni,ni->n', displacement, displacement) <= (np.linalg.norm(half) + margin) ** 2
            local = displacement[near] @ rotation
            count = int((np.abs(local) <= half + margin[near, None]).all(1).sum())
            if count >= 3:
                candidates[j].append((index, count, direction / distance))

    selections = {}
    for box, choices in zip(objects, candidates):
        picks = []
        if choices:
            counts = np.asarray([choice[1] for choice in choices], dtype=float)
            directions = np.asarray([choice[2] for choice in choices])
            quality = np.log1p(counts) / np.log1p(counts.max())
            novelty = np.ones(len(choices))
            for _ in range(min(len(choices), VIEW_LIMIT)):
                i = int(np.argmax(quality * (.6 + .4 * novelty)))
                picks.append(i)
                quality[i] = -1
                similarity = directions @ directions[i]
                novelty = np.minimum(novelty, np.clip((1 - similarity) / .5, 0, 1))
        views = [choices[i] for i in picks]
        selections[str(box['node_id'])] = dict(
            indices=[entry[0] for entry in views],
            frames=[records[entry[0]]['frame'] for entry in views],
            source_indices=[records[entry[0]].get('source_index', entry[0]) for entry in views],
            depth_samples=[entry[1] for entry in views],
            visible_count=len(choices),
        )
    return selections


class CachedImageFeatures:
    """Cache the native frame embeddings while retaining per-crop image extraction."""

    def __init__(self, extractor, selector):
        extractor.cuda()
        self.extractor = extractor
        self.model = extractor.model
        self.selector = selector
        self.process_images = type(selector)._process_images
        self.entries = {}
        self.features = []

    def cuda(self):
        return self

    def prepare(self, paths, intrinsics, crop_boxes=None):
        import torch

        if crop_boxes is not None:
            raise ValueError('The frame embedding cache requires the native center crop.')
        missing = [(path, k) for path, k in zip(paths, intrinsics) if path not in self.entries]
        for start in range(0, len(missing), 4):
            group = missing[start:start + 4]
            k, images, unused = self.process_images(
                self.selector, [entry[0] for entry in group], torch.stack([entry[1] for entry in group]))
            del unused
            with torch.autocast('cuda', enabled=False):
                encoded = self.extractor(images.cuda()).to(device='cpu', dtype=torch.bfloat16)
            for (path, original_k), projected_k, feature in zip(group, k, encoded):
                self.entries[path] = len(self.features), original_k, projected_k
                self.features.append(feature)
        entries = [self.entries[path] for path in paths]
        if any(not torch.equal(entry[1], k) for entry, k in zip(entries, intrinsics)):
            raise ValueError('A frame has multiple calibrations in the same feature run.')
        return torch.stack([entry[2] for entry in entries]), torch.tensor([entry[0] for entry in entries]), None

    def __call__(self, images):
        import torch

        if images.ndim == 1:
            return torch.stack([self.features[index] for index in images.tolist()])
        return self.extractor(images)


def prepare_features(workflow):
    """Use the released feature builder with the same view set for both input modalities."""
    from genrecon.trainers.flow_matching.mixins.image_conditioned import DinoV3FeatureExtractor
    from inference.get_images import BaseImageSelecter
    from scripts.inference_pipeline import common, features
    from scripts.inference_pipeline.fast_pipeline import bind

    prep = workflow.prepared('000')
    bind(prep, 'features', 4)
    manifest = common.manifest()
    case = manifest['cases'][0]
    destination = common.case_dir(case)
    plan = read(destination / 'plan.json')
    selections = read(destination / 'lingbot_views.json')
    pipe = manifest['pipeline']
    model_name = pipe.get('args', pipe)['image_cond_model']['args']['model_name']
    cache = CachedImageFeatures(DinoV3FeatureExtractor(model_name=model_name, image_size=512), BaseImageSelecter())
    run_features = dict(required_stages=['ss', 'shape'], feature_extractor=cache)

    def build(identity, rows, indices, relative_centers):
        subset = dict(case, id=identity, global_indices=indices, fusion_indices=indices)
        directory = common.case_dir(subset)
        directory.mkdir(parents=True, exist_ok=True)
        cameras = directory / 'camera_records.json'
        if not cameras.is_symlink():
            cameras.symlink_to(destination / 'camera_records.json')
        write(directory / 'plan.json', dict(plan, rows=rows, structure_relative_centers=relative_centers,
                    case=subset, global_feature_indices=indices))
        features.conditions(subset, **run_features)
        return directory / 'cache'

    with patch.object(BaseImageSelecter, '_process_images', lambda _, *args, **kw: cache.prepare(*args, **kw)):
        for row in plan['rows']:
            if row['kind'] != 'object':
                continue
            indices = selections['objects'][str(row['box']['node_id'])]['indices']
            directory = build(row['sample_id'], [row], indices, [])
            row['lingbot_shape_field'] = str(directory / 'global_shape.pt')
            row['lingbot_feature_views'] = indices
        # Keep the joint chunk conditions in the existing scene coordinate field.
        chunks = [row for row in plan['rows'] if row['kind'] == 'structure_chunk']
        room_cache = build('lingbot-room', chunks, selections['room_indices'], plan['structure_relative_centers'])
    scene_cache = destination / 'cache'
    scene_cache.mkdir(exist_ok=True)
    for filename in ('global_ss.pt', 'global_shape.pt'):
        target = scene_cache / filename
        if not target.exists():
            target.hardlink_to(room_cache / filename)
    write(destination / 'plan.json', plan)
    write(prep / 'prepare_complete.json', dict(complete=True, spatial_resolutions=[32, 64],
          global_stages=['ss', 'shape'], object_view_limit=VIEW_LIMIT, image_frames_encoded=len(cache.entries)))


def object_condition(worker, original, row, active, stage):
    """Supply the selected object field to the native Shape and Texture worker."""
    field = row.get('lingbot_shape_field')
    if not field:
        return original(row, active, stage)
    from scripts.inference_pipeline.features import load

    shared = worker.fields['shape']
    destination = worker.dest
    worker.fields['shape'] = load(field)
    worker.dest = Path(field).parents[1]
    try:
        return original(row, active, stage)
    finally:
        worker.fields['shape'] = shared
        worker.dest = destination
