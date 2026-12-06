"""Adapt posed video RGB-D and reviewed world-space boxes to GenRecon."""

from pathlib import Path
from shutil import copyfile
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import copy
import os
import time

import numpy as np

from .config import PROJECT
from .geometry import read, write


def snapshot_cameras(records, floor_transform, destination):
    """Snapshot RGB-D pairs and transform their cameras into the inference world."""
    if len(records) < 2:
        raise ValueError('Video reconstruction needs at least two registered RGB-D views.')
    frame_folder = destination / 'frames'
    frame_folder.mkdir(exist_ok=True)
    cameras = []
    for index, record in enumerate(records):
        rgb = Path(record['rgb'])
        rgb_copy = frame_folder / f'{index:04d}{rgb.suffix}'
        depth_copy = frame_folder / f'{index:04d}.npy'
        copyfile(rgb, rgb_copy)
        copyfile(record['depth'], depth_copy)

        c2w = floor_transform @ np.asarray(record['camera_to_world'], dtype=float)
        cameras.append(dict(record, index=index, rgb=str(rgb_copy), depth=str(depth_copy),
                            camera_to_world=c2w.tolist(), world_to_camera=np.linalg.inv(c2w).tolist()))
    return cameras


def prepare_fixed_views(geometry, case, workers, *, object_views=None):
    """Pick the same per-crop views concurrently, then publish the fixed rows."""
    from scripts.run_single_view_0129_ss_20261009 import bbox_wireframe

    scene = case['scene']
    source = read(geometry.OUT/'sources'/f'{scene}.json')
    destination = geometry.OUT/'fixed'/scene
    if (destination/'complete.json').is_file():
        return
    destination.mkdir(parents=True, exist_ok=True)
    rows = geometry.ownership(copy.deepcopy(source['rows']))
    records = source['camera_records']
    scene_indices = case['fusion_indices'] if object_views is None else case['global_indices']
    cameras = [records[index] for index in scene_indices]

    def prepare(row):
        folder = destination/row['sample_id']
        folder.mkdir(exist_ok=True)
        views = cameras
        if object_views is not None and row['kind'] == 'object':
            views = [records[index] for index in object_views[str(row['box']['node_id'])]['indices']]
        row['selected_view'] = geometry.image_for(row['box'], views, folder)
        row['fixed_image'] = str(folder/'condition_rgb.png')
        bbox_wireframe(row['box']['cube_corners_xyz_m'], folder/'bbox.ply')
        print('[FIXED RGB]', scene, row['sample_id'], flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(prepare, rows))
    write(destination/'rows.json', rows)
    write(destination/'complete.json', dict(complete=True, rows=len(rows), local_RGB_fixed_across_all_variants=True))


def prepare_geometry(run, workflow, crop_scale, *, cpu_workers=4):
    """Fuse all video views and use the existing GenRecon geometry preparation."""
    from scripts.height_rerun_20261105.geometry import clip_depth_z, height_interval, layout
    from scripts.inference_pipeline import cli, common, data, geometry
    from scripts.inference_pipeline.fast_pipeline import bind
    from scripts.scene_preparation.fixed256 import fuse

    receipt = run / 'receipts/000/prepare.json'
    if receipt.exists():
        return
    target = run / 'sources/000'
    prep = workflow.prepared('000')
    fit = read(target / 'geometry.json')
    source = fit['source']
    records = source['camera_records']
    indices = list(range(len(records)))
    bounds = np.asarray(fit['bounds'])
    interval = height_interval(bounds, 'centered')
    print(f'Preparing {len(indices)} registered RGB-D views for GenRecon.', flush=True)
    clipping = []
    for record in records:
        depth = np.load(record['depth'], allow_pickle=False) * record['depth_scale']
        depth, details = clip_depth_z(depth, record['intrinsics_depth_pixels'],
                                      record['world_to_camera'], interval)
        if not details['kept']:
            raise ValueError(f"View {record['frame']} has no valid depth within the video scene bounds.")
        clipped_path = target / f"depth_clipped_{record['index']:04d}.npy"
        np.save(clipped_path, depth)
        record.update(depth=str(clipped_path), depth_scale=1.)
        clipping.append(dict(frame=record['frame'], **details))

    depth_source = source['depth_source']
    dataset, scene = source['dataset'], source['scene']
    depth_manifest = target / 'depth_manifest.json'
    fusion_manifest = target / 'fusion.json'
    write(depth_manifest, dict(scene=scene, dataset=dataset, depth_source=depth_source,
                               pixel_convention='boundary', camera_records=records))
    if not fusion_manifest.exists():
        fusion = fuse(records, indices, target)
        fusion['source'] = depth_source
        write(fusion_manifest, fusion)
    fusion = read(fusion_manifest)
    print(f"Multi-view TSDF contains {fusion['faces']:,} triangles. Preparing scene and object crops.", flush=True)
    if not (target / 'source.json').exists():
        # Keep the native radius predicate while bounding work in dense video TSDFs.
        os.environ.setdefault('GENRECON_EXACT_RADIUS_FILTER', '1')
        layout(source, target, indices, bounds, 'centered')

    global_indices = indices
    if depth_source == 'lingbot_map2':
        from .lingbot_views import VIEW_LIMIT

        global_indices = np.linspace(0, len(records) - 1, min(len(records), VIEW_LIMIT), dtype=int).tolist()
    cfg = cli.defaults()
    cfg.update(dataset=dataset, scene=scene, output=str(prep), bbox_source='manual_review',
               depth_source=depth_source, boxes_manifest=str(target / 'boxes.json'),
               source_manifest=str(target / 'source.json'), depth_manifest=str(depth_manifest),
               prepared_tsdf_manifest=str(fusion_manifest), fusion_indices=indices, global_indices=global_indices,
               fusion_views=len(indices), global_views=len(global_indices), object_crop_scale=crop_scale,
               resolution=64, method='inverse', stages='ss_shape', seed=20261019, ss_steps=12,
               shape_steps=12, texture_cfg=1., texture_steps=12, ss_cfg=1., shape_cfg=7.5,
               ss_checkpoint=workflow.SS, ss_config=workflow.SS_CONFIG,
               shape_checkpoint=workflow.SH, shape_config=workflow.SH_CONFIG, shape_family='trained')
    cli.initialize(cfg, 'prepare')
    bind(prep, 'prepare', 4)
    source = data.source(cfg)
    write(prep / 'sources' / f'{scene}.json', source)
    case = dict(id='scene', scene=scene, prediction=None, fusion_indices=indices, global_indices=global_indices)
    defaults = read(PROJECT / 'scripts/inference_pipeline/defaults.json')
    write(prep / 'manifest.json', dict(pipeline=defaults['pipeline'], cases=[case], blend=common.BLEND))
    data.prepare_depths(case)
    data.fuse(case)
    selections = None
    if depth_source == 'lingbot_map2':
        from .lingbot_views import select_views

        source_path = prep / 'sources' / f'{scene}.json'
        prepared_source = read(source_path)
        selections = select_views(prepared_source['camera_records'], prepared_source['detector_boxes'])
        skipped = {name for name, item in selections.items() if not item['indices']}
        prepared_source['rows'] = [
            row for row in prepared_source['rows']
            if row['kind'] != 'object' or str(row['box']['node_id']) not in skipped]
        prepared_source['detector_boxes'] = [
            box for box in prepared_source['detector_boxes'] if str(box['node_id']) not in skipped]
        write(source_path, prepared_source)
        write(prep / 'cases/scene/lingbot_views.json',
              dict(limit=VIEW_LIMIT, objects=selections, no_visible_view=sorted(skipped),
                   room_indices=global_indices))
        if skipped:
            print(f'[LINGBOT VIEWS] No depth-supported views for {sorted(skipped)}', flush=True)
        source = prepared_source
    if cpu_workers > 4 or selections is not None:
        prepare_fixed_views(geometry, case, cpu_workers, object_views=selections)
        # The frozen geometry stage imports a fixed-size pool inside the call.
        with patch('concurrent.futures.ThreadPoolExecutor', lambda _: ThreadPoolExecutor(cpu_workers)):
            geometry.geometry(case)
    else:
        geometry.fixed(scene)
        geometry.geometry(case)

    plan = read(prep / 'cases/scene/plan.json')
    object_count = sum(row['kind'] == 'object' for row in plan['rows'])
    if (plan['global_feature_indices'] != global_indices or len(plan['camera_records']) != len(indices)
            or object_count != len(source['detector_boxes'])):
        raise RuntimeError('Multi-view preparation lost camera records or reviewed boxes.')
    write(receipt, dict(complete=True, objects=object_count, views=len(indices),
                        chunks=sum(row['kind'] == 'structure_chunk' for row in plan['rows']),
                        depth_clip=clipping, updated_unix=time.time()))
