"""Adapt registered GloB3R RGB-D and BoxFusion boxes to the demo scene."""

import shutil
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .geometry import COLORS, CORNERS, backproject, floor_record, plane_fit, read, validate_boxes, write


# Perceptually ordered anchors keep near/far colors stable across video views.
DEPTH_COLORS = np.array([
    [252, 238, 164], [240, 158, 77], [186, 81, 101], [102, 48, 119], [30, 32, 82],
], dtype=np.uint8)


def load_cloud(path):
    from plyfile import PlyData

    vertices = PlyData.read(str(path))['vertex']
    points = np.column_stack([vertices[axis] for axis in ('x', 'y', 'z')]).astype('<f4')
    colors = np.column_stack([vertices[channel] for channel in ('red', 'green', 'blue')]).astype('u1')
    if len(points) < 100 or not np.isfinite(points).all():
        raise ValueError('GloB3R produced fewer than 100 valid scene points or nonfinite coordinates.')
    return points, colors


def editor_box(box, number):
    corners = np.asarray(box['corners'], dtype=float)
    if corners.shape != (8, 3) or not np.isfinite(corners).all():
        raise ValueError(f'BoxFusion box {number} has invalid world-space corners.')
    # BoxFusion corners 1, 4 and 3 follow native +X, +Z and +Y from
    # corner 0. G3R crops use +X, +Z and −Y of the native box.
    axes = np.column_stack((corners[1] - corners[0], corners[4] - corners[0], corners[0] - corners[3]))
    sizes = np.linalg.norm(axes, axis=0)
    if np.any(sizes <= 0):
        raise ValueError(f'BoxFusion box {number} has a zero-length edge.')
    rotation = axes / sizes
    if np.linalg.det(rotation) < 0:
        rotation[:, 1] *= -1
    center = corners.mean(axis=0)
    reconstructed = (CORNERS * sizes) @ rotation.T + center
    distances = np.linalg.norm(reconstructed[:, None] - corners[None, :], axis=-1)
    if not np.allclose(distances.min(axis=1), 0, atol=1e-4) or not np.allclose(rotation[:, 2], [0, 0, 1], atol=1e-4):
        raise ValueError(f'BoxFusion box {number} is inconsistent with the upright scene.')

    side = float(sizes.max())
    return dict(
        node_id=str(number), object_index=number, label=str(box['category'])[:160],
        color=COLORS[(number - 1) % len(COLORS)], score=float(box['score']),
        raw_box_id=box.get('raw_id', box.get('id')),
        source='BoxFusion multi-view RGB-D', coordinate_convention='local_z_up_world_z_up',
        perturbed_center_xyz_m=center.tolist(), perturbed_size_local_xyz_m=sizes.tolist(),
        perturbed_rotation_matrix_local_to_world=rotation.tolist(), cube_center_xyz_m=center.tolist(),
        cube_side_m=side, cube_rotation_matrix_local_to_world=rotation.tolist(),
        cube_corners_xyz_m=(CORNERS * side @ rotation.T + center).tolist(),
    )


def video_camera(result, frame, index, manifest, depth_source):
    width = int(frame.get('width', manifest.get('width', 0)))
    height = int(frame.get('height', manifest.get('height', 0)))
    rgb = (result / frame['rgb']).resolve(strict=True)
    depth = (result / frame['depth']).resolve(strict=True)
    k = np.asarray(frame['intrinsics'], dtype=float).copy()
    pose = np.asarray(frame['camera_to_world'], dtype=float)
    if width < 1 or height < 1 or k.shape != (3, 3) or pose.shape != (4, 4):
        raise ValueError(f'GloB3R keyframe {index} has invalid image or camera geometry.')
    if not np.isfinite(k).all() or not np.isfinite(pose).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError(f'GloB3R keyframe {index} has invalid camera parameters.')

    # The normalized pipeline usually projects in integer pixel centers.
    if manifest.get('pixel_convention') != 'boundary':
        k[:2, 2] += 0.5
    intrinsic = k.tolist()
    return dict(
        index=index, source_index=int(frame.get('source_frame_id', frame['id'])),
        frame=f'frames/{index}.png', rgb=str(rgb), depth=str(depth), depth_scale=1.,
        width=width, height=height, depth_width=width, depth_height=height,
        intrinsics_rgb_pixels=intrinsic, intrinsics_depth_pixels=intrinsic,
        intrinsics_normalized=(k / np.array([[width], [height], [1]])).tolist(),
        camera_to_world=pose.tolist(), world_to_camera=np.linalg.inv(pose).tolist(),
        depth_source=depth_source,
    )


def save_frame(source, target, size):
    pending = target.with_suffix('.png.pending')
    with Image.open(source) as image:
        if image.size != size:
            raise ValueError(f'GloB3R image size {image.size} disagrees with registered size {size}.')
        if image.format == 'PNG' and image.mode == 'RGB':
            shutil.copyfile(source, pending)
        else:
            image.convert('RGB').save(pending, format='PNG')
    pending.replace(target)


def make_depth_previews(cameras, target):
    """Write registered depth frames with a single near/far color scale."""
    target.mkdir(exist_ok=True)
    depths = []
    valid_fractions = []
    samples = []
    for camera in cameras:
        depth = np.load(camera['depth'], allow_pickle=False, mmap_mode='r')
        if depth.shape != (camera['height'], camera['width']) or depth.dtype != np.float32:
            raise ValueError(f'Invalid GloB3R or DA3 depth at keyframe {camera["index"]}.')
        valid = np.isfinite(depth) & (depth > 0)
        valid_fractions.append(float(valid.mean()))
        points = depth[valid]
        samples.append(points[::max(1, len(points) // 512)])
        depths.append(depth)
    samples = np.concatenate(samples)
    if not len(samples):
        raise ValueError('The registered frames contain no valid depth.')
    near, far = map(float, np.percentile(samples, [2, 98]))
    far = max(near + 1e-6, far)
    palette_positions = np.linspace(0, 255, len(DEPTH_COLORS))
    palette = np.stack([
        np.interp(np.arange(256), palette_positions, channel) for channel in DEPTH_COLORS.T
    ], axis=1).astype(np.uint8)
    for index, depth in enumerate(depths):
        valid = np.isfinite(depth) & (depth > 0)
        rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
        color_index = ((np.clip(depth[valid], near, far) - near) * (255 / (far - near))).astype(np.uint8)
        rgb[valid] = palette[color_index]
        pending = target / f'{index}.png.pending'
        Image.fromarray(rgb).save(pending, format='PNG')
        pending.replace(target / f'{index}.png')
    return [near, far], valid_fractions


def make_video_scene(job, result, *, scene_dir=None, rgbd_manifest=None, options=None):
    """Publish preview assets and a private RGB-D camera manifest."""
    job, result = Path(job), Path(result)
    scene_dir = Path(scene_dir) if scene_dir is not None else job
    scene_dir.mkdir(parents=True, exist_ok=True)
    status_path = result / 'status.json'
    status = read(status_path) if status_path.is_file() else {}
    manifest = read(result / 'viewer_manifest.json')
    summary = manifest['summary']
    rgbd_path = Path(rgbd_manifest or status.get('boxfusion_input_manifest') or result / 'normalized-rgbd/manifest.json')
    rgbd_root = rgbd_path.parent
    rgbd = read(rgbd_path)
    normalization = rgbd['geometry_normalization']
    world_up = np.asarray(normalization.get('world_up', []), dtype=float)
    if (
        not normalization.get('applied')
        or not normalization.get('scale_applied_to_depth_and_translation')
        or world_up.shape != (3,)
        or not np.allclose(world_up, [0, 0, 1])
    ):
        raise ValueError('Video requires registered RGB-D with depth and camera translations in the same Z-up coordinate system.')

    # The viewer may keep only the BoxFusion detection frames.
    frames = rgbd['frames']
    if len(frames) < 2:
        raise ValueError('Found fewer than two registered keyframes. Use a video that shows the scene from multiple positions.')
    sampling_path = Path(status.get('video_sampling') or result / 'video-sampling.json')
    if not sampling_path.is_file():
        sampling_path = rgbd_root.parent / 'video-sampling.json'
    sampling = read(sampling_path) if sampling_path.is_file() else {}
    timestamps = {frame['source_frame_index']: frame['timestamp_seconds'] for frame in sampling.get('frames', [])}
    sequence_path = result / 'boxfusion/sequence-summary.json'
    sequence = read(sequence_path) if sequence_path.is_file() else {}
    prepared_path = result / 'boxfusion/prepared_manifest.json'
    prepared = read(prepared_path)['frames'] if prepared_path.is_file() else frames
    detector_frames = {
        int(prepared[index].get('source_frame_id', prepared[index]['id']))
        for index in sequence.get('detection_frame_ids', []) if 0 <= index < len(prepared)
    }
    cloud_path = (result / manifest['cloud']['path']).resolve(strict=True)
    points, colors = load_cloud(cloud_path)
    boxes = sorted(manifest['boxes'], key=lambda item: item['score'], reverse=True)[:64]
    proposals = [editor_box(box, i + 1) for i, box in enumerate(boxes)]
    review = dict(
        schema='reviewed_boxes_v1', scene='demo_' + job.name, dataset='front3d',
        bbox_source='manual_review', objects=proposals,
    )
    validate_boxes(review)

    (scene_dir / 'frames').mkdir(exist_ok=True)
    options = options if options is not None else status.get('options', {})
    inferred_depth_source = 'da3' if options.get('route') in {'glob3r_da3', 'colmap_da3'} else 'glob3r'
    depth_source = rgbd.get('depth_source') or status.get('depth_source') or inferred_depth_source
    cameras = [
        video_camera(rgbd_root, frame, index, rgbd, depth_source)
        for index, frame in enumerate(frames)
    ]
    depth_range, valid_fractions = make_depth_previews(cameras, scene_dir / 'depth')
    views = []
    for index, camera in enumerate(cameras):
        image = camera['frame']
        width, height = camera['width'], camera['height']
        save_frame(camera['rgb'], scene_dir / image, (width, height))
        timestamp = timestamps.get(camera['source_index'])
        label = f'Frame {camera["source_index"]}'
        if timestamp is not None:
            label += f' · {timestamp:.1f}s'
        views.append(dict(
            index=index, source_index=camera['source_index'], label=label,
            timestamp_seconds=timestamp, image=image, camera=camera, width=width, height=height,
            depth_preview=f'depth/{index}.png', depth_file=f'depth/{index}.npy',
            valid_depth_fraction=valid_fractions[index], detection_frame=camera['source_index'] in detector_frames,
        ))

    primary = views[0]
    width, height = primary['width'], primary['height']
    save_frame(scene_dir / primary['image'], scene_dir / 'input.png', (width, height))
    count = len(points)
    pending = scene_dir / 'points.bin.pending'
    with pending.open('wb') as stream:
        stream.write(struct.pack('<4sIII', b'DPC1', count, width, height))
        stream.write(points.tobytes())
        stream.write(colors.tobytes())
        stream.write(np.ones(count, dtype='u1').tobytes())
    pending.replace(scene_dir / 'points.bin')

    # The upstream origin is the first camera center. Estimate a horizontal
    # floor in those coordinates, so camera projection and boxes stay registered.
    floor_z = float(np.quantile(points[:, 2], 0.02))
    distances = np.abs(points[:, 2] - floor_z)
    threshold = 0.04
    inliers = distances <= threshold
    rmse = float(np.sqrt(np.mean(distances[inliers] ** 2))) if inliers.any() else 0.
    stats = dict(threshold=threshold, sample_count=count, inlier_count=int(inliers.sum()), inlier_rmse=rmse)
    floor = floor_record([0, 0, 1], -floor_z, stats, automatic=True, size=[width, height])
    floor.update(
        source='Multi-view point cloud', regions_view_index=primary['index'],
        note='Floor height estimated from the lower point cloud. Inspect the grid and select a floor patch if needed.',
    )
    quality = dict(
        registered_frames=len(cameras), sampled_frames=sampling.get('sampled_frames'), point_count=count,
        mean_valid_depth_fraction=float(np.mean(valid_fractions)),
        depth_scale_mode=normalization.get('scale_mode'), depth_scale=normalization.get('scale'),
    )
    reconstruction_result = rgbd_root.parent
    ba_path = reconstruction_result / 'posed-rgbd/ba-quality.json'
    colmap_path = reconstruction_result / 'colmap/summary.json'
    da3_report_path = reconstruction_result / 'posed-da3/da3-report.json'
    if da3_report_path.is_file():
        confidence = read(da3_report_path).get('confidence_filter')
        if confidence:
            quality['da3_confidence_filter'] = confidence
    if ba_path.is_file():
        final_ba = read(ba_path)['stages'][-1]
        quality.update(bundle_adjustment_tracks=final_ba['tracks'],
                       bundle_adjustment_reprojection_px=final_ba.get('reprojection_px'))
    if colmap_path.is_file():
        colmap = read(colmap_path)
        quality.update(colmap_registered_images=colmap['registered_images'],
                       colmap_mean_reprojection_error_px=colmap['mean_reprojection_error_px'])
    detector_parameters = options.get('boxfusion', {})
    write(scene_dir / 'proposals.json', dict(objects=proposals, threshold=0., detector='BoxFusion'))
    write(scene_dir / 'video_views.json', dict(
        camera_records=cameras, pixel_convention='boundary', cloud_ply=str(cloud_path),
        coordinate_frame=summary['coordinate_frame'], rgbd_manifest=str(rgbd_path),
    ))
    scene = dict(
        id=job.name, title=read(job / 'upload.json')['name'], input_kind='video',
        width=width, height=height, point_count=count, foreground_count=count,
        cloud='points.bin', image='input.png', camera=primary['camera'], boxes=review,
        primary_view_index=primary['index'], views=views,
        normalization_scale=1., focus_bounds=np.quantile(points, [.005, .995], axis=0).tolist(),
        default_crop_scale=1.1, coordinate_frame=summary['coordinate_frame'], depth_source=depth_source,
        depth_units=summary['depth_units'], depth_preview_range=depth_range, floor=floor, options=options,
        quality=quality,
        detector=dict(available=True, proposals=len(proposals), retained=len(proposals), name='BoxFusion',
                      parameters=detector_parameters, stats=sequence),
    )
    write(scene_dir / 'scene.json', scene)
    return scene


def refit_video_floor(job, polygons, view_index, *, scene_dir=None):
    """Fit the floor patch selected in one registered video keyframe."""
    scene_dir = Path(scene_dir) if scene_dir is not None else job
    scene = read(scene_dir / 'scene.json')
    cameras = read(scene_dir / 'video_views.json')['camera_records']
    if type(view_index) is not int or not 0 <= view_index < len(cameras):
        raise ValueError('Select a registered video keyframe.')
    if not isinstance(polygons, list) or not polygons or len(polygons) > 20:
        raise ValueError('Select a floor polygon.')
    camera = cameras[view_index]
    size = (camera['width'], camera['height'])
    mask = Image.new('1', size)
    draw = ImageDraw.Draw(mask)
    for polygon in polygons:
        points = np.asarray(polygon, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not 3 <= len(points) <= 100 or not np.isfinite(points).all():
            raise ValueError('Invalid floor polygon.')
        draw.polygon([tuple(point) for point in points], fill=1)
    depth = np.load(camera['depth'], allow_pickle=False)
    valid = (depth > 0) & np.isfinite(depth) & np.asarray(mask)
    xyz = backproject(np.where(valid, depth, 0), np.array(camera['intrinsics_depth_pixels']))
    pose = np.asarray(camera['camera_to_world'])
    world = xyz[valid] @ pose[:3, :3].T + pose[:3, 3]
    normal, offset, stats = plane_fit(world)
    floor = floor_record(normal, offset, stats, polygons, size)
    floor.update(source='Registered video depth', regions_view_index=view_index)
    scene['floor'] = floor
    write(scene_dir / 'scene.json', scene)
    return floor
