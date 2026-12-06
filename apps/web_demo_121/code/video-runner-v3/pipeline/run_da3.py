"""Infer DA3 optical Z on calibrated views, with the supplied camera trajectory."""

import argparse
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image


RUNTIME = Path(os.environ.get('G3R_DA3_ROOT', '/opt/g3r-da3'))


def matrix(value, folder):
    return np.loadtxt(folder / value) if isinstance(value, str) else np.asarray(value)


def load_glob_frames(manifest, folder, pose_dir, images):
    from glob3r.inference.images import image_paths, preprocess_image, read_rgb

    files = image_paths(str(images))
    count = len(files)
    width, height = manifest['width'], manifest['height']
    size = width, height
    poses = np.repeat(np.eye(4)[None], count, axis=0)
    poses[:, :3] = np.loadtxt(pose_dir / 'poses_final.txt').reshape(count, 3, 4)
    intrinsics = np.loadtxt(pose_dir / 'intrinsics.txt').reshape(count, 3, 3)
    radial = np.loadtxt(pose_dir / 'distortions.txt').reshape(count)
    original_width, original_height = read_rgb(files[0]).size
    intrinsics = np.diag([width / original_width, height / original_height, 1.]) @ intrinsics
    pinhole = np.asarray(manifest['intrinsic_matrix'])
    anchors = {frame['source_prediction_index']: frame for frame in manifest['frames']}
    frames = []
    for index, file in enumerate(files):
        identity = int(Path(file).stem)
        rgb = preprocess_image(read_rgb(file), 'crop', width)
        rgb = np.rint(rgb.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        if rgb.shape[:2] != (height, width):
            raise ValueError('GloB3R camera and preprocessing image dimensions disagree.')
        map_x, map_y = cv2.initUndistortRectifyMap(
            intrinsics[index], np.array([radial[index], 0, 0, 0]), np.eye(3), pinhole, size, cv2.CV_32FC1,
        )
        valid = (map_x >= 0) & (map_x <= width - 1) & (map_y >= 0) & (map_y <= height - 1)
        rgb = cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR)
        anchor = anchors.get(index)
        if anchor:
            if (identity != anchor['source_frame_id']
                    or not np.allclose(poses[index], matrix(anchor['camera_to_world'], folder), atol=1e-6)
                    or not np.allclose(intrinsics[index], anchor['source_intrinsics_network'], atol=1e-5)
                    or not np.isclose(radial[index], anchor['source_radial_k1'], atol=1e-6)):
                raise ValueError(f'GloB3R trajectory disagrees with registered RGB-D anchor {identity}.')
        frames.append((identity, index, rgb, valid))
    return frames, poses, pinhole


def load_registered_frames(manifest, folder):
    frames, poses = [], []
    pinhole = np.asarray(manifest['intrinsic_matrix'])
    for ordinal, frame in enumerate(manifest['frames']):
        rgb = np.asarray(Image.open(folder / frame['rgb']).convert('RGB'))
        if frame.get('valid'):
            valid = np.asarray(Image.open(folder / frame['valid'])) > 0
        else:
            valid = np.ones(rgb.shape[:2], dtype=bool)
        if not np.allclose(matrix(frame['intrinsics'], folder), pinhole, atol=1e-5):
            raise ValueError('DA3 input views must share the same rectified pinhole matrix.')
        frames.append((frame['id'], frame.get('source_prediction_index', ordinal), rgb, valid))
        poses.append(matrix(frame['camera_to_world'], folder))
    return frames, np.asarray(poses), pinhole


def windows(count, width):
    for first in range(0, count, width - 6):
        last = min(count, first + width - 6)
        start = max(0, min(first - 3, count - width))
        yield first, last, start, min(start + width, count)


def remap_depth(model_depth, geometric_valid, model_k, pinhole, confidence, percentile):
    """Remap model depth to the video camera after optional confidence filtering."""
    height, width = geometric_valid.shape
    available = np.isfinite(model_depth) & (model_depth > 0) & (model_depth < 30)
    map_x, map_y = cv2.initUndistortRectifyMap(
        model_k, None, np.eye(3), pinhole, (width, height), cv2.CV_32FC1,
    )
    remapped = cv2.remap(np.where(available, model_depth, 0), map_x, map_y, cv2.INTER_LINEAR)
    valid = geometric_valid & (cv2.remap(available.astype(np.uint8), map_x, map_y, cv2.INTER_LINEAR) > 0)
    valid &= remapped > 0
    before = int(valid.sum())
    statistics = dict(valid_pixels_before_confidence=before, valid_fraction_before_confidence=before / valid.size)
    if not percentile:
        return remapped, valid, statistics

    if confidence is None or confidence.shape != model_depth.shape:
        raise ValueError('DA3 did not return a matching per-pixel confidence map.')
    reverse_x, reverse_y = cv2.initUndistortRectifyMap(
        pinhole, None, np.eye(3), model_k, (model_depth.shape[1], model_depth.shape[0]), cv2.CV_32FC1,
    )
    model_geometric_valid = cv2.remap(geometric_valid.astype(np.uint8), reverse_x, reverse_y, cv2.INTER_NEAREST) > 0
    model_valid = available & model_geometric_valid
    eligible = model_valid & np.isfinite(confidence)
    if not eligible.any():
        raise ValueError('DA3 confidence map contains no finite scores at valid depth pixels.')
    threshold = float(np.percentile(confidence[eligible], percentile))
    retained = eligible & (confidence >= threshold)
    statistics.update(confidence_threshold=threshold, model_valid_pixels=int(model_valid.sum()),
                      model_finite_confidence_pixels=int(eligible.sum()), model_retained_pixels=int(retained.sum()))

    # Gate on the closest eligible model pixel and renormalize the retained bilinear weights.
    weights = cv2.remap(retained.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR)
    weighted_depth = cv2.remap(np.where(retained, model_depth, 0), map_x, map_y, cv2.INTER_LINEAR)
    valid &= (cv2.remap(retained.astype(np.uint8), map_x, map_y, cv2.INTER_NEAREST) > 0) & (weights > 0)
    np.divide(weighted_depth, weights, out=remapped, where=valid)
    remapped[~valid] = 0
    return remapped, valid, statistics


def run(args):
    sys.path[:0] = [str(RUNTIME / 'source/src'), str(RUNTIME / 'deps'), str(RUNTIME / 'colmap/deps')]
    import torch
    from depth_anything_3.api import DepthAnything3
    from depth_anything_3.utils.pose_align import align_poses_umeyama

    path = args.input.resolve()
    source = json.loads(path.read_text())
    if source.get('geometry_normalization', {}).get('applied'):
        raise ValueError('Provide DA3 with camera poses in the original reconstruction coordinates.')
    if args.glob_poses:
        frames, poses, pinhole = load_glob_frames(source, path.parent, args.glob_poses, args.images)
        pose_source = 'glob3r'
    else:
        frames, poses, pinhole = load_registered_frames(source, path.parent)
        pose_source = source.get('pose_source', 'glob3r')
    if len(frames) < 6:
        raise ValueError('DA3 needs at least six registered views.')
    ids = [frame[0] for frame in frames]
    if ids != sorted(set(ids)):
        raise ValueError('DA3 source frame IDs must be ordered and unique.')
    width, height = source['width'], source['height']
    if (not np.isfinite(poses).all() or not np.isfinite(pinhole).all()
            or not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-6)
            or any(rgb.shape[:2] != (height, width) or mask.shape != (height, width)
                   for _, _, rgb, mask in frames)):
        raise ValueError('Invalid DA3 image or camera geometry.')
    w2c = np.linalg.inv(poses)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name in ('color', 'depth', 'valid'):
        (output / name).mkdir()
    model = DepthAnything3.from_pretrained(str(args.weights)).to('cuda').eval()
    torch.cuda.reset_peak_memory_stats()
    rows, mapping = [], []
    for first, last, start, stop in windows(len(frames), args.window):
        rgbs = [rgb for _, _, rgb, _ in frames[start:stop]]
        intrinsic_inputs = np.repeat(pinhole[None], stop - start, axis=0)
        processed, extrinsics, intrinsics = model.input_processor(
            rgbs, w2c[start:stop].copy(), intrinsic_inputs, args.resolution, 'upper_bound_resize',
        )
        images, extrinsic_tensor, intrinsic_tensor = model._prepare_model_inputs(processed, extrinsics, intrinsics)
        output_raw = model(images, model._normalize_extrinsics(extrinsic_tensor.clone()),
                           intrinsic_tensor, export_feat_layers=[])
        prediction = model.output_processor(output_raw)
        if prediction.is_metric != 1:
            raise ValueError('The configured DA3 model did not return metric depth.')
        _, _, scale = align_poses_umeyama(prediction.extrinsics, extrinsics.numpy(), ransac=False)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f'DA3 could not align its depth scale on frames {ids[start]} to {ids[stop-1]}.')
        mapping.append(dict(first=ids[first], last=ids[last-1], context=ids[start:stop],
                            scale_native_to_da3=float(scale)))
        print(f'DA3_DEPTH frames {ids[first]}–{ids[last-1]} of {len(frames)} views, {stop-start} in window, scale {scale:.5f}',
              flush=True)

        for index in range(first, last):
            identity, source_index, rgb, valid = frames[index]
            local_index = index - start
            at_model_grid = prediction.depth[local_index].astype(np.float32)
            confidence = prediction.conf[local_index] if args.confidence_percentile and prediction.conf is not None else None
            remapped, valid, confidence_stats = remap_depth(
                at_model_grid, valid, intrinsics[local_index].numpy(), pinhole, confidence, args.confidence_percentile,
            )
            if valid.sum() < 100:
                raise ValueError(f'DA3 produced fewer than 100 valid depth pixels for video frame {identity} '
                                 f'at confidence percentile {args.confidence_percentile:g}.')
            depth = np.where(valid, remapped / scale, 0).astype(np.float32)
            name = f'{identity:06d}'
            rgb_file, depth_file, valid_file = f'color/{name}.png', f'depth/{name}.npy', f'valid/{name}.png'
            Image.fromarray(rgb).save(output / rgb_file)
            np.save(output / depth_file, depth)
            Image.fromarray(valid.astype(np.uint8) * 255).save(output / valid_file)
            rows.append(dict(id=identity, source_frame_id=identity, source_prediction_index=source_index,
                             rgb=rgb_file, depth=depth_file, valid=valid_file, camera_to_world=poses[index].tolist(),
                             intrinsics=pinhole.tolist(), width=width, height=height, valid_pixels=int(valid.sum()),
                             valid_fraction=float(valid.mean()), **confidence_stats))
        del output_raw, prediction, images, extrinsic_tensor, intrinsic_tensor

    estimate = source.get('metric_scale_estimate') if pose_source == 'glob3r' else None
    if not estimate or not estimate.get('valid') or estimate.get('accepted') is False:
        estimate = dict(valid=True, uses_gt=False, method='median of DA3-conditioned window camera scales',
                        scale_native_to_model_metric=float(np.median([window['scale_native_to_da3'] for window in mapping])))
    before = sum(row['valid_pixels_before_confidence'] for row in rows)
    after = sum(row['valid_pixels'] for row in rows)
    total = len(rows) * width * height
    confidence_report = dict(
        percentile=args.confidence_percentile, enabled=bool(args.confidence_percentile),
        method='Per-frame DA3 confidence percentile among geometrically valid pixels with finite scores. Keep ties.',
        valid_pixels_before=before, valid_pixels_after=after,
        valid_fraction_before=before / total, valid_fraction_after=after / total,
    )
    report = dict(camera_conditioned=True, pose_source=pose_source, frames=len(rows), window=args.window,
                  process_resolution=args.resolution, windows=mapping, confidence_filter=confidence_report,
                  peak_gpu_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)
    (output / 'da3-report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    manifest = dict(format='posed_rgbd_v1', scene=source['scene'], pose_source=pose_source, depth_source='da3',
                    camera_model='pinhole', depth_kind='z', depth_scale=1., camera_reconstruction=source.get('camera_reconstruction'),
                    width=width, height=height, frames=rows, frame_count=len(rows), fixed_intrinsics=True, distortion=[0] * 5,
                    intrinsic_matrix=pinhole.tolist(), pixel_convention='integer pixel centers',
                    pose_convention='OpenCV x-right, y-down, z-forward camera_to_world',
                    units=f'{pose_source} reconstruction units', depth_units=f'{pose_source} reconstruction units',
                    uses_gt=False, metric_scale_calibrated=False, metric_scale_estimate=estimate, da3=report)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(f'DA3_RGBD {output / "manifest.json"}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', type=Path, default=RUNTIME / 'models/nested')
    parser.add_argument('--glob-poses', type=Path)
    parser.add_argument('--images', type=Path)
    parser.add_argument('--resolution', type=int, default=504)
    parser.add_argument('--window', type=int, default=20)
    parser.add_argument('--confidence-percentile', type=float, default=0,
                        help='Per-frame DA3 confidence percentile to discard in [0, 90]. 0 disables filtering.')
    arguments = parser.parse_args()
    if bool(arguments.glob_poses) != bool(arguments.images):
        parser.error('Use --glob-poses and --images together.')
    if not 8 <= arguments.window <= 24 or not 224 <= arguments.resolution <= 560 or arguments.resolution % 14:
        parser.error('Use a window of 8–24 and a resolution of 224–560 divisible by 14.')
    if not 0 <= arguments.confidence_percentile <= 90:
        parser.error('Use a confidence percentile from 0 to 90.')
    run(arguments)
