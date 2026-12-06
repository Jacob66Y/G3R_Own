"""Register sampled video frames in COLMAP and export one fixed pinhole grid."""

import argparse
import json
import math
import os
from pathlib import Path
import sys

import cv2
import numpy as np


def run(args):
    runtime = Path(os.environ.get('G3R_DA3_ROOT', '/opt/g3r-da3'))
    sys.path.insert(0, str(runtime / 'colmap/deps'))
    import pycolmap as colmap

    images, output = args.images.resolve(), args.output.resolve()
    files = sorted(path for path in images.iterdir() if path.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if len(files) < 6:
        raise ValueError('COLMAP needs at least six sampled video frames.')
    threads = min(8, len(os.sched_getaffinity(0)))
    output.mkdir(parents=True, exist_ok=False)
    database = output / 'features.db'
    colmap.extract_features(
        str(database), str(images), image_names=[path.name for path in files],
        camera_mode=colmap.CameraMode.SINGLE, camera_model='SIMPLE_RADIAL',
        sift_options=colmap.SiftExtractionOptions(num_threads=threads, max_num_features=4096,
                                                 max_image_size=args.max_image_size),
        device=colmap.Device.cpu,
    )

    matching = colmap.SiftMatchingOptions(num_threads=threads, guided_matching=True)

    def reconstruct(matcher):
        if matcher == 'sequential':
            colmap.match_sequential(
                str(database), sift_options=matching, device=colmap.Device.cpu,
                matching_options=colmap.SequentialMatchingOptions(overlap=args.overlap, quadratic_overlap=True),
            )
        else:
            colmap.match_exhaustive(str(database), sift_options=matching, device=colmap.Device.cpu)
        sparse = output / matcher
        sparse.mkdir()
        models = colmap.incremental_mapping(
            str(database), str(images), str(sparse),
            options=colmap.IncrementalPipelineOptions({
                'num_threads': threads,
                'mapper': {'abs_pose_min_num_inliers': 20, 'abs_pose_min_inlier_ratio': .20, 'max_reg_trials': 5},
            }),
        )
        if not models:
            return None, None
        best_id = max(models, key=lambda key: models[key].num_reg_images())
        return models[best_id], str(sparse.relative_to(output) / str(best_id))

    matcher = args.matcher
    model, model_path = reconstruct(matcher)
    if matcher == 'sequential' and (model is None or model.num_reg_images() < .8 * len(files)):
        print('COLMAP sequential coverage is below 80%. Trying exhaustive matching.', flush=True)
        alternative, alternative_path = reconstruct('exhaustive')
        if alternative is not None and (model is None or alternative.num_reg_images() > model.num_reg_images()):
            model, model_path, matcher = alternative, alternative_path, 'exhaustive'
    if model is None or model.num_reg_images() < 6:
        count = model.num_reg_images() if model is not None else 0
        raise ValueError(f'COLMAP registered {count}/{len(files)} frames. DA3 needs at least six registered poses.')

    rows = sorted((model.images[index] for index in model.reg_image_ids()), key=lambda row: row.name)
    if len({row.camera_id for row in rows}) != 1:
        raise ValueError('COLMAP produced multiple cameras for a single video.')
    camera = model.cameras[rows[0].camera_id]
    focal, cx, cy, radial = camera.params
    # COLMAP marks the top-left pixel center at (.5, .5). Remap uses (0, 0).
    intrinsic = np.array([[focal, 0, cx - .5], [0, focal, cy - .5], [0, 0, 1.]])
    factor = min(1., 518 / max(camera.width, camera.height))
    width, height = max(1, round(camera.width * factor)), max(1, round(camera.height * factor))
    sx, sy = width / camera.width, height / camera.height
    resize = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.]])
    pinhole = resize @ intrinsic
    map_x, map_y = cv2.initUndistortRectifyMap(
        intrinsic, np.array([radial, 0, 0, 0]), np.eye(3), pinhole, (width, height), cv2.CV_32FC1,
    )
    valid = (map_x >= 0) & (map_x <= camera.width - 1) & (map_y >= 0) & (map_y <= camera.height - 1)
    if not cv2.imwrite(str(output / 'valid.png'), valid.astype(np.uint8) * 255):
        raise OSError('Could not save COLMAP rectification mask.')
    rgb_folder = output / 'rgb'
    rgb_folder.mkdir()
    source_order = {path.name: index for index, path in enumerate(files)}
    frames = []
    for ordinal, row in enumerate(rows):
        stem = Path(row.name).stem
        source_index = source_order[row.name]
        identity = int(stem) if stem.isdecimal() else source_index
        path = rgb_folder / f'{ordinal:06d}.png'
        image = cv2.imread(str(images / row.name))
        if image is None or image.shape[:2] != (camera.height, camera.width):
            raise ValueError(f'COLMAP image dimensions disagree with camera calibration: {row.name}')
        rectified = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)
        if not cv2.imwrite(str(path), rectified):
            raise OSError(f'Could not save rectified COLMAP frame: {path}')
        w2c = np.eye(4)
        w2c[:3] = row.cam_from_world().matrix()
        frames.append(dict(id=identity, source_frame_id=identity, source_prediction_index=source_index,
                           rgb=str(path.relative_to(output)), valid='valid.png',
                           camera_to_world=np.linalg.inv(w2c).tolist(), intrinsics=pinhole.tolist()))

    error = float(model.compute_mean_reprojection_error())
    report = dict(model=model_path, matcher=matcher, requested_matcher=args.matcher,
                  sequential_overlap=args.overlap, max_image_size=args.max_image_size, registered_images=len(frames),
                  input_images=len(files), points=model.num_points3D(),
                  mean_reprojection_error_px=error if math.isfinite(error) else None)
    (output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    manifest = dict(scene=images.parent.name, pose_source='colmap', camera_model='pinhole',
                    pose_convention='OpenCV x-right, y-down, z-forward camera_to_world',
                    pixel_convention='integer pixel centers', width=width, height=height,
                    frame_count=len(frames), frames=frames, camera_reconstruction=report,
                    intrinsic_matrix=pinhole.tolist(), fixed_intrinsics=True, distortion=[0] * 5)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print('COLMAP_REGISTERED ' + json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--matcher', choices=['sequential', 'exhaustive'], default='sequential')
    parser.add_argument('--overlap', type=int, default=12)
    parser.add_argument('--max-image-size', type=int, default=960)
    arguments = parser.parse_args()
    if not 4 <= arguments.overlap <= 30 or not 480 <= arguments.max_image_size <= 1600:
        parser.error('Use overlap 4–30 and max-image-size 480–1600.')
    run(arguments)
