#!/usr/bin/env python3
"""Run GloB3R predicted RGB-D, BoxFusion, and the interactive-viewer export."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
WEIGHTS_ROOT = Path('/mnt/jfs-hdd/datasets/work/model-weights')
LEGACY_GLOB_ROOT = Path('/mnt/jfs-hdd/datasets/work/boxfusion-scene0169-full-20261117/glob3r-full')
LEGACY_MANIFEST = Path('/mnt/jfs-hdd/datasets/work/glob3r-boxfusion-pipeline-20261117/predicted-rgbd/manifest.json')
GLOB_PYTHON = Path('/opt/conda/envs/glob3r/bin/python')
BOX_PYTHON = Path('/usr/local/bin/boxfusion-python')
DA3_ROOT = Path('/opt/g3r-da3')


def timestamp():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def write_status(output, status):
    status['updated_at'] = timestamp()
    temporary = output / f'.status.{os.getpid()}.json'
    temporary.write_text(json.dumps(status, indent=2) + '\n')
    temporary.replace(output / 'status.json')


def posed_manifest(source):
    path = source / 'manifest.json' if source.is_dir() else source
    if not path.is_file():
        raise FileNotFoundError(f'Predicted RGB-D manifest not found: {path}')
    data = json.loads(path.read_text())
    if not isinstance(data.get('frames'), list) or not data['frames']:
        raise ValueError(f'Manifest must contain a nonempty frames array: {path}')
    for frame in data['frames']:
        missing = {'id', 'rgb', 'depth', 'camera_to_world', 'intrinsics'} - frame.keys()
        if missing:
            raise ValueError(f'Manifest frame is missing {sorted(missing)}: {path}')
        for field in ('rgb', 'depth'):
            value = Path(frame[field])
            value = value if value.is_absolute() else path.parent / value
            if not value.is_file():
                raise FileNotFoundError(f'Frame {frame["id"]} {field} is missing: {value}')
    return path.resolve()


def glob_manifest(source):
    if not source.is_dir():
        raise ValueError(f'GloB3R input must be a reconstruction directory: {source}')
    candidates = [source / 'posed-rgbd/manifest.json', source.parent / 'posed-rgbd/manifest.json']
    if source.resolve() == LEGACY_GLOB_ROOT.resolve():
        candidates.append(LEGACY_MANIFEST)
    for path in candidates:
        if path.is_file():
            return posed_manifest(path)
    raise FileNotFoundError(
        'This GloB3R result has no exported final per-frame depth manifest. Expected '
        f'{candidates[0]} (or a sibling posed-rgbd directory). Re-run RGB input with '
        'run_glob3r_rgbd.py to retain final refined depth. A dense PLY does not provide '
        'the pixel-wise depth/validity mapping required by BoxFusion; it will not be used as a substitute.'
    )


def glob_command(args, output, rgb_directory=None):
    rgb = (rgb_directory or args.rgb_dir or args.input).expanduser().resolve()
    if not rgb.is_dir():
        raise ValueError(f'RGB input must be an image directory: {rgb}')
    images = sorted(path for path in rgb.iterdir() if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if len(images) <= args.window_size:
        raise ValueError(f'Found {len(images)} RGB images in {rgb}; GloB3R requires more than window-size={args.window_size}.')
    checkpoint = args.weights_root / 'glob3r/pytorch_model.bin'
    if not checkpoint.is_file():
        raise FileNotFoundError(f'GloB3R checkpoint not found: {checkpoint}')
    command = [str(GLOB_PYTHON), str(ROOT / 'run_glob3r_rgbd.py'),
               '--rgbd-output', str(output / 'posed-rgbd'),
               '--memory-cache', str(output / 'glob3r/memory-cache'),
               '--data_path', str(rgb), '--save_path', str(output / 'glob3r'),
               '--ckpt', str(checkpoint), '--weights_dir', str(args.weights_root / 'glob3r'),
               '--interval', '1', '--start', '0', '--end', str(len(images)),
               '--window_size', str(args.window_size), '--anchor_imgs_per_window', '1',
               '--keyframe_mode', 'fixed', '--num_points', str(args.num_points),
               '--tracking_conf', str(args.tracking_conf), '--loop_conf', str(args.loop_conf),
               '--save_dense', '--ba', args.ba]
    if args.loop_closure:
        command.append('--running_keyframe')
    else:
        command.append('--no-loop-closure')
    if not args.depth_refine:
        command.append('--no-depth-refine')
    return command, rgb, len(images)


def video_geometry(args, output, status, rgb_directory):
    settings = args.settings
    if args.route == 'colmap_da3':
        colmap_output = output / 'colmap'
        run_stage('colmap', [str(GLOB_PYTHON), str(ROOT / 'run_colmap.py'),
                             '--images', str(rgb_directory), '--output', str(colmap_output),
                             '--overlap', str(settings['colmap_overlap']),
                             '--matcher', settings['colmap_matcher'],
                             '--max-image-size', str(settings['colmap_max_image_size'])], output, status)
        manifest = colmap_output / 'manifest.json'
    else:
        command, rgb, count = glob_command(args, output, rgb_directory)
        status.update(rgb_directory=str(rgb), input_rgb_frames=count, image_order='lexicographic filename; interval=1')
        run_stage('glob3r', command, output, status)
        manifest = posed_manifest(output / 'posed-rgbd')

    if args.route == 'glob3r_refine':
        return manifest
    da3_output = output / 'posed-da3'
    command = [str(GLOB_PYTHON), str(ROOT / 'run_da3.py'),
               '--input', str(manifest), '--output', str(da3_output),
               '--weights', str(DA3_ROOT / 'models/nested'),
               '--resolution', str(settings['da3_resolution']),
               '--window', str(settings['da3_window']),
               '--confidence-percentile', str(settings.get('da3_confidence_percentile', 0))]
    if args.route == 'glob3r_da3':
        command.extend(('--glob-poses', str(output / 'glob3r'), '--images', str(rgb_directory)))
    run_stage('da3', command, output, status)
    return posed_manifest(da3_output)


def run_stage(stage, command, output, status):
    log_path = output / f'{stage}.log'
    status.update(status='running', stage=stage, command=command, log=str(log_path))
    write_status(output, status)
    print(f'[{timestamp()}] {stage}: {shlex.join(command)}', flush=True)
    started = time.monotonic()
    process = None
    try:
        with log_path.open('a', buffering=1) as log:
            log.write(f'[{timestamp()}] {shlex.join(command)}\n')
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, errors='replace', bufsize=1,
                                       env={**os.environ, 'PYTHONUNBUFFERED': '1'})
            for line in process.stdout:
                log.write(line)
                print(line, end='', flush=True)
            returncode = process.wait()
        record = {'stage': stage, 'returncode': returncode, 'elapsed_seconds': time.monotonic() - started,
                  'log': str(log_path), 'command': command}
        status['stages'].append(record)
        write_status(output, status)
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)
    except BaseException:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise


def run(args):
    args.input = args.input.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    args.weights_root = args.weights_root.expanduser().resolve()
    output = args.output
    if not math.isfinite(args.scale) or args.scale <= 0:
        raise ValueError('--scale must be finite and positive.')
    if min(args.gap, args.window_size, args.num_points) < 1:
        raise ValueError('--gap, --window-size and --num-points must be positive integers.')
    if not math.isfinite(args.video_fps) or args.video_fps <= 0 or args.video_max_frames < 6:
        raise ValueError('--video-fps must be positive; --video-max-frames must be >= 6.')
    output.mkdir(parents=True, exist_ok=True)
    old_status = output / 'status.json'
    if (output / 'viewer_manifest.json').exists() or (
        old_status.is_file() and json.loads(old_status.read_text()).get('status') == 'completed'
    ):
        raise FileExistsError(f'This output already contains completed results; choose a new --output: {output}')
    lock = output / '.pipeline-running'
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as error:
        raise FileExistsError(f'Output is locked by another or interrupted pipeline: {lock}. Use a new --output.') from error
    os.close(descriptor)
    status = {'status': 'running', 'stage': 'prepare', 'started_at': timestamp(), 'stages': [],
              'input': str(args.input), 'input_kind': args.input_kind, 'output': str(output),
              'scale': args.scale, 'gap': args.gap, 'window_size': args.window_size,
              'num_points': args.num_points, 'uses_gt': False, 'coordinate_frame': args.coordinate_frame,
              'options': args.settings, 'route': args.route}
    status['depth_source'] = ('da3' if args.route != 'glob3r_refine'
                              else 'glob3r_refined' if args.depth_refine else 'glob3r_native')
    try:
        if args.video_sampling is not None:
            status['video_sampling'] = str(args.video_sampling)
        write_status(output, status)
        if not args.input.exists():
            raise FileNotFoundError(f'Input does not exist: {args.input}')
        if args.input_kind == 'posed-rgbd':
            manifest = posed_manifest(args.input)
        elif args.input_kind == 'glob3r':
            manifest = glob_manifest(args.input)
        else:
            rgb_directory = None
            if args.input_kind == 'video':
                rgb_directory = output / 'video-frames'
                minimum_frames = 6 if args.route == 'colmap_da3' else max(6, args.window_size + 1)
                run_stage('video', [str(BOX_PYTHON), str(ROOT / 'extract_video.py'),
                                   '--input', str(args.input), '--output', str(rgb_directory),
                                   '--fps', str(args.video_fps), '--max-frames', str(args.video_max_frames),
                                   '--min-frames', str(minimum_frames)], output, status)
                status['video_sampling'] = str(output / 'video-sampling.json')
            manifest = video_geometry(args, output, status, rgb_directory or args.rgb_dir or args.input)
        status['posed_rgbd_manifest'] = str(manifest)
        metadata = json.loads(manifest.read_text())
        already_normalized = metadata.get('geometry_normalization', {}).get('applied', False)
        if already_normalized and args.scale != 1.0:
            raise ValueError('Input RGB-D is already normalized; use --scale 1 to avoid applying scale twice.')
        scale_mode = args.scale_mode
        if scale_mode == 'auto':
            scale_mode = metadata['geometry_normalization'].get('scale_mode', 'native') if already_normalized else ('model-metric' if metadata.get('metric_scale_estimate') else 'native')
            if args.input_kind in {'video', 'rgb'} and scale_mode != 'model-metric':
                raise ValueError('Fresh reconstruction did not export its model metric scale estimate.')
        if args.coordinate_frame == 'native' and scale_mode == 'model-metric':
            raise ValueError('Use --coordinate-frame z-up to apply the model metric scale consistently.')
        status['scale_mode'] = scale_mode
        box_scale = args.scale
        if args.coordinate_frame == 'z-up' and not already_normalized:
            run_stage('normalize', [str(BOX_PYTHON), str(ROOT / 'normalize_rgbd.py'),
                                   '--input', str(manifest), '--output', str(output / 'normalized-rgbd'),
                                   '--scale', str(args.scale), '--scale-mode', scale_mode], output, status)
            manifest = posed_manifest(output / 'normalized-rgbd')
            box_scale = 1.0
        status['boxfusion_input_manifest'] = str(manifest)
        write_status(output, status)
        command = [str(BOX_PYTHON), str(ROOT / 'run_boxfusion_rgbd.py'),
                   '--input', str(manifest), '--output', str(output / 'boxfusion'),
                   '--scale', str(box_scale), '--gap', str(args.gap),
                   '--weights-root', str(args.weights_root / 'boxfusion')]
        if 'boxfusion' in args.settings:
            from boxfusion_options import write_profile
            profile = write_profile(output / 'boxfusion-overrides.json', args.settings['boxfusion'])
            command.extend(('--config-overrides', str(profile)))
        run_stage('boxfusion', command, output, status)
        run_stage('viewer', [str(BOX_PYTHON), str(ROOT / 'build_viewer.py'),
                            '--box-dir', str(output / 'boxfusion'), '--output', str(output)], output, status)
        if not (output / 'viewer_manifest.json').is_file():
            raise FileNotFoundError('Viewer process exited successfully but viewer_manifest.json is missing.')
        status.update(status='completed', stage='completed', finished_at=timestamp(),
                      viewer_manifest=str(output / 'viewer_manifest.json'))
        write_status(output, status)
        print(f'PIPELINE_COMPLETE {output / "viewer_manifest.json"}', flush=True)
        return status
    except BaseException as error:
        status.update(status='failed', finished_at=timestamp(), error=f'{type(error).__name__}: {error}')
        if isinstance(error, subprocess.CalledProcessError):
            status['returncode'] = error.returncode
        write_status(output, status)
        print(f'PIPELINE_FAILED stage={status["stage"]}: {error}\nLogs and status preserved in {output}',
              file=sys.stderr, flush=True)
        raise
    finally:
        lock.unlink(missing_ok=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--input-kind', choices=['posed-rgbd', 'glob3r', 'rgb', 'video'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rgb-dir', type=Path)
    parser.add_argument('--scale', type=float, default=1.0)
    parser.add_argument('--scale-mode', choices=['auto', 'model-metric', 'native'], default='auto')
    parser.add_argument('--coordinate-frame', choices=['z-up', 'native'], default='z-up')
    parser.add_argument('--video-fps', type=float, default=2.0)
    parser.add_argument('--video-max-frames', type=int, default=300)
    parser.add_argument('--gap', type=int, default=5)
    parser.add_argument('--window-size', type=int, default=5)
    parser.add_argument('--num-points', type=int, default=256)
    parser.add_argument('--tracking-conf', type=float, default=0.7)
    parser.add_argument('--loop-conf', type=float, default=0.5)
    parser.add_argument('--extra-ba', action='store_true')
    parser.add_argument('--options', type=Path)
    parser.add_argument('--video-sampling', type=Path)
    parser.add_argument('--weights-root', type=Path, default=WEIGHTS_ROOT)
    args = parser.parse_args(argv)
    args.settings = json.loads(args.options.read_text()) if args.options else {}
    args.route = args.settings.get('route', 'glob3r_refine')
    args.ba = args.settings.get('ba', 'extra' if args.extra_ba else 'standard')
    args.loop_closure = args.settings.get('loop_closure', True)
    args.depth_refine = args.settings.get('depth_refine', True) and args.route == 'glob3r_refine'
    args.video_fps = args.settings.get('fps', args.video_fps)
    args.video_max_frames = args.settings.get('max_frames', args.video_max_frames)
    args.gap = args.settings.get('boxfusion', {}).get('gap', args.gap)
    for name in ('window_size', 'num_points', 'tracking_conf', 'loop_conf'):
        setattr(args, name, args.settings.get(name, getattr(args, name)))
    return args


if __name__ == '__main__':
    try:
        args = parse_args()
        with (ROOT / '.gpu.lock').open('a') as gpu_lock:
            try:
                fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print('Waiting for the GPU to finish the current pipeline or parameter experiment...', flush=True)
                fcntl.flock(gpu_lock, fcntl.LOCK_EX)
            run(args)
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as error:
        print(f'{type(error).__name__}: {error}', file=sys.stderr, flush=True)
        sys.exit(1)
