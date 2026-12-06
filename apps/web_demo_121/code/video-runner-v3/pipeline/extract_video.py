"""Sample an entire local video, retaining source frame indices and timestamps."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def extract(source, output, fps=2.0, max_frames=300, min_frames=6):
    source, output = Path(source).resolve(), Path(output).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if not math.isfinite(fps) or fps <= 0 or not 6 <= min_frames <= max_frames:
        raise ValueError('Sampling FPS must be positive and max-frames must cover the required frame count.')
    if output.exists():
        raise FileExistsError(f'Use a new frame output directory: {output}')
    cap = cv2.VideoCapture(str(source))
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot decode video: {source}')
        source_fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(source_fps) or source_fps <= 0 or count < 1:
            raise ValueError('Video has no reliable FPS/frame-count metadata; remux to MP4 first.')
        duration = count / source_fps
        requested = max(min_frames, int(math.ceil(duration * fps)))
        selected_count = min(count, requested, max_frames)
        if selected_count < min_frames:
            raise ValueError(f'The selected pipeline requires a video with at least {min_frames} source frames.')
        indices = np.unique(np.rint(np.linspace(0, count - 1, selected_count)).astype(int))
        wanted = set(indices.tolist())
        output.mkdir(parents=True)
        frames, dimensions = [], None
        decoded = 0
        last_timestamp = -1.0
        for index in range(count):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f'Video decode stopped at {index}/{count}; partial frames retained for diagnosis.')
            decoded += 1
            if index not in wanted:
                continue
            shape = image.shape[:2]
            if dimensions is None:
                dimensions = shape
            if shape != dimensions:
                raise ValueError('Frame dimensions change within this video.')
            timestamp = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000
            timestamp_source = 'decoder'
            if not math.isfinite(timestamp) or timestamp <= last_timestamp:
                timestamp, timestamp_source = index / source_fps, 'frame_index/source_fps'
            last_timestamp = timestamp
            name = f'{index:09d}.jpg'
            if not cv2.imwrite(str(output / name), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError(f'Cannot save video frame {name}')
            frames.append({'file': name, 'source_frame_index': index, 'timestamp_seconds': timestamp,
                           'timestamp_source': timestamp_source})
        if len(frames) != selected_count:
            raise ValueError(f'Expected {selected_count} samples, wrote {len(frames)}')
        report = {'video': str(source), 'source_fps': source_fps, 'source_frame_count': count,
                  'decoded_frame_count': decoded, 'duration_seconds_metadata': duration,
                  'requested_fps': fps, 'max_frames': max_frames, 'min_frames': min_frames, 'sampled_frames': len(frames),
                  'cap_reduced_sampling': requested > max_frames,
                  'sampling': 'Uniform source-frame indices over the entire video, including first and last; cap reduces sampling density rather than truncating the video.',
                  'height': dimensions[0], 'width': dimensions[1], 'frames': frames}
        (output.parent / 'video-sampling.json').write_text(json.dumps(report, indent=2) + '\n')
        print('VIDEO_SAMPLED ' + json.dumps({key: value for key, value in report.items() if key != 'frames'}), flush=True)
        return report
    finally:
        cap.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fps', type=float, default=2.0)
    parser.add_argument('--max-frames', type=int, default=300)
    parser.add_argument('--min-frames', type=int, default=6)
    args = parser.parse_args()
    extract(args.input, args.output, args.fps, args.max_frames, args.min_frames)
