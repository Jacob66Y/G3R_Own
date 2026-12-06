"""Read a video's frame count, then keep one frame every N frames inside a time range."""
import cv2


def probe_video(path):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError('Cannot read this video.')
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    capture.release()
    if fps <= 0 or count < 2 or min(width, height) < 2:
        raise ValueError('Could not read the video frame count.')
    return dict(frame_count=count, fps=fps, duration_seconds=count / fps, width=width, height=height)


def frame_indices(probe, start, end, interval):
    """Source frame numbers from start to end, stepping by interval."""
    fps = float(probe['fps'])
    count = int(probe['frame_count'])
    duration = float(probe['duration_seconds'])
    if end <= 0:
        end = duration
    if not 0 <= start < end:
        raise ValueError('The time range must start before it ends.')
    if end > duration + 1 / fps:
        raise ValueError('The time range extends past the end of the video.')
    first = max(0, min(count - 1, int(round(start * fps))))
    last = max(first + 1, min(count, int(round(end * fps))))
    if int(interval) < 1:
        raise ValueError('The frame interval must be at least 1.')
    return list(range(first, last, int(interval)))


def write_selected_frames(source, destination, probe, indices, fps=12):
    """Write the chosen frames as their own video so later sampling keeps each one."""
    if not indices:
        raise ValueError('No frames were selected.')
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError('Cannot read this video.')
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*'mp4v'), float(fps),
                             (int(probe['width']), int(probe['height'])))
    if not writer.isOpened():
        capture.release()
        raise ValueError('Cannot prepare the selected frames.')
    wanted = 0
    index = 0
    try:
        while wanted < len(indices):
            ok, frame = capture.read()
            if not ok:
                break
            if index == indices[wanted]:
                writer.write(frame)
                wanted += 1
            index += 1
    finally:
        capture.release()
        writer.release()
    if wanted != len(indices):
        raise ValueError('Could not read every selected frame.')
    return len(indices)
