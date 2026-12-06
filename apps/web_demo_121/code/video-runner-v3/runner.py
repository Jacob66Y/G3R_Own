#!/usr/bin/env python3
"""Serve the GloB3R and BoxFusion pipeline over the demo's Unix socket."""

import json
import os
from pathlib import Path
import re
import signal
import socketserver
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler

from video_options import validate_options


SOCKET = Path('/run/g3r-video/runner.sock')
PIPELINE = Path('/opt/pipeline/run_pipeline.py')
JOBS = Path('/data/jobs')
JOB_ID = r'[0-9a-f]{12}'
INPUT_PATTERN = re.compile(rf'/data/jobs/({JOB_ID})/input\.mp4')
OUTPUT_PATTERN = re.compile(rf'video-pipeline-{JOB_ID}')
CACHED_MANIFEST = re.compile(rf'/data/jobs/({JOB_ID})/video-pipeline-({JOB_ID})/normalized-rgbd/manifest\.json')
BUSY = threading.Lock()
PIPELINE_TIMEOUT = 6900


def job_paths(payload):
    if not isinstance(payload, dict):
        raise ValueError('Expected a JSON object with input and output paths.')
    source = payload.get('input')
    destination = payload.get('output')
    match = INPUT_PATTERN.fullmatch(source) if isinstance(source, str) else None
    if not match or not isinstance(destination, str):
        raise ValueError('Use a video input and a new video pipeline directory in the same job.')
    source, destination = Path(source), Path(destination)
    job = JOBS / match[1]
    if (destination.parent != job or not OUTPUT_PATTERN.fullmatch(destination.name)
            or job.resolve() != job or source.resolve() != source):
        raise ValueError('Use a video input and a new video pipeline directory in the same job.')
    if not source.is_file():
        raise FileNotFoundError('The uploaded video is missing.')
    return source, destination


def cached_geometry(payload, source):
    previous_job, attempt = payload.get('source_job'), payload.get('source_attempt')
    if not all(isinstance(value, str) and re.fullmatch(JOB_ID, value) for value in (previous_job, attempt)):
        raise ValueError('Detection reruns require a source job and attempt.')
    previous_output = JOBS / previous_job / f'video-pipeline-{attempt}'
    if previous_output.resolve() != previous_output:
        raise ValueError('Invalid source attempt.')
    previous_input = previous_output.parent / 'input.mp4'
    if previous_input.resolve() != previous_input or not source.samefile(previous_input):
        raise ValueError('The source attempt belongs to a different video.')
    previous_status = json.loads((previous_output / 'status.json').read_text())
    manifest = previous_status.get('boxfusion_input_manifest', '')
    match = CACHED_MANIFEST.fullmatch(manifest) if isinstance(manifest, str) else None
    if match is None:
        raise ValueError('The source attempt has no normalized RGB-D manifest.')
    manifest = Path(manifest)
    original_input = JOBS / match[1] / 'input.mp4'
    if (manifest.resolve() != manifest or original_input.resolve() != original_input
            or not source.samefile(original_input)):
        raise ValueError('The original geometry belongs to a different video.')
    if not manifest.is_file():
        raise FileNotFoundError('The source RGB-D manifest is missing.')
    normalized = json.loads(manifest.read_text())
    if not normalized.get('geometry_normalization', {}).get('applied'):
        raise ValueError('The source attempt has no normalized RGB-D geometry.')
    sampling = manifest.parents[1] / 'video-sampling.json'
    return manifest, sampling if sampling.is_file() and sampling.resolve() == sampling else None


def process_video(source, destination, options, cached=None):
    destination.mkdir(exist_ok=False)
    option_file = destination / 'options.json'
    option_file.write_text(json.dumps(options, indent=2, allow_nan=False) + '\n')
    input_path, input_kind = (cached[0], 'posed-rgbd') if cached else (source, 'video')
    command = [
        '/usr/local/bin/boxfusion-python', str(PIPELINE),
        '--input', str(input_path), '--input-kind', input_kind, '--output', str(destination),
        '--options', str(option_file),
    ]
    if cached and cached[1] is not None:
        command.extend(('--video-sampling', str(cached[1])))
    with tempfile.TemporaryDirectory(prefix='g3r-video-') as cache:
        with (destination / 'worker.log').open('w', encoding='utf-8', buffering=1) as log:
            with subprocess.Popen(
                command, cwd=PIPELINE.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace', bufsize=1, start_new_session=True,
                env={**os.environ, 'GLOB3R_LOCAL_CACHE': cache, 'PYTHONUNBUFFERED': '1'},
            ) as process:
                def stop_pipeline():
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        return
                    message = f'Video pipeline exceeded {PIPELINE_TIMEOUT} seconds.'
                    log.write(message + '\n')
                    print(message, flush=True)

                deadline = threading.Timer(PIPELINE_TIMEOUT, stop_pipeline)
                deadline.start()
                try:
                    for line in process.stdout:
                        log.write(line)
                        print(line, end='', flush=True)
                    return process.wait()
                finally:
                    deadline.cancel()
                    deadline.join()


class RequestHandler(BaseHTTPRequestHandler):
    def address_string(self):
        return 'g3r-demo'

    def reply(self, status, payload):
        body = json.dumps(payload).encode('utf-8')
        try:
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if self.path == '/health':
            self.reply(200, {'ok': True, 'busy': BUSY.locked(), 'api_version': 2})
        else:
            self.reply(404, {'detail': 'Unknown video worker endpoint.'})

    def do_POST(self):
        if self.path != '/run':
            self.reply(404, {'detail': 'Unknown video worker endpoint.'})
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 4096:
                raise ValueError('Expected a JSON request of at most 4096 bytes.')
            self.connection.settimeout(10)
            payload = json.loads(self.rfile.read(length))
            source, destination = job_paths(payload)
            mode = payload.get('mode', 'full')
            if mode not in ('full', 'detect'):
                raise ValueError('The video run mode must be full or detect.')
            options = validate_options(payload.get('options'))
            cached = cached_geometry(payload, source) if mode == 'detect' else None
        except FileNotFoundError as error:
            self.reply(404, {'detail': str(error)})
            return
        except (OSError, ValueError) as error:
            self.reply(422, {'detail': str(error)})
            return
        if not BUSY.acquire(blocking=False):
            self.reply(409, {'detail': 'The video worker is already processing a job.'})
            return
        try:
            result = process_video(source, destination, options, cached)
            if result == 0:
                self.reply(200, {'ok': True})
            else:
                self.reply(500, {'detail': f'Video pipeline exited with code {result}. See worker.log.'})
        except FileExistsError:
            self.reply(409, {'detail': 'This video pipeline directory already exists.'})
        except Exception as error:
            self.log_error('Video pipeline error: %s', error)
            self.reply(500, {'detail': 'Could not run the video pipeline. See worker.log.'})
        finally:
            BUSY.release()


def main():
    def stop(_signum, _frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    SOCKET.unlink(missing_ok=True)
    with socketserver.ThreadingUnixStreamServer(str(SOCKET), RequestHandler) as server:
        SOCKET.chmod(0o600)
        server.serve_forever()


if __name__ == '__main__':
    main()
