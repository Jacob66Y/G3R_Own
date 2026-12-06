"""Copy finished reference-image jobs and texture those copies with Triverse."""
import json
import os
import shutil
import subprocess
import time
import uuid
import urllib.request
from pathlib import Path
from urllib.parse import unquote

DATA = Path('/data/jobs')
SRC = Path('/data/genrecon-src')
PROJECT = Path('/mnt/afs/yangjiarui/projects/GenRecon')
PYTHON = Path('/mnt/afs/yangjiarui/envs/miniconda3/envs/genrecon/bin/python.real')
RUNTIME = PYTHON.parent.parent
LOG = SRC / 'triverse-batch.log'
# Highlighted scene, then the checked scene, then the one-object scene.
# Larger scenes wait until the credit balance can cover every object.
ORDER = ['cf691e0aedb1', '9cb688c82eea', '385528e36d17', '232ffdd9777d', 'd61fb3b87901', '9b7e7e8a8361']


def log(message):
    line = f'{time.strftime("%H:%M:%S")} {message}'
    print(line, flush=True)
    with LOG.open('a') as stream:
        stream.write(line + '\n')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.pending')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def detach(path):
    path = Path(path)
    if path.is_file() and path.stat().st_nlink > 1:
        data = path.read_bytes()
        path.unlink()
        path.write_bytes(data)


def credits():
    key = (SRC / '.triverse_api_key').read_text().strip()
    request = urllib.request.Request(
        'https://api.triverse.ai/api/v1/tasks/pricing/quote',
        data=json.dumps({'flow_name': 'texture-model', 'params': {}}).encode(),
        headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json', 'Accept': 'application/json'})
    with urllib.request.urlopen(request, timeout=60) as response:
        body = json.loads(response.read())
    data = body.get('data', body)
    return int(data['available_credits']), int(data['cost_credits'])


def find_copy(source_id):
    for path in DATA.glob('*/status.json'):
        state = read(path)
        if state.get('copied_from') != source_id:
            continue
        run = state.get('current_run') or state.get('result_run')
        if run:
            return path.parent.name, run, state.get('state') or ''
    return None


def clone(source_id):
    source = DATA / source_id
    state = read(source / 'status.json')
    run_id = state.get('result_run') or state.get('current_run')
    if not run_id or not (source / 'runs' / run_id).is_dir():
        raise RuntimeError(f'{source_id} has no finished reconstruction to copy.')
    objects = read(source / 'runs' / run_id / 'boxes.json').get('objects') or []
    new_id = uuid.uuid4().hex[:12]
    destination = DATA / new_id
    destination.mkdir()
    for entry in source.iterdir():
        if entry.name in {'runs', 'worker.log'}:
            continue
        target = destination / entry.name
        if entry.is_file():
            os.link(entry, target)
        elif entry.is_dir():
            shutil.copytree(entry, target, copy_function=os.link)
    new_run = uuid.uuid4().hex[:12]
    shutil.copytree(source / 'runs' / run_id, destination / 'runs' / new_run, copy_function=os.link)
    exports = destination / 'runs' / new_run / 'exports'
    if exports.exists():
        shutil.rmtree(exports)
    log_file = destination / 'runs' / new_run / 'worker.log'
    if log_file.exists():
        log_file.unlink()
    for name in ('upload.json', 'scene.json', 'status.json'):
        detach(destination / name)
    upload = read(destination / 'upload.json')
    title = unquote(str(upload.get('name') or source_id)) + ' · Triverse'
    upload['name'] = title
    upload['copied_from'] = source_id
    upload['copied_run'] = run_id
    write(destination / 'upload.json', upload)
    scene = read(destination / 'scene.json')
    scene['id'] = new_id
    scene['title'] = title
    if isinstance(scene.get('boxes'), dict):
        scene['boxes']['scene'] = 'demo_' + new_id
    write(destination / 'scene.json', scene)
    write(destination / 'status.json', dict(id=new_id, state='queued', stage='triverse', error=None,
                                            current_run=new_run, result_run=None, copied_from=source_id,
                                            copied_run=run_id, updated_at=time.time()))
    return new_id, new_run, len(objects), title


def run_stage(job, run, stage):
    env = os.environ.copy()
    key = (SRC / '.triverse_api_key').read_text().strip()
    env.update(TRIVERSE_API_KEY=key, PYTHONPATH=os.pathsep.join([str(SRC), str(PROJECT)]),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4',
               GENRECON_SHARED_OUTPUT_ROOT=str(DATA / job / 'runs' / run),
               GENRECON_SPARSE_BATCH_SIZE='1', GENRECON_CACHE_OBJECT_CONDITIONS='1',
               GENRECON_CACHE_JOINT_CONDITIONS='1', GENRECON_LINK_SS_INPUTS='1',
               GENRECON_AUTOTUNE_MERGE_ONLY='1', MIDI_PERSIST_FEATURES='1',
               XDG_CACHE_HOME=str(Path('/data/cache/genrecon')),
               TRITON_CACHE_DIR=str(Path('/data/cache/genrecon/triton')),
               TORCHINDUCTOR_CACHE_DIR=str(Path('/data/cache/genrecon/inductor')),
               CUDA_CACHE_PATH=str(Path('/data/cache/genrecon/cuda')),
               TORCH_EXTENSIONS_DIR=str(Path('/data/cache/genrecon/torch_extensions')),
               FLEX_GEMM_AUTOTUNE_CACHE_PATH=str(Path('/data/cache/genrecon/flex_gemm')))
    env['PATH'] = str(RUNTIME / 'bin') + ':' + env.get('PATH', '')
    env['LD_LIBRARY_PATH'] = str(RUNTIME / 'lib') + ':/usr/local/nvidia/lib64:/usr/local/cuda/lib64'
    Path('/data/cache/genrecon').mkdir(parents=True, exist_ok=True)
    command = [str(PYTHON), '-m', 'demo.worker', stage, str(DATA / job), '--run', str(DATA / job / 'runs' / run)]
    log_path = DATA / job / 'runs' / run / 'worker.log'
    with log_path.open('a') as stream:
        stream.write(f'\n--- {stage} {time.ctime()} ---\n')
        stream.flush()
        process = subprocess.Popen(command, cwd=PROJECT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        code = process.wait()
    if code:
        raise RuntimeError(f'{stage} failed with exit {code}')


def main():
    report = []
    available, cost = credits()
    log(f'credits {available}, {cost} each')
    for source_id in ORDER:
        state_path = DATA / source_id / 'status.json'
        if not state_path.is_file():
            log(f'skip {source_id}: missing')
            continue
        state = read(state_path)
        run_id = state.get('result_run') or state.get('current_run')
        boxes = DATA / source_id / 'runs' / str(run_id) / 'boxes.json'
        count = len(read(boxes).get('objects') or []) if boxes.is_file() else 0
        if count < 1:
            log(f'skip {source_id}: no generated objects')
            report.append(dict(source=source_id, skipped='no mesh'))
            continue
        existing = find_copy(source_id)
        if existing and existing[2] == 'complete':
            log(f'skip {source_id}: copy {existing[0]} already complete')
            report.append(dict(source=source_id, copy=existing[0], run=existing[1], skipped='complete'))
            continue
        available, cost = credits()
        need = count * cost
        if not existing and available < need:
            log(f'skip {source_id}: {count} objects need {need} credits, {available} left')
            report.append(dict(source=source_id, skipped='credits', objects=count, need=need, available=available))
            continue
        if existing:
            new_id, new_run, _state = existing
            title = source_id
            log(f'resume {source_id} -> {new_id} run {new_run}')
        else:
            new_id, new_run, count, title = clone(source_id)
            log(f'copy {source_id} -> {new_id} run {new_run} ({count} objects) {title}')
        write(DATA / new_id / 'status.json', dict(id=new_id, state='running', stage='triverse', error=None,
                                                  current_run=new_run, copied_from=source_id, updated_at=time.time()))
        try:
            run_stage(new_id, new_run, 'triverse')
            write(DATA / new_id / 'status.json', dict(id=new_id, state='running', stage='export', error=None,
                                                      current_run=new_run, copied_from=source_id, updated_at=time.time()))
            run_stage(new_id, new_run, 'export')
        except Exception as error:
            log(f'FAILED {new_id}: {error}')
            write(DATA / new_id / 'status.json', dict(id=new_id, state='error', stage='failed', error=str(error),
                                                      current_run=new_run, copied_from=source_id, updated_at=time.time()))
            report.append(dict(source=source_id, copy=new_id, run=new_run, error=str(error)))
            continue
        write(DATA / new_id / 'runs' / new_run / 'status.json', dict(state='complete'))
        write(DATA / new_id / 'status.json', dict(id=new_id, state='complete', stage='complete', error=None,
                                                  current_run=new_run, result_run=new_run, copied_from=source_id,
                                                  updated_at=time.time()))
        log(f'done {new_id}')
        report.append(dict(source=source_id, copy=new_id, run=new_run, objects=count, title=title))
    write(SRC / 'triverse-copies.json', dict(jobs=report, updated_at=time.time()))
    log('batch finished')


if __name__ == '__main__':
    main()
