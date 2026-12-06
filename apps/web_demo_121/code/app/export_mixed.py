"""Export copied scenes, using a Triverse mesh when one exists."""
import json
import os
import subprocess
import time
from pathlib import Path

JOBS = [('5955883bbd5a', '02b59c893cb1'), ('7de6ac79effc', '3b3146f744b6')]
SRC = Path('/data/genrecon-src')
PROJECT = Path('/mnt/afs/yangjiarui/projects/GenRecon')
RUNTIME = Path('/mnt/afs/yangjiarui/envs/miniconda3/envs/genrecon')
PYTHON = RUNTIME / 'bin' / 'python.real'


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.pending')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    for job, run in JOBS:
        status_path = Path(f'/data/jobs/{job}/status.json')
        status = json.loads(status_path.read_text())
        status.update(state='running', stage='export', error=None, current_run=run, updated_at=time.time())
        write(status_path, status)
        env = os.environ.copy()
        env.update(PYTHONPATH=os.pathsep.join([str(SRC), str(PROJECT)]),
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4',
                   GENRECON_SHARED_OUTPUT_ROOT=f'/data/jobs/{job}/runs/{run}')
        env['PATH'] = str(RUNTIME / 'bin') + ':' + env.get('PATH', '')
        env['LD_LIBRARY_PATH'] = str(RUNTIME / 'lib') + ':/usr/local/nvidia/lib64:/usr/local/cuda/lib64'
        log_path = Path(f'/data/jobs/{job}/runs/{run}/worker.log')
        with log_path.open('a') as log:
            log.write(f'\n--- export {time.ctime()} ---\n')
            log.flush()
            code = subprocess.call([str(PYTHON), '-m', 'demo.worker', 'export', f'/data/jobs/{job}', '--run', f'/data/jobs/{job}/runs/{run}'],
                                   cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)
        status = json.loads(status_path.read_text())
        if code:
            status.update(state='error', stage='failed', error=f'export failed with exit {code}', updated_at=time.time())
            write(status_path, status)
            raise SystemExit(f'{job} export failed')
        manifest = json.loads(Path(f'/data/jobs/{job}/runs/{run}/exports/manifest.json').read_text())
        counts = {}
        for item in manifest['objects']:
            source = item.get('texture_source', '?')
            counts[source] = counts.get(source, 0) + 1
        print(job, 'exported', counts, flush=True)
        status.update(state='complete', stage='complete', error=None, current_run=run, result_run=run, updated_at=time.time())
        write(status_path, status)
    print('both scenes ready', flush=True)


if __name__ == '__main__':
    main()
