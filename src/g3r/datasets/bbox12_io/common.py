import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).absolute().parent
TARGET_SCHEMA = 'sage_global_token_shared32_v1'
NATIVE_SCHEMA = 'sage_centered_shared64_v1'
SOURCES = ('gt', 'arkit', 'vggt')


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            result.update(block)
    return result.hexdigest()


def fingerprint(path):
    path = Path(path).absolute()
    stat = path.stat()
    if not path.is_file():
        raise ValueError('Not a file: '+str(path))
    return dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2)+'\n')
    temp.replace(path)


def jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temp.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True)+'\n')
    temp.replace(path)


def lines(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def safe_id(value):
    if not isinstance(value, str) or not value or value in ('.', '..') or '/' in value or '\\' in value:
        raise ValueError('Unsafe sample/scene ID')
    return value


def shard(scene, nodes):
    return int(hashlib.sha256(scene.encode()).hexdigest(), 16) % nodes


def code_hashes():
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(ROOT.glob('*.py'))} | {
        'run_remote.sh': sha(ROOT/'run_remote.sh'), 'DESIGN.md': sha(ROOT/'DESIGN.md')}


def validate_row(row, schema, pool):
    safe_id(row['sample_id'])
    safe_id(row['scene_id'])
    if pool not in ('trainval', 'test') or row['schema'] != schema or row['pool'] != pool or row['kind'] not in ('object', 'chunk'):
        raise ValueError('Wrong source schema/pool/kind')
    if row['split'] not in (('train', 'val') if pool == 'trainval' else ('test',)):
        raise ValueError('Train/test split contamination')
    if set(row['sources']) != set(SOURCES):
        raise ValueError('All three depth sources required for every sample')


def load_pt(path):
    import torch
    return torch.load(path, map_location='cpu', weights_only=False, mmap=True)


def check_depth(field, row, contract):
    import numpy as np
    if (field['schema'] != NATIVE_SCHEMA or field['sample_id'] != row['sample_id']
            or field['contract_hash'] != contract or field['resolution'] != 64
            or abs(field['truncation_m']-.025) > 1e-8):
        raise ValueError('Wrong native64 depth identity/contract/resolution/truncation')
    depth, observation = np.asarray(field['tsdf']), np.asarray(field['observation'])
    if depth.shape != (64,)*3 or observation.shape != (64,)*3:
        raise ValueError('Wrong native64 depth shape')
    if (not np.isfinite(depth).all() or np.max(np.abs(depth)) > 1.00001
            or observation.dtype != np.uint8 or np.any(observation > 1)
            or np.any(depth[observation == 0] != 0)):
        raise ValueError('Invalid native64 depth/observation semantics')
    return depth, observation
