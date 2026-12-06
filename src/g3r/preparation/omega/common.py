import hashlib
import json
import os
from pathlib import Path
import socket
from contextlib import contextmanager
import time
import uuid

SCHEMA = 'bbox12_dino_omega_icp_v2'
LAYERS = (4, 11, 17, 23)
CHANNELS = 9216
HERE = Path(__file__).resolve().parent
WRITE = Path(os.environ.get('G3R_WRITE_ROOT','outputs')).absolute()


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def existing(path):
    path = Path(path)
    if path.exists():
        return path.resolve()
    text = str(path)
    for a, b in [('/mnt/5pb01/5pb01/hkust_data/', '/mnt/5pb01/hkust_data/'),
                 ('/mnt/5pb01/hkust_data/', '/mnt/5pb01/5pb01/hkust_data/')]:
        if text.startswith(a) and Path(b + text[len(a):]).exists():
            return Path(b + text[len(a):]).resolve()
    raise FileNotFoundError(path)


def stamp(path):
    path = existing(path)
    st = path.stat()
    return dict(path=str(path), size=st.st_size, mtime_ns=st.st_mtime_ns)


def check_stamp(record):
    if stamp(record['path']) != record:
        raise ValueError('Dependency changed: ' + record['path'])


def write_path(path):
    path = Path(path).absolute()
    if not path.resolve().is_relative_to(WRITE.resolve()):
        raise ValueError('All writes must be under ' + str(WRITE))
    return path


def safe_id(value):
    if not isinstance(value, str) or not value or value in ('.', '..') or '/' in value or '\\' in value:
        raise ValueError('Unsafe identity')
    return value


def lines(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def atomic_json(path, value):
    atomic_bytes(path, (json.dumps(value, sort_keys=True, indent=2) + '\n').encode())


def atomic_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temp.open('wb') as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def atomic_pt(path, value):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temp.open('wb') as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(host=socket.gethostname(), pid=os.getpid(), token=uuid.uuid4().hex, created_unix=time.time())
    try:
        path.mkdir()
    except FileExistsError:
        raise RuntimeError(f'Writer lock exists: {path}; inspect owner.json and verify owner/descendant exit before clearing') from None
    try:
        atomic_json(path / 'owner.json', record)
        lease = {'preserve': False}
        yield lease
    finally:
        if not locals().get('lease', {}).get('preserve') and (path / 'owner.json').exists() and read(path / 'owner.json') == record:
            (path / 'owner.json').unlink()
            path.rmdir()


def load_pt(path):
    import torch
    return torch.load(existing(path), map_location='cpu', weights_only=False, mmap=True)


def verify_code():
    """Also protect direct Python invocations, not only the shell wrapper."""
    for line in (HERE/'SHA256SUMS').read_text().splitlines():
        expected,name=line.split('  ',1)
        path=HERE/name
        if not path.resolve().is_relative_to(HERE.resolve()) or sha(path)!=expected:
            raise ValueError('Package checksum mismatch: '+name)
