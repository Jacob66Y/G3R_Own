"""Cache full checkpoint SHA256 only while file identity/stat remain unchanged."""
import fcntl
import hashlib
import json
import os
from pathlib import Path

from .common import sha, write


def identity(path):
    stat = path.stat()
    return dict(path=str(path), device=stat.st_dev, inode=stat.st_ino,
                size=stat.st_size, mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns)


def checkpoint_sha(path):
    directory = os.environ.get('GENRECON_CHECKPOINT_HASH_CACHE')
    if os.environ.get('GENRECON_FAST_INFERENCE', '0') != '1' or not directory:
        return sha(path)
    path = Path(path).resolve()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(str(path).encode()).hexdigest()
    receipt = directory / (key + '.json')
    with (directory / (key + '.lock')).open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before = identity(path)
        if receipt.exists():
            try:
                saved = json.loads(receipt.read_text())
                if saved['identity'] == before and len(saved['sha256']) == 64:
                    print('[CHECKPOINT HASH CACHE]', path.name, flush=True)
                    return saved['sha256']
            except (ValueError, KeyError, TypeError):
                pass
        digest = sha(path)
        if before != identity(path):
            raise RuntimeError(f'Checkpoint changed while hashing: {path}')
        write(receipt, dict(identity=before, sha256=digest))
        return digest
