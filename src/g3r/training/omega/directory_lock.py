"""Atomic mkdir ownership, without NFS flock/lockd calls.

No automatic stale-lock removal: another host's writer must never be evicted.
After interruption, check owner.json and remove only a confirmed inactive lock.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import time
import uuid


@contextmanager
def directory_lock(path):
    path=Path(path)
    owner=dict(host=socket.gethostname(),pid=os.getpid(),token=uuid.uuid4().hex,created_unix=time.time())
    print('[lock mkdir]',path,flush=True)
    try:path.mkdir()
    except FileExistsError:
        raise RuntimeError(f'Writer lock exists: {path}. Inspect owner.json; do not remove while that writer is active.') from None
    try:
        (path/'owner.json').write_text(json.dumps(owner,indent=2)+'\n')
        print('[lock acquired]',path,flush=True)
        yield
    finally:
        receipt=path/'owner.json'
        if receipt.exists() and json.loads(receipt.read_text()).get('token')==owner['token']:
            receipt.unlink();path.rmdir()
