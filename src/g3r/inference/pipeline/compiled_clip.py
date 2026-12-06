"""CPU boundary clip accelerator; no change to face order or float precision."""
import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess

import numpy as np

_LIBRARY = None


def library():
    global _LIBRARY
    if _LIBRARY is None:
        source = Path(__file__).with_name('clip_boundary.cpp')
        flags = ['-O3', '-shared', '-fPIC', '-ffp-contract=off', '-fno-fast-math']
        key = hashlib.sha256(source.read_bytes() + repr(flags).encode()).hexdigest()
        directory = Path(os.environ.get('GENRECON_CPU_KERNEL_CACHE', '/tmp/genrecon_cpu_kernels'))
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / (key + '.so')
        with (directory / (key + '.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.exists():
                temporary = target.with_suffix('.tmp.so')
                subprocess.run(['c++', *flags, str(source), '-o', str(temporary)], check=True, capture_output=True)
                temporary.replace(target)
        _LIBRARY = ctypes.CDLL(str(target))
        _LIBRARY.clip_boundary.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64]
        _LIBRARY.clip_boundary.restype = ctypes.c_int64
    return _LIBRARY


def clip_boundary(triangles, colors):
    packed = np.ascontiguousarray(np.concatenate([triangles, colors], axis=-1), dtype=np.float64)
    # A triangle clipped by six planes has at most nine vertices (seven faces).
    output = np.empty((len(packed)*7, 3, 7), dtype=np.float64)
    count = library().clip_boundary(packed.ctypes.data, len(packed), output.ctypes.data, len(output))
    if count < 0:
        raise RuntimeError(f'Compiled boundary clip capacity error: {count}')
    return output[:count]
