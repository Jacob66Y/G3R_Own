"""Exact CPU corner accumulation, avoiding hundreds of threaded tensor gathers.

Coordinate/validity/weight arithmetic remains in the original Torch operations.
Only independent 1024-channel gather/multiply/add loops move to native code.
No thread-count, RNG, model or inference configuration is changed.
"""
import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess

_LIBRARY=None


def library():
    global _LIBRARY
    if _LIBRARY is None:
        source=Path(__file__).with_suffix('.cpp')
        flags=['-O3','-shared','-fPIC','-ffp-contract=off','-fno-fast-math']
        key=hashlib.sha256(source.read_bytes()+repr(flags).encode()).hexdigest()
        directory=Path(os.environ.get('GENRECON_CPU_KERNEL_CACHE','/tmp/genrecon_cpu_kernels'))
        directory.mkdir(parents=True,exist_ok=True)
        target=directory/(key+'.so')
        with (directory/(key+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not target.exists():
                temporary=target.with_suffix('.tmp.so')
                subprocess.run(['c++',*flags,str(source),'-o',str(temporary)],check=True,capture_output=True)
                temporary.replace(target)
        _LIBRARY=ctypes.CDLL(str(target))
        _LIBRARY.interpolate_exact.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64,ctypes.c_void_p]
        _LIBRARY.interpolate_exact.restype=None
    return _LIBRARY


def supported(field):
    import torch
    return field.device.type=='cpu' and field.dtype in (torch.float32,torch.bfloat16) and field.is_contiguous() and field.ndim==2 and field.shape[1]==1024


def accumulate(field,lo,frac,dims,values):
    import torch
    # Keep the original 1024-row partition and Torch weight operations.
    for start in range(0,len(lo),1024):
        end=min(len(lo),start+1024);keys=[];weights=[]
        for x in (0,1):
            for y in (0,1):
                for z in (0,1):
                    delta=torch.tensor([x,y,z]);c=torch.minimum(lo[start:end]+delta,dims-1)
                    keys.append((c[:,0]*dims[1]+c[:,1])*dims[2]+c[:,2])
                    weights.append(torch.where(delta.bool(),frac[start:end],1-frac[start:end]).prod(1))
        keys=torch.stack(keys,1).contiguous();weights=torch.stack(weights,1).contiguous()
        if keys.numel() and (int(keys.min())<0 or int(keys.max())>=len(field)):
            raise IndexError('Interpolation coordinate outside feature field')
        library().interpolate_exact(field.data_ptr(),int(field.dtype==torch.bfloat16),keys.data_ptr(),weights.data_ptr(),end-start,values[start:end].data_ptr())
