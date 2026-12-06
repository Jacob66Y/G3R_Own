"""Local execution timing; contains no worker, scheduler or heartbeat operations."""
from contextlib import contextmanager
import time
@contextmanager
def timed(stage,*args,**kwargs):
    start=time.perf_counter()
    try:yield
    finally:print('[G3R timing]',stage,time.perf_counter()-start,flush=True)
def gpu(*args,**kwargs):pass
def cpu(*args,**kwargs):pass
def enable_cpu_tail(*args,**kwargs):pass
def mesh_ram_budget(n):return max(32,int(n/2**20))
