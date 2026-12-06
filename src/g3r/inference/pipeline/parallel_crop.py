"""Bounded CPU-only room crops with immutable shared face indexing."""
import copy
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import time

from .performance import IndexedRoom


class ImmutableIndex(IndexedRoom):
    def crop(self,bounds):
        # The legacy index stores the active bounds on itself. Give every task
        # a private view while sharing the large read-only triangle arrays.
        local=copy.copy(self)
        return IndexedRoom.crop(local,bounds)


class LazyImmutableIndex:
    """Construct the shared triangle index only if a crop cache misses."""
    def __init__(self, world):
        self.world = world
        self.index = None
        self.lock = threading.Lock()
        self.build_seconds = 0.

    def crop(self, bounds):
        if self.index is None:
            with self.lock:
                if self.index is None:
                    started = time.perf_counter()
                    self.index = ImmutableIndex(self.world)
                    self.build_seconds = time.perf_counter()-started
        return self.index.crop(bounds)


def prefetch(cache,rows,workers=3):
    if not 1<=workers<=4:raise ValueError('Use 1–4 bounded CPU crop workers')
    rows=iter(rows)
    # Initialize Trimesh's lazy colors and the immutable index before threads.
    cache.world.visual.vertex_colors
    index_started=time.perf_counter()
    lazy=os.environ.get('GENRECON_LAZY_ROOM_INDEX','0')=='1'
    if lazy:
        if not isinstance(cache.index,(ImmutableIndex,LazyImmutableIndex)):
            cache.index=LazyImmutableIndex(cache.world)
    elif not isinstance(cache.index,ImmutableIndex):cache.index=ImmutableIndex(cache.world)
    eager_index_seconds=time.perf_counter()-index_started
    started=time.perf_counter();records=[]
    def compute(row):
        start=time.perf_counter();mesh=cache.crop(row)
        return row,mesh,time.perf_counter()-start
    with ThreadPoolExecutor(max_workers=workers,thread_name_prefix='room_crop') as pool:
        pending=deque()
        for _ in range(workers):
            row=next(rows,None)
            if row is not None:pending.append(pool.submit(compute,row))
        while pending:
            row,mesh,seconds=pending.popleft().result()
            following=next(rows,None)
            if following is not None:pending.append(pool.submit(compute,following))
            records.append(dict(sample=row['sample_id'],seconds=seconds))
            yield row,mesh
    cache.parallel_crop_stats=dict(workers=workers,elapsed_seconds=time.perf_counter()-started,
        tasks=records,lazy_index=lazy,
        index_build_seconds=cache.index.build_seconds if isinstance(cache.index,LazyImmutableIndex) else eager_index_seconds,
        note='Task durations overlap; elapsed includes downstream consumption; eager index construction is timed separately')
