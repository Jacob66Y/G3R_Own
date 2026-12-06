"""Bound CPU mesh publication by both outstanding count and memory estimate."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor


class Publisher:
    def __init__(self, workers=4, byte_limit=2 * 1024**3):
        self.workers = workers
        self.limit = byte_limit
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='mesh-publish')
        self.pending = deque()
        self.bytes = 0

    def reap(self):
        future, size = self.pending.popleft()
        try:
            future.result()
        finally:
            self.bytes -= size

    def reserve(self, size):
        while self.pending and (len(self.pending) >= self.workers or self.bytes + size > self.limit):
            self.reap()

    def submit(self, size, function):
        self.reserve(size)
        if size > self.limit:
            # A single unusually large mesh must not grow a background queue.
            function()
            return
        self.pending.append((self.pool.submit(function), size))
        self.bytes += size

    def finish(self, close=False):
        try:
            while self.pending:
                self.reap()
        finally:
            if close:
                self.pool.shutdown(wait=True)
