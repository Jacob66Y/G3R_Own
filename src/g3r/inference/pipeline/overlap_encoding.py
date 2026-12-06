"""Overlap observed encoding with room direct SS, retaining inversion waits."""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from .common import timed, timing_scope, write


@contextmanager
def observed_encoding(case, source, needed, overlap):
    if not needed:
        yield None
        return
    from .ss import encode
    def run():
        try:
            with timed('encode'):
                encode(case)
        except BaseException as error:
            write(source / 'observed_encode_failed.json', dict(error_type=type(error).__name__, error=str(error)))
            raise
    if not overlap:
        run()
        yield None
        return
    def background():
        # Separate timing files avoid read/modify/write races with the room.
        with timing_scope('encode_background'):
            run()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='observed_encode') as executor:
        future = executor.submit(background)
        # Caller MUST wait before binding another output root. The context
        # also joins on failure, so no encoder outlives this request.
        try:
            yield future.result
        finally:
            future.result()
