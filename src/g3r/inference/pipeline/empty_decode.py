"""Detect genuinely empty learned subdivision before sparse kernels reduce it."""
from contextlib import contextmanager


class EmptyDecodedSupport(RuntimeError):
    pass


@contextmanager
def guard_empty_subdivision(decoder):
    def check(module, inputs, output):
        if output.coords.shape[0] == 0:
            raise EmptyDecodedSupport('Decoder subdivision selected no active voxels')
    hooks = [module.register_forward_hook(check) for module in decoder.modules()
             if type(module).__name__ == 'SparseChannel2Spatial']
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()
