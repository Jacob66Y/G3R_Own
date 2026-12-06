"""Bounded process-local GPU copy of one immutable room PBR volume.

Only explicit shared-volume references qualify. The key includes the physical
file identity and tensor metadata; a new room, method or texture replaces it.
"""
from pathlib import Path


class BakeVolumeCache:
    def __init__(self, max_bytes=1 << 30):
        self.max_bytes=max_bytes
        self.clear()

    def clear(self):
        self.key=None
        self.value=None

    def get(self, reference, coords, attrs, device, transfer):
        size=sum(x.numel()*x.element_size() for x in (coords,attrs))
        if reference is None or size>self.max_bytes:
            self.clear()
            return transfer(coords),transfer(attrs)
        path=Path(reference).resolve();stat=path.stat()
        key=(str(path),stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,
             str(device),tuple(coords.shape),str(coords.dtype),tuple(attrs.shape),str(attrs.dtype))
        if self.key!=key:
            self.clear()
            value=(transfer(coords),transfer(attrs))
            self.key,self.value=key,value
        return self.value


_CACHE=BakeVolumeCache()


def gpu_volume(data):
    import torch
    return _CACHE.get(data.get('volume_reference'),data['coords'],data['attrs'],
                      torch.cuda.current_device(),lambda value:value.cuda())
