"""Bounded CPU snapshots for a second texture on the exact same fresh shape.

No predictions are read from a prior request. Sparse backend caches are not
retained: only subdivision features/coordinates and decoder output arrays.
The consumer must present identical latent tensors, layout and decoder object.
"""
from collections import OrderedDict
import os
from pathlib import Path
import torch


def pack(value):
    from g3r.modules.sparse import SparseTensor
    from g3r.representations import Mesh
    from g3r.pipelines.joint_decode import JointDecodeContext
    if isinstance(value, torch.Tensor):
        return ('tensor', value.detach().to('cpu', copy=True))
    if isinstance(value, SparseTensor):
        return ('sparse', pack(value.feats), pack(value.coords))
    if isinstance(value, Mesh):
        return ('mesh', pack(value.vertices), pack(value.faces), pack(value.vertex_attrs))
    if isinstance(value, JointDecodeContext):
        return ('context', pack(vars(value)))
    if isinstance(value, dict):
        return ('dict', {k: pack(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return ('tuple' if isinstance(value, tuple) else 'list', [pack(v) for v in value])
    if value is None or isinstance(value, (int, float, str, bool)):
        return ('scalar', value)
    raise TypeError(type(value))


def unpack(value, device):
    from g3r.modules.sparse import SparseTensor
    from g3r.representations import Mesh
    from g3r.pipelines.joint_decode import JointDecodeContext
    kind = value[0]
    if kind == 'tensor':
        return value[1].to(device, copy=True)
    if kind == 'sparse':
        return SparseTensor(feats=unpack(value[1], device), coords=unpack(value[2], device))
    if kind == 'mesh':
        return Mesh(*(unpack(v, device) for v in value[1:]))
    if kind == 'context':
        fields = value[1][1]
        grouped = fields['inflated_aabbs'] != ('scalar', None)
        # Grouped decoding normally keeps subdivisions on CPU between groups.
        result = {k: unpack(v, 'cpu' if grouped and k == 'subs_inflated' else device)
                  for k, v in fields.items()}
        return JointDecodeContext(**result)
    if kind == 'dict':
        return {k: unpack(v, device) for k, v in value[1].items()}
    if kind in ('tuple', 'list'):
        result = [unpack(v, device) for v in value[1]]
        return tuple(result) if kind == 'tuple' else result
    if kind == 'scalar':
        return value[1]
    raise ValueError(kind)


def nbytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(nbytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(nbytes(v) for v in value)
    return 0


def exact(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(exact(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))
    return a == b


class DecodedShapeReuse:
    def __init__(self, max_bytes=2 * 1024**3, max_entries=2):
        self.max_bytes, self.max_entries = max_bytes, max_entries
        self.entries = OrderedDict()
        self.bytes = 0
        self.hits = self.misses = self.evictions = 0

    def put(self, key, decoder, inputs, output):
        record = (decoder, pack(inputs), pack(output))
        size = nbytes(record[1:])
        if key in self.entries:
            _, previous = self.entries.pop(key)
            self.bytes -= previous
        if size > self.max_bytes:
            return False
        while self.entries and (len(self.entries) >= self.max_entries or self.bytes + size > self.max_bytes):
            _, (_, previous) = self.entries.popitem(last=False)
            self.bytes -= previous
            self.evictions += 1
        self.entries[key] = (record, size)
        self.bytes += size
        return True

    def take(self, key, decoder, inputs, device):
        item = self.entries.pop(key, None)
        if item is None:
            self.misses += 1
            return None
        (old_decoder, signature, output), size = item
        self.bytes -= size
        if old_decoder is not decoder or not exact(signature, pack(inputs)):
            raise ValueError('Fresh shape decoder reuse received different decoder/inputs/layout')
        self.hits += 1
        return unpack(output, device)


# Each grouped object contributes direct + inverse shapes before the paired
# texture pass consumes them. Keep the existing byte bound for larger groups.
CACHE = DecodedShapeReuse(max_entries=max(2,2*int(os.environ.get('GENRECON_OBJECT_GROUP_SIZE','1'))))


def decode(decoder, inputs, source_endpoint, compute, consume=False):
    """Optional same-request reuse; a miss always runs the original decoder."""
    if os.environ.get('GENRECON_REUSE_DECODED_SHAPE', '0') != '1':
        return compute(), None
    key = str(Path(source_endpoint).resolve())
    if consume:
        output = CACHE.take(key, decoder, inputs, 'cuda')
        if output is not None:
            return output, dict(hit=True, source_endpoint=key, same_request=True,
                                exact_inputs_checked=True, cache_cpu_bytes=CACHE.bytes)
        return compute(), dict(hit=False, source_endpoint=key, fallback='original_decoder')
    output = compute()
    stored = CACHE.put(key, decoder, inputs, output)
    return output, dict(stored=stored, source_endpoint=key, same_request=True,
                        cache_cpu_bytes=CACHE.bytes, byte_limit=CACHE.max_bytes)
