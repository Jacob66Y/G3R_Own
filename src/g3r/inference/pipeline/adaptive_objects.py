"""Object-shape-only batching; room sampling and all decoding stay serial.

Batch limits are bounded by the 2026-11-03 H100 measurements. Endpoints
retain original per-object seeds, coordinates, conditioning and precision.
"""
import gc
import os
from contextlib import contextmanager
import torch
from .batched_objects import serial
from .batched_sparse_candidate import GuidedSparseBatch, combine
from .common import timed, write
from .features import save

GIB = 1024 ** 3


def fits(counts):
    if len(counts) == 1:
        return True
    if min(counts) < 256 or max(counts) > 8985:
        return False
    if max(counts) <= 4096:
        return len(counts) <= 8 and sum(counts) <= 16384
    return len(counts) <= 4 and sum(counts) <= 25127


def groups(jobs):
    pending = []
    for job in jobs:
        if pending and not fits([len(j[3]) for j in pending + [job]]):
            yield pending
            pending = []
        pending.append(job)
    if pending:
        yield pending


def admitted(counts, allocated, free):
    # Conservative envelope above observed peaks. Leaves room for persistent
    # weights and unrelated allocations; do not use reserved cache as live RAM.
    extra = 4 * GIB + sum(counts) * 1024 ** 2 + len(counts) * .35 * GIB
    return allocated + extra <= 44 * GIB and free - extra >= 24 * GIB


@contextmanager
def allocator_guard():
    # Scoped only to multi-object diffusion, never decoder/room/evaluation.
    previous = torch.cuda.get_per_process_memory_fraction()
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(previous, .65, 52 * GIB / total))
    try:
        yield
    finally:
        torch.cuda.set_per_process_memory_fraction(previous)


def sample(worker, group):
    """Return CPU endpoints; no GPU tensors survive this function on failure."""
    model = worker.models['shape']
    # Restore every forward even if an exception occurs while building a cache.
    forwards = {m: m.forward for m in model.modules()}
    candidate = None
    try:
        pos, neg = map(list, zip(*(worker.condition(r, a, 'shape') for r, _, _, a in group)))
        noises = [worker.object_noise(r, 'shape', p) for (r, _, _, _), p in zip(group, pos)]
        params = worker.params('shape')
        candidate = GuidedSparseBatch(model, pos, neg, noises, [{} for _ in group], params['guidance_strength'])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            merged = worker.samplers['shape'].sample(candidate, combine(noises), cond=candidate.pos,
                neg_cond=candidate.neg, **params, verbose=False).samples
        assert torch.equal(merged.coords, combine(noises).coords)
        outputs = []
        offset = 0
        for noise, positive, negative in zip(noises, pos, neg):
            count = len(noise.feats)
            value = merged.feats[offset:offset + count]; offset += count
            assert torch.isfinite(value).all()
            if os.environ.get('GENRECON_VERIFY_SPARSE_BATCH') == '1':
                reference = serial(worker, 'shape', noise, positive, negative, {}, params)
                assert torch.equal(reference.feats, value), 'Adaptive object trajectory changed'
            outputs.append(dict(coords=noise.coords.cpu(), shape=value.float().cpu()))
        return outputs
    finally:
        if candidate is not None:
            candidate.close()
        for module, forward in forwards.items():
            module.forward = forward


def run_group(worker, group, records):
    if len(group) == 1:
        records.append(dict(entries=1, voxels=[len(group[0][3])], action='original_serial'))
        return  # Original Worker.objects path samples the singleton.
    gc.collect(); torch.cuda.empty_cache()
    counts = [len(j[3]) for j in group]
    free, _ = torch.cuda.mem_get_info()
    reason = None
    if not admitted(counts, torch.cuda.memory_allocated(), free):
        reason = 'memory_admission'
    else:
        try:
            with allocator_guard(), timed('shape_sample_adaptive', entries=len(group), voxels=counts):
                outputs = sample(worker, group)
        except torch.OutOfMemoryError:
            # Exit the exception handler before retrying: traceback frames can
            # otherwise retain the failed group's CUDA tensors.
            reason = 'cuda_allocator_oom'
        else:
            for job, output in zip(group, outputs):
                save(job[2], output)
            records.append(dict(entries=len(group), voxels=counts, action='batched'))
            return
    records.append(dict(entries=len(group), voxels=counts, action='split', reason=reason))
    gc.collect(); torch.cuda.empty_cache()
    middle = len(group) // 2
    run_group(worker, group[:middle], records)
    run_group(worker, group[middle:], records)


class Pending:
    """Sample just the next bounded group, then let ordinary decoding run."""
    def __init__(self, worker):
        if worker.enabled != ['shape']:
            raise ValueError('Adaptive object batching is shape-only')
        self.worker = worker
        self.records = []
        jobs = []
        for row in worker.plan['rows']:
            if row['kind'] != 'object':
                continue
            for method in worker.methods:
                summary = worker.out / ('object_' + row['component_id']) / ('summary_' + method + '.json')
                endpoint = worker.out / 'cache' / row['sample_id'] / method / 'endpoints.pt'
                if summary.exists() or endpoint.exists():
                    continue
                active = worker.support(row, method).cpu()
                if len(active):
                    jobs.append((row, method, endpoint, active))
        self.pending = iter(groups(jobs))
        self.consumed = set()

    def prepare(self, endpoint):
        if endpoint.exists() or endpoint in self.consumed:
            return
        for group in self.pending:
            run_group(self.worker, group, self.records)
            self.consumed.update(j[2] for j in group)
            write(self.worker.out / 'adaptive_object_sampling.json', dict(
                version='adaptive_objects_20261103', records=self.records,
                room_sampling_unchanged=True, decoder_batch=1))
            if endpoint in self.consumed:
                return
