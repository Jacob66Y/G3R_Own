"""Batch joint sparse velocities while retaining the original overlap update."""
import os
import numpy as np
import torch
from .batched_sparse_candidate import GuidedSparseBatch, combine

AUDIT_RECORDS = []


def sample(orch, model, noise, cond, neg_cond, relative, *, chunk_kwargs=None,
           steps=50, rescale_t=1., guidance_strength=3., guidance_interval=(0., 1.),
           guidance_rescale=0., verbose=True, tqdm_desc='Sampling',
           boundary_sensitive=False, boundary_width=2):
    if boundary_sensitive:
        raise ValueError('Batched joint candidate only supports the current ordinary overlap policy')
    # The original SparseTensor std computes each batch segment separately;
    # keep the original sampler's CFG rescaling, including its current value.
    size = int(os.environ.get('GENRECON_SPARSE_BATCH_SIZE', '4'))
    if not 1 <= size <= 16:
        raise ValueError('Sparse batch size must be 1–16')
    verify = os.environ.get('GENRECON_VERIFY_SPARSE_BATCH', '0') == '1'
    cpu_cache = os.environ.get('GENRECON_JOINT_CACHE_CPU', '0') == '1'
    recompute_projections = os.environ.get('GENRECON_JOINT_RECOMPUTE_PROJECTIONS', '0') == '1'
    extras = chunk_kwargs if chunk_kwargs is not None else [{} for _ in noise]
    chunks = orch._initialize_noise(noise, relative, model.resolution)
    groups = []
    calls = 0
    allocation_before = torch.cuda.memory_allocated()
    cache_gpu_bytes = 0
    params = dict(guidance_strength=guidance_strength, guidance_interval=guidance_interval,
                  guidance_rescale=guidance_rescale)
    try:
        for start in range(0, len(chunks), size):
            indices = list(range(start, min(start + size, len(chunks))))
            candidate = GuidedSparseBatch(model, [cond[i] for i in indices], [neg_cond[i] for i in indices],
                                          [chunks[i] for i in indices], [extras[i] for i in indices], guidance_strength,
                                          cpu_cache=cpu_cache, recompute_projections=recompute_projections)
            groups.append((indices, candidate))
        cache_gpu_bytes = torch.cuda.memory_allocated() - allocation_before
        times = np.linspace(1, 0, steps + 1)
        times = (rescale_t * times / (1 + (rescale_t - 1) * times)).tolist()
        for step, (t, previous) in enumerate(zip(times[:-1], times[1:])):
            for indices, candidate in groups:
                merged = combine([chunks[i] for i in indices])
                velocity = orch.sampler._inference_model(candidate, merged, t,
                    cond=candidate.pos, neg_cond=candidate.neg, **params)
                assert torch.equal(velocity.coords, merged.coords)
                offset = 0
                for i in indices:
                    count = len(chunks[i].feats)
                    part = chunks[i].replace(velocity.feats[offset:offset + count]); offset += count
                    if verify:
                        reference = orch.sampler._inference_model(model, chunks[i], t,
                            cond=cond[i], neg_cond=neg_cond[i], **params, **extras[i])
                        assert torch.equal(reference.coords, part.coords) and torch.equal(reference.feats, part.feats), 'Sparse batch changes a real joint velocity'
                        calls += 1
                    chunks[i] = chunks[i] - (t - previous) * part
            # Same input order and original implementation, including its
            # existing CUDA scatter nondeterminism. No overlap is omitted.
            chunks = orch._aggregate_overlaps(chunks, relative, model.resolution)
            if verbose:
                print('[BATCHED JOINT STEP]', step + 1, '/', steps, flush=True)
    finally:
        for _, candidate in groups:
            candidate.close()
    record = dict(batch_size=size, chunks=len(chunks), steps=steps, verified_velocities=calls, cpu_condition_cache=cpu_cache,
                  recompute_projections=recompute_projections,
                  cache_gpu_bytes=cache_gpu_bytes,
                  overlap_implementation_unchanged=True)
    AUDIT_RECORDS.append(record)
    print('[BATCHED JOINT COMPLETE]', record, flush=True)
    return chunks
