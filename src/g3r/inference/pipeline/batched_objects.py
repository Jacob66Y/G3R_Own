"""Compute fresh object endpoints in batches, retaining ordinary mesh decoding.

Each entry keeps its original seed, coordinates, conditions and CFG parameters.
The two SS methods remain separate entries; attention never crosses entries.
"""
import hashlib
import os
import torch
from g3r.modules.sparse import SparseTensor
from .batched_sparse_candidate import GuidedSparseBatch, combine
from .common import timed, write
from .features import load, save


def groups(jobs, size):
    """Keep tiny supports on their original single-sample GEMM path."""
    pending = []
    for job in jobs:
        if len(job[3]) < 256:
            if pending:
                yield pending; pending = []
            yield [job]
        else:
            pending.append(job)
            if len(pending) == size:
                yield pending; pending = []
    if pending:
        yield pending


def serial(worker, stage, noise, positive, negative, extra, params):
    from .stages import cache
    branches = [positive, negative] if params['guidance_strength'] != 1 else [positive]
    restore = cache(worker.models[stage], branches, [noise] * len(branches), [extra] * len(branches))
    try:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return worker.samplers[stage].sample(worker.models[stage], noise, cond=positive,
                neg_cond=negative, **params, **extra, verbose=False).samples
    finally:
        restore()


@torch.inference_mode()
def prepare(worker, fixed_shapes=False):
    size = int(os.environ.get('GENRECON_SPARSE_BATCH_SIZE', '1'))
    if size <= 1:
        return
    if size > 16:
        raise ValueError('Sparse batch size must be 1–16')
    verify = os.environ.get('GENRECON_VERIFY_SPARSE_BATCH', '0') == '1'
    jobs = []
    for row in worker.plan['rows']:
        if row['kind'] != 'object':
            continue
        for method in worker.methods:
            summary = worker.out / ('object_' + row['component_id']) / ('summary_' + method + '.json')
            endpoint = worker.out / 'cache' / row['sample_id'] / method / 'endpoints.pt'
            if summary.exists() or endpoint.exists():
                continue
            active = worker.support(row, method)
            if len(active):
                jobs.append((row, method, endpoint, active))
    records = []
    for group in groups(jobs, size):
        results = [{} for _ in group]
        if fixed_shapes:
            for result, (row, method, _, active) in zip(results, group):
                original = load(worker.reference_case / 'stages/configured/cache' / row['sample_id'] / method / 'endpoints.pt')
                assert torch.equal(original['coords'][:, 1:], active.cpu())
                result['shape'] = SparseTensor(original['shape'].cuda(), original['coords'].cuda())
        stages = ['texture'] if fixed_shapes else worker.enabled
        for stage in stages:
            pos, neg = map(list, zip(*(worker.condition(row, active, stage) for row, _, _, active in group)))
            noises = [worker.object_noise(row, stage, condition) for (row, _, _, _), condition in zip(group, pos)]
            extras = [dict(concat_cond=result['shape']) if stage == 'texture' else {} for result in results]
            params = worker.params(stage)
            with timed(stage + '_sample_batch', samples=[r['sample_id'] for r, _, _, _ in group],
                       methods=[m for _, m, _, _ in group], verification=verify):
                if len(group) == 1:
                    merged = serial(worker, stage, noises[0], pos[0], neg[0], extras[0], params)
                else:
                    candidate = GuidedSparseBatch(worker.models[stage], pos, neg, noises, extras, params['guidance_strength'])
                    try:
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            merged = worker.samplers[stage].sample(candidate, combine(noises), cond=candidate.pos,
                                neg_cond=candidate.neg, **params, verbose=False).samples
                    finally:
                        candidate.close()
                    del candidate
                assert torch.equal(merged.coords, combine(noises).coords)
                offset = 0
                for result, noise, positive, negative, extra in zip(results, noises, pos, neg, extras):
                    count = len(noise.feats)
                    output = noise.replace(merged.feats[offset:offset + count]); offset += count
                    assert torch.isfinite(output.feats).all()
                    if verify:
                        reference = serial(worker, stage, noise, positive, negative, extra, params)
                        assert torch.equal(reference.coords, output.coords) and torch.equal(reference.feats, output.feats), 'Batched object trajectory changed'
                    result[stage] = output
            records.append(dict(stage=stage, entries=len(group), original_single_sample=len(group)==1,
                                full_trajectories_verified=verify))
        for result, (_, _, endpoint, _) in zip(results, group):
            save(endpoint, dict(coords=result['shape'].coords.cpu(),
                                **{stage: value.feats.float().cpu() for stage, value in result.items()}))
    if records:
        entries = [dict(sample=row['sample_id'], method=method) for row, method, _, _ in jobs]
        receipt = dict(batch_size=size, records=records, entries=entries,
                       fresh_sampling=True, fixed_fresh_shapes=fixed_shapes)
        # Keep each partition/group receipt, as well as the legacy latest receipt.
        # An atomic replace alone cannot preserve competing writers' histories.
        key = hashlib.sha256(repr(entries).encode()).hexdigest()
        write(worker.out / 'batched_object_sampling' / (key + '.json'), receipt)
        write(worker.out / 'batched_object_sampling.json', receipt)
