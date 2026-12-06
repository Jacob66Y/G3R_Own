#!/usr/bin/env python3
"""Prepare one signed bbox12/native64 cache using the established init/run/finalize workflow."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import json
import multiprocessing
from pathlib import Path
import resource
import shutil
import time
from g3r.preparation.bbox12.common import *
from g3r.preparation.bbox12.directory_lock import directory_lock
from g3r.preparation.bbox12.geometry import SCHEMA, CHANNELS, backend_identity

CACHE = Path('/opt/ssd/datasets/SAGE-10k/reverse_training_cache')
CONTROL = Path(__import__('os').environ.get('G3R_WRITE_ROOT','outputs'))/'bbox12-control'


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('init', 'preflight', 'run', 'status', 'finalize'))
    p.add_argument('--target-cache', type=Path, required=True)
    p.add_argument('--native-cache', type=Path, help='Defaults to target-cache base provenance')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--control', type=Path, default=CONTROL)
    p.add_argument('--nodes', type=int, default=1)
    p.add_argument('--node-rank', type=int, default=0)
    p.add_argument('--workers', type=int, default=4, help='CPU processes per host, bounded to 1..16')
    p.add_argument('--scenes', nargs='+', help='Explicit smoke subset; never silently drops other scenes')
    return p


def cache_contract(path, expected_schema):
    contract, complete = read(path/'dataset_contract.json'), read(path/'complete.json')
    if (contract['schema'] != expected_schema or complete.get('complete') is not True
            or complete['schema'] != expected_schema or complete['contract_hash'] != digest(contract)):
        raise ValueError('Cache not finalized or wrong schema: '+str(path))
    if contract['sources'] != list(SOURCES):
        raise ValueError('All three depth sources required')
    return contract, complete


def build_scene_jobs(target, native, target_receipt, native_receipt, control, selected_scenes=None):
    """Established preparation pattern: in-memory manifests -> per-scene JSON jobs.

    Mirrors sage_global_token32_drop100_20261027 grouping/parallel publication.
    No database or scratch filesystem; tensors and depth payloads are not scanned.
    """
    pairs = {}
    print('[inventory] Reading manifests into memory; no database or payload scan', flush=True)
    for cache, schema, receipt, native_pass in (
            (target, TARGET_SCHEMA, target_receipt, False),
            (native, NATIVE_SCHEMA, native_receipt, True)):
        observed = Counter()
        for pool in ('trainval', 'test'):
            print('[inventory]', cache.name, pool, flush=True)
            for i, row in enumerate(lines(cache/'splits/mixed'/(pool+'.jsonl')), 1):
                validate_row(row, schema, pool)
                observed[pool+'_'+row['kind']] += 1
                sample = row['sample_id']
                if native_pass:
                    pair = pairs.get(sample)
                    if pair is None or 'native' in pair:
                        raise ValueError('Extra/duplicate native64 identity: '+sample)
                    if any(pair['target'][k] != row[k] for k in ('scene_id','kind','pool','split','image')):
                        raise ValueError('Changed sample split/crop identity/RGB')
                    pair['native'] = row
                else:
                    if sample in pairs:
                        raise ValueError('Duplicate target identity/train-test overlap: '+sample)
                    pairs[sample] = dict(target=row)
                if i % 25000 == 0:
                    print('[inventory rows]', cache.name, pool, i, flush=True)
        if dict(observed) != receipt['counts']:
            raise ValueError('Source manifest counts differ from completion receipt')
    groups = {}
    for sample, pair in pairs.items():
        if 'native' not in pair:
            raise ValueError('Missing native64 sample: '+sample)
        groups.setdefault(pair['target']['scene_id'], []).append(pair)
    scenes = sorted(groups)
    if selected_scenes:
        if set(selected_scenes)-set(scenes):
            raise ValueError('Requested smoke scene missing')
        scenes = [s for s in scenes if s in selected_scenes]
    print('[inventory matched]', len(pairs), 'samples;', len(scenes), 'selected scenes', flush=True)
    def publish(scene):
        rows = sorted(groups[scene], key=lambda pair: pair['target']['sample_id'])
        job = control/'jobs'/(scene+'.jsonl')
        jsonl(job, rows)
        atomic_json(control/'jobs'/(scene+'.sha.json'), dict(sha256=sha(job)))
        return Counter(pair['target']['pool']+'_'+pair['target']['kind'] for pair in rows)
    counts = Counter()
    print('[jobs] Publishing scene metadata with 16 readers, as in the previous package', flush=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        for i, scene_counts in enumerate(pool.map(publish, scenes), 1):
            counts.update(scene_counts)
            if i % 100 == 0 or i == len(scenes):
                print('[jobs]', i, '/', len(scenes), flush=True)
    return counts, scenes


def init(a):
    target = a.target_cache.absolute()
    print('[init] Reading completed target-cache receipt:', target, flush=True)
    tc, tr = cache_contract(target, TARGET_SCHEMA)
    native = Path(a.native_cache or tc['base']).absolute()
    print('[init] Reading native64 receipt:', native, flush=True)
    nc, nr = cache_contract(native, NATIVE_SCHEMA)
    if (tc['bbox_resolution'] != 32 or tc['retention'] != 'remove_all_objects_v1'
            or nc['bbox_resolution'] != 64 or digest(nc) != tc['base_contract_hash']
            or tr['counts'] != nr['counts']):
        raise ValueError('Wrong cache lineage, dimensions, retention or inventory')
    # Symlink resolution is used only to protect the existing caches, with a
    # visible stage message, never as an unlogged process-matching operation.
    print('[init] Checking separate output/control locations', flush=True)
    out, control = a.output.absolute(), a.control.absolute()
    for source in (target.resolve(), native.resolve()):
        for destination in (out.resolve(), control.resolve()):
            if destination == source or source in destination.parents or destination in source.parents:
                raise ValueError('Output/control must be separate from existing caches')
    if out == control or out in control.parents or control in out.parents:
        raise ValueError('Use separate output and control trees')
    out.mkdir(parents=True, exist_ok=True)
    control.mkdir(parents=True, exist_ok=True)
    with directory_lock(out/'init.lock.d'), directory_lock(control/'lifecycle.lock.d'):
        manifests = []
        for root in (target, native):
            for pool in ('trainval', 'test'):
                path = root/'splits/mixed'/(pool+'.jsonl')
                print('[init] Fingerprinting manifest:', path, flush=True)
                manifests.append(dict(fingerprint(path), sha256=sha(path)))
                print("[init] Manifest fingerprint complete:", path, flush=True)
        contract = dict(schema=SCHEMA, target_cache=str(target), native_cache=str(native),
                        target_contract_hash=digest(tc), native_contract_hash=digest(nc),
                        source_manifests=manifests, output=str(out), control=str(control), nodes=a.nodes,
                        selected_scenes=sorted(set(a.scenes)) if a.scenes else None,
                        bbox_resolution=64, bbox_channels=12, total_channels=14,
                        channel_names=CHANNELS, sources=list(SOURCES),
                        profile='signed_surface_crop_normalized', negative_dilation=0,
                        region_source='existing_perturbed_boxes_only_no_target_or_prediction_leakage',
                        negative_policy='union_of_saved_eligible_negatives_no_dilation_no_subtraction',
                        crop_policy='preserve_saved_transform_no_recenter_or_resize',
                        boundary_policy='exposed_faces_of_cell_center_rasterized_union_clipped_to_crop',
                        position_scale='L/2', displacement_scale='L', surface_length_scale='sqrt(3)*L',
                        center_distance_scale='sqrt(3)*L/2', empty_sentinel='vector=0,distance=+1',
                        geometry_dtype='float32_lossless_npz',
                        backend=backend_identity(), code_hashes=code_hashes(),
                        training_hint=dict(condition_shape=[14, 64, 64, 64], encoder_output=[128, 16, 16, 16],
                                           global_features=[4096, 1024], concat_width=1152,
                                           tsdf_index=12, observation_index=13,
                                           old_nine_channel_loader_compatible=False))
        marker, frozen = out/'dataset_contract.json', control/'contract.json'
        for path in (marker, frozen):
            if path.exists() and read(path) != contract:
                raise ValueError('Changed recipe/code/dependencies/paths; use new output and control')
        if frozen.exists():
            print('[init already complete]', control, flush=True)
            return
        if not marker.exists() and any(p.name != 'init.lock.d' for p in out.iterdir()):
            raise ValueError('Untracked output files; use an empty output')
        atomic_json(marker, contract)
        counts, scenes = build_scene_jobs(target, native, tr, nr, control, a.scenes)
        for dep in manifests:
            if fingerprint(dep['path']) != {k: dep[k] for k in ('path','size','mtime_ns')}:
                raise ValueError('Manifest changed during initialization')
        for node in range(a.nodes):
            atomic_json(control/f'node_{node}_jobs.json', [s for s in scenes if shard(s, a.nodes) == node])
        atomic_json(control/'inventory.json', dict(scenes=len(scenes), counts=dict(counts), source_counts=tr['counts']))
        atomic_json(frozen, contract)
        print('[initialized]', dict(counts), 'CPU preparation only; no GPU/model required', flush=True)


def context(a):
    c = read(a.control/'contract.json')
    if read(Path(c['output'])/'dataset_contract.json') != c or code_hashes() != c['code_hashes']:
        raise ValueError('Changed output contract or package')
    if backend_identity() != c['backend']:
        raise ValueError('NumPy/SciPy version or EDT tie behavior differs from initialization')
    for dep in c['source_manifests']:
        if fingerprint(dep['path']) != {k: dep[k] for k in ('path', 'size', 'mtime_ns')}:
            raise ValueError('Upstream manifest changed')
    if not 0 <= a.node_rank < c['nodes']:
        raise ValueError('Invalid node rank')
    jobs = read(a.control/f'node_{a.node_rank}_jobs.json')
    for scene in jobs:
        if sha(a.control/'jobs'/(scene+'.jsonl')) != read(a.control/'jobs'/(scene+'.sha.json'))['sha256']:
            raise ValueError('Frozen job changed')
    return c, jobs


def preflight(a):
    from g3r.preparation.bbox12.worker import process_sample, initialize_worker
    from g3r.preparation.bbox12.sample_reader import load_sample
    import numpy as np
    c, jobs = context(a)
    initialize_worker(c['backend'])
    chosen = {}
    for scene in jobs:
        for pair in lines(a.control/'jobs'/(scene+'.jsonl')):
            chosen.setdefault(pair['target']['kind'], pair)
        if len(chosen) == 2:
            break
    metrics = []
    for kind, pair in chosen.items():
        scene_dir = Path(c['output'])/'scenes'/pair['target']['scene_id']
        scene_dir.mkdir(parents=True, exist_ok=True)
        with directory_lock(scene_dir/'write.lock.d'):
            row, metric, _ = process_sample(pair, c)
            for source in SOURCES:
                batch = load_sample(row, source, allow_test=row['pool'] == 'test')
                field = load_pt(row['sources'][source])
                if (tuple(batch['bbox_tsdf'].shape) != (14, 64, 64, 64)
                        or not np.array_equal(batch['bbox_tsdf'][12].numpy(), np.asarray(field['tsdf']))
                        or not np.array_equal(batch['bbox_tsdf'][13].numpy(), np.asarray(field['observation']))):
                    raise ValueError('Reader changed observation values')
            metrics.append(dict(kind=kind, **metric))
            print('[preflight]', kind, '14x64^3; GT/ARKit/VGGT exact; target/global loaded', metric, flush=True)
    report = dict(passed=True, samples=metrics, backend=c['backend'],
                  peak_process_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  free_output_gib=shutil.disk_usage(c['output']).free/2**30)
    atomic_json(a.control/f'preflight_node{a.node_rank}.json', report)
    print('[preflight passed]', report, flush=True)


def run(a):
    from g3r.preparation.bbox12.worker import process_scene, initialize_worker
    c, jobs = context(a)
    dest = a.control/'nodes'/str(a.node_rank)
    dest.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        # Coordinate start/finalize across nodes without advisory filesystem locks.
        with directory_lock(a.control/'lifecycle.lock.d'):
            stack.enter_context(directory_lock(dest/'run.lock.d'))
            (Path(c['output'])/'complete.json').unlink(missing_ok=True)
            (dest/'complete.json').unlink(missing_ok=True)
        print('[run] node', a.node_rank, 'scenes', len(jobs), 'CPU workers', a.workers, flush=True)
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=initialize_worker, initargs=(c['backend'],)) as pool:
            futures = [pool.submit(process_scene, str(a.control), scene) for scene in jobs]
            failed = []
            for i, future in enumerate(as_completed(futures), 1):
                try:
                    scene, count = future.result()
                    print('[scene complete]', scene, count, flush=True)
                except Exception as exc:
                    failed.append(str(exc))
                    print('[scene failed]', repr(exc), 'see control/errors', flush=True)
                print('[node progress]', i, '/', len(jobs), 'errors', len(failed), flush=True)
        if failed:
            raise RuntimeError(f'{len(failed)} scenes failed; successful samples are resumable')
        atomic_json(dest/'complete.json', dict(complete=True, contract_hash=digest(c), scenes=len(jobs)))
        print('[node complete]', a.node_rank, flush=True)


def status(a):
    inventory = read(a.control/'inventory.json')
    print('[status]', len(list((a.control/'receipts').glob('*.json'))), '/', inventory['scenes'],
          'scenes;', len(list((a.control/'errors').glob('*.json'))), 'errors', flush=True)


def finalize(a):
    c, _ = context(a)
    root = Path(c['output'])
    with directory_lock(a.control/'lifecycle.lock.d'):
        # A failed revalidation must not leave an earlier completion marker
        # certifying files that were since corrupted or removed.
        (root/'complete.json').unlink(missing_ok=True)
        scenes = []
        for node in range(c['nodes']):
            dest = a.control/'nodes'/str(node)
            if (dest/'run.lock.d').exists():
                raise ValueError('A node is still running or has an unreviewed stale lock')
            done = read(dest/'complete.json')
            if done.get('complete') is not True or done['contract_hash'] != digest(c):
                raise ValueError('Node incomplete')
            scenes.extend(read(a.control/f'node_{node}_jobs.json'))
        scenes = sorted(scenes)
        counts, ids = Counter(), set()
        split_root = root/'splits'
        for kind in ('mixed', 'objects', 'chunks'):
            (split_root/kind).mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            streams = {(pool, kind): stack.enter_context((split_root/kind/(pool+'.jsonl.tmp')).open('w'))
                       for pool in ('trainval', 'test') for kind in ('mixed', 'objects', 'chunks')}
            compressed_bytes = empty_positive = empty_negative = 0
            for index, scene in enumerate(scenes, 1):
                receipt = read(a.control/'receipts'/(scene+'.json'))
                if (receipt['contract_hash'] != digest(c) or not receipt['complete']
                        or sha(receipt['manifest']) != receipt['manifest_sha256']):
                    raise ValueError('Scene receipt/manifest mismatch')
                actual = 0
                for row in lines(receipt['manifest']):
                    validate_row(row, SCHEMA, row['pool'])
                    if row['contract_hash'] != digest(c) or row['sample_id'] in ids:
                        raise ValueError('Wrong output contract or duplicate sample')
                    ids.add(row['sample_id'])
                    if fingerprint(row['geometry']) != row['geometry_fingerprint']:
                        raise ValueError('Geometry missing or changed after scene completion')
                    counts[row['pool']+'_'+row['kind']] += 1
                    actual += 1
                    for kind in ('mixed', row['kind']+'s'):
                        streams[row['pool'], kind].write(json.dumps(row, sort_keys=True)+'\n')
                if actual != receipt['samples']:
                    raise ValueError('Scene sample count mismatch')
                compressed_bytes += receipt['compressed_bytes']
                empty_positive += receipt['empty_positive']
                empty_negative += receipt['empty_negative']
                if index % 100 == 0:
                    print('[finalize]', index, '/', len(scenes), flush=True)
        if dict(counts) != read(a.control/'inventory.json')['counts']:
            raise ValueError('Final inventory differs from accepted input')
        manifests = {}
        for pool, kind in streams:
            path = split_root/kind/(pool+'.jsonl')
            path.with_name(path.name+'.tmp').replace(path)
            manifests[f'{kind}/{pool}'] = sha(path)
        atomic_json(root/'complete.json', dict(complete=True, schema=SCHEMA, contract_hash=digest(c),
                    counts=dict(counts), manifests=manifests, geometry_compressed_bytes=compressed_bytes,
                    empty_positive=empty_positive, empty_negative=empty_negative,
                    reader='sample_reader.py', condition_shape=[14, 64, 64, 64],
                    requires_new_14_channel_training_loader_and_model=True))
        print('[complete]', root/'complete.json', 'counts', dict(counts), flush=True)


if __name__ == '__main__':
    args = parser().parse_args()
    args.control = args.control.absolute()
    if args.nodes < 1 or not 1 <= args.workers <= 16:
        raise ValueError('nodes >= 1 and workers in 1..16 required')
    print('[start]', args.mode, flush=True)
    globals()[args.mode](args)
