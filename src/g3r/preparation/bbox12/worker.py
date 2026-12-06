"""CPU-only geometry builder. Existing observations and supervision stay referenced."""
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np
from g3r.preparation.bbox12.common import (read, digest, sha, fingerprint, atomic_json, jsonl, lines,
                    load_pt, check_depth, TARGET_SCHEMA, NATIVE_SCHEMA, SOURCES)
from g3r.preparation.bbox12.directory_lock import directory_lock
from g3r.preparation.bbox12.geometry import SCHEMA, build_from_shared, backend_identity, CHANNELS


def process_sample(pair, contract):
    target, native = pair['target'], pair['native']
    root = Path(contract['output'])/'scenes'/target['scene_id']/'samples'/target['sample_id']
    root.mkdir(parents=True, exist_ok=True)
    record = root/'record.json'
    ch = digest(contract)
    if record.exists():
        saved = read(record)
        if saved['contract_hash'] != ch:
            raise ValueError('Wrong existing sample contract')
        for dep in saved['dependencies']:
            if fingerprint(dep['path']) != dep:
                raise ValueError('Completed sample dependency changed: '+dep['path'])
        if sha(saved['row']['geometry']) != saved['geometry_sha256']:
            raise ValueError('Completed geometry checksum mismatch')
        return saved['row'], saved['metrics'], True
    started = time.perf_counter()
    paths = [target['shared'], native['shared'], target['image'], *native['sources'].values()]
    paths.append(target['target'] if target['kind'] == 'chunk' else target['reused_base']['path'])
    dependencies = [fingerprint(p) for p in paths]
    if target['kind'] == 'object' and fingerprint(target['reused_base']['path']) != target['reused_base']:
        raise ValueError('Changed original object archive')
    old, original = load_pt(target['shared']), load_pt(native['shared'])
    for shared, schema, resolution, expected in (
        (old, TARGET_SCHEMA, 32, contract['target_contract_hash']),
        (original, NATIVE_SCHEMA, 64, contract['native_contract_hash'])):
        if (shared['schema'] != schema or shared['resolution'] != resolution
                or shared['contract_hash'] != expected or shared['sample_id'] != target['sample_id']
                or shared['scene_id'] != target['scene_id']):
            raise ValueError('Wrong shared-cache provenance')
    if not np.array_equal(np.asarray(old['bbox_to_world']), np.asarray(original['bbox_to_world'])):
        raise ValueError('Native64 observations and target use different crops')
    # Check every source for every sample, not only whichever training picks first.
    for source in SOURCES:
        field = load_pt(native['sources'][source])
        if field['source'] != source:
            raise ValueError('Mislabeled depth source')
        check_depth(field, target, contract['native_contract_hash'])
    bbox, positive, negative = build_from_shared(old)
    metadata = dict(schema=SCHEMA, contract_hash=ch, sample_id=target['sample_id'],
                    scene_id=target['scene_id'], positive_present=bool(positive.any()),
                    negative_present=bool(negative.any()), negative_dilation=0,
                    positive_box_count=len(old.get('positive_bboxes', [old['bbox']])),
                    negative_box_count=len(old['negative_bboxes']), channels=CHANNELS[:12])
    geometry = root/'bbox12.npz'
    temp = geometry.with_name(f'bbox12.{os.getpid()}.tmp')
    with temp.open('wb') as stream:
        # Lossless compression, FP32 geometry. No feature quantization or cast.
        np.savez_compressed(stream, bbox12=bbox, positive_occupancy=positive,
                            negative_occupancy=negative,
                            bbox_to_world=np.asarray(old['bbox_to_world']),
                            metadata=json.dumps(metadata, sort_keys=True))
    temp.replace(geometry)
    row = {k: target[k] for k in ('sample_id', 'scene_id', 'kind', 'pool', 'split', 'image')}
    row.update(schema=SCHEMA, contract_hash=ch, geometry=str(geometry),
               geometry_fingerprint=fingerprint(geometry),
               target_shared=target['shared'], native_shared=native['shared'],
               sources=native['sources'], target_contract_hash=contract['target_contract_hash'],
               native_contract_hash=contract['native_contract_hash'])
    for key in ('target', 'reused_base', 'reused_keys', 'source_sample_id'):
        if key in target:
            row[key] = target[key]
    for dep in dependencies:
        if fingerprint(dep['path']) != dep:
            raise ValueError('Dependency changed during geometry export')
    metrics = dict(seconds=time.perf_counter()-started, compressed_bytes=geometry.stat().st_size,
                   positive_cells=int(positive.sum()), negative_cells=int(negative.sum()),
                   **{k: metadata[k] for k in ('positive_present', 'negative_present', 'negative_box_count')})
    atomic_json(record, dict(contract_hash=ch, row=row, dependencies=dependencies,
                            geometry_sha256=sha(geometry), metrics=metrics))
    return row, metrics, False


def process_scene(control, scene):
    control = Path(control)
    contract = read(control/'contract.json')
    output = Path(contract['output'])/'scenes'/scene
    output.mkdir(parents=True, exist_ok=True)
    try:
        with directory_lock(output/'write.lock.d'):
            rows, metrics = [], []
            for i, pair in enumerate(lines(control/'jobs'/(scene+'.jsonl')), 1):
                row, metric, resumed = process_sample(pair, contract)
                rows.append(row)
                metrics.append(metric)
                print('[sample]', scene, i, row['sample_id'], 'reused' if resumed else 'built',
                      round(metric['seconds'], 3), 's', metric['compressed_bytes'], 'bytes', flush=True)
            manifest = output/'manifest.jsonl'
            jsonl(manifest, rows)
            atomic_json(control/'receipts'/(scene+'.json'),
                        dict(complete=True, contract_hash=digest(contract), scene_id=scene,
                             samples=len(rows), manifest=str(manifest), manifest_sha256=sha(manifest),
                             compressed_bytes=sum(m['compressed_bytes'] for m in metrics),
                             empty_positive=sum(not m['positive_present'] for m in metrics),
                             empty_negative=sum(not m['negative_present'] for m in metrics)))
            (control/'errors'/(scene+'.json')).unlink(missing_ok=True)
            return scene, len(rows)
    except Exception:
        atomic_json(control/'errors'/(scene+'.json'), dict(scene_id=scene, traceback=traceback.format_exc()))
        raise


def initialize_worker(expected_backend):
    import torch
    torch.set_num_threads(1)
    if backend_identity() != expected_backend:
        raise ValueError('NumPy/SciPy version or EDT tie behavior differs from initialization')
