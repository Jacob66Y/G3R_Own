"""Persistent spawned object workers plus one coordinated joint-room worker.

Experimental full-scene runner: unchanged samplers, seeds, models and outputs.
No prediction cache hit is allowed in a fresh timing run. Independent processes
own their mutable conditioning caches and timing files. Extra packaging is timed
separately; the critical-path receipt must include final requested deliveries.
"""
import argparse
import csv
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone
from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor


def bind(root, tag, threads):
    os.environ.update(GENRECON_PIPELINE_OUT=str(root), GENRECON_TIMING_TAG=tag,
                      GENRECON_FAST_INFERENCE='1', GENRECON_PERSIST_MODELS='1',
                      OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
                      OPENBLAS_NUM_THREADS=str(threads))
    import torch
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    if os.environ.get('GENRECON_SHARED_AUTOTUNE','0')=='1':
        from .sparse_kernel_cache import enable
        enable()
    from . import common
    common.OUT = Path(root)
    # Older modules imported OUT by value. Rebind only our pipeline modules;
    # model objects stay in the persistent worker's private model cache.
    for name, module in list(sys.modules.items()):
        if name.startswith('g3r.inference.pipeline.') and hasattr(module, 'OUT'):
            module.OUT = Path(root)


def run_partition(root, sample_ids, tag, threads, room=False, return_conditions=False):
    bind(root, tag, threads)
    import torch
    from .common import read, write, manifest, config, timed
    from . import ss
    from .stages import Worker
    case = manifest()['cases'][0]
    plan = read(Path(root) / 'cases/scene/plan.json')
    selected = [r for r in plan['rows'] if r['sample_id'] in set(sample_ids)]
    assert len(selected) == len(sample_ids)
    assert all((r['kind'] == 'structure_chunk') == room for r in selected)
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_initialized() else torch.cuda.init()
    start = time.perf_counter()
    worker = None
    with timed('partition_ss', partition=tag):
        ss.main(case, rows_override=selected, finalize=False)
    if config()['stages'] != 'ss':
        with timed('partition_shape_texture', partition=tag):
            worker = Worker(case, 'configured')
            if room:
                # Keep ALL chunk definitions when anchoring joint noise.
                worker.room_sample()
                worker.room_decode()
            else:
                worker.plan = dict(worker.plan, rows=selected)
                worker.objects()
            worker.finish_exports(close=True)
    torch.cuda.synchronize()
    result = dict(complete=True, tag=tag, samples=sample_ids, elapsed_seconds=time.perf_counter()-start,
                  max_allocated_bytes=torch.cuda.max_memory_allocated(),
                  max_reserved_bytes=torch.cuda.max_memory_reserved())
    write(Path(root) / 'worker_partitions' / (tag + '.json'), result)
    if return_conditions:
        return result, worker.dense_condition_cache if worker is not None else {}
    return result


def preload_models(config_path, tag, threads, barrier=None):
    """Initialize one persistent worker without producing predictions."""
    started=time.perf_counter()
    from . import cli
    from .common import read, write
    cfg=cli.resolve(config_path);root=Path(cfg['output'])
    bind(root,tag,threads)
    # The coordinator prepares immutable manifest/config files before spawning
    # warmup tasks. Worker instances keep private mutable conditioning state.
    from .models import build,decoder
    from .stages import Worker
    from g3r.utils.encoder_refs import DEFAULT_SS_ENCODER
    case=read(root/'manifest.json')['cases'][0]
    build('ss')
    decoder(read(root/'manifest.json')['pipeline']['models']['sparse_structure_decoder'])
    if tag=='warmup_coordinator':decoder(str(DEFAULT_SS_ENCODER))
    if cfg['stages']!='ss':
        worker=Worker(case,'configured');worker.finish_exports(close=True)
    import torch
    torch.cuda.synchronize()
    result=dict(pid=os.getpid(),tag=tag,seconds=time.perf_counter()-started,
                allocated_bytes=torch.cuda.memory_allocated(),predictions_produced=False)
    write(root/'warmup'/(tag+'.json'),result)
    if barrier is not None:barrier.wait(timeout=300)
    return result


def initialize_workers(config_path,pool,workers,threads):
    start=time.perf_counter()
    from . import cli
    from .common import read,write
    cfg=cli.resolve(config_path);root=Path(cfg['output'])
    assert not (root/'infer_complete.json').exists()
    assert not list((root/'cases/scene').glob('*/ss_summary.json'))
    bind(root,'warmup_coordinator',threads);cli.initialize(cfg,'infer')
    case=read(root/'manifest.json')['cases'][0]
    write(root/'manifest.json',cli.build_manifest(cfg,case))
    records=[]
    if workers:
        # Block each warmup task until all processes are initialized, ensuring
        # the executor cannot run two warmups in the same worker process.
        with multiprocessing.get_context('spawn').Manager() as manager:
            barrier=manager.Barrier(workers)
            futures=[pool.submit(preload_models,config_path,f'warmup_object_{i}',threads,barrier) for i in range(workers)]
            try:
                records.append(preload_models(config_path,'warmup_coordinator',threads))
                records += [f.result() for f in futures]
            except BaseException:
                barrier.abort()
                raise
        assert len({r['pid'] for r in records})==workers+1
    else:records.append(preload_models(config_path,'warmup_coordinator',threads))
    result=dict(complete=True,elapsed_seconds=time.perf_counter()-start,workers=records,
                completed_utc=datetime.now(timezone.utc).isoformat(),
                scope='Persistent model initialization only; included separately from request latency')
    write(root/'initialization.json',result)
    print('[WORKERS INITIALIZED]',result['elapsed_seconds'],flush=True)


def infer(config_path, pool, workers, threads,prepare=False):
    start = time.perf_counter()
    from . import cli
    from .common import read, write, selected_methods
    cfg = cli.resolve(config_path)
    if cfg.get('shape_reference'):raise ValueError('Use fast_texture for fixed-shape texture inference')
    root = Path(cfg['output'])
    bind(root, 'coordinator', threads)
    preparation_reused=(root/'prepare_complete.json').exists()
    if prepare:
        cli.execute(cfg,'prepare',in_process=True)
        bind(root,'coordinator',threads)
    preparation_seconds=time.perf_counter()-start
    import fcntl
    root.mkdir(parents=True,exist_ok=True)
    lock=(root/'pipeline.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (root / 'infer_complete.json').exists(), 'Fresh benchmark requires fresh inference output'
    assert not list((root / 'cases/scene').glob('*/ss_summary.json')), 'Prediction cache reuse is not a fresh benchmark'
    cli.initialize(cfg, 'infer')
    case = read(root / 'manifest.json')['cases'][0]
    write(root / 'manifest.json', cli.build_manifest(cfg, case))
    write(root / 'inference_contract.json', cfg)
    from .performance import execution_settings
    write(root / 'execution_settings.json', dict(execution_settings(), object_workers=workers,
          room_workers=1, threads_per_worker=threads, persistent_models=True))
    import torch
    write(root / 'hardware.json', dict(device_name=torch.cuda.get_device_name(0),
          total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
          device_count=torch.cuda.device_count(), torch=torch.__version__))
    if cfg['method'] != 'direct':
        from .ss import encode
        from .common import timed
        with timed('encode'):
            encode(case)
        write(root / 'receipts/encode.json', dict(complete=True))
    plan = read(root / 'cases/scene/plan.json')
    objects = [r for r in plan['rows'] if r['kind'] == 'object']
    chunks = [r['sample_id'] for r in plan['rows'] if r['kind'] == 'structure_chunk']
    # Round-robin large inputs to avoid assigning all large objects to one worker.
    objects.sort(key=lambda r: r.get('input_faces', 0), reverse=True)
    if workers==0:
        results=[run_partition(str(root),[r['sample_id'] for r in objects],'objects_serial',threads)] if objects else []
        room_result=run_partition(str(root),chunks,'room',threads,room=True) if chunks else None
    else:
        groups = [[r['sample_id'] for r in objects[i::workers]] for i in range(workers)]
        futures = [pool.submit(run_partition, str(root), group, f'objects_{i}', threads)
                   for i, group in enumerate(groups) if group]
        room_result = run_partition(str(root), chunks, 'room', threads, room=True) if chunks else None
        results = [future.result() for future in futures]
    bind(root, 'coordinator', threads)
    stage = root / 'cases/scene/stages/configured'
    for row in plan['rows']:
        name = ('object_' if row['kind'] == 'object' else 'chunk_') + row['component_id']
        assert read(root / 'cases/scene' / name / 'ss_summary.json')['complete']
        if cfg['stages'] != 'ss':
            for method in selected_methods():
                assert read(stage / name / f'summary_{method}.json')['complete']
    write(root / 'cases/scene/ss_completion.json', dict(complete=True, methods=selected_methods(),
          rows=len(plan['rows']), condition_resolution=cfg['resolution']))
    write(root / 'receipts/ss.json', dict(complete=True))
    if cfg['stages'] != 'ss':
        write(stage / 'complete.json', dict(complete=True, case=case['id'],
              stages=['shape','texture'] if cfg['stages']=='ss_shape_texture' else ['shape']))
        write(root / 'receipts/shape_texture.json', dict(complete=True))
    from .delivery import assemble
    from .common import timed
    with timed('final_mesh_delivery'):
        subsets=tuple(os.environ.get('GENRECON_DELIVERY_SUBSETS','room,objects,scene').split(','))
        delivery=assemble(root,selected_methods(),cfg['stages'],subsets=subsets)
    elapsed = time.perf_counter() - start
    write(root / 'parallel_inference.json', dict(complete=True, elapsed_seconds=elapsed,
          object_workers=results, room_worker=room_result, model_outputs_recomputed=True,
          preparation_seconds=preparation_seconds,preparation_reused=preparation_reused,
          final_scene_delivery_included=True, final_delivery=delivery, target_seconds=300,
          initialization=read(root/'initialization.json') if (root/'initialization.json').exists() else None,
          target_achieved=False,
          target_status='Full scope and result-equivalence audit still required; timing alone does not prove completion'))
    write(root / 'infer_complete.json', dict(complete=True, output=str(root / 'cases/scene'),
          stages=['encode','ss','shape_texture'], elapsed_seconds=elapsed))
    # Preserve worker files and provide the normal unified diagnostic timeline.
    events = []
    for path in (root / 'worker_timings').glob('*/timings.json'):
        if path.parent.name.startswith('warmup_'):continue
        events += [dict(event, worker=path.parent.name) for event in read(path)]
    events=sorted(events,key=lambda event:event['start_utc'])
    write(root / 'timings.json',events)
    with (root/'timings.csv').open('w',newline='') as stream:
        fields=['stage','start_utc','seconds','status']
        writer=csv.DictWriter(stream,fieldnames=fields+['details']);writer.writeheader()
        for event in events:
            writer.writerow(dict(**{key:event[key] for key in fields},details=json.dumps({key:value for key,value in event.items() if key not in fields})))
    print('[PARALLEL INFERENCE COMPLETE]', root, elapsed, flush=True)
    lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('configs', type=Path, nargs='+')
    parser.add_argument('--workers', type=int, default=0,help='Independent object processes; 0 keeps all models in one persistent process')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--prepare',action='store_true',help='Run missing preparation stages in the coordinator process')
    parser.add_argument('--preload',action='store_true',help='Measure worker initialization separately, then time fresh inference requests')
    args = parser.parse_args()
    assert 0 <= args.workers <= 4
    os.environ['GENRECON_PERSIST_MODELS'] = '1'
    os.environ['GENRECON_FAST_INFERENCE'] = '1'
    os.environ.setdefault('GENRECON_CHECKPOINT_HASH_CACHE', '/tmp/genrecon_under5_20261021/checkpoint_hashes')
    os.environ.setdefault('GENRECON_OWNED_CROP_CACHE', '/tmp/genrecon_under5_20261021/owned_crops')
    os.environ.setdefault('GENRECON_BAKE_SURFACE_CACHE', '/tmp/genrecon_under5_20261021/bake_surfaces')
    manager=ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) if args.workers else nullcontext(None)
    with manager as pool:
        if args.preload:
            if args.prepare:raise ValueError('Preload requires prepared inputs; preparation must be measured separately')
            initialize_workers(args.configs[0],pool,args.workers,args.threads)
        for path in args.configs:
            infer(path, pool, args.workers, args.threads,args.prepare)


if __name__ == '__main__':
    main()
