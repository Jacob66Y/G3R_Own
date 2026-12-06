"""Fresh SS/shape and both texture families in persistent partition workers.

Every partition finishes the first texture family, then samples the second
from those exact saved SS/shape endpoints. Shared bake surfaces fix geometry.
The timer includes both families' final meshes and fixed-shape verification.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, nullcontext
import fcntl
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .fast_pipeline import bind,preload_models,run_partition


def setup(first_path,second_path):
    from . import cli
    from .common import read,write,ROOT
    a,b=cli.resolve(first_path),cli.resolve(second_path)
    source,target=Path(a['output']),Path(b['output'])
    assert b.get('shape_reference')==str(source) and a['stages']==b['stages']=='ss_shape_texture'
    assert not a.get('shape_reference')
    allowed={'output','shape_reference','texture_family','texture_checkpoint','texture_config','texture_cfg','texture_steps'}
    assert {k:v for k,v in a.items() if k not in allowed}=={k:v for k,v in b.items() if k not in allowed}
    assert a['texture_checkpoint']!=b['texture_checkpoint']
    assert not (source/'infer_complete.json').exists()
    assert not list((source/'cases/scene').glob('*/ss_summary.json'))
    assert not target.exists(),'Use a new paired texture output directory'
    # A fresh prepared-data fork has config.json, but resolved_config.json is
    # created by initialize. Materialize that contract before forking again.
    bind(source,'coordinator',4);cli.initialize(a,'infer')
    subprocess.run([sys.executable,'-m','g3r.inference.pipeline.cli','fork',str(source),str(target)],cwd=ROOT,check=True)
    src,dst=source/'cases/scene',target/'cases/scene'
    for name in ['ss_predictions','observed_latents']:
        (src/'cache'/name).mkdir(parents=True,exist_ok=True)
        (dst/'cache'/name).symlink_to(src/'cache'/name,target_is_directory=True)
    for row in read(src/'plan.json')['rows']:
        name=('object_' if row['kind']=='object' else 'chunk_')+row['component_id']
        (dst/name).symlink_to(src/name,target_is_directory=True)
    for name in ['ss_completion.json','condition_complete.json','room_ss_direct.ply','room_ss_inverse_exponential.ply']:
        (dst/name).symlink_to(src/name)
    for cfg in [a,b]:
        root=Path(cfg['output']);bind(root,'coordinator',4);cli.initialize(cfg,'infer')
        case=read(root/'manifest.json')['cases'][0]
        write(root/'manifest.json',cli.build_manifest(cfg,case));write(root/'inference_contract.json',cfg)
    return a,b


def warm_pair(paths,tag,threads,barrier=None):
    started=time.perf_counter()
    records=[preload_models(p,tag,threads) for p in paths]
    if barrier is not None:barrier.wait(timeout=300)
    return dict(pid=os.getpid(),seconds=time.perf_counter()-started,models=records,
                mps_client_priority=os.environ.get('CUDA_MPS_CLIENT_PRIORITY','default'))


def initialize_object_process():
    """Set an optional MPS scheduling hint before task CUDA tensors unpickle.

    The room/coordinator retains normal priority. This does not modify model
    execution, seeds, arithmetic or the joint overlap policy.
    """
    priority=os.environ.get('GENRECON_OBJECT_MPS_PRIORITY')
    if priority is not None:
        if priority not in {'0','1'}:raise ValueError('Object MPS priority must be 0 or 1')
        os.environ['CUDA_MPS_CLIENT_PRIORITY']=priority


def warm_shared_pair(paths,tag,threads,barrier,states):
    from .models import install_shared_flow_states
    install_shared_flow_states(states)
    return warm_pair(paths,tag,threads,barrier)


def paired_partition(source,target,sample_ids,tag,threads,room=False,before_rebind=None):
    if not room and os.environ.get('GENRECON_INTERLEAVE_OBJECTS','0')=='1':
        group_size=int(os.environ.get('GENRECON_OBJECT_GROUP_SIZE','1'))
        if group_size not in (1,2,4):
            raise ValueError('Object group size must be 1, 2 or 4')
        if group_size>1:
            from .grouped_interleaved_objects import run
            return run(source,target,sample_ids,tag,threads,group_size)
        from .interleaved_objects import run
        return run(source,target,sample_ids,tag,threads)
    start=time.perf_counter()
    share_conditions=os.environ.get('GENRECON_SHARE_DENSE_CONDITIONS','0')=='1'
    if share_conditions:
        first,conditions=run_partition(source,sample_ids,tag,threads,room,return_conditions=True)
    else:first=run_partition(source,sample_ids,tag,threads,room)
    if before_rebind is not None:before_rebind()
    bind(target,tag,threads)
    import torch
    from .common import read,write,manifest,timed
    from .texture_from_shape import TextureWorker
    with timed('partition_second_texture',partition=tag):
        worker=TextureWorker(manifest()['cases'][0],'configured',completed_reference_samples=sample_ids)
        if share_conditions:
            from g3r.conditions.shared import share
            write(Path(target)/'condition_reuse'/(tag+'.json'),share(worker,conditions,Path(source)/'cases/scene'))
        if room:
            worker.room_sample();worker.room_decode()
        else:
            wanted=set(sample_ids)
            worker.plan=dict(worker.plan,rows=[r for r in worker.plan['rows'] if r['sample_id'] in wanted])
            worker.objects()
        worker.finish_exports(close=True)
    torch.cuda.synchronize()
    result=dict(complete=True,first=first,elapsed_seconds=time.perf_counter()-start,
        max_allocated_bytes=torch.cuda.max_memory_allocated(),max_reserved_bytes=torch.cuda.max_memory_reserved())
    write(Path(target)/'worker_pairs'/(tag+'.json'),result)
    return result


def finalize(root,cfg,write_ss=True,delivery_options=None):
    from .common import read,write,selected_methods,timed
    from .delivery import assemble
    delivery_workers=int(os.environ.get('GENRECON_DELIVERY_WORKERS','1'))
    if delivery_workers not in (1,2,4,8):
        raise ValueError('Delivery workers must be 1, 2, 4 or 8')
    if delivery_workers>1:
        from functools import partial
        from .parallel_delivery_candidate import parallel_assemble
        assemble=partial(parallel_assemble,workers=delivery_workers)
    case=root/'cases/scene';stage=case/'stages/configured';plan=read(case/'plan.json')
    for row in plan['rows']:
        name=('object_' if row['kind']=='object' else 'chunk_')+row['component_id']
        assert read(case/name/'ss_summary.json')['complete']
        for method in selected_methods():assert read(stage/name/f'summary_{method}.json')['complete']
    if write_ss:
        write(case/'ss_completion.json',dict(complete=True,methods=selected_methods(),rows=len(plan['rows']),condition_resolution=cfg['resolution']))
    for name in ['encode','ss','shape_texture']:write(root/'receipts'/f'{name}.json',dict(complete=True))
    write(stage/'complete.json',dict(complete=True,case='scene',stages=['shape','texture']))
    with timed('final_mesh_delivery'):return assemble(root,selected_methods(),cfg['stages'],**(delivery_options or {}))


def infer(a,b,pool,workers,threads,initialization,setup_seconds):
    start=time.perf_counter();source,target=Path(a['output']),Path(b['output'])
    from .common import read,write,manifest,selected_methods,timed
    from .performance import execution_settings
    import torch
    for root in [source,target]:
        bind(root,'coordinator',threads)
        write(root/'execution_settings.json',dict(execution_settings(),paired_textures=True,object_workers=workers))
        write(root/'attempt.json',dict(state='running',scope='Both texture families on freshly computed SS and shape'))
    bind(source,'coordinator',threads)
    from .ss import encode
    plan=read(source/'cases/scene/plan.json')
    objects=sorted([r for r in plan['rows'] if r['kind']=='object'],key=lambda r:r.get('input_faces',0),reverse=True)
    chunks=[r['sample_id'] for r in plan['rows'] if r['kind']=='structure_chunk']
    groups=[[r['sample_id'] for r in objects[i::workers]] for i in range(workers)] if workers else []
    streamed=os.environ.get('GENRECON_STREAM_OBSERVED','0')=='1' and workers>0
    def submit_objects():
        return [pool.submit(paired_partition,str(source),str(target),ids,f'objects_{i}',threads) for i,ids in enumerate(groups) if ids]
    futures=submit_objects() if streamed else None
    from .overlap_encoding import observed_encoding
    overlap=os.environ.get('GENRECON_OVERLAP_ROOM_ENCODING','0')=='1'
    if overlap and not streamed:raise ValueError('Overlapping room encoding requires streamed observations and object workers')
    with observed_encoding(manifest()['cases'][0],source,a['method']!='direct',overlap) as wait_encode:
        if workers:
            if futures is None:futures=submit_objects()
            room=paired_partition(str(source),str(target),chunks,'room',threads,True,before_rebind=wait_encode) if chunks else None
            results=[f.result() for f in futures]
        else:
            results=[paired_partition(str(source),str(target),[r['sample_id'] for r in objects],'objects_serial',threads)] if objects else []
            room=paired_partition(str(source),str(target),chunks,'room',threads,True) if chunks else None
        if wait_encode is not None:wait_encode()
    bind(target,'coordinator',threads)
    from .texture_from_shape import TextureWorker
    verifier=TextureWorker.__new__(TextureWorker)
    verifier.reference=source;verifier.reference_case=source/'cases/scene'
    verifier.dest=target/'cases/scene';verifier.out=verifier.dest/'stages/configured'
    verifier.plan=plan;verifier.methods=selected_methods()
    verifier.smoke=False
    with timed('verify_fixed_shapes'):verifier.verify_reused_shapes()
    deliveries=[]
    defer_extra=os.environ.get('GENRECON_DEFER_EXTRA_DELIVERY','0')=='1'
    for cfg,root in [(a,source),(b,target)]:
        bind(root,'coordinator',threads)
        options=dict(subsets=('room','objects'),include_geometry=root==source) if defer_extra else None
        deliveries.append(finalize(root,cfg,write_ss=root==source,delivery_options=options))
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    from datetime import datetime,timezone
    required_complete=datetime.now(timezone.utc).isoformat()
    extras=[];extra_seconds=0.
    if defer_extra:
        from .delivery import assemble
        extra_start=time.perf_counter()
        for cfg,root in [(a,source),(b,target)]:
            bind(root,'coordinator',threads)
            with timed('extra_mesh_delivery'):
                if root==target:
                    extras.append(assemble(root,selected_methods(),cfg['stages'],subsets=('room','objects'),
                        include_texture=False,receipt='extra_geometry_complete.json'))
                extras.append(assemble(root,selected_methods(),cfg['stages'],subsets=('scene',),
                    receipt='extra_scene_complete.json'))
        extra_seconds=time.perf_counter()-extra_start
    report=dict(complete=True,elapsed_seconds=elapsed,setup_seconds=setup_seconds,initialization=initialization,
        initialization_plus_request_seconds=setup_seconds+(initialization['elapsed_seconds'] if initialization else 0)+elapsed,
        scope='Fresh SS and shape, both texture checkpoints, both requested SS methods, final meshes and fixed-shape verification',
        texture_checkpoints=[a['texture_checkpoint'],b['texture_checkpoint']],object_workers=results,room_worker=room,
        preparation_reused=True,ss_shape_recomputed=True,texture_predictions_recomputed=True,
        final_deliveries=deliveries,target_seconds=300,target_achieved=False,
        deferred_extra_delivery=defer_extra,required_delivery_complete_utc=required_complete,
        extra_deliveries=extras,extra_delivery_seconds=extra_seconds,
        elapsed_including_extra_delivery_seconds=time.perf_counter()-start,
        target_status='All-scene and result-equivalence audit still required')
    for root in [source,target]:
        write(root/'paired_inference.json',report)
        write(root/'infer_complete.json',dict(complete=True,elapsed_seconds=elapsed,scope=report['scope'],output=str(root/'cases/scene')))
        write(root/'attempt.json',dict(state='complete',elapsed_seconds=elapsed))
    write(source/'parallel_inference.json',report)
    write(target/'fixed_texture_benchmark.json',dict(report,scope='Integrated paired inference, not an additional standalone texture pass'))
    print('[PAIRED INFERENCE COMPLETE]',source,target,elapsed,flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('first',type=Path);p.add_argument('second',type=Path)
    p.add_argument('--additional-pair',type=Path,nargs=2,action='append',default=[],
                   help='Process another prepared scene using the same model workers')
    p.add_argument('--batch-report',type=Path)
    p.add_argument('--workers',type=int,default=2);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--preload',action='store_true');args=p.parse_args()
    assert 0<=args.workers<=4
    os.environ.update(GENRECON_FAST_INFERENCE='1',GENRECON_PERSIST_MODELS='1')
    from .common import read,write
    from .cli import resolve
    batch_started=time.perf_counter();batch=dict(complete=False,scenes=[])
    paths_list=[[args.first,args.second]]+args.additional_pair
    # A single executor survives between scenes. No predictions or scene
    # conditions are reused; only frozen model instances remain cached.
    pool_context=ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('spawn'),
                                    initializer=initialize_object_process) if args.workers else nullcontext(None)
    with pool_context as pool:
        for index,paths in enumerate(paths_list):
            setup_start=time.perf_counter();source=Path(resolve(paths[0])['output'])
            with ExitStack() as stack:
                lock=stack.enter_context((source/'pipeline.lock').open('a'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                a,b=setup(*paths);target=Path(b['output'])
                lock=stack.enter_context((target/'pipeline.lock').open('a'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                setup_seconds=time.perf_counter()-setup_start
                initialization=None
                try:
                    if args.preload and index==0:
                        initialization=initialize_pair(paths,pool,args.workers,args.threads)
                        for root in [source,target]:write(root/'initialization.json',initialization)
                        print('[PAIRED WORKERS INITIALIZED]',initialization['elapsed_seconds'],flush=True)
                    result=infer(a,b,pool,args.workers,args.threads,initialization,setup_seconds)
                    batch['scenes'].append(dict(scene=a['scene'],outputs=[str(source),str(target)],
                        request_seconds=result['elapsed_seconds'],setup_seconds=setup_seconds,
                        initialization_seconds=initialization['elapsed_seconds'] if initialization else 0,
                        existing_workers_reused=index>0,complete=True))
                    if args.batch_report:write(args.batch_report,batch)
                except BaseException as error:
                    for root in [source,target]:write(root/'attempt.json',dict(state='failed',error_type=type(error).__name__,error=str(error)))
                    raise
    batch.update(complete=True,elapsed_seconds=time.perf_counter()-batch_started)
    if args.batch_report:write(args.batch_report,batch)


def initialize_pair(paths,pool,workers,threads):
    started=time.perf_counter()
    shared=os.environ.get('GENRECON_SHARE_FLOW_WEIGHTS','0')=='1'
    producer=None;states=None
    if shared:
        producer=warm_pair(paths,'warmup_coordinator',threads)
        from .models import export_shared_flow_states
        states=export_shared_flow_states()
    if workers:
        with multiprocessing.get_context('spawn').Manager() as manager:
            barrier=manager.Barrier(workers)
            if shared:futures=[pool.submit(warm_shared_pair,paths,f'warmup_object_{i}',threads,barrier,states) for i in range(workers)]
            else:futures=[pool.submit(warm_pair,paths,f'warmup_object_{i}',threads,barrier) for i in range(workers)]
            try:
                records=[producer or warm_pair(paths,'warmup_coordinator',threads)]
                records += [f.result() for f in futures]
            except BaseException:barrier.abort();raise
    else:records=[producer or warm_pair(paths,'warmup_coordinator',threads)]
    assert len({r['pid'] for r in records})==workers+1
    return dict(complete=True,elapsed_seconds=time.perf_counter()-started,workers=records,
                shared_frozen_flow_weights=shared,shared_flow_families=len(states) if states else 0)


if __name__=='__main__':main()
