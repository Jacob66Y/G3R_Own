"""Run each object's full paired pipeline while other workers use the GPU.

Frozen models and image fields stay resident. Each second texture waits for
that object's completed first-family dependencies; all objects are retained.
"""
import time
import os
from pathlib import Path


def run(source,target,sample_ids,tag,threads):
    from .fast_pipeline import bind
    bind(source,tag,threads)
    import torch
    from .common import read,write,manifest,selected_methods,timed
    from . import ss
    from .stages import Worker
    from .texture_from_shape import TextureWorker,validate_reference_partition
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    source_case=manifest()['cases'][0];plan=read(Path(source)/'cases/scene/plan.json')
    wanted=set(sample_ids);rows=[r for r in plan['rows'] if r['sample_id'] in wanted]
    assert len(rows)==len(sample_ids) and all(r['kind']=='object' for r in rows)
    first=Worker(source_case,'configured');second=None;completed=[]
    first_family_seconds=0.;second_family_seconds=0.;last_first_done=None
    try:
        for row in rows:
            bind(source,tag,threads);begin=time.perf_counter()
            with timed('partition_ss',partition=tag,sample=row['sample_id']):
                ss.main(source_case,rows_override=[row],finalize=False)
            with timed('partition_shape_texture',partition=tag,sample=row['sample_id']):
                first.plan=dict(plan,rows=[row]);first.objects()
                first.finish_exports()
            first_family_seconds+=time.perf_counter()-begin
            last_first_done=time.perf_counter()-start
            validate_reference_partition(Path(source),[row['sample_id']],selected_methods())
            bind(target,tag,threads);begin=time.perf_counter()
            if second is None:
                second=TextureWorker(manifest()['cases'][0],'configured',completed_reference_samples=[row['sample_id']])
                if os.environ.get('GENRECON_SHARE_DENSE_CONDITIONS','0')=='1':
                    from g3r.conditions.shared import share
                    write(Path(target)/'condition_reuse'/(tag+'.json'),share(second,first.dense_condition_cache,first.dest))
            with timed('partition_second_texture',partition=tag,sample=row['sample_id']):
                second.plan=dict(plan,rows=[row]);second.objects()
            second_family_seconds+=time.perf_counter()-begin
            completed.append(row['sample_id'])
        bind(target,tag,threads)
        if second is not None:second.finish_exports(close=True)
    finally:
        first.finish_exports(close=True)
        if second is not None:second.finish_exports(close=True)
    torch.cuda.synchronize()
    first_report=dict(complete=True,tag=tag,samples=completed,elapsed_seconds=last_first_done,
                      timing_scope='Elapsed through last released output, including prior interleaved trained work',
                      first_family_seconds_sum=first_family_seconds)
    result=dict(complete=True,first=first_report,elapsed_seconds=time.perf_counter()-start,
                interleaved_objects=True,second_family_seconds_sum=second_family_seconds,
                max_allocated_bytes=torch.cuda.max_memory_allocated(),max_reserved_bytes=torch.cuda.max_memory_reserved())
    write(Path(source)/'worker_partitions'/(tag+'.json'),first_report)
    write(Path(target)/'worker_pairs'/(tag+'.json'),result)
    return result
