"""Candidate: batch a bounded group of objects before its paired texture pass.

Scientific settings and per-object noise seeds are unchanged. Opt-in via
GENRECON_OBJECT_GROUP_SIZE; the default dispatcher still uses one object.
"""
import os
from pathlib import Path
import time


def run(source, target, sample_ids, tag, threads, group_size):
    if group_size not in (2, 4):
        raise ValueError('Grouped object candidate supports groups of 2 or 4')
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
    first_seconds=second_seconds=0.;last_first=None
    try:
        for start_row in range(0,len(rows),group_size):
            selected=rows[start_row:start_row+group_size]
            ids=[r['sample_id'] for r in selected]
            bind(source,tag,threads);begin=time.perf_counter()
            with timed('partition_ss',partition=tag,samples=ids):
                ss.main(source_case,rows_override=selected,finalize=False)
            with timed('partition_shape_texture',partition=tag,samples=ids):
                first.plan=dict(plan,rows=selected);first.objects()
                first.finish_exports()
            first_seconds+=time.perf_counter()-begin;last_first=time.perf_counter()-start
            validate_reference_partition(Path(source),ids,selected_methods())
            bind(target,tag,threads);begin=time.perf_counter()
            if second is None:
                second=TextureWorker(manifest()['cases'][0],'configured',completed_reference_samples=ids)
                if os.environ.get('GENRECON_SHARE_DENSE_CONDITIONS','0')=='1':
                    from g3r.conditions.shared import share
                    write(Path(target)/'condition_reuse'/(tag+'.json'),share(second,first.dense_condition_cache,first.dest))
            with timed('partition_second_texture',partition=tag,samples=ids):
                second.plan=dict(plan,rows=selected);second.objects()
                second.finish_exports()
            second_seconds+=time.perf_counter()-begin;completed.extend(ids)
        bind(target,tag,threads)
    finally:
        first.finish_exports(close=True)
        if second is not None:second.finish_exports(close=True)
    torch.cuda.synchronize()
    first_report=dict(complete=True,tag=tag,samples=completed,elapsed_seconds=last_first,
        timing_scope='Through last first-family group including prior second-family work',
        first_family_seconds_sum=first_seconds)
    result=dict(complete=True,first=first_report,elapsed_seconds=time.perf_counter()-start,
        interleaved_objects=True,object_group_size=group_size,second_family_seconds_sum=second_seconds,
        max_allocated_bytes=torch.cuda.max_memory_allocated(),max_reserved_bytes=torch.cuda.max_memory_reserved())
    write(Path(source)/'worker_partitions'/(tag+'.json'),first_report)
    write(Path(target)/'worker_pairs'/(tag+'.json'),result)
    return result
