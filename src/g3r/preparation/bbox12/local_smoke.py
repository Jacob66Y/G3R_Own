"""Real-cache end-to-end validation in a NEW isolated work directory, CPU only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from g3r.preparation.bbox12.common import ROOT, read, lines, load_pt, fingerprint, sha, atomic_json
from g3r.preparation.bbox12.sample_reader import load_sample
from g3r.preparation.bbox12.worker import process_sample


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target-cache',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    a=p.parse_args()
    work=a.work.absolute()
    if work.exists():raise ValueError('Smoke work must be a new directory')
    work.mkdir(parents=True)
    torch.set_num_threads(1)
    control,output=work/'control',work/'cache'
    base=[sys.executable,'-u','-m','g3r.preparation.bbox12.launch','--target-cache',str(a.target_cache.absolute()),'--output',str(output)]
    def call(mode,*args,fail=False):
        command=base+[mode,'--control',str(control),*map(str,args)]
        result=subprocess.run(command,check=False)
        if (result.returncode!=0)!=fail:raise RuntimeError('Unexpected exit: '+str(command))
        if fail and mode=='finalize' and (output/'complete.json').exists():
            raise AssertionError('Failed finalization retained a stale completion marker')
    started=time.perf_counter()
    call('init','--target-cache',a.target_cache.absolute(),'--output',output,'--nodes','2')
    call('finalize',fail=True)  # Must not publish incomplete multi-node output.
    call('preflight','--node-rank','0')
    call('run','--node-rank','0','--workers','2')
    call('finalize',fail=True)
    call('run','--node-rank','1','--workers','2')
    call('finalize')
    complete=read(output/'complete.json')
    rows=[row for pool in ('trainval','test') for row in lines(output/'splits/mixed'/(pool+'.jsonl'))]
    before={r['geometry']:fingerprint(r['geometry']) for r in rows}
    call('run','--node-rank','0','--workers','2')
    call('run','--node-rank','1','--workers','2')
    call('finalize')
    if before!={r['geometry']:fingerprint(r['geometry']) for r in rows}:raise AssertionError('Resume rewrote geometry')
    if read(output/'complete.json')!=complete:raise AssertionError('Resume changed completion')
    sample_checks=0
    for row in rows:
        if row['pool']=='test':
            try:load_sample(row)
            except ValueError:pass
            else:raise AssertionError('Test row admitted without explicit opt-in')
        archive=load_pt(row['target'] if row['kind']=='chunk' else row['reused_base']['path'])
        z=archive['ss_latent'] if row['kind']=='chunk' else archive['targets']['ss_latent_unmasked']
        g=archive['global_features'] if row['kind']=='chunk' else archive['conditioning']['global_ss_condition_16_flat']
        for source in ('gt','arkit','vggt'):
            sample=load_sample(row,source,allow_test=row['pool']=='test')
            depth=load_pt(row['sources'][source])
            assert torch.equal(sample['x_0'],z.float())
            assert torch.equal(sample['cond_3D'],g.float())
            assert torch.equal(sample['bbox_tsdf'][12],depth['tsdf'].float())
            assert torch.equal(sample['bbox_tsdf'][13],depth['observation'].float())
            assert sample['bbox_tsdf'].shape==(14,64,64,64)
            sample_checks+=1
    # Corrupt only a file produced inside this smoke work, never an input/cache.
    contract=read(control/'contract.json')
    first_scene=rows[0]['scene_id']
    pair=next(lines(control/'jobs'/(first_scene+'.jsonl')))
    row=next(r for r in rows if r['sample_id']==pair['target']['sample_id'])
    geometry=Path(row['geometry']);data=geometry.read_bytes();stat=geometry.stat()
    try:
        geometry.write_bytes(b'corrupted local test geometry')
        try:process_sample(pair,contract)
        except ValueError:pass
        else:raise AssertionError('Corrupt geometry accepted on resume')
        call('finalize',fail=True)
    finally:
        geometry.write_bytes(data)
        os.utime(geometry,ns=(stat.st_atime_ns,stat.st_mtime_ns))
    call('finalize')
    report=dict(passed=True,samples=len(rows),source_sample_checks=sample_checks,
                counts=complete['counts'],two_node_partitions_tested=True,workers_per_node=2,
                exact_native64_depths=True,exact_targets_and_global_features=True,
                resume_without_rewrites=True,incomplete_and_corrupt_outputs_rejected=True,
                test_requires_explicit_opt_in=True,geometry_compressed_bytes=complete['geometry_compressed_bytes'],
                seconds=time.perf_counter()-started,work=str(work),
                scope='small real local cache; no full remote export or model training executed')
    atomic_json(work/'SMOKE_REPORT.json',report)
    print('[SMOKE PASSED]',json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
