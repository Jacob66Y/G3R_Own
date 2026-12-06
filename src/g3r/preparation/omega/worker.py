"""One process per GPU, one scene at a time; no DataLoader subprocess fan-out."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time
import traceback
import torch
from .common import *
from .targets import shared_and_ss,check_bbox,reused_shape,MissingShapeEncoder
from .icp import load_scene


def verify_receipt(path,c):
    receipt=read(path)
    if receipt['contract_hash']!=digest(c) or not receipt['complete']:raise ValueError('Wrong/incomplete receipt')
    for item in receipt['dependencies']+receipt['outputs']:check_stamp(item)
    return receipt


def verify_inputs(c):
    if sha(HERE/'SHA256SUMS')!=c['code_sha256']:raise ValueError('Preparation code changed')
    for group in ('dino','encoder'):
        for model in c['models'][group]:check_stamp(model['fingerprint'])
    check_stamp(c['models']['omega']['fingerprint'])
    check_stamp(c['omega_python_fingerprint'])
    for dependency in c['icp_index_dependencies']:check_stamp(dependency['fingerprint'])


def targets_for_scene(out,c,sid,models,audit=False):
    jobs=out/'jobs'/f'{sid}.json'
    if sha(jobs)!=c['jobs_sha256'][sid]:raise ValueError('Scene jobs changed')
    rows=read(jobs); results=[]; missing=[]; reused=0
    scene=out/'scenes'/sid; scene.mkdir(parents=True,exist_ok=True)
    for index,row in enumerate(rows):
        dest=scene/'samples'/row['sample_id']; receipt=dest/'receipt.json'
        if receipt.exists():
            record=verify_receipt(receipt,c)['record']; results.append(record)
            reused+=int(record['shape_target']['reused']); continue
        deps=[stamp(row['target_shared']),stamp(row['geometry']),stamp(row['image'])]
        matrix,ss=shared_and_ss(row); deps.append(ss['fingerprint'])
        check_bbox(row,matrix)
        shape,reasons=reused_shape(row,matrix,c)
        if shape:deps.append(shape['fingerprint']);reused+=1
        else:
            missing.append(dict(sample_id=row['sample_id'],kind=row['kind'],rejected=reasons))
            if audit or not c['allow_encode_missing']:continue
            print('[encode missing shape]',sid,row['sample_id'],flush=True)
            if models.get('encoder') is None:models['encoder']=MissingShapeEncoder(c)
            shape,extra=models['encoder'].encode(row,matrix,dest/'shape.pt');deps+=extra
        for dep in deps:check_stamp(dep)
        record=dict(schema=SCHEMA,**{k:row[k] for k in ('sample_id','scene_id','kind','split')},pool='trainval',
            bbox_path=str(existing(row['geometry'])),bbox_key='bbox12',bbox_fingerprint=stamp(row['geometry']),
            bbox_to_world=matrix.tolist(),image=str(existing(row['image'])),image_fingerprint=stamp(row['image']),
            ss_target=ss,shape_target=shape,scene_features=str(scene/'features.pt'))
        results.append(record)
        if not audit:
            atomic_json(receipt,dict(complete=True,contract_hash=digest(c),record=record,
                dependencies=deps,outputs=[shape['fingerprint']] if not shape['reused'] else []))
        if index%25==0:print('[targets]',sid,index+1,'/',len(rows),'shape reused',reused,'missing',len(missing),flush=True)
    report=dict(scene_id=sid,contract_hash=digest(c),samples=len(rows),shape_reused=reused,
                shape_missing=len(missing),missing=missing,checked_unix=time.time())
    atomic_json(out/'audits'/f'{sid}.json',report)
    if not audit and len(results)!=len(rows):
        raise RuntimeError(f'{sid}: {len(missing)} shape targets unavailable/incompatible; see audits/{sid}.json. '
                           'Reuse-only plan did not run an encoder. A plan initialized with --encode-missing may fill these targets.')
    return results


def process_scene(out,c,sid,models,audit=False):
    receipt=out/'receipts'/f'{sid}.json'
    if receipt.exists() and not audit:
        r=verify_receipt(receipt,c)
        if sha(r['manifest'])!=r['manifest_sha256']:raise ValueError('Scene manifest changed')
        print('[resume scene]',sid,flush=True);return
    with lock(out/'scenes'/sid/'writer.lock.d'):
        icp_entry=out/'icp_inputs'/f'{sid}.json'
        if sha(icp_entry)!=c['icp_jobs_sha256'][sid]:raise ValueError('Changed ICP input assignment')
        sidecar=load_scene(c,sid,read(icp_entry),verify_rgb=True)
        if not sidecar['eligible'].any():raise ValueError('No eligible ICP camera views: '+sid)
        print('[ICP cameras]',sid,'views',len(sidecar['frame_ids']),'eligible',int(sidecar['eligible'].sum()),
              'selection',sidecar['selection'],flush=True)
        records=targets_for_scene(out,c,sid,models,audit)
        if audit:print('[audit complete]',sid,read(out/'audits'/f'{sid}.json')['shape_missing'],'missing shape targets',flush=True);return
        feature_receipt=out/'scenes'/sid/'features.receipt.json'
        if feature_receipt.exists():
            fr=verify_receipt(feature_receipt,c)
            print('[resume features]',sid,flush=True)
        else:
            from .features import Extractor,scene_images
            directory=out/'scenes'/sid
            with tempfile.TemporaryDirectory(prefix='image_selection_',dir=directory) as scratch:
                images,metadata=scene_images(sid,c['clean_root'],Path(scratch),sidecar)
                if models.get('extractor') is None:models['extractor']=Extractor(c['omega_checkpoint'],c['dino_root'],c['omega_python'])
                features=models['extractor'](images,metadata)
            features.update(schema=SCHEMA,scene_id=sid,contract_hash=digest(c))
            for dep in metadata['dependencies']:check_stamp(dep)
            path=directory/'features.pt'
            atomic_pt(path,features)
            fr=dict(complete=True,contract_hash=digest(c),dependencies=metadata['dependencies'],outputs=[stamp(path)],
                    sha256=sha(path),views=len(images),omega_alignment=features['omega_alignment'])
            atomic_json(feature_receipt,fr)
            print('[features saved]',sid,'camera alignment',fr['omega_alignment'],flush=True)
            del images,features
        manifest=out/'scenes'/sid/'manifest.jsonl'
        atomic_bytes(manifest,(''.join(json.dumps(r,sort_keys=True)+'\n' for r in records)).encode())
        dependencies=[stamp(out/'jobs'/f'{sid}.json'),stamp(icp_entry),stamp(feature_receipt)]+fr['dependencies']
        dependencies.extend(stamp(out/'scenes'/sid/'samples'/r['sample_id']/'receipt.json') for r in records)
        atomic_json(receipt,dict(complete=True,contract_hash=digest(c),dependencies=dependencies,
            outputs=[stamp(manifest)]+fr['outputs'],manifest=str(manifest),manifest_sha256=sha(manifest)))
        (out/'errors'/f'{sid}.json').unlink(missing_ok=True)
        print('[scene complete]',sid,len(records),'SS + shape samples',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--jobs',required=True)
    p.add_argument('--audit',action='store_true');p.add_argument('--worker',required=True);a=p.parse_args()
    out=write_path(a.output);c=read(out/'contract.json'); verify_inputs(c)
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False
    models={}
    for sid in read(a.jobs):
        atomic_json(out/'status'/f'{a.worker}.json',dict(scene=sid,state='running',time=time.time()))
        try:process_scene(out,c,sid,models,a.audit)
        except Exception:
            atomic_json(out/'errors'/f'{sid}.json',dict(traceback=traceback.format_exc(),time=time.time()))
            raise
    atomic_json(out/'status'/f'{a.worker}.json',dict(state='complete',time=time.time()))


if __name__=='__main__':main()
