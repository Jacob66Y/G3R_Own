import contextlib
import csv
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
from PIL import Image
from .geometry import load_parts, crop, aabb_matrix, voxel_clip, SceneCropper
from .metrics import geometry, image_sums, pooled, modality_images


def read(path):
    if os.environ.get('REVIEW54_AOSS_ONLY')=='1':
        from g3r.storage.references import resolve
        path=resolve(path)
    from g3r.inference.settings import read_config
    return read_config(path)


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n'); tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()


class Timer:
    def __init__(self, out, cuda):
        self.out=out; self.cuda=cuda
        self.rows=read(out/'timings.json') if (out/'timings.json').exists() else []
    def sync(self):
        if self.cuda:
            import torch
            torch.cuda.synchronize()
    @contextlib.contextmanager
    def stage(self, name):
        self.sync(); start=time.perf_counter(); status='failed'
        try:
            yield
            self.sync(); status='complete'
        finally:
            self.rows.append(dict(stage=name,seconds=time.perf_counter()-start,status=status))
            write(self.out/'timings.json',self.rows)
            with (self.out/'timings.csv').open('w') as f:
                writer=csv.DictWriter(f,fieldnames=['stage','seconds','status']);writer.writeheader();writer.writerows(self.rows)


def resolve(config_path):
    config_path=Path(config_path).resolve(); cfg=read(config_path); base=config_path.parent
    def path(p): return str((base/Path(p)).resolve())
    def part(x):
        result=dict(x,path=path(x['path'])) if isinstance(x,dict) else dict(path=path(x))
        if result.get('face_indices'): result['face_indices']=path(result['face_indices'])
        return result
    cfg['output']=path(cfg['output'])
    for scope in ['gt']+['method:'+x['name'] for x in cfg['methods']]:
        item=cfg['gt'] if scope=='gt' else next(x for x in cfg['methods'] if 'method:'+x['name']==scope)
        for key in ('room_parts','object_parts','structure_parts'):
            if key in item:
                item[key]=[part(x) for x in item[key]]
    for method in cfg['methods']:
        if 'object_meshes' in method:
            method['object_meshes']={str(k):[part(x) for x in v] for k,v in method['object_meshes'].items()}
    for obj in cfg['gt'].get('objects',[]):
        obj['parts']=[part(x) for x in obj.get('parts',[])]
    for c in cfg.get('cameras',[]):
        if c.get('valid_mask'): c['valid_mask']=path(c['valid_mask'])
    if cfg.get('envelope',{}).get('path'): cfg['envelope']['path']=path(cfg['envelope']['path'])
    cfg.setdefault('samples',200000);cfg.setdefault('seed',19);cfg.setdefault('scopes',['room','object_scene'])
    cfg.setdefault('evaluate_2d',True);cfg.setdefault('perceptual',True)
    cfg.setdefault('resolution',[876,584] if cfg['dataset']=='scannetpp' else [512,512])
    cfg.setdefault('depth_range_m',[0.,10.]);cfg.setdefault('near_m',.01);cfg.setdefault('far_m',100.)
    cfg.setdefault('object_bbox_scale',1.1)
    local_paths=json.loads(os.environ.get('G3R_PATHS_JSON','{}'))
    cfg.setdefault('weights',dict(alexnet=local_paths.get('eval_alexnet','/configure/eval_alexnet'),
                                clip=local_paths.get('eval_clip','/configure/eval_clip')))
    cfg['weights']={k:path(v) for k,v in cfg['weights'].items()}
    return cfg


def uses_2d(cfg):
    return cfg['evaluate_2d'] and bool(set(cfg['scopes']) & {'room','object_scene'})


def validate(cfg):
    import re
    if cfg['dataset'] not in ('sage10k','scannetpp','sccream','3dfront','custom'): raise ValueError('Unknown dataset')
    if 'object' in cfg['scopes']:
        raise ValueError('Legacy object scope used structural exclusion. Choose object_scene (both scene crops) or object_mesh (separate meshes, 3D only), and a new output directory.')
    if set(cfg['scopes'])-{'room','object_scene','object_mesh'} or not cfg['scopes'] or len(set(cfg['scopes']))!=len(cfg['scopes']):
        raise ValueError('Choose distinct room, object_scene and/or object_mesh scopes')
    if 'structural_mask' in cfg:
        raise ValueError('structural_mask is obsolete: object_scene retains all scene content; remove this setting')
    if not isinstance(cfg['samples'],int) or cfg['samples']<=0: raise ValueError('samples must be a positive integer')
    if cfg['object_bbox_scale'] != 1.1: raise ValueError('Fixed object protocol uses 1.1 times full GT bbox side lengths')
    if not cfg.get('coverage'): raise ValueError('Declare coverage, e.g. full_scene or partial_scene_smoke')
    ids=[x['name'] for x in cfg['methods']]
    if len(ids)!=len(set(ids)) or not ids: raise ValueError('Method names must be unique and nonempty')
    if set(cfg['scopes']) & {'room','object_scene'} and any('room_parts' not in method for method in cfg['methods']):
        raise ValueError('Declare room_parts for every scene method; [] explicitly represents an empty scene')
    object_ids=[str(x['id']) for x in cfg['gt'].get('objects',[])]
    if len(object_ids)!=len(set(object_ids)): raise ValueError('Duplicate GT object IDs')
    if any(not re.fullmatch(r'[a-zA-Z0-9_.-]+',x) or x in ('.','..') for x in ids+object_ids): raise ValueError('Unsafe output identifier')
    if 'room' in cfg['scopes']:
        if not cfg['gt'].get('room_parts'): raise ValueError('GT room meshes are required')
        env=cfg.get('envelope',{})
        if env.get('type') not in ('gt_aabb','voxel'): raise ValueError('Declare GT AABB or scanner voxel observation envelope')
        if cfg['dataset']=='scannetpp' and env['type']!='voxel':
            raise ValueError('ScanNet++ requires the full-scanner 1.1 cm / 15 cm envelope')
        if env['type']=='gt_aabb' and env.get('scale',1.2)!=1.2: raise ValueError('Fixed synthetic AABB side scale is 1.2')
        if env['type']=='voxel':
            data=np.load(env['path'])
            if not np.isclose(float(data['voxel_m']),.011) or not np.isclose(float(data['dilation_m']),.15):
                raise ValueError('Expected 1.1 cm scanner occupancy dilated 15 cm')
    if set(cfg['scopes']) & {'object_scene','object_mesh'}:
        if not cfg['gt'].get('objects'): raise ValueError('Provide every GT instance, including undetected objects')
    if 'object_mesh' in cfg['scopes']:
        if any(not obj.get('parts') for obj in cfg['gt']['objects']):
            raise ValueError('object_mesh requires isolated GT object parts for every instance')
        for method in cfg['methods']:
            mapping=method.get('object_meshes')
            if not isinstance(mapping,dict) or set(mapping)!=set(object_ids):
                raise ValueError('object_meshes must explicitly map every GT object ID to its generated mesh parts; [] means missing. No unknown IDs allowed.')
            if any(not isinstance(parts,list) for parts in mapping.values()):
                raise ValueError('Each object_meshes value must be a list of mesh parts')
    if 'object_scene' in cfg['scopes']:
        if not cfg['gt'].get('room_parts'): raise ValueError('object_scene requires the complete GT scene in gt.room_parts')
        for obj in cfg['gt']['objects']:
            m=np.asarray(obj['bbox_to_world'],float)
            if m.shape!=(4,4) or not np.isfinite(m).all() or not np.allclose(m[3],[0,0,0,1]): raise ValueError('Invalid GT OBB transform')
            axes=m[:3,:3];lengths=np.linalg.norm(axes,axis=0)
            if (lengths<=0).any(): raise ValueError('GT OBB side lengths must be positive')
            unit=axes/lengths
            if not np.allclose(unit.T@unit,np.eye(3),atol=1e-5): raise ValueError('Invalid GT OBB axes')
    if uses_2d(cfg):
        if not cfg.get('cameras'): raise ValueError('2D evaluation requires held-out calibrated cameras')
        if len(cfg['resolution'])!=2 or min(cfg['resolution'])<64 or cfg['depth_range_m'][1]<=cfg['depth_range_m'][0]: raise ValueError('Invalid rendering dimensions/range')
        if not 0<cfg['near_m']<cfg['far_m']: raise ValueError('Expected 0 < near_m < far_m')
        camera_ids=[str(c['id']) for c in cfg['cameras']]
        if len(camera_ids)!=len(set(camera_ids)): raise ValueError('Duplicate evaluation camera IDs')
        for c in cfg['cameras']:
            if not re.fullmatch(r'[a-zA-Z0-9_.-]+',str(c['id'])) or str(c['id']) in ('.','..'): raise ValueError('Unsafe camera ID')
            e=np.asarray(c['world_to_camera']);k=np.asarray(c['intrinsics_rgb_pixels'])
            if e.shape!=(4,4) or k.shape!=(3,3) or not np.isfinite(e).all() or not np.isfinite(k).all(): raise ValueError('Invalid camera')
            if not np.allclose(e[:3,:3].T@e[:3,:3],np.eye(3),atol=1e-4): raise ValueError('Camera rotation must be rigid')
        for method in cfg['methods']:
            if 'conditioning_camera_ids' not in method: raise ValueError('Declare all conditioning camera IDs for held-out validation')
            overlap=set(map(str,method['conditioning_camera_ids'])) & set(camera_ids)
            if overlap: raise ValueError(f"Evaluation views also used for inference in {method['name']}: {overlap}")


def inputs(cfg):
    paths=[]
    for item in [cfg['gt']]+cfg['methods']:
        for key in ('room_parts','object_parts','structure_parts'):
            paths += [x['path'] for x in item.get(key,[])]
            paths += [x['face_indices'] for x in item.get(key,[]) if x.get('face_indices')]
    for method in cfg['methods']:
        for parts in method.get('object_meshes',{}).values():
            paths += [x['path'] for x in parts]
            paths += [x['face_indices'] for x in parts if x.get('face_indices')]
    for obj in cfg['gt'].get('objects',[]):
        paths += [x['path'] for x in obj['parts']]
        paths += [x['face_indices'] for x in obj['parts'] if x.get('face_indices')]
    paths += [c['valid_mask'] for c in cfg.get('cameras',[]) if c.get('valid_mask')]
    if cfg.get('envelope',{}).get('path'): paths.append(cfg['envelope']['path'])
    if uses_2d(cfg) and cfg['perceptual']:
        import importlib.util
        package=Path(importlib.util.find_spec('lpips').origin).parent
        paths.append(str(package/'weights/v0.1/alex.pth'))
        paths.append(cfg['weights']['alexnet'])
        paths += [str(p) for p in Path(cfg['weights']['clip']).glob('*') if p.is_file() and p.suffix in ('.json','.bin','.safetensors')]
    if Path('/mnt/aoss/GenRecon.pdf').is_file(): paths.append('/mnt/aoss/GenRecon.pdf')
    return sorted(set(paths))


def aggregate(rows):
    """Macro targets for 3D, pooled frame-pixels for 2D, macro valid views for perceptual."""
    output=[]
    for method,scope in sorted({(r['method'],r['scope']) for r in rows}):
        group=[r for r in rows if r['method']==method and r['scope']==scope]
        entry=dict(method=method,scope=scope,targets=len(group),empty_predictions=sum(r['geometry']['prediction_samples']==0 for r in group))
        for key in ('cd_m','precision_10cm','recall_10cm','fscore_10cm_paper_mean','f1_10cm','normal_consistency_20cm'):
            vals=[r['geometry'][key] for r in group]
            entry[key]=float(np.mean(vals)) if all(v is not None for v in vals) else None
        entry['cd_status']='infinite_due_to_empty_predictions' if entry['cd_m'] is None else 'finite'
        views=[v for r in group for v in r.get('views',[])]
        if views:
            entry.update(pooled([v['sums'] for v in views]))
            entry['valid_views']=sum(v['sums']['gt_pixels']>0 for v in views)
            for modality in ('depth','normal'):
                for metric in ('lpips','clip_cosine'):
                    vals=[v[modality][metric] for v in views if modality in v]
                    entry[modality+'_'+metric]=float(np.mean(vals)) if vals else None
        output.append(entry)
    return output


def run(config_path):
    cfg=resolve(config_path);validate(cfg)
    out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True)
    timer=Timer(out,uses_2d(cfg))
    with timer.stage('provenance'):
        hashes={p:sha(p) for p in inputs(cfg)}
        hashes.update({str(p):sha(p) for p in Path(__file__).parent.glob('*.py')})
        external=Path(__file__).parents[1]/'sage_preparation_v7_geometry.py';hashes[str(external)]=sha(external)
        fingerprint=hashlib.sha256(json.dumps(dict(config=cfg,hashes=hashes),sort_keys=True).encode()).hexdigest()
        if (out/'provenance.json').exists() and read(out/'provenance.json')['fingerprint']!=fingerprint:
            raise ValueError('Inputs/code/config changed; choose a new output directory to avoid mixing results')
        write(out/'resolved_config.json',cfg)
        write(out/'provenance.json',dict(fingerprint=fingerprint,sha256=hashes,paper='/mnt/aoss/GenRecon.pdf',protocol='appendix_b_object_modes_v2'))
    render=perceptual=None
    if uses_2d(cfg):
        with timer.stage('load_renderer_and_metric_models'):
            import torch
            from .render import Renderer,Perceptual
            render=Renderer()
            if cfg['perceptual']: perceptual=Perceptual(cfg['weights']['alexnet'],cfg['weights']['clip'])
            write(out/'hardware.json',dict(device=torch.cuda.get_device_name(0),visible_devices=torch.cuda.device_count()))
    with timer.stage('load_GT'):
        gtroom=load_parts(cfg['gt']['room_parts']) if set(cfg['scopes']) & {'room','object_scene'} else None
        targets=[]
        if 'room' in cfg['scopes']: targets.append(('room','room',None,gtroom,None))
        if 'object_scene' in cfg['scopes']:
            gt_cropper=SceneCropper(gtroom)
            for obj in cfg['gt']['objects']:
                mesh,audit=gt_cropper.crop(obj['bbox_to_world'],1.1)
                targets.append(('object_scene',str(obj['id']),obj,mesh,audit))
            del gt_cropper
        if 'object_mesh' in cfg['scopes']:
            targets += [('object_mesh',str(obj['id']),obj,load_parts(obj['parts']),
                         dict(protocol='complete_isolated_GT_object_no_crop')) for obj in cfg['gt']['objects']]
        for scope,identity,obj,mesh,audit in targets:
            if not len(mesh.faces): raise ValueError(f'Empty GT target: {scope}/{identity}')
            gtfolder=out/'GT'/scope/identity;gtfolder.mkdir(parents=True,exist_ok=True)
            if not (gtfolder/'evaluated_GT.ply').exists(): mesh.export(gtfolder/'evaluated_GT.ply')
    rows=[]
    for method in cfg['methods']:
        name=method['name']
        with timer.stage(name+'/load_prediction'):
            room=load_parts(method.get('room_parts',[])) if set(cfg['scopes']) & {'room','object_scene'} else None
            cropper=SceneCropper(room) if 'object_scene' in cfg['scopes'] else None
        for target_index,(scope,identity,obj,gtmesh,gt_audit) in enumerate(targets):
            folder=out/name/scope/identity;folder.mkdir(parents=True,exist_ok=True)
            cached=folder/'metrics.json'
            if cached.exists(): rows.append(read(cached));continue
            print(f'EVALUATE {name} {scope} {identity}',flush=True)
            with timer.stage(f'{name}/{scope}/{identity}/crop_and_geometry'):
                if scope=='object_scene':
                    pred,audit=cropper.crop(obj['bbox_to_world'],1.1)
                    audit['protocol']='all_scene_content_in_1.1x_GT_OBB';pred3d=pred
                elif scope=='object_mesh':
                    pred=load_parts(method['object_meshes'][identity]);pred3d=pred
                    audit=dict(protocol='separately_generated_object_no_crop',
                               mapped_GT_id=identity, parts=method['object_meshes'][identity])
                else:
                    pred=room;env=cfg['envelope']
                    if env['type']=='gt_aabb': pred3d,audit=crop(pred,aabb_matrix(gtmesh.bounds,1.2))
                    else: pred3d,audit=voxel_clip(pred,env['path'])
                scores=geometry(pred3d,gtmesh,cfg['samples'],cfg['seed']+target_index*2)
                # Crop exports are geometry only; image metrics use depth/normals.
                pred3d.export(folder/'evaluated_prediction.ply')
                record=dict(method=name,scope=scope,target=identity,geometry=scores,crop_audit=audit,gt_audit=gt_audit,views=[],coverage=cfg['coverage'],
                            metrics_2d_enabled=bool(render and scope!='object_mesh'))
            if render and scope!='object_mesh':
                with timer.stage(f'{name}/{scope}/{identity}/render_and_2d'):
                    for camera in cfg['cameras']:
                        cid=str(camera['id']);gtfolder=out/'GT'/scope/identity;gtfolder.mkdir(parents=True,exist_ok=True)
                        gtfile=gtfolder/(cid+'.npz')
                        if gtfile.exists():
                            with np.load(gtfile) as arrays: gt={k:arrays[k] for k in ('depth','normal')}
                        else:
                            gt=render(gtmesh,camera,cfg['resolution'],cfg['near_m'],cfg['far_m'])
                            np.savez_compressed(gtfile,**gt)
                        prediction=render(pred,camera,cfg['resolution'],cfg['near_m'],cfg['far_m'])
                        mask=gt['depth']>0
                        if camera.get('valid_mask'):
                            supplied=Image.open(camera['valid_mask']).convert('L').resize(tuple(cfg['resolution']),Image.Resampling.NEAREST)
                            mask &= np.asarray(supplied)>0
                        sums=image_sums(prediction,gt,mask)
                        view=dict(id=cid,sums=sums,metrics=pooled([sums]),status='valid' if sums['gt_pixels'] else 'no_GT_pixels')
                        pairs=modality_images(prediction,gt,mask,cfg['depth_range_m'])
                        for modality,(p,g) in pairs.items():
                            Image.fromarray(p).save(folder/(cid+'_'+modality+'.png'))
                            Image.fromarray(g).save(gtfolder/(cid+'_'+modality+'.png'))
                            if sums['gt_pixels'] and perceptual: view[modality]=perceptual(p,g)
                        np.savez_compressed(folder/(cid+'.npz'),**prediction,gt_valid_mask=mask)
                        record['views'].append(view)
                    record['image_metrics']=pooled([v['sums'] for v in record['views']])
            write(cached,record);rows.append(record)
        del cropper,room
    report=dict(protocol='appendix_b_object_modes_v2',scene=cfg['scene'],dataset=cfg['dataset'],coverage=cfg['coverage'],
                summary=aggregate(rows),targets=rows,
                notes=['object_scene: both complete scenes cropped to the same 1.1x GT box; all content retained.',
                       'object_mesh: explicit GT-instance mapping, complete separate object meshes, 3D metrics only.',
                       'LPIPS/CLIP compare depth and normal images, not RGB texture.',
                       'Paper F-score is arithmetic mean of precision/recall as written; harmonic F1 also reported.',
                       'Empty predictions retain zero completeness/F scores; CD is null with infinite status.',
                       'Pixel metrics pool valid intersections; perceptual metrics average GT-valid views.',
                       'No ICP, per-method rescaling, or prediction-dependent view selection.'])
    write(out/'report.json',report)
    columns=sorted(set(k for row in report['summary'] for k in row))
    with (out/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(report['summary'])
    lines=[f"# Evaluation: {cfg['scene']}",f"\nCoverage: **{cfg['coverage']}**. See protocol and resolved configuration.\n",
           '| Method | Scope | Targets | Empty | CD (m) | Paper score @10cm | F1 @10cm | NC @20cm | Completeness |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(v): return 'n/a' if v is None else f'{v:.5f}'
    for r in report['summary']:
        lines.append(f"| {r['method']} | {r['scope']} | {r['targets']} | {r['empty_predictions']} | "+' | '.join(fmt(r.get(k)) for k in ['cd_m','fscore_10cm_paper_mean','f1_10cm','normal_consistency_20cm','completeness'])+' |')
    if uses_2d(cfg):
        lines += ['\n2D depth and normal metrics (pooled valid pixels):\n',
                  '| Method | Scope | Depth MAE (m) | Depth RMSE (m) | AbsRel | SqRel (m) | Normal error (deg) | Completeness |',
                  '|---|---|---:|---:|---:|---:|---:|---:|']
        for r in report['summary']:
            if r['scope']=='object_mesh': continue
            lines.append(f"| {r['method']} | {r['scope']} | "+' | '.join(
                'undefined' if r.get(k) is None else f'{r[k]:.5f}' for k in
                ['depth_mae_m','depth_rmse_m','depth_absrel','depth_sqrel_m','normal_error_deg','completeness'])+' |')
        if cfg['perceptual']:
            lines += ['\nPerceptual metrics on depth/normal images, **not RGB textures**:\n',
                      '| Method | Scope | Depth LPIPS | Normal LPIPS | Depth CLIP cosine | Normal CLIP cosine |',
                      '|---|---|---:|---:|---:|---:|']
            for r in report['summary']:
                if r['scope']=='object_mesh': continue
                lines.append(f"| {r['method']} | {r['scope']} | "+' | '.join(
                    'undefined' if r.get(k) is None else f'{r[k]:.5f}' for k in
                    ['depth_lpips','normal_lpips','depth_clip_cosine','normal_clip_cosine'])+' |')
    else:
        lines += ['\n2D metrics were explicitly disabled for this run: '+cfg.get('image_metrics_reason','object_mesh is 3D-only' if cfg['scopes']==['object_mesh'] else 'evaluate_2d=false')+'.']
    if 'object_mesh' in cfg['scopes']:
        lines += ['\n`object_mesh` intentionally computes 3D metrics only, without scene cropping or alignment.']
    lines += ['\nAll metrics: `comparison.csv`. Per-view/per-object results: `report.json`.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    write(out/'complete.json',dict(complete=True,fingerprint=fingerprint,targets=len(rows),report=str(out/'report.json')))
    print(out/'REPORT.md',flush=True)
    return report
