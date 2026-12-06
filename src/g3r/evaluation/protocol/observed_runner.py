"""Versioned evaluation: scene-rigid ICP, input visibility and object context."""
import csv
import gc
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from . import runner as legacy
from .geometry import load_parts, SceneCropper
from .metrics import image_sums, pooled, modality_images
from .observed import InputVisibility, sample_visible, rigid_icp, visible_render_mesh, context_mask, masked_render

PROTOCOL='input_visible_scene_rigid_v3'


def resolve(path):
    cfg=legacy.resolve(path);base=Path(path).resolve().parent
    cfg.setdefault('visibility',{})
    for k,v in dict(tolerance_m=.01,render_width=640,max_edge_m=.02,boundary_m=.005).items():cfg['visibility'].setdefault(k,v)
    for method in cfg['methods']:
        method.setdefault('post_icp',True)
        for c in method.get('input_cameras',[]):
            for key in ['valid_mask','mask']:
                if c.get(key):c[key]=str((base/c[key]).resolve())
    return cfg


def validate(cfg):
    legacy.validate(cfg)
    if not cfg['gt'].get('room_parts'):raise ValueError('Full GT scene is required even for object-only visibility and scene ICP')
    v=cfg['visibility']
    if not 0<=v['tolerance_m']<=.05 or not 0<v['boundary_m']<=v['max_edge_m']<=.1 or not 64<=v['render_width']<=4096:
        raise ValueError('Invalid visibility raster/tolerance/boundary settings')
    for m in cfg['methods']:
        if not m.get('input_cameras'):raise ValueError('Provide actual selected input_cameras for '+m['name'])
        if m['post_icp'] and not m.get('room_parts'):raise ValueError('Scene ICP requires the method full scene; do not fit objects independently')
        ids=[str(c['id']) for c in m['input_cameras']]
        if len(ids)!=len(set(ids)):raise ValueError('Duplicate input camera IDs')
        for c in m['input_cameras']:
            k=np.asarray(c['intrinsics_rgb_pixels']);e=np.asarray(c['world_to_camera'])
            if k.shape!=(3,3) or e.shape!=(4,4) or not np.isfinite(k).all() or not np.isfinite(e).all():raise ValueError('Invalid input calibration')
            if c['width']<=0 or c['height']<=0 or not np.allclose(e[:3,:3].T@e[:3,:3],np.eye(3),atol=1e-4):raise ValueError('Input camera must be calibrated and rigid')
            for key in ['mask','valid_mask']:
                if c.get(key) and not Path(c[key]).is_file():raise FileNotFoundError(c[key])
        if 'object_mesh' in cfg['scopes']:
            assigned={}
            for identity,parts in m['object_meshes'].items():
                for part in parts:
                    signature=json.dumps(part,sort_keys=True)
                    if signature in assigned:
                        raise ValueError(f'Identical predicted object part assigned twice: {assigned[signature]} and {identity}')
                    assigned[signature]=identity


def envelope_filter(cfg, gt):
    env=cfg['envelope']
    if env['type']=='gt_aabb':
        lo,hi=gt.bounds;mid=(lo+hi)/2;radius=(hi-lo)*1.2/2
        return lambda p:((p>=mid-radius)&(p<=mid+radius)).all(1)
    with np.load(env['path']) as a:mask=a['mask'];origin=a['origin'];voxel=float(a['voxel_m'])
    shape=np.array(mask.shape)
    def allowed(p):
        c=np.floor((p-origin)/voxel).astype(np.int64);ok=((c>=0)&(c<shape)).all(1);ids=np.flatnonzero(ok)
        ok[ids]&=mask[tuple(c[ids].T)];return ok
    return allowed


def make_visibility(cfg, method, gtroom, render, out, device='cuda:0'):
    cameras=method['input_cameras'];settings=cfg['visibility']
    binding=dict(cameras=cameras,settings=settings)
    key=hashlib.sha256(json.dumps(binding,sort_keys=True).encode()).hexdigest()[:20]
    folder=out/'input_visibility'/key;folder.mkdir(parents=True,exist_ok=True)
    depths=[]
    for i,c in enumerate(cameras):
        p=folder/f'{i:04d}.npz'
        if p.exists():
            with np.load(p) as a:depth=a['depth']
        else:
            width=min(settings['render_width'],int(c['width']));height=round(c['height']*width/c['width'])
            depth=render(gtroom,c,[width,height],cfg['near_m'],cfg['far_m'])['depth']
            mask=c.get('valid_mask') or c.get('mask')
            if mask:
                valid=np.asarray(Image.open(mask).convert('L').resize((width,height),Image.Resampling.NEAREST))>0
                depth=np.where(valid,depth,0)
            np.savez_compressed(p,depth=depth)
        depths.append(depth)
    legacy.write(folder/'manifest.json',dict(protocol=PROTOCOL,**binding,reference='full GT scene first-hit depth',
        rule='positive camera Z, in selected input image, valid GT hit, Z <= GT_Z + tolerance',
        prediction_independent=True,cameras_fixed_after_ICP=True,
        includes_free_space_in_front_of_GT=True,GT_render_shapes=[list(d.shape) for d in depths]))
    return InputVisibility(cameras,depths,settings['tolerance_m'],device),str(folder/'manifest.json')


def cached_render(render,mesh,camera,cfg,path):
    if path.exists():
        with np.load(path) as a:return {k:a[k] for k in ['depth','normal']}
    r=render(mesh,camera,cfg['resolution'],cfg['near_m'],cfg['far_m'])
    path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**r);return r


def run(config_path):
    import torch
    from .render import Renderer,Perceptual
    from g3r.evaluation.scanner import geometry_scores
    cfg=resolve(config_path);validate(cfg);out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True)
    timer=legacy.Timer(out,True)
    with timer.stage('provenance'):
        paths=legacy.inputs(cfg)
        paths += [c[k] for m in cfg['methods'] for c in m['input_cameras'] for k in ['mask','valid_mask'] if c.get(k)]
        paths += [str(Path(__file__).parents[1]/'evaluate_scannet_six_20261026.py')]
        hashes={p:legacy.sha(p) for p in sorted(set(paths))}
        hashes.update({str(p):legacy.sha(p) for p in Path(__file__).parent.glob('*.py')})
        fingerprint=hashlib.sha256(json.dumps(dict(config=cfg,hashes=hashes),sort_keys=True).encode()).hexdigest()
        if (out/'provenance.json').exists() and legacy.read(out/'provenance.json')['fingerprint']!=fingerprint:
            raise ValueError('Inputs/code/config changed: use a new output directory')
        legacy.write(out/'provenance.json',dict(protocol=PROTOCOL,fingerprint=fingerprint,sha256=hashes))
        legacy.write(out/'resolved_config.json',cfg)
    render=Renderer();perceptual=None
    if legacy.uses_2d(cfg) and cfg['perceptual']:perceptual=Perceptual(cfg['weights']['alexnet'],cfg['weights']['clip'])
    with timer.stage('load_GT'):
        gtroom=load_parts(cfg['gt']['room_parts']);gtcropper=SceneCropper(gtroom)
        targets=[]
        if 'room' in cfg['scopes']:targets.append(('room','room',None,gtroom))
        if 'object_scene' in cfg['scopes']:
            targets.extend(('object_scene',str(o['id']),o,gtcropper.crop(o['bbox_to_world'],1.1)[0]) for o in cfg['gt']['objects'])
        if 'object_mesh' in cfg['scopes']:
            targets.extend(('object_mesh',str(o['id']),o,load_parts(o['parts'])) for o in cfg['gt']['objects'])
        if any(not len(g.faces) for _,_,_,g in targets):raise ValueError('Empty original GT target')
    rows=[]
    for method in cfg['methods']:
        name=method['name'];root=out/name;root.mkdir(exist_ok=True)
        completed=[root/scope/identity/'metrics.json' for scope,identity,_,_ in targets]
        if all(p.exists() for p in completed):
            rows.extend(legacy.read(p) for p in completed);continue
        with timer.stage(name+'/load_and_visibility'):
            room=load_parts(method.get('room_parts',[]))
            visible,vismanifest=make_visibility(cfg,method,gtroom,render,out)
        with timer.stage(name+'/post_reconstruction_ICP'):
            if (root/'alignment.json').exists():
                alignment=legacy.read(root/'alignment.json');transform=np.asarray(alignment['transformation'])
            elif method['post_icp']:
                transform,alignment=rigid_icp(room,gtroom,visible,cfg['seed'],**cfg.get('icp',{}))
                alignment['transformation']=transform.tolist();legacy.write(root/'alignment.json',alignment)
            else:
                transform=np.eye(4);alignment=dict(status='disabled_for_this_baseline',icp_calls=0,transformation=transform.tolist(),scale=1.)
                legacy.write(root/'alignment.json',alignment)
            room.apply_transform(transform)
        cropper=SceneCropper(room)
        room_render=None;render_audit=None
        if legacy.uses_2d(cfg):
            with timer.stage(name+'/visible_render_geometry'):
                room_render,render_audit=visible_render_mesh(room,visible,cfg['visibility']['max_edge_m'],cfg['visibility']['boundary_m'])
                legacy.write(root/'render_visibility_audit.json',render_audit)
            render_cropper=SceneCropper(room_render)
        for index,(scope,identity,obj,gt) in enumerate(targets):
            folder=root/scope/identity;folder.mkdir(parents=True,exist_ok=True);done=folder/'metrics.json'
            if done.exists():rows.append(legacy.read(done));continue
            print('EVALUATE',name,scope,identity,flush=True)
            with timer.stage(f'{name}/{scope}/{identity}/visible_geometry'):
                if scope=='room':pred=room;audit=dict(protocol='full_room');extra=envelope_filter(cfg,gtroom)
                elif scope=='object_scene':
                    pred,audit=cropper.crop(obj['bbox_to_world'],1.1);extra=None
                    audit['protocol']='all_scene_content_in_same_1.1x_GT_OBB'
                else:
                    pred=load_parts(method['object_meshes'][identity]);pred.apply_transform(transform);extra=None
                    audit=dict(protocol='separate_object_no_bbox_crop_shared_scene_transform',mapped_GT_id=identity,
                               parts=method['object_meshes'][identity],independent_object_ICP=False)
                g,gn,ga=sample_visible(gt,cfg['samples'],cfg['seed']+index*2+1,visible)
                p,pn,pa=sample_visible(pred,cfg['samples'],cfg['seed']+index*2,visible,extra)
                record=dict(protocol=PROTOCOL,method=name,scope=scope,target=identity,coverage=cfg['coverage'],
                    input_visibility_manifest=vismanifest,alignment=str(root/'alignment.json'),crop_audit=audit,
                    sampling=dict(GT=ga,prediction=pa),views=[],metrics_2d_enabled=bool(legacy.uses_2d(cfg) and scope!='object_mesh'))
                if not len(g):
                    record.update(status='excluded_no_visible_GT_samples',geometry=None)
                    legacy.write(done,record);rows.append(record);continue
                scores=geometry_scores(p,pn,g,gn)
                scores.update(prediction_samples=len(p),gt_samples=len(g))
                record.update(status='evaluated',geometry=scores)
                np.savez_compressed(folder/'visible_samples.npz',prediction=p,prediction_normals=pn,GT=g,GT_normals=gn)
            if record['metrics_2d_enabled']:
                pred_render=room_render if scope=='room' else render_cropper.crop(obj['bbox_to_world'],1.1)[0]
                with timer.stage(f'{name}/{scope}/{identity}/visible_images'):
                    for camera in cfg['cameras']:
                        cid=str(camera['id'])
                        gr=cached_render(render,gt,camera,cfg,out/'GT'/scope/identity/(cid+'.npz'))
                        pr=render(pred_render,camera,cfg['resolution'],cfg['near_m'],cfg['far_m'])
                        mask=visible.pixel_mask(gr['depth'],camera)
                        pr=masked_render(pr,visible.pixel_mask(pr['depth'],camera))
                        context_gt=context_pred=None
                        if scope=='object_scene':
                            fullgt=cached_render(render,gtroom,camera,cfg,out/'GT/context'/(cid+'.npz'))
                            fullpred=cached_render(render,room_render,camera,cfg,root/'context'/(cid+'.npz'))
                            context_gt=context_mask(gr,fullgt);context_pred=context_mask(pr,fullpred)
                            mask &= context_gt;pr=masked_render(pr,context_pred)
                        if camera.get('valid_mask'):
                            mask &= np.asarray(Image.open(camera['valid_mask']).convert('L').resize(tuple(cfg['resolution']),Image.Resampling.NEAREST))>0
                        sums=image_sums(pr,gr,mask);v=dict(id=cid,sums=sums,metrics=pooled([sums]),
                            GT_pixels_before_visibility=int((gr['depth']>0).sum()),
                            crop_GT_occluded_pixels=int(((gr['depth']>0)&~context_gt).sum()) if context_gt is not None else 0,
                            status='valid' if sums['gt_pixels'] else 'no_visible_GT_pixels')
                        for modality,(a,b) in modality_images(pr,gr,mask,cfg['depth_range_m']).items():
                            Image.fromarray(a).save(folder/(cid+'_'+modality+'.png'))
                            Image.fromarray(b).save(folder/(cid+'_GT_'+modality+'.png'))
                            if sums['gt_pixels'] and perceptual:v[modality]=perceptual(a,b)
                        np.savez_compressed(folder/(cid+'.npz'),**pr,GT_depth=gr['depth'],GT_normal=gr['normal'],gt_valid_mask=mask)
                        record['views'].append(v)
                    record['image_metrics']=pooled([v['sums'] for v in record['views']])
            legacy.write(done,record);rows.append(record)
        del room,cropper,room_render,visible
        if legacy.uses_2d(cfg):del render_cropper
        gc.collect();torch.cuda.empty_cache()
    scored=[r for r in rows if r['status']=='evaluated'];excluded=[dict(method=r['method'],scope=r['scope'],target=r['target'],reason=r['status']) for r in rows if r['status']!='evaluated']
    report=dict(protocol=PROTOCOL,scene=cfg['scene'],dataset=cfg['dataset'],summary=legacy.aggregate(scored),
        targets=rows,excluded_targets=excluded,notes=[
        'One rigid scene ICP per enabled method; shared by room and objects. No scale fit or per-object ICP.',
        'Input visibility comes from the full GT scene at actual selected input cameras, with occlusion.',
        'Both GT and prediction samples are filtered. GT-invisible targets are explicitly excluded, never scored perfect.',
        '3D uses point-wise visibility on original triangles; 2D uses adaptive visible-face geometry plus pixel masks.',
        'object_scene retains all content in the common 1.1x GT box and full-scene occlusion context.',
        'object_mesh uses explicit instance correspondence, shared scene transform, visibility and 3D only.',
        'This is a new evaluation protocol, not an unchanged reproduction of Appendix B.'])
    legacy.write(out/'report.json',report)
    fields=sorted({k for r in report['summary'] for k in r})
    with (out/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(report['summary'])
    legacy.write(out/'complete.json',dict(complete=True,protocol=PROTOCOL,targets=len(rows),evaluated=len(scored),excluded=len(excluded),fingerprint=fingerprint))
    return report
