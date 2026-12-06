"""GPU stages run in separate frozen environments, one job at a time."""
import argparse
import base64
import copy
import gc
import os
from pathlib import Path
import sys
import struct
import time
import numpy as np
from PIL import Image
from .config import PROJECT, MOGE, CUTR, SS, SHAPE, SS_CONFIG, SHAPE_CONFIG
from .geometry import read, write, make_scene, COLORS, CORNERS
sys.path.insert(0,str(PROJECT))


def depth(job):
    import torch
    from moge.model.v3 import MoGeModel
    torch.set_num_threads(4)
    model=MoGeModel.from_pretrained(str(MOGE)).cuda().eval()
    image=np.asarray(Image.open(job/'input.png').convert('RGB'))
    tensor=torch.from_numpy(image.copy()).permute(2,0,1).float().cuda()/255
    with torch.inference_mode():
        output=model.infer(tensor,resolution_level=9,refine_steps=3,use_fp16=False)
    np.savez_compressed(job/'moge3.npz',**{key:output[key].detach().cpu().numpy() for key in ['depth','mask','intrinsics']})
    make_scene(job)


def detect(job):
    import torch
    from boxfusion.cubify_transformer import make_cubify_transformer
    from boxfusion.measurement import ImageMeasurementInfo,DepthMeasurementInfo
    from boxfusion.sensor import SensorArrayInfo,PosedSensorInfo,SensorArrayInfo
    from boxfusion.preprocessor import Augmentor,Preprocessor,move_input_to_current_device
    from boxfusion.capture_stream import get_camera_to_gravity_transform
    from boxfusion.orientation import ImageOrientation
    from scripts.inference_pipeline.data import box,canonicalize_boxfusion_box
    torch.set_num_threads(4)
    checkpoint=torch.load(CUTR,map_location='cpu',weights_only=False)['model']
    model=make_cubify_transformer(dimension=checkpoint['backbone.0.patch_embed.proj.weight'].shape[0],depth_model=True).cuda().eval()
    model.load_state_dict(checkpoint,strict=True);del checkpoint
    scene=read(job/'scene.json');rgb=np.asarray(Image.open(job/'input.png').convert('RGB'));h,w=rgb.shape[:2]
    # CuTR expects metric-like scene depth, matching normalized indoor inference units.
    raw=np.load(job/'moge3.npz');d=np.where(raw['mask']&np.isfinite(raw['depth']),raw['depth']*scene['normalization_scale'],0).astype('f4')
    k=np.array(scene['camera']['intrinsics_rgb_pixels'])
    if max(w,h)>1024:
        size=(round(w*1024/max(w,h)),round(h*1024/max(w,h)))
        rgb=np.asarray(Image.fromarray(rgb).resize(size,Image.Resampling.LANCZOS))
        d=np.asarray(Image.fromarray(d).resize(size,Image.Resampling.NEAREST)).copy()
        k[0]*=size[0]/w;k[1]*=size[1]/h;w,h=size
    k=torch.tensor(k,dtype=torch.float32)[None]
    c2w=torch.tensor(scene['camera']['camera_to_world'],dtype=torch.float32)
    wide=PosedSensorInfo();wide.image=ImageMeasurementInfo(size=(w,h),K=k)
    wide.depth=DepthMeasurementInfo(size=(w,h),K=k.clone());wide.RT=torch.eye(4)[None]
    wide.T_gravity=get_camera_to_gravity_transform(c2w,ImageOrientation.UPRIGHT)[None]
    info=SensorArrayInfo();info.wide=wide
    sample=dict(wide=dict(image=torch.tensor(rgb.transpose(2,0,1).copy())[None],depth=torch.tensor(d.copy())[None]),sensor_info=info)
    sample=Augmentor(('wide/image','wide/depth')).package(sample)
    sample=move_input_to_current_device(sample,model.pixel_mean)
    with torch.inference_mode():prediction=model(Preprocessor().preprocess([sample]))[0].to('cpu')
    scores=prediction.scores.numpy();centers=prediction.pred_boxes_3d.gravity_center.numpy()
    dims=prediction.pred_boxes_3d.dims.numpy();rotations=prediction.pred_boxes_3d.R.numpy()
    proposals=[];world=np.array(scene['camera']['camera_to_world'])
    for index in np.argsort(-scores):
        if scores[index]<.05:continue
        if not np.isfinite(np.r_[centers[index],dims[index],rotations[index].ravel()]).all() or np.any(dims[index]<=0):continue
        identity=len(proposals)+1
        item=box(world[:3,:3]@centers[index]+world[:3,3],dims[index],world[:3,:3]@rotations[index],identity)
        item=canonicalize_boxfusion_box(item)
        item.update(node_id=str(identity),object_index=identity,label=f'Object {identity}',color=COLORS[(identity-1)%len(COLORS)],
            score=float(scores[index]),source='CuTR RGB-D proposal from uploaded image and MoGe3 depth')
        proposals.append(item)
    write(job/'proposals.json',dict(objects=proposals,threshold=.4,checkpoint=str(CUTR)))
    scene['boxes']['objects']=[p for p in proposals if p['score']>=.4][:32]
    scene['detector']=dict(available=True,proposals=len(proposals),retained=len(scene['boxes']['objects']))
    write(job/'scene.json',scene)


def setup_inputs(job, run):
    from scripts.inference_pipeline.data import box
    from .geometry import backproject
    scene=read(run/'scene_snapshot.json');review=read(run/'boxes.json')
    frame=np.array(scene['floor']['original_world_to_floor']);r=frame[:3,:3]
    objects=[]
    for b in review['objects']:
        value=box(r@np.array(b['perturbed_center_xyz_m'])+frame[:3,3],b['perturbed_size_local_xyz_m'],r@np.array(b['perturbed_rotation_matrix_local_to_world']),b['node_id'])
        value.update(node_id=b['node_id'],object_index=int(b['node_id']),label=b.get('label','Object'),color=b.get('color',COLORS[len(objects)%len(COLORS)]),coordinate_convention='local_z_up_world_z_up')
        objects.append(value)
    target=run/'sources/000';target.mkdir(parents=True,exist_ok=True)
    video_manifest=run/'video_views.json'
    if video_manifest.is_file():
        from .multiview import snapshot_cameras
        from .video import load_cloud
        video=read(video_manifest)
        cameras=snapshot_cameras(video['camera_records'],frame,target)
        cloud,_=load_cloud(video['cloud_ply'])
        bounds=np.quantile(cloud@r.T+frame[:3,3],[.005,.995],axis=0)
        depth_source=scene.get('depth_source','glob3r')
        units=scene.get('depth_units','Glob3R estimated units')
    else:
        camera=copy.deepcopy(scene['camera']);c2w=frame@np.array(camera['camera_to_world'])
        camera.update(camera_to_world=c2w.tolist(),world_to_camera=np.linalg.inv(c2w).tolist())
        d=np.load(job/'depth_normalized.npy')
        xyz=backproject(d,np.array(camera['intrinsics_depth_pixels']))
        xyz=xyz@c2w[:3,:3].T+c2w[:3,3]
        bounds=np.quantile(xyz[d>0],[.005,.995],axis=0)
        np.save(target/'depth_normalized.npy',d)
        camera['depth']=str(target/'depth_normalized.npy')
        cameras=[camera]
        depth_source='moge3'
        units='original MoGe3 estimated units'
    if objects:
        corners=np.concatenate([CORNERS*np.array(b['perturbed_size_local_xyz_m'])@np.array(b['perturbed_rotation_matrix_local_to_world']).T+b['perturbed_center_xyz_m'] for b in objects])
        bounds[0]=np.minimum(bounds[0],corners.min(0));bounds[1]=np.maximum(bounds[1],corners.max(0))
    source=dict(dataset='front3d',scene='demo_'+job.name,camera_records=cameras,rows=[],detector_boxes=objects,bbox_source='manual_review',pixel_convention='boundary',depth_source=depth_source)
    write(target/'boxes.json',dict(schema='reviewed_boxes_v1',scene=source['scene'],dataset='front3d',bbox_source='manual_review',objects=objects))
    write(target/'geometry.json',dict(complete=True,source=source,bounds=bounds.tolist(),normalization_scale=scene['normalization_scale']))
    write(run/'coordinate_frame.json',dict(inference_to_editor=np.linalg.inv(frame).tolist(),normalization_scale=scene['normalization_scale'],floor=scene['floor'],units=units))


def prepare(job, run):
    from scripts.manual_three_20261119 import common as manual_common
    from scripts.manual_three_20261119 import inference as manual
    from scripts.midi_single50_20261118 import workflow as w
    from scripts.inference_pipeline import cli
    manual_common.ROOT=run;manual.ROOT=run;w.OUT=run
    w.SS=str(SS);w.SH=str(SHAPE);w.SS_CONFIG=str(SS_CONFIG);w.SH_CONFIG=str(SHAPE_CONFIG)
    if (run/'video_views.json').is_file():
        from .multiview import prepare_geometry
        manual.bind()
        crop_scale=read(run/'boxes.json').get('viewer_edit',{}).get('object_crop_scale',1.1)
        prepare_geometry(run, w, crop_scale)
        if (w.prepared('000')/'cases/scene/lingbot_views.json').is_file():
            from .lingbot_views import prepare_features
            prepare_features(w)
        else:
            w.features('000')
        w.encode('000')
        return
    original=cli.defaults
    def defaults():
        cfg=original();cfg.update(texture_cfg=1.,texture_steps=12,object_crop_scale=read(run/'boxes.json').get('viewer_edit',{}).get('object_crop_scale',1.1));return cfg
    cli.defaults=defaults
    # manual.prepare has the established crop default; set the requested scale at creation.
    original_initialize=cli.initialize
    def initialize(cfg, phase):
        cfg['object_crop_scale']=defaults()['object_crop_scale']
        return original_initialize(cfg,phase)
    cli.initialize=initialize
    manual.prepare('000')
    w.features('000');w.encode('000')


def _box_signature(box):
    import numpy as np
    center=np.asarray(box['perturbed_center_xyz_m'],float)
    size=np.asarray(box['perturbed_size_local_xyz_m'],float)
    rotation=np.asarray(box['perturbed_rotation_matrix_local_to_world'],float)
    return center,size,rotation


def _same_box(old,new):
    import numpy as np
    try:
        old_sig,new_sig=_box_signature(old),_box_signature(new)
    except Exception:
        return False
    return all(np.allclose(a,b,rtol=0,atol=1e-5) for a,b in zip(old_sig,new_sig))


def _crop_scale(boxes):
    try:
        return float((boxes.get('viewer_edit') or {}).get('object_crop_scale',1.1))
    except Exception:
        return 1.1


def reuse_unchanged(job, run):
    """Keep meshes for objects whose box and crop scale are unchanged."""
    import shutil
    previous_name=read(job/'status.json').get('result_run')
    candidates=[]
    if previous_name and previous_name!=run.name:
        candidates.append(job/'runs'/previous_name)
    if (job/'runs').is_dir():
        others=[path for path in (job/'runs').iterdir() if path.name not in {run.name,previous_name}]
        candidates.extend(sorted(others,key=lambda path:path.stat().st_mtime,reverse=True))
    previous=next((path for path in candidates if (path/'runtime/000/ss/cases/scene/cache/ss_predictions').is_dir()
                   and (path/'boxes.json').is_file()),None)
    if previous is None:
        print('[REUSE] no earlier reconstruction to reuse',flush=True)
        return
    current,prior=read(run/'boxes.json'),read(previous/'boxes.json')
    scale_changed=abs(_crop_scale(current)-_crop_scale(prior))>1e-6
    prior_by_id={str(box['node_id']):box for box in prior.get('objects',[])}
    kept,changed=[],[]
    for box in current.get('objects',[]):
        identity=str(box['node_id'])
        if not scale_changed and identity in prior_by_id and _same_box(prior_by_id[identity],box):
            kept.append(identity)
        else:
            changed.append(identity)
    plan_path=run/'prepared/000/cases/scene/plan.json'
    previous_plan=previous/'prepared/000/cases/scene/plan.json'
    chunk_ids=set()
    if plan_path.is_file() and previous_plan.is_file():
        chunk_ids={row['sample_id'] for row in read(plan_path)['rows'] if row.get('kind')=='structure_chunk'}
        previous_chunks={row['sample_id'] for row in read(previous_plan)['rows'] if row.get('kind')=='structure_chunk'}
        if chunk_ids!=previous_chunks:
            chunk_ids=set()
    ss_source=previous/'runtime/000/ss/cases/scene/cache/ss_predictions'
    ss_dest=run/'runtime/000/ss/cases/scene/cache/ss_predictions'
    shape_source=previous/'runtime/000/shape/cases/scene/stages/configured'
    shape_dest=run/'runtime/000/shape/cases/scene/stages/configured'
    copied=0
    for sample in sorted(chunk_ids):
        source=ss_source/f'{sample}.pt'
        if not source.is_file():
            copied=0
            chunk_ids=set()
            break
    for sample in sorted(chunk_ids):
        destination=ss_dest/f'{sample}.pt'
        destination.parent.mkdir(parents=True,exist_ok=True)
        if not destination.exists():
            shutil.copy2(ss_source/f'{sample}.pt',destination)
        copied+=1
    reused=[]
    for identity in kept:
        sample=f'demo_{job.name}_object_{int(identity):03d}'
        prediction=ss_source/f'{sample}.pt'
        mesh=shape_source/'cache'/sample/'inverse_exponential'/'mesh_world.ply'
        if not prediction.is_file() or not mesh.is_file():
            changed.append(identity)
            continue
        destination=ss_dest/f'{sample}.pt'
        destination.parent.mkdir(parents=True,exist_ok=True)
        if not destination.exists():
            shutil.copy2(prediction,destination)
        cache_dest=shape_dest/'cache'/sample/'inverse_exponential'
        if not cache_dest.exists():
            shutil.copytree(shape_source/'cache'/sample/'inverse_exponential',cache_dest)
        summary=shape_dest/f'object_{int(identity):03d}'/'summary_inverse_exponential.json'
        summary.parent.mkdir(parents=True,exist_ok=True)
        write(summary,dict(complete=True,reused=True,sample_id=sample,source_run=previous.name))
        reused.append(sample)
    write(run/'reuse.json',dict(source_run=previous.name,crop_scale_changed=scale_changed,
        reused_objects=reused,regenerate_objects=[f'demo_{job.name}_object_{int(i):03d}' for i in changed],
        reused_chunks=sorted(chunk_ids)))
    print(f'[REUSE] kept {len(reused)} objects from {previous.name}; regenerating {len(changed)}; chunks {len(chunk_ids)}',flush=True)


def guided(job, run, operation):
    from scripts.midi_single50_20261118 import workflow as w
    if operation=='chunks':
        reuse_unchanged(job, run)
    w.OUT=run
    if operation=='objects':
        plan=read(w.prepared('000')/'cases/scene/plan.json')
        if not any(row['kind']=='object' for row in plan['rows']):
            return
    w.guided('000',operation)


def generate(job, run):
    """Same SS and shape conditions as the comparison workflow, plus trained texture."""
    import torch
    from scripts.midi_single50_20261118 import workflow as w
    from scripts.inference_pipeline import cli,common
    from scripts.inference_pipeline.fast_pipeline import bind
    from scripts.inference_pipeline.stages import Worker
    from scripts.review7_benchmark_20261030.validate import register
    register()
    w.OUT=run;root=w.root('000','shape');prep=w.prepared('000')
    cfg=read(root/'resolved_config.json');cfg.update(stages='ss_shape_texture',texture_cfg=1.,texture_steps=12)
    cli.initialize(cfg,'prepare');write(root/'manifest.json',cli.build_manifest(cfg,read(prep/'manifest.json')['cases'][0]))
    # The trained texture model uses the shape feature field; Worker still opens this file.
    source=prep/'cases/scene/cache/global_shape.pt';target=source.with_name('global_texture.pt')
    if not target.exists():os.link(source,target)
    cli.initialize(cfg,'infer');bind(root,'demo_shape_texture',4)
    class DemoWorker(Worker):
        def condition(self,row,active,stage):
            if stage=='texture':
                # Texture EMA100k was trained on native spatial32, unlike SH-U105.
                # This is the same field used by the established trained-texture exporter.
                row=dict(row,spatial_condition=str(Path(row['preparation'])/'spatial_condition_32.pt'))
            from .lingbot_views import object_condition
            return object_condition(self,super().condition,row,active,stage)
        def deliver(self,row,method,folder,joint):
            write(folder/'demo_complete.json',dict(complete=True,sample_id=row['sample_id'],joint=joint))
        def export_volume(self,*args,**kwargs):
            # Retain the learned volume; the exporter samples its native full-resolution PBR.
            kwargs['vertex_attrs']=False
            return super().export_volume(*args,**kwargs)
    with common.method_scope(['inverse_exponential']):
        worker=DemoWorker(common.manifest()['cases'][0],'configured')
        worker.ss_predictions_root=w.predictions('000')
        worker.objects()
        if read(run/'options.json').get('include_room',False):worker.room_sample();worker.room_decode()
        worker.finish_exports(close=True)
    write(run/'generation_complete.json',dict(complete=True,stages=['ss','shape','texture']))


def flat_preview(vertices, faces, colors):
    """Drop duplicate triangles and stop sharing vertices, so shading stays flat."""
    faces=np.asarray(faces, np.int64)
    colors=np.asarray(colors)
    if len(faces):
        keys=np.sort(faces, axis=1)
        _, keep=np.unique(keys, axis=0, return_index=True)
        faces=faces[np.sort(keep)]
        corners=np.asarray(vertices, np.float64)[faces]
        area=np.linalg.norm(np.cross(corners[:,1]-corners[:,0], corners[:,2]-corners[:,0]), axis=1)
        faces=faces[area>1e-12]
    if not len(faces):
        return np.zeros((0,3), np.float32), np.zeros((0,3), np.uint32), np.zeros((0,3), np.uint8)
    flat_vertices=np.asarray(vertices, np.float32)[faces].reshape(-1,3)
    flat_colors=colors[faces].reshape(-1, colors.shape[-1])
    flat_faces=np.arange(len(flat_vertices), dtype=np.uint32).reshape(-1,3)
    return flat_vertices, flat_faces, flat_colors


def export(job, run):
    import torch
    import trimesh
    from scipy.spatial import cKDTree
    from scripts.downsample_scannetpp_final_scenes_20261012 import simplify
    from scripts.inference_pipeline.exports import finish_atlas
    from scripts.midi_single50_20261118 import workflow as w
    w.OUT=run;stage=w.root('000','shape')/'cases/scene/stages/configured'
    plan=read(w.root('000','shape')/'cases/scene/plan.json');coord=read(run/'coordinate_frame.json')
    transform=np.array(coord['inference_to_editor']);scale=coord['normalization_scale']
    out=run/'exports';out.mkdir(exist_ok=True);full=trimesh.Scene();colored=trimesh.Scene();plain=trimesh.Scene();semantic=trimesh.Scene()
    previews=[];entries=[];room=read(run/'options.json').get('include_room',False)
    selected=[r for r in plan['rows'] if r['kind']=='object' or room]
    total_budget=180000;budget=max(2000,total_budget//max(1,len(selected)))
    for row in selected:
        folder=stage/'cache'/row['sample_id']/'inverse_exponential';volume=folder/'texture_volume.pt'
        if not volume.exists():
            entries.append(dict(sample_id=row['sample_id'],empty=True));continue
        name=row['sample_id']
        from .triverse import load_placed, placed_file, preview_colors
        use_triverse=row['kind']=='object' and placed_file(run, name).is_file()
        if use_triverse:
            # Textured result, already size-aligned in the inference frame. Same scene transform as the generated mesh.
            mesh=load_placed(run, name)
            colors=preview_colors(mesh)
            mesh.apply_transform(transform);mesh.apply_scale(1/scale)
            textured=mesh.copy();textured.export(out/(name+'_pbr.glb'));full.add_geometry(textured,node_name=name,geom_name=name)
            mesh.visual.vertex_colors=np.c_[colors,np.full(len(colors),255,dtype='u1')]
            colored.add_geometry(mesh,node_name=name,geom_name=name)
        else:
            mesh=trimesh.load(folder/'mesh_world.ply',process=False,force='mesh')
            data=torch.load(volume,map_location='cpu',weights_only=False,mmap=True)
            if 'volume_reference' in data:
                shared=torch.load(data['volume_reference'],map_location='cpu',weights_only=False,mmap=True)
                data=dict(shared,**data)
            if (folder/'vertex_pbr.npy').exists():attrs=np.load(folder/'vertex_pbr.npy')
            else:
                # Same sparse trilinear PBR interpolation as the native texture exporter.
                from scripts.audit_texture_detail_20261024 import Volume
                sampler=Volume(data);vertices=data['vertices'].numpy();attrs=np.empty((len(vertices),6),dtype='f4')
                for start in range(0,len(vertices),100000):attrs[start:start+100000]=sampler.query(vertices[start:start+100000])[0]
                np.save(folder/'vertex_pbr.npy',attrs);del sampler
            assert len(attrs)==len(mesh.vertices) and np.isfinite(attrs).all()
            colors=np.rint(np.clip(attrs[:,:3],0,1)*255).astype('u1')
            mesh.visual.vertex_colors=np.c_[colors,np.full(len(colors),255,dtype='u1')]
            mesh.apply_transform(transform);mesh.apply_scale(1/scale)
            colored.add_geometry(mesh,node_name=name,geom_name=name)
            data=torch.load(volume,map_location='cpu',weights_only=False,mmap=True)
            if 'volume_reference' in data:
                shared=torch.load(data['volume_reference'],map_location='cpu',weights_only=False,mmap=True)
                data=dict(shared,**data)
            local=trimesh.Trimesh(data['vertices'].numpy(),data['faces'].numpy(),process=False)
            matrix=np.diag([1/scale,1/scale,1/scale,1.])@transform@np.array(data['bbox_to_world'])
            pbr=finish_atlas(local,attrs,matrix,out/(name+'_pbr.glb'),len(local.faces))
            full.add_geometry(pbr,node_name=name,geom_name=name)
            del data,local,pbr
        clean=trimesh.Trimesh(mesh.vertices,mesh.faces,process=False);plain.add_geometry(clean,node_name=name)
        b=row.get('box',{});color=b.get('color','#8694a8') if row['kind']=='object' else '#697787'
        rgb=np.array([int(color.lstrip('#')[i:i+2],16) for i in (0,2,4)],dtype='u1')
        sem=clean.copy();sem.visual.vertex_colors=np.r_[rgb,255];semantic.add_geometry(sem,node_name=name)
        low=simplify(clean,budget) if len(clean.faces)>budget else clean.copy()
        nearest=cKDTree(mesh.vertices).query(low.vertices,workers=4)[1]
        # Preview uses editor units/frame, so floor, cloud, boxes and result align.
        positions=np.asarray(low.vertices*scale,dtype='<f4');faces=np.asarray(low.faces,dtype='<u4')
        preview_colors_u8=colors[nearest]
        if use_triverse:
            # The viewer interpolates vertex normals. Triverse triangles are not consistently wound,
            # so shared normals stripe. Give each triangle its own vertices; that is flat shading.
            positions,faces,preview_colors_u8=flat_preview(positions,faces,preview_colors_u8)
        n=len(positions);f=len(faces);filename=f'preview_{len(previews):03d}.bin'
        with (out/filename).open('wb') as stream:
            stream.write(struct.pack('<4sIII',b'MSH1',n,f,0));stream.write(positions.tobytes());stream.write(faces.tobytes());stream.write(np.asarray(preview_colors_u8,dtype='u1').tobytes())
        source='triverse' if use_triverse else 'generated'
        label=(b.get('label','Room structure')+' · Triverse') if use_triverse else b.get('label','Room structure')
        previews.append(dict(file=filename,label=label,color=color,faces=f,texture_source=source))
        entry=dict(sample_id=name,label=label,native_faces=len(mesh.faces),preview_faces=f,empty=False,texture_source=source)
        condition=next((run/'prepared').glob(f'**/fixed/**/{name}/condition_rgb.png'), None)
        if condition and condition.is_file():
            entry['texture_views']=[dict(role='裁剪',image='data:image/png;base64,'+base64.b64encode(condition.read_bytes()).decode(),sent=True)]
        entries.append(entry)
    if not previews:raise RuntimeError('Inference produced empty meshes for all boxes. Check box placement and dimensions.')
    full.export(out/'scene_textured_full.glb');plain.export(out/'scene_plain_full.glb');semantic.export(out/'scene_semantic_full.glb')
    trimesh.util.concatenate(list(colored.geometry.values())).export(out/'scene_textured_full.ply')
    import zipfile
    resolved=read(w.root('000','shape')/'resolved_config.json')
    settings={key:resolved[key] for key in ['seed','resolution','ss_steps','shape_steps','texture_steps','ss_cfg','shape_cfg','texture_cfg','object_crop_scale','ss_config','shape_config']}
    settings.update(ss_sampler='RK2, time warp 5',shape_sampler='Euler, time warp 3',texture_sampler='Euler, time warp 3',texture_spatial_resolution=32,include_room=room)
    write(out/'manifest.json',dict(complete=True,previews=previews,objects=entries,settings=settings,units=coord.get('units','original MoGe3 estimated units'),
        texture='Objects with a Triverse result use that mesh. Objects Triverse could not texture keep the generated mesh.',
        checkpoints=dict(ss=str(SS),shape=str(SHAPE),texture=read(w.root('000','shape')/'manifest.json')['models']['texture']),
        downloads=['scene_textured_full.glb','scene_plain_full.glb','scene_semantic_full.glb','scene_textured_full.ply','full_resolution.zip']))
    with zipfile.ZipFile(out/'full_resolution.zip','w',compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(out.glob('scene_*_full.*')):archive.write(path,path.name)
        for path in [run/'boxes.json',run/'coordinate_frame.json',out/'manifest.json',run/'options.json']:archive.write(path,path.name)


def triverse(job, run):
    if os.environ.get('GENRECON_USE_TRIVERSE') != '1':
        print('Skipping Triverse. This reconstruction keeps the Trellis mesh and texture.', flush=True)
        return
    from .triverse import texture_objects
    texture_objects(job, run)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage');parser.add_argument('job',type=Path);parser.add_argument('--run',type=Path)
    args=parser.parse_args();os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    if args.stage in ('depth','detect'):globals()[args.stage](args.job)
    elif args.stage=='inputs':setup_inputs(args.job,args.run)
    elif args.stage in ('prepare','generate','triverse','export'):globals()[args.stage](args.job,args.run)
    else:
        # A room-only run still needs chunk SS; object SS has no targets.
        if args.stage=='objects' and not read(args.run/'boxes.json')['objects']:return
        guided(args.job,args.run,args.stage)

if __name__=='__main__':main()
