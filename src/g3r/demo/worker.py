"""GPU stages run in separate frozen environments, one job at a time."""
import argparse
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
    from g3r.inference.pipeline.data import box,canonicalize_boxfusion_box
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
    from g3r.inference.pipeline.data import box
    scene=read(job/'scene.json');review=read(run/'boxes.json')
    frame=np.array(scene['floor']['original_world_to_floor']);r=frame[:3,:3]
    camera=copy.deepcopy(scene['camera']);c2w=frame@np.array(camera['camera_to_world'])
    camera.update(camera_to_world=c2w.tolist(),world_to_camera=np.linalg.inv(c2w).tolist())
    objects=[]
    for b in review['objects']:
        value=box(r@np.array(b['perturbed_center_xyz_m'])+frame[:3,3],b['perturbed_size_local_xyz_m'],r@np.array(b['perturbed_rotation_matrix_local_to_world']),b['node_id'])
        value.update(node_id=b['node_id'],object_index=int(b['node_id']),label=b.get('label','Object'),color=b.get('color',COLORS[len(objects)%len(COLORS)]),coordinate_convention='local_z_up_world_z_up')
        objects.append(value)
    raw=np.load(job/'moge3.npz');d=np.load(job/'depth_normalized.npy')
    from .geometry import backproject
    xyz=backproject(d,np.array(camera['intrinsics_depth_pixels']))
    xyz=xyz@c2w[:3,:3].T+c2w[:3,3]
    valid=d>0
    bounds=np.quantile(xyz[valid],[.005,.995],axis=0)
    if objects:
        corners=np.concatenate([CORNERS*np.array(b['perturbed_size_local_xyz_m'])@np.array(b['perturbed_rotation_matrix_local_to_world']).T+b['perturbed_center_xyz_m'] for b in objects])
        bounds[0]=np.minimum(bounds[0],corners.min(0));bounds[1]=np.maximum(bounds[1],corners.max(0))
    source=dict(dataset='front3d',scene='demo_'+job.name,camera_records=[camera],rows=[],detector_boxes=objects,bbox_source='manual_review',pixel_convention='boundary')
    target=run/'sources/000';target.mkdir(parents=True,exist_ok=True)
    # Snapshot input depth/camera references; subsequent edits cannot change this run.
    np.save(target/'depth_normalized.npy',d);camera['depth']=str(target/'depth_normalized.npy')
    write(target/'boxes.json',dict(schema='reviewed_boxes_v1',scene=source['scene'],dataset='front3d',bbox_source='manual_review',objects=objects))
    write(target/'geometry.json',dict(complete=True,source=source,bounds=bounds.tolist(),normalization_scale=scene['normalization_scale']))
    write(run/'coordinate_frame.json',dict(inference_to_editor=np.linalg.inv(frame).tolist(),normalization_scale=scene['normalization_scale'],floor=scene['floor']))


def prepare(job,run):
    from g3r.inference import single_image as workflow
    workflow.OUT=run
    workflow.prepare('000')
    workflow.features('000');workflow.encode('000')


def guided(job, run, operation):
    from g3r.inference import single_image as w
    w.OUT=run
    w.guided('000',operation)


def generate(job, run):
    """Same SS and shape conditions as the comparison workflow, plus trained texture."""
    import torch
    from g3r.inference import single_image as w
    from g3r.inference.pipeline import cli,common
    from g3r.inference.pipeline.fast_pipeline import bind
    from g3r.inference.pipeline.stages import Worker
    w.OUT=run;root=w.root('000','shape');prep=w.prepared('000')
    cfg=read(root/'resolved_config.json');cfg.update(stages='ss_shape_texture',texture_cfg=7.5,texture_steps=12)
    cli.initialize(cfg,'prepare');write(root/'manifest.json',cli.build_manifest(cfg,read(prep/'manifest.json')['cases'][0]))
    # The trained texture model uses the shape feature field; Worker still opens this file.
    source=prep/'cases/scene/cache/global_shape.pt';target=source.with_name('global_texture.pt')
    if not target.exists():os.link(source,target)
    cli.initialize(cfg,'infer');bind(root,'demo_shape_texture',4)
    class DemoWorker(Worker):
        def deliver(self,row,method,folder,joint):
            write(folder/'demo_complete.json',dict(complete=True,sample_id=row['sample_id'],joint=joint))
        def export_volume(self,*args,**kwargs):
            # Full-resolution learned vertex PBR, not input-image projection.
            kwargs['vertex_attrs']=True
            return super().export_volume(*args,**kwargs)
    with common.method_scope(['inverse_exponential']):
        worker=DemoWorker(common.manifest()['cases'][0],'configured')
        worker.ss_predictions_root=w.predictions('000')
        worker.objects()
        if read(run/'options.json').get('include_room',False):worker.room_sample();worker.room_decode()
        worker.finish_exports(close=True)
    write(run/'generation_complete.json',dict(complete=True,stages=['ss','shape','texture']))


def export(job, run):
    import torch
    import trimesh
    from scipy.spatial import cKDTree
    from g3r.visualization.simplify import simplify
    from g3r.inference.pipeline.exports import finish_atlas
    from g3r.inference import single_image as w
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
        mesh=trimesh.load(folder/'mesh_world.ply',process=False,force='mesh')
        attrs=np.load(folder/'vertex_pbr.npy')
        colors=np.rint(np.clip(attrs[:,:3],0,1)*255).astype('u1')
        mesh.visual.vertex_colors=np.c_[colors,np.full(len(colors),255,dtype='u1')]
        mesh.apply_transform(transform);mesh.apply_scale(1/scale)
        name=row['sample_id'];colored.add_geometry(mesh,node_name=name,geom_name=name)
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
        n=len(positions);f=len(faces);filename=f'preview_{len(previews):03d}.bin'
        with (out/filename).open('wb') as stream:
            stream.write(struct.pack('<4sIII',b'MSH1',n,f,0));stream.write(positions.tobytes());stream.write(faces.tobytes());stream.write(colors[nearest].tobytes())
        previews.append(dict(file=filename,label=b.get('label','Room structure'),color=color,faces=f))
        entries.append(dict(sample_id=name,label=b.get('label','Room structure'),native_faces=len(mesh.faces),preview_faces=f,empty=False))
    if not previews:raise RuntimeError('Inference produced empty meshes for all boxes. Check box placement and dimensions.')
    full.export(out/'scene_textured_full.glb');plain.export(out/'scene_plain_full.glb');semantic.export(out/'scene_semantic_full.glb')
    trimesh.util.concatenate(list(colored.geometry.values())).export(out/'scene_textured_full.ply')
    import zipfile
    write(out/'manifest.json',dict(complete=True,previews=previews,objects=entries,units='original MoGe3 estimated units',
        texture='trained texture flow and decoder; full-resolution GLB has native UV/PBR, PLY has learned vertex base colors',
        checkpoints=dict(ss=str(SS),shape=str(SHAPE),texture=read(w.root('000','shape')/'manifest.json')['models']['texture']),
        downloads=['scene_textured_full.glb','scene_plain_full.glb','scene_semantic_full.glb','scene_textured_full.ply','full_resolution.zip']))
    with zipfile.ZipFile(out/'full_resolution.zip','w',compression=zipfile.ZIP_STORED) as archive:
        for path in sorted(out.glob('scene_*_full.*')):archive.write(path,path.name)
        for path in [run/'boxes.json',run/'coordinate_frame.json',out/'manifest.json',run/'options.json']:archive.write(path,path.name)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage');parser.add_argument('job',type=Path);parser.add_argument('--run',type=Path)
    args=parser.parse_args();os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    if args.stage in ('depth','detect'):globals()[args.stage](args.job)
    elif args.stage=='inputs':setup_inputs(args.job,args.run)
    elif args.stage in ('prepare','generate','export'):globals()[args.stage](args.job,args.run)
    else:
        # A room-only run still needs chunk SS; object SS has no targets.
        if args.stage=='objects' and not read(args.run/'boxes.json')['objects']:return
        guided(args.job,args.run,args.stage)

if __name__=='__main__':main()
