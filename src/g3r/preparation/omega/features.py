"""DINO square crops + Omega original joint group, using saved ICP cameras."""
import random
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image
from .common import HERE,LAYERS,CHANNELS,existing,read,stamp
from .cameras import homogeneous,validate_cameras,blender_camera_to_opencv


def runtime_paths():
    # No fallback into an original project tree. Vendored extraction source is pinned.
    vendor=Path(__file__).resolve().parents[2]/'features/omega_vendor'
    if str(vendor) not in sys.path:sys.path.insert(0,str(vendor))


def concatenate_patches(dino,layers,prefix):
    """Square-layout check retained for full-width regression tests."""
    if dino.shape[1:]!=(1029,1024) or prefix!=17:raise ValueError('Unexpected prefix/token layout')
    selected=[layers[i][0,:,prefix:].cpu().bfloat16() for i in LAYERS]
    if any(t.shape!=(len(dino),1024,2048) for t in selected):raise ValueError('Unexpected Omega patch layout')
    return torch.cat([dino[:,5:].cpu().bfloat16()]+selected,-1).contiguous()


def dino_pixel_map(path,intrinsics,crop_box=None):
    """Original pixel centres -> old principal-point square512 crop."""
    with Image.open(path) as im:w,h=im.size
    left=top=0;side=w
    if crop_box is not None:left,top,side=crop_box
    elif w!=h:
        cx=float(intrinsics[0,2])*w;cy=float(intrinsics[1,2])*h
        side=int(2*min(cx,w-cx,cy,h-cy))
        left=max(0,min(int(round(cx-.5*side)),w-side))
        top=max(0,min(int(round(cy-.5*side)),h-side))
    if side<1:raise ValueError('Empty DINO crop')
    scale=512/side
    return torch.tensor([[scale,0,-scale*left+(scale-1)/2],
                         [0,scale,-scale*top+(scale-1)/2],[0,0,1]],dtype=torch.float32)


def resample_omega_patches(tokens,omega_hw,omega_from_original,dino_from_original,record):
    """Map rectangular/padded Omega features onto DINO32x32 patch centres."""
    h,w=omega_hw
    if h%16 or w%16 or tokens.ndim!=2 or tokens.shape[0]!=(h//16)*(w//16):raise ValueError('Invalid Omega patch layout')
    axis=(torch.arange(32,dtype=torch.float32)+.5)*16-.5
    yy,xx=torch.meshgrid(axis,axis,indexing='ij');points=torch.stack([xx,yy,torch.ones_like(xx)],-1)
    mapping=omega_from_original.float()@torch.linalg.inv(dino_from_original.float())
    mapped=points@mapping.T;uv=mapped[...,:2]/mapped[...,2:]
    pl,pt,_,_=record['padding_ltrb'];rw,rh=record['resized_wh']
    valid=(uv[...,0]>=pl-.5)&(uv[...,0]<pl+rw-.5)&(uv[...,1]>=pt-.5)&(uv[...,1]<pt+rh-.5)
    grid=2*(uv+.5)/torch.tensor([w,h])-1
    field=tokens.float().T.reshape(1,tokens.shape[-1],h//16,w//16)
    sampled=F.grid_sample(field,grid[None],mode='bilinear',padding_mode='border',align_corners=False)
    sampled=sampled[0].permute(1,2,0).reshape(1024,-1)
    return sampled.masked_fill(~valid.reshape(-1,1),0).bfloat16(),valid.reshape(-1)


def verify_raw_camera_reproduction(extrinsics,intrinsics,reference):
    e=homogeneous(extrinsics.cpu().float());k=intrinsics.cpu().float()
    if not torch.allclose(e,reference['raw_w2c'],atol=2e-3,rtol=2e-3):
        raise ValueError('Replayed Omega poses differ from ICP raw source; refusing mismatched feature/camera pairing')
    if not torch.allclose(k,reference['raw_K'],atol=.2,rtol=2e-3):raise ValueError('Replayed Omega intrinsics differ from ICP raw source')


def scene_images(scene_id,clean_root,scratch,sidecar):
    runtime_paths()
    from g3r.data.scene_images.get_chunks import SageGtChunker
    from g3r.data.scene_images.get_images import SageImageSelecter
    from g3r.preparation.global_layout import global_grid_layout
    root=existing(Path(clean_root)/'renders_room'/scene_id)
    _,w2cs,_,relative=SageGtChunker(min_overlap_factor=4).get_chunks(root,scratch)
    selector=SageImageSelecter();all_cameras=selector._get_cameras(root/'transforms.json')
    cameras=selector._prepare_scene_pool(selector._sample_scene_cameras(all_cameras,32,random.Random(42),m_original_to_chunk=w2cs))
    lookup={existing(p):i for i,p in enumerate(sidecar['paths'])}
    indices=[lookup[existing(c['img_path'])] for c in cameras]
    paths=[str(existing(c['img_path'])) for c in cameras]
    maps=torch.stack([dino_pixel_map(p,c['intrinsics'],c.get('crop_box')) for p,c in zip(paths,cameras)])
    intr,images,large=selector._process_images(paths,torch.stack([c['intrinsics'] for c in cameras]),[c.get('crop_box') for c in cameras])
    del large
    extr=torch.stack([blender_camera_to_opencv(c['c2w_blender']) for c in cameras]);validate_cameras(extr,intr)
    if not torch.allclose(extr,sidecar['gt_w2c'][indices],atol=2e-4,rtol=1e-5):
        raise ValueError('Dataset GT world/poses differ from saved ICP reference')
    converted=[]
    for i,a in zip(indices,maps):
        old_a=torch.tensor(sidecar['preprocessing'][i]['original_to_processed'],dtype=torch.float32)
        converted.append(a@torch.linalg.solve(old_a,sidecar['K'][i]))
    predicted_k=torch.stack(converted);predicted_k[:,:2]/=512
    predicted_e=sidecar['w2c'][indices].clone()
    validate_cameras(predicted_e,predicted_k)
    eligible=sidecar['eligible'][indices]
    if not eligible.any():raise ValueError('No eligible ICP lifting views in selected32 pool: '+scene_id)
    layout=existing(Path(clean_root)/'rooms_raw'/scene_id/f'layout_{scene_id}.json');grids={}
    for res in (16,32):
        _,dims,minimum=global_grid_layout(relative,res)
        grids[str(res)]=dict(resolution=res,dims_xyz=dims,origin_chunk0=minimum.float()-.5,world_to_chunk0=w2cs[0].float())
    refs=sidecar['dependencies']+[stamp(root/'transforms.json'),stamp(layout)]
    return images,dict(view_paths=paths,selected_indices=indices,selected_frame_ids=[sidecar['frame_ids'][i] for i in indices],
        gt_w2c=extr,gt_K=intr,grids=grids,dimensions=read(layout)['rooms'][0]['dimensions'],dependencies=refs,
        dino_from_original=maps,icp_w2c=predicted_e,icp_K=predicted_k,icp_view_valid=eligible,sidecar=sidecar,
        image_processing='legacy_dino512_plus_original_omega_balanced_reprojected',selected_views_cap=32,seed=42)


class Extractor:
    def __init__(self,omega_checkpoint,dino_root,omega_python):
        runtime_paths()
        from transformers import DINOv3ViTModel
        self.checkpoint=omega_checkpoint;self.omega_python=omega_python
        self.dino=DINOv3ViTModel.from_pretrained(str(existing(dino_root)),local_files_only=True).eval().requires_grad_(False).cuda()
        self.mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]

    @torch.inference_mode()
    def __call__(self,images,metadata):
        import os,subprocess,tempfile
        from .common import atomic_json,load_pt
        tokens=[];self.dino.cuda()
        print('[features] DINO',len(images),'views',flush=True)
        with torch.autocast('cuda',enabled=False):
            for start in range(0,len(images),4):
                im=(images[start:start+4].cuda()-self.mean)/self.std
                hidden=self.dino.embeddings(im.to(self.dino.embeddings.patch_embeddings.weight.dtype),bool_masked_pos=None)
                position=self.dino.rope_embeddings(im)
                for layer in self.dino.layer:hidden=layer(hidden,position_embeddings=position)
                tokens.append(F.layer_norm(hidden,hidden.shape[-1:]).cpu().bfloat16())
        dino=torch.cat(tokens)
        if dino.shape[1:]!=(1029,1024):raise ValueError('Unexpected DINO layout')
        del hidden,position,im
        self.dino.cpu();torch.cuda.empty_cache()
        with tempfile.TemporaryDirectory(prefix='omega_features_',dir=os.environ['TMPDIR']) as tmp:
            tmp=Path(tmp);request=tmp/'request.json';output=tmp/'omega.pt';sidecar=metadata['sidecar']
            atomic_json(request,dict(checkpoint=self.checkpoint,paths=sidecar['paths'],preprocessing=sidecar['preprocessing'],
                inference_config=sidecar['inference_config'],selected_indices=metadata['selected_indices'],output=str(output)))
            env=dict(os.environ,PYTHONPATH=os.environ.get('PYTHONPATH','')+':'+str(Path(__file__).resolve().parents[2]/'features/omega_vendor'));env.pop('PYTHONHOME',None)
            print('[features] Omega original joint group',len(sidecar['paths']),'views; existing runtime',self.omega_python,flush=True)
            subprocess.run([self.omega_python,'-u','-m','g3r.preparation.omega.omega_extract','--request',str(request)],env=env,check=True)
            omega=load_pt(output);verify_raw_camera_reproduction(omega['raw_w2c'],omega['raw_K'],sidecar)
            patches=torch.empty(len(images),1024,CHANNELS,dtype=torch.bfloat16);patches[:,:,:1024]=dino[:,5:];patch_valid=[]
            for j,i in enumerate(metadata['selected_indices']):
                record=sidecar['preprocessing'][i];mapping=torch.tensor(record['original_to_processed'])
                for n,layer in enumerate(LAYERS):
                    sampled,valid=resample_omega_patches(omega['layers'][str(layer)][j],omega['image_hw'],mapping,metadata['dino_from_original'][j],record)
                    patches[j,:,1024+n*2048:1024+(n+1)*2048]=sampled
                patch_valid.append(valid)
            if not torch.isfinite(patches).all():raise ValueError('Nonfinite feature cache')
            del omega
        valid=torch.stack(patch_valid)
        cameras=dict(gt=dict(w2c=metadata['gt_w2c'],K=metadata['gt_K'],patch_valid=valid),
            omega=dict(w2c=metadata['icp_w2c'],K=metadata['icp_K'],patch_valid=valid,view_valid=metadata['icp_view_valid']))
        saved={k:v for k,v in metadata.items() if k!='sidecar'}
        return dict(patches=patches,dino_special_tokens=dino[:,:5].contiguous(),cameras=cameras,
            omega_alignment=dict(method='saved_icp_S_selected',camera_file=sidecar['camera_path'],selection=sidecar['selection'],
                selected_transform=sidecar['selected_transform'],inference_frame_ids=sidecar['frame_ids']),
            layers=list(LAYERS),patch_hw=(32,32),feature_order=['dino']+[f'omega_{i}_frame_crossview' for i in LAYERS],
            omega_features='raw_attention_reprojected_bilinear_to_dino_grid',**saved)
