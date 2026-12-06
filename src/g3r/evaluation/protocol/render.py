"""CUDA depth and geometric view-space normals, OpenCV calibrated cameras."""
import numpy as np
import torch


class Renderer:
    def __init__(self, device='cuda:0', max_faces_per_batch=1000000):
        import nvdiffrast.torch as dr
        self.dr = dr; self.device = device
        self.ctx = dr.RasterizeCudaContext(device=device)
        self.max_faces_per_batch = max_faces_per_batch

    @torch.inference_mode()
    def __call__(self, mesh, camera, resolution, near=.01, far=100.):
        width, height = resolution
        if not len(mesh.faces):
            return dict(depth=np.zeros((height,width),np.float32), normal=np.zeros((height,width,3),np.float32))
        if len(mesh.faces)>self.max_faces_per_batch:
            # Native whole scenes can exceed the rasterizer's practical primitive
            # limits. Render independent triangle batches and compose exact depth
            # winners; never decimate or drop geometry for image metrics.
            result=None
            vertices=np.asarray(mesh.vertices);faces=np.asarray(mesh.faces)
            for start in range(0,len(faces),self.max_faces_per_batch):
                selected=faces[start:start+self.max_faces_per_batch]
                local_vertices=vertices[selected].reshape(-1,3)
                local_faces=np.arange(len(local_vertices),dtype=np.int32).reshape(-1,3)
                current=self._arrays(local_vertices,local_faces,camera,resolution,near,far)
                if result is None:
                    result=current
                else:
                    take=(current['depth']>0)&((result['depth']<=0)|(current['depth']<result['depth']))
                    for key in ('depth','normal'): result[key][take]=current[key][take]
            return result
        return self._arrays(np.asarray(mesh.vertices),np.asarray(mesh.faces),camera,resolution,near,far)

    @torch.inference_mode()
    def _arrays(self, mesh_vertices, mesh_faces, camera, resolution, near, far):
        width,height=resolution
        k = np.array(camera['intrinsics_rgb_pixels'], dtype=float, copy=True)
        k[0] *= width/camera['width']; k[1] *= height/camera['height']
        e = torch.tensor(camera['world_to_camera'], device=self.device, dtype=torch.float32)
        vertices = torch.tensor(mesh_vertices, device=self.device, dtype=torch.float32)
        vertices = vertices @ e[:3,:3].T+e[:3,3]
        faces = torch.tensor(mesh_faces, device=self.device, dtype=torch.int32)
        x,y,z = vertices.unbind(-1)
        # Raster row zero has NDC y=-1: directly encode OpenCV's top-down y.
        clip = torch.stack([2*(k[0,0]*x+k[0,1]*y+k[0,2]*z)/width-z,
                            2*(k[1,0]*x+k[1,1]*y+k[1,2]*z)/height-z,
                            (far+near)/(far-near)*z-2*far*near/(far-near), z],-1)[None]
        rast,_ = self.dr.rasterize(self.ctx, clip.contiguous(), faces, resolution=[height,width])
        depth = self.dr.interpolate(vertices[None,:,2:3].contiguous(),rast,faces)[0][0,:,:,0]
        tri = vertices[faces.long()]
        normals = torch.nn.functional.normalize(torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1),dim=-1)
        # Two-sided geometry; orient every visible face toward the camera.
        normals = torch.where((normals*tri[:,0]).sum(-1,keepdim=True)>0,-normals,normals)
        ids = rast[0,:,:,3].long()-1; mask = ids>=0
        normal = torch.where(mask[...,None],normals[ids.clamp_min(0)],0.)
        depth = torch.where(mask,depth,0.)
        return dict(depth=depth.cpu().numpy(),normal=normal.cpu().numpy())


class Perceptual:
    def __init__(self, alexnet_path, clip_path, device='cuda:0'):
        import lpips
        from transformers import CLIPModel, CLIPImageProcessor
        from pathlib import Path
        self.device = device
        if not Path(alexnet_path).is_file() or not Path(clip_path).is_dir():
            raise FileNotFoundError('Provide pretrained AlexNet weights and local CLIP model directory; no random fallback')
        # lpips loads official pretrained AlexNet through torchvision's hub cache.
        # Put a symlink into a pipeline-specific torch cache before constructing it.
        cache = Path(alexnet_path).resolve().parent/'torch/hub/checkpoints'
        cache.mkdir(parents=True,exist_ok=True)
        target = cache/'alexnet-owt-7be5be79.pth'
        if not target.exists(): target.symlink_to(Path(alexnet_path).resolve())
        torch.hub.set_dir(str(cache.parent))
        self.lpips = lpips.LPIPS(net='alex',version='0.1',verbose=False).to(device).eval()
        self.clip = CLIPModel.from_pretrained(clip_path,local_files_only=True).to(device).eval()
        self.processor = CLIPImageProcessor.from_pretrained(clip_path,local_files_only=True)

    @torch.inference_mode()
    def __call__(self, pred, gt):
        from PIL import Image
        tensors = torch.from_numpy(np.stack([pred,gt])).permute(0,3,1,2).float().to(self.device)/127.5-1
        lpips = float(self.lpips(tensors[:1],tensors[1:]).item())
        inputs = self.processor(images=[Image.fromarray(pred),Image.fromarray(gt)],return_tensors='pt')
        feats = self.clip.get_image_features(pixel_values=inputs.pixel_values.to(self.device))
        # Some newer transformers return a model output instead of a bare tensor.
        if not isinstance(feats,torch.Tensor): feats = feats.pooler_output
        feats = torch.nn.functional.normalize(feats.float(),dim=-1)
        return dict(lpips=lpips,clip_cosine=float((feats[0]*feats[1]).sum().clamp(-1,1).item()))
