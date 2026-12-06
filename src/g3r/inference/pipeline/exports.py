"""Native PBR atlas export with shared room texture-volume references."""
from pathlib import Path
import gc,json,os
import numpy as np
import torch,trimesh
from scipy.spatial import cKDTree
from PIL import Image
from .common import write as write_json
from .performance import cleanup, enabled as fast_enabled, cached_bake_surface
from g3r.visualization.simplify import simplify
LIMIT=500_000_000
TARGET=450_000_000
def texture_sampler(tree):
    tree['samplers']=[dict(magFilter=9729,minFilter=9729,wrapS=33071,wrapT=33071)]
    for texture in tree.get('textures',[]):texture['sampler']=0

def wire_mesh(box,crop=False):
    import itertools
    center=np.asarray(box['cube_center_xyz_m'] if crop else box['perturbed_center_xyz_m'])
    rotation=np.asarray(box['cube_rotation_matrix_local_to_world'] if crop else box['perturbed_rotation_matrix_local_to_world'])
    size=np.full(3,box['cube_side_m']) if crop else np.asarray(box['perturbed_size_local_xyz_m'])
    vertices=np.asarray(list(itertools.product((-.5,.5),repeat=3)))*size@rotation.T+center
    edges=[(a,b) for a in range(8) for b in range(a+1,8) if (a^b) in (1,2,4)]
    lines=[trimesh.creation.cylinder(radius=.002,sections=6,segment=vertices[[a,b]]) for a,b in edges]
    mesh=trimesh.util.concatenate(lines)
    mesh.visual.vertex_colors=[40,200,220,255] if crop else [40,230,80,255]
    return mesh

def pure(mesh):
    if isinstance(mesh,trimesh.Scene):
        meshes=[m for m in mesh.geometry.values() if isinstance(m,trimesh.Trimesh)]
        mesh=trimesh.util.concatenate(meshes) if meshes else trimesh.Trimesh(vertices=np.empty((0,3)),faces=np.empty((0,3),np.int64),process=False)
    if not len(mesh.vertices):
        return trimesh.Trimesh(vertices=np.empty((0,3)),faces=np.empty((0,3),np.int64),process=False)
    return trimesh.Trimesh(np.asarray(mesh.vertices),np.asarray(mesh.faces),process=False)

def bounded_plain(source,target,keep_color=False):
    """Keep the native source intact; simplify only an oversized delivery copy."""
    mesh=trimesh.load(source,force='mesh',process=False)
    geometry=mesh if keep_color and isinstance(mesh,trimesh.Trimesh) else pure(mesh)
    geometry.export(target)
    if target.stat().st_size>=LIMIT:
        original_faces=len(geometry.faces)
        budget=max(100,int(original_faces*TARGET/target.stat().st_size))
        for attempt in range(6):
            from g3r.storage import phases
            phases.gpu('mesh_simplification')
            with phases.timed('mesh_simplification'):geometry=simplify(geometry,budget)
            phases.cpu('mesh_serialization')
            if keep_color and isinstance(mesh,trimesh.Trimesh) and mesh.visual.kind=='vertex':
                nearest=cKDTree(mesh.vertices).query(geometry.vertices,workers=4)[1]
                geometry.visual.vertex_colors=mesh.visual.vertex_colors[nearest]
            geometry.export(target)
            size=target.stat().st_size
            if size<LIMIT:break
            budget=max(4,min(budget//2,int(len(geometry.faces)*TARGET/size*.8)))
        if target.stat().st_size>=LIMIT:raise ValueError('Mesh simplifier could not meet export byte limit: '+str(target))
    return geometry

@torch.inference_mode()
def bake_native(source,out,face_budget=None,texture_size=2048):
    import o_voxel
    data=torch.load(source,map_location='cpu',weights_only=False,mmap=True)
    if 'volume_reference' in data:
        shared=torch.load(data['volume_reference'],map_location='cpu',weights_only=False,mmap=True)
        data=dict(shared,**data)
    faces=len(data['faces'])
    if face_budget is None:face_budget=faces
    result=o_voxel.postprocess.to_glb(data['vertices'].cuda(),data['faces'].cuda(),data['attrs'].cuda(),data['coords'].cuda(),
        data['layout'],data['aabb'],voxel_size=data['voxel_size'],decimation_target=face_budget,
        texture_size=texture_size,remesh=False,verbose=False,use_tqdm=False)
    restore=np.eye(4);restore[:3,:3]=[[1,0,0],[0,0,-1],[0,1,0]]
    result.apply_transform(restore);result.apply_transform(np.asarray(data['bbox_to_world']))
    assert isinstance(result.visual,trimesh.visual.TextureVisuals) and result.visual.material.baseColorTexture is not None
    result.export(out)
    del data;gc.collect();torch.cuda.empty_cache()
    return result

@torch.inference_mode()
def bake(source,out,face_budget=None,texture_size=2048,executor=None,on_complete=None):
    """Preserve geometry with a fast triangle atlas of native predicted PBR.

    Each triangle gets a 2x2 patch whose first three texel centers reproduce
    its corner attributes. The fourth extrapolates the affine corner field.
    Linear sampling without mipmaps avoids cross-triangle atlas bleeding.
    """
    data=torch.load(source,map_location='cpu',weights_only=False,mmap=True)
    if 'volume_reference' in data:
        shared=torch.load(data['volume_reference'],map_location='cpu',weights_only=False,mmap=True)
        data=dict(shared,**data)
    vertices=data['vertices'].numpy();faces=data['faces'].numpy().astype(np.int64)
    geometry=trimesh.Trimesh(vertices,faces,process=False)
    attrs=None
    if face_budget is None or len(faces)<=face_budget:
        attrs=np.load(source.parent/'vertex_pbr.npy',mmap_mode='r')
        assert len(attrs)==len(vertices) and attrs.shape[1]==6
    original_faces=len(faces)
    surface_cache=None
    if face_budget is not None and face_budget<len(faces):
        import cumesh
        surface_points=None
        if fast_enabled():
            geometry,surface_points,surface_cache=cached_bake_surface(vertices,faces,face_budget)
        else:
            original_vertices=torch.from_numpy(vertices).float().cuda()
            original_indices=torch.from_numpy(faces).int().cuda()
            source_bvh=cumesh.cuBVH(original_vertices,original_indices)
            geometry=simplify(geometry,face_budget)
        # Query the original predicted PBR volume on the simplified surface.
        from g3r.representations.mesh import MeshWithVoxel
        dims=np.rint((np.asarray(data['aabb'])[1]-np.asarray(data['aabb'])[0])/data['voxel_size']).astype(int)
        if os.environ.get('GENRECON_CACHE_BAKE_VOLUME','0')=='1':
            from .bake_volume_cache import gpu_volume
            gpu_coords,gpu_attrs=gpu_volume(data)
        else:gpu_coords,gpu_attrs=data['coords'].cuda(),data['attrs'].cuda()
        volume=MeshWithVoxel(torch.from_numpy(geometry.vertices).float().cuda(),torch.from_numpy(geometry.faces).int().cuda(),
            origin=data['origin'],voxel_size=data['voxel_size'],coords=gpu_coords,attrs=gpu_attrs,
            voxel_shape=torch.Size([1,6,*dims.tolist()]),layout=data['layout'])
        queried=[]
        for i in range(0,len(geometry.vertices),100000):
            if surface_points is not None:
                surface=torch.tensor(surface_points[i:i+100000],device='cuda',dtype=torch.float32)
            else:
                point=torch.tensor(geometry.vertices[i:i+100000],device='cuda',dtype=torch.float32)
                _,face_ids,bary=source_bvh.unsigned_distance(point,return_uvw=True)
                surface=(original_vertices[original_indices[face_ids].long()]*bary[:,:,None]).sum(1)
            if os.environ.get('GENRECON_DYNAMIC_PBR','0')=='1':
                from .dynamic_pbr import query_attrs
                values=query_attrs(volume,surface)
            else:values=volume.query_attrs(surface)
            queried.append(values.float().cpu())
        attrs=torch.cat(queried).numpy()
        del volume,queried,gpu_coords,gpu_attrs
        if surface_points is None:del source_bvh,original_vertices,original_indices
        del surface_points;cleanup()
    matrix=np.asarray(data['bbox_to_world'])
    if executor is not None:
        return executor.submit(finish_atlas,geometry,attrs,matrix,out,original_faces,surface_cache,on_complete)
    result=finish_atlas(geometry,attrs,matrix,out,original_faces,surface_cache,on_complete)
    del data,geometry;cleanup()
    return result


def finish_atlas(geometry,attrs,matrix,out,original_faces,surface_cache=None,on_complete=None):
    """Pure CPU atlas construction and serialization; safe for bounded threads."""
    vertices=np.asarray(geometry.vertices);faces=np.asarray(geometry.faces)
    n=len(faces);tiles=int(np.ceil(np.sqrt(n)));resolution=1<<int(np.ceil(np.log2(max(2,tiles*2))))
    ids=np.arange(n);r=(ids//tiles)*2;c=(ids%tiles)*2
    packed=np.rint(np.clip(attrs,0,1)*255).astype(np.uint8)
    base=np.zeros((resolution,resolution,4),np.uint8)
    mr=np.zeros((resolution,resolution,3),np.uint8)
    for corner,(dr,dc) in enumerate([(0,0),(0,1),(1,0),(1,1)]):
        if corner<3:values=packed[faces[:,corner]]
        else:values=np.clip(packed[faces[:,1]].astype(np.int16)+packed[faces[:,2]].astype(np.int16)-packed[faces[:,0]].astype(np.int16),0,255).astype(np.uint8)
        base[r+dr,c+dc,:3]=values[:,:3];base[r+dr,c+dc,3]=values[:,5]
        mr[r+dr,c+dc,1]=values[:,4];mr[r+dr,c+dc,2]=values[:,3]
    uv=np.empty((n,3,2),np.float32)
    for corner,(dr,dc) in enumerate([(0,0),(0,1),(1,0)]):
        uv[:,corner,0]=(c+dc+.5)/resolution;uv[:,corner,1]=1-(r+dr+.5)/resolution
    from .lossless_png import configure as png_image
    material=trimesh.visual.material.PBRMaterial(baseColorTexture=png_image(Image.fromarray(base)),
        baseColorFactor=[255,255,255,255],metallicRoughnessTexture=png_image(Image.fromarray(mr)),
        metallicFactor=1.,roughnessFactor=1.,alphaMode='OPAQUE',doubleSided=True)
    flat=faces.reshape(-1)
    result=trimesh.Trimesh(vertices=vertices[flat],faces=np.arange(len(flat)).reshape(-1,3),
        vertex_normals=geometry.vertex_normals[flat],process=False,
        visual=trimesh.visual.TextureVisuals(uv=uv.reshape(-1,2),material=material))
    result.apply_transform(matrix)
    result.export(out,tree_postprocessor=texture_sampler)
    write_json(out.with_suffix('.texture.json'),dict(true_UV_PBR=True,UV_layout='per-triangle 2x2 texel atlas',
        bake_surface_cache=surface_cache,
        color_source='native predicted PBR at original vertices; native volume queried after simplification',
        sampler='linear, no mipmaps, clamp to edge',atlas_resolution=resolution,original_faces=original_faces,
        exported_faces=n,geometry_unchanged=n==original_faces,coordinate_frame='aligned COLMAP world Z-up metres'))
    print('[UV/PBR atlas exported]',out.name,n,'faces',out.stat().st_size,'bytes',flush=True)
    if on_complete is not None:on_complete(result)
    return result
