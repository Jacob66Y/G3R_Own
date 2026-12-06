import torch
from pathlib import Path


def interpolation_plan(cache, world, dimensions):
    """Original centre-bounded XY/walls, above-floor clamp, now at native shape32.

    No mask ever changes GT support. Only the global feature is zero outside
    room/source bounds or below world z=0. Camera transforms and weights are FP32.
    """
    transform = cache['world_to_chunk0'].float()
    p = world.float() @ transform[:3, :3].T + transform[:3, 3]
    q = (p-cache['origin_chunk0'].float())*32-.5
    maximum = torch.tensor(cache['dims_xyz'], dtype=torch.float32)-1
    q = q.clone()
    floor_band = (world[:, 2] >= 0) & (q[:, 2] < 0)
    q[floor_band, 2] = 0
    upper = torch.tensor([dimensions['width'], dimensions['length'], 2.7], dtype=torch.float32)
    valid = ((world >= 0) & (world <= upper)).all(1) & ((q >= 0) & (q <= maximum)).all(1)
    q = torch.minimum(torch.maximum(q, torch.zeros_like(q)), maximum)
    lo = q.floor().long(); fraction = q-lo.float()
    keys, weights = [], []
    dims = cache['dims_xyz']
    for x in (0, 1):
        for y in (0, 1):
            for z in (0, 1):
                offset = torch.tensor([x, y, z]); ijk = torch.minimum(lo+offset, maximum.long())
                keys.append(ijk[:, 0]*dims[1]*dims[2]+ijk[:, 1]*dims[2]+ijk[:, 2])
                weights.append(torch.where(offset.bool(), fraction, 1-fraction).prod(1)*valid)
    return torch.stack(keys), torch.stack(weights), valid

@torch.no_grad()
def shape_global_field(scene, sage_root, output, dino, aggregator, batch=256):
    """Build native GenRecon shape32 lattice using the released sparse aggregator.

    Image selection is native cap32/seed42. DINO uses the original FP32 encoding
    path; tokens are then cast to the shape model's BF16 before aggregation;
    point positions, intrinsics and extrinsics are FP32 with autocast disabled
    during projection. Save aggregator outputs in their native resulting dtype;
    do not add an FP16 storage cast (the residual mean can promote to FP32).
    """
    from g3r.data.scene_images.get_chunks import SageGtChunker
    from g3r.data.scene_images.get_images import SageImageSelecter
    from g3r.preparation.global_layout import global_grid_layout
    from g3r.modules.cond_3D.projection import project_features_on_points
    from g3r.modules.cond_3D.sparse_projection import Projection
    from g3r.modules.sparse import SparseTensor
    directory = output/'scene_cache'/scene
    path = directory/'shape_global.pt'
    directory.mkdir(parents=True, exist_ok=True)
    scene_root = sage_root/'renders_room'/scene
    _, w2cs, _, relative = SageGtChunker(min_overlap_factor=4).get_chunks(scene_root, directory)
    selected = SageImageSelecter().get_images(w2cs, scene_root/'transforms.json', 32, directory, seed=42)
    if selected.chunk_indices != list(range(len(w2cs))): raise ValueError('Missing native chunk views')
    _, dims, mins = global_grid_layout(relative, 32)
    tokens = []
    with torch.autocast('cuda', enabled=False):
        for start in range(0, len(selected.scene_images_512), 4):
            tokens.append(dino(selected.scene_images_512[start:start+4]).cpu())
    features = torch.cat(tokens)[None].to(device='cuda', dtype=torch.bfloat16)
    extr = selected.scene_extrinsics_c0[None].cuda().float()
    intr = selected.scene_intrinsics[None].cuda().float()
    xyz = torch.stack(torch.meshgrid(*[torch.arange(n) for n in dims], indexing='ij'), -1).reshape(-1, 3)
    projection = Projection(grid_res=32, img_patch_res=32)
    values, counts = [], []
    for start in range(0, len(xyz), batch):
        coords = xyz[start:start+batch].cuda()
        points = (coords.float()+.5)/32 + (mins.cuda().float()-.5)
        with torch.autocast('cuda', enabled=False):
            projected, valid, _ = project_features_on_points(projection, points, features, extr, intr)
        sparse = SparseTensor(feats=projected[0].permute(1, 0, 2).contiguous(),
            coords=torch.cat([torch.zeros((len(coords), 1), dtype=torch.int32, device='cuda'), coords.int()], 1))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            result = aggregator(sparse, valid[0].T.contiguous()).feats
        values.append(result.cpu()); counts.append(valid[0].sum(0).cpu().to(torch.int16))
        if start % (batch*100) == 0: print('[shape global]', scene, start, '/', len(xyz), flush=True)
    cache = dict(field=torch.cat(values), valid_view_count=torch.cat(counts), dims_xyz=dims,
                 origin_chunk0=mins.float()-.5, world_to_chunk0=w2cs[0].float(),
                 resolution=32, grid_policy='original_genrecon_shape32_selected32_seed42_floor0',
                 camera_precision='float32', image_count=len(selected.scene_images_512))
    return cache
