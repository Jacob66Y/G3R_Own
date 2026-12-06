"""Same sparse PBR interpolation, with query count kept out of JIT signatures.

The installed weighted-sum kernel specializes AND autotunes on the exact number
of sampled mesh vertices. Each new simplified mesh triggers new compilation.
Here the eight-neighbor arithmetic and CUDA neighbor map remain unchanged;
only the independent output-row count is a runtime value.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['M'])
def weighted_sum(input,indices,weight,output,M,C:tl.constexpr,V:tl.constexpr,
                 BM:tl.constexpr=16,BK:tl.constexpr=8):
    rows=tl.program_id(0)*BM+tl.arange(0,BM)
    channels=tl.arange(0,BK)
    accumulator=tl.zeros((BM,BK),tl.float32)
    for v in range(V):
        index=tl.load(indices+rows*V+v,mask=rows<M,other=0xffffffff)
        values=tl.load(input+index[:,None]*C+channels[None,:],
                       mask=(rows[:,None]<M)&(channels[None,:]<C)&(index[:,None]!=0xffffffff),other=0.)
        w=tl.load(weight+rows*V+v,mask=rows<M,other=0.)
        accumulator+=values*w[:,None]
    tl.store(output+rows[:,None]*C+channels[None,:],accumulator.to(input.dtype.element_ty),
             mask=(rows[:,None]<M)&(channels[None,:]<C))


def query_attrs(volume,xyz):
    from flex_gemm.ops import utils,grid_sample
    from flex_gemm import kernels
    if volume.attrs.shape[1]!=6 or volume.attrs.dtype!=torch.float32:
        raise ValueError('Fast PBR interpolation is validated for six float32 attributes')
    points=((xyz-volume.origin)/volume.voxel_size).reshape(1,-1,3)
    coords=torch.cat([torch.zeros_like(volume.coords[...,:1]),volume.coords],dim=-1).int()
    _,width,height,depth=volume.voxel_shape[-4:]
    keys,values=utils.init_hashmap(volume.voxel_shape,int(grid_sample.HASHMAP_RATIO*len(coords)),coords.device)
    indices,weights=kernels.cuda.hashmap_build_grid_sample_3d_trilinear_neighbor_map_weight(
        keys,values,coords,points,width,height,depth)
    indices=indices.view(-1,8);weights=weights.view(-1,8)
    count=len(indices)
    result=torch.empty((count,6),dtype=volume.attrs.dtype,device=volume.attrs.device)
    if count:
        weighted_sum[(triton.cdiv(count,16),)](volume.attrs,indices,weights,result,count,6,8,
                                             num_warps=2,num_stages=2)
    return result
