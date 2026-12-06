"""Vectorized exact exposed voxel faces, with the native triangulation and winding."""
import numpy as np

def binary_occupancy_surface(volume):
    volume=np.asarray(volume,dtype=bool);quads=[]
    directions=(
        (0,-1,((0,0,0),(0,0,1),(0,1,1),(0,1,0))),
        (0,1,((1,0,0),(1,1,0),(1,1,1),(1,0,1))),
        (1,-1,((0,0,0),(1,0,0),(1,0,1),(0,0,1))),
        (1,1,((0,1,0),(0,1,1),(1,1,1),(1,1,0))),
        (2,-1,((0,0,0),(0,1,0),(1,1,0),(1,0,0))),
        (2,1,((0,0,1),(1,0,1),(1,1,1),(0,1,1))))
    for axis,sign,corners in directions:
        neighbors=np.roll(volume,-sign,axis=axis)
        edge=[slice(None)]*3;edge[axis]=-1 if sign==1 else 0;neighbors[tuple(edge)]=False
        cells=np.argwhere(volume&~neighbors)
        if len(cells):quads.append(cells[:,None,:]+np.asarray(corners)[None])
    if not quads:return np.empty((0,3),float),np.empty((0,3),np.int64)
    q=np.concatenate(quads).reshape(-1,3);ny,nz=volume.shape[1]+1,volume.shape[2]+1
    encoded=(q[:,0]*ny+q[:,1])*nz+q[:,2];unique,inverse=np.unique(encoded,return_inverse=True)
    vertices=np.stack([unique//(ny*nz),(unique//nz)%ny,unique%nz],1).astype(float)
    ids=inverse.reshape(-1,4);faces=np.stack([ids[:,[0,1,2]],ids[:,[0,2,3]]],1).reshape(-1,3)
    return vertices,faces
