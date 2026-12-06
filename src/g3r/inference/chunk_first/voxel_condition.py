"""Exact cubical-union SDF on the aligned native32/native64 query lattices.

No dilation, hole filling, hull or surface-only conversion. Occupied SS cells
are solid boxes. Native32 points lie on native64 cell boundaries.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.special import expit

def fields(occ):
 occ=np.asarray(occ,dtype=bool)
 assert occ.shape==(64,64,64)
 if not occ.any():return {n:(np.ones((n,n,n),np.float32),np.zeros((n,n,n),np.float32)) for n in (32,64)}
 # At these query points the nearest point of an axis-aligned boundary square
 # lies on the half-voxel lattice. Rasterizing all nine lattice points per
 # exposed unit face therefore gives the exact Euclidean distance here.
 boundary=np.zeros((129,129,129),bool)
 for axis in range(3):
  pad=[(0,0)]*3;pad[axis]=(1,1);p=np.pad(occ,pad)
  a=[slice(None)]*3;b=a.copy();a[axis]=slice(None,-1);b[axis]=slice(1,None)
  faces=np.argwhere(p[tuple(a)]!=p[tuple(b)]);other=[i for i in range(3) if i!=axis]
  for i in range(3):
   for j in range(3):
    ix=faces*2;ix[:,other[0]]+=i;ix[:,other[1]]+=j;boundary[tuple(ix.T)]=True
 distance=distance_transform_edt(~boundary,sampling=1/128)
 result={}
 for n in (32,64):
  ix=np.arange(n)*(128//n)+(64//n);d=distance[np.ix_(ix,ix,ix)].copy()
  if n==64:inside=occ
  else:inside=occ.reshape(32,2,32,2,32,2).any(axis=(1,3,5))
  d[inside]*=-1
  result[n]=(d.astype(np.float32),expit(-d/.03125).astype(np.float32))
 assert np.array_equal(result[64][0]<0,occ)
 return result
