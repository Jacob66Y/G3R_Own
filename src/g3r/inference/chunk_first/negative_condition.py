"""Map neighboring SS occupancies through world coordinates into C1's fixed grid."""
import numpy as np

def conservative_resample(occupancy,source_to_world,target_to_world):
 """Rasterize overlapping target cells using each transformed source-cell AABB.

 This conservative overapproximation preserves thin source occupancies that
 fall between target centers. It does not claim exact oriented-cell overlap.
 """
 occ=np.asarray(occupancy,dtype=bool);assert occ.shape==(64,64,64)
 if not occ.any():return np.zeros_like(occ)
 m=np.linalg.solve(np.asarray(target_to_world),np.asarray(source_to_world))
 q=(np.argwhere(occ)+.5)/64-.5
 centers=q@m[:3,:3].T+m[:3,3]
 half=np.abs(m[:3,:3]).sum(1)/(2*64)
 lo=np.floor((centers-half+.5)*64+1e-8).astype(np.int64)
 hi=np.ceil((centers+half+.5)*64-1e-8).astype(np.int64)-1
 valid=((hi>=0)&(lo<64)&(hi>=lo)).all(1)
 lo=lo[valid].clip(0,63);hi=hi[valid].clip(0,63)+1
 diff=np.zeros((65,65,65),np.int32)
 for bits in np.ndindex(2,2,2):
  ix=[hi[:,axis] if upper else lo[:,axis] for axis,upper in enumerate(bits)]
  np.add.at(diff,tuple(ix),(-1)**sum(bits))
 return diff.cumsum(0).cumsum(1).cumsum(2)[:64,:64,:64]>0

def resample(occupancy, source_to_world, target_to_world, resolution=64):
 occupancy=np.asarray(occupancy,dtype=bool);assert occupancy.shape==(64,64,64)
 axes=(np.arange(resolution)+.5)/resolution-.5
 q=np.stack(np.meshgrid(axes,axes,axes,indexing='ij'),-1).reshape(-1,3)
 target=np.asarray(target_to_world,dtype=np.float64);source=np.asarray(source_to_world,dtype=np.float64)
 world=q@target[:3,:3].T+target[:3,3]
 local=(world-source[:3,3])@np.linalg.inv(source[:3,:3]).T
 ix=np.floor((local+.5)*64).astype(np.int64);valid=((ix>=0)&(ix<64)).all(1)
 inside=np.zeros(len(q),bool);inside[valid]=occupancy[tuple(ix[valid].T)]
 return inside.reshape((resolution,)*3)

def union_neighbors(rows, target_row, eligible_ids, loader, method):
 result=np.zeros((64,)*3,bool);records=[]
 for row in rows:
  if row['sample_id']==target_row['sample_id']:continue
  if row['box']['node_id'] not in eligible_ids:continue
  occ=loader(row,method);mask=resample(occ,row['bbox_to_world'],target_row['bbox_to_world']);result|=mask
  records.append(dict(sample_id=row['sample_id'],node_id=row['box']['node_id'],source_occupied=int(occ.sum()),inside_target_crop=int(mask.sum()),source_bbox_to_world=row['bbox_to_world']))
 assert {r['node_id'] for r in records}==set(eligible_ids)
 assert target_row['box']['node_id'] not in set(eligible_ids)
 return result,records
