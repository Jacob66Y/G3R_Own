"""The original Open3D radius predicate with bounded neighbor enumeration.

Open3D 0.19 keeps a point iff SearchRadius returns MORE than nb_points.
SearchHybrid uses the same KD tree, squared-distance arithmetic and strict
radius boundary, but retains at most nb_points+1 neighbors. Additional
neighbors cannot affect this boolean predicate. Input order is retained.
"""
import time
import numpy as np


def remove_radius_outlier(pcd,nb_points=10,radius=.1):
    import open3d as o3d
    if o3d.__version__!='0.19.0' or nb_points<1 or radius<=0:
        return pcd.remove_radius_outlier(nb_points=nb_points,radius=radius)
    start=time.monotonic();points=np.asarray(pcd.points)
    if not len(points):return pcd.select_by_index([]),[]
    tree=o3d.geometry.KDTreeFlann(pcd);query=tree.search_hybrid_vector_3d
    indices=[i for i,point in enumerate(points) if query(point,radius,nb_points+1)[0]>nb_points]
    result=pcd.select_by_index(indices)
    print(f'[EXACT RADIUS] {len(points)} -> {len(indices)} points in {time.monotonic()-start:.3f}s',flush=True)
    return result,indices
