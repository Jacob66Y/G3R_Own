import numpy as np

def bbox_wireframe(corners, path):
    """Write the eight corners/12 edges as a red line mesh in world coordinates."""
    corners=np.asarray(corners,np.float32); edges=np.array([(0,1),(0,2),(1,3),(2,3),(4,5),(4,6),(5,7),(6,7),(0,4),(1,5),(2,6),(3,7)],np.int64)
    # Represent each edge by a thin degenerate-free cylinder-like pair of faces
    # is unnecessary for inspection; PLY line elements are supported by most viewers.
    with open(path,'w') as f:
        f.write('ply\nformat ascii 1.0\n');f.write(f'element vertex {len(corners)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n');f.write(f'element edge {len(edges)}\nproperty int vertex1\nproperty int vertex2\nend_header\n')
        for p in corners:f.write(f'{p[0]} {p[1]} {p[2]} 255 40 40\n')
        for a,b in edges:f.write(f'{a} {b}\n')
