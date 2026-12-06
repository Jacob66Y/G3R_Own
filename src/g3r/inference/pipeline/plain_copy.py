"""Stream an unsimplified plain PLY delivery without loading a Trimesh object."""
from pathlib import Path

import numpy as np
from plyfile import PlyData


def copy_plain(source, target, limit=500_000_000):
    """Return False for inputs requiring the original bounded export path.

    Match ``pure(mesh).export``: float32 XYZ and int32 triangles only. Drop
    colors/normals from the delivery copy; leave the native source untouched.
    The caller must not need the returned Trimesh of the original exporter.
    """
    source, target = Path(source), Path(target)
    if source.suffix.lower() != '.ply':
        return False
    try:
        data = PlyData.read(source, mmap='r', known_list_len={'face': {'vertex_indices': 3}})
    except (ValueError, KeyError):
        return False
    if data.text or data.byte_order != '<' or set(e.name for e in data.elements) != {'vertex', 'face'}:
        return False
    vertices, faces = data['vertex'].data, data['face'].data
    if not {'x', 'y', 'z'} <= set(vertices.dtype.names):
        return False
    if 'vertex_indices' not in faces.dtype.names or faces['vertex_indices'].shape[1:] != (3,):
        return False
    if len(vertices) > np.iinfo(np.int32).max:
        return False
    header = ('ply\nformat binary_little_endian 1.0\n'
              f'element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n'
              f'element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n').encode('ascii')
    if len(header) + len(vertices)*12 + len(faces)*13 >= limit:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + '.tmp')
    with temporary.open('wb') as output:
        output.write(header)
        for start in range(0, len(vertices), 1_000_000):
            part = vertices[start:start+1_000_000]
            xyz = np.empty((len(part), 3), dtype='<f4')
            for j, name in enumerate(['x', 'y', 'z']):
                xyz[:, j] = part[name]
            output.write(xyz.tobytes())
        for start in range(0, len(faces), 1_000_000):
            part = faces[start:start+1_000_000]['vertex_indices']
            block = np.empty(len(part), dtype=[('count', 'u1'), ('indices', '<i4', (3,))])
            block['count'] = 3
            block['indices'] = part
            output.write(block.tobytes())
    temporary.replace(target)
    return True
