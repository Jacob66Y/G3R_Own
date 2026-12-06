import numpy as np
import torch
import trimesh
import cumesh

def simplify(mesh, target):
    if len(mesh.faces) <= target:
        return trimesh.Trimesh(mesh.vertices.copy(), mesh.faces.copy(), process=False)
    native = cumesh.CuMesh()
    native.init(torch.as_tensor(np.asarray(mesh.vertices), dtype=torch.float32, device='cuda'),
                torch.as_tensor(np.asarray(mesh.faces), dtype=torch.int32, device='cuda'))
    native.simplify(int(target))
    vertices, faces = native.read()
    result = trimesh.Trimesh(vertices.cpu().numpy(), faces.cpu().numpy(), process=False)
    assert len(result.faces) > 0 and np.isfinite(result.vertices).all()
    del native, vertices, faces
    return result
