"""GenRecon's observed-cloud chunker, driven by one case's fused TSDF.

Only the point loader differs from ScannetChunker: observations are TSDF
vertices rather than COLMAP points. All subsequent chunking methods are native.
"""
import copy
import os
import numpy as np
from g3r.data.scene_images.get_chunks import ScannetChunker
from pathlib import Path
from g3r.inference.pipeline.common import read,write,sha


class TsdfChunker(ScannetChunker):
    def _get_clean_points(self, path, out_path, **kwargs):
        import open3d as o3d
        mesh = o3d.io.read_triangle_mesh(str(path))
        points = np.asarray(mesh.vertices)
        if not len(points) or not np.isfinite(points).all():
            raise ValueError('Empty or nonfinite source TSDF')
        self.raw_count = len(points)
        pcd = o3d.geometry.PointCloud(mesh.vertices)
        del mesh
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.)
        if os.environ.get('GENRECON_EXACT_RADIUS_FILTER') == '1':
            from g3r.preparation.radius_filter_exact import remove_radius_outlier
            pcd, _ = remove_radius_outlier(pcd, nb_points=10, radius=.1)
        else:
            pcd, _ = pcd.remove_radius_outlier(nb_points=10, radius=.1)
        clean = np.asarray(pcd.points).copy()
        if len(clean) < 500:
            raise ValueError('Insufficient observed TSDF points for native chunking')
        self.clean_count = len(clean)
        self.room_size = self._get_room_size(clean)
        return clean


def build(source, destination, fusion_indices):
    destination = Path(destination)
    mesh = destination / 'tsdf_mesh.ply'
    fusion = read(destination / 'fusion.json')
    if fusion['fusion_indices'] != fusion_indices or sha(mesh) != fusion['sha256']:
        raise ValueError('Chunk source does not match this case fusion')
    folder = destination / 'chunks'
    folder.mkdir(exist_ok=True)
    chunker = TsdfChunker()
    centers, _, transforms, relative = chunker.get_chunks(mesh, folder)
    if not centers:
        raise ValueError('Native chunker removed every chunk')
    from g3r.geometry.crops import native_chunk_box
    # Use native JSON float64 transforms (tensor return values are float32).
    chunks = read(folder / 'chunk_transforms.json')['chunks']
    rows = [dict(kind='structure_chunk', component_id=f"{c['index']:03d}",
                 box=native_chunk_box(c), bbox_to_world=c['M_chunk_to_original'],
                 sample_id=f"{source['scene']}_chunk_{c['index']:03d}") for c in chunks]
    relative = np.asarray([c['relative_translation'] for c in chunks])
    np.testing.assert_allclose(relative * 16, np.round(relative * 16), atol=1e-7)
    x0,x1,y0,y1,z0,z1,height = chunker.room_size
    contract = dict(schema='case_source_native_chunks_v1', source_tsdf=str(mesh),
                    source_tsdf_sha256=fusion['sha256'], fusion_indices=fusion_indices,
                    implementation_sha256=sha(__file__),
                    native_chunker_sha256=sha(Path(__import__('g3r.data.scene_images.get_chunks',fromlist=['__file__']).__file__)),
                    native_class='ScannetChunker', point_source='all fused TSDF vertices',
                    cleaning=dict(stat_nb_neighbors=20,stat_std_ratio=2.,radius_nb_points=10,radius_m=.1),
                    bounds_percentiles=dict(xy=[.5,99.5],z=[.2,99.97]),
                    chunk_size_factor=1.08,chunk_size_m=height*1.08,
                    min_overlap_factor=4,min_padding_fraction=3.5/16,atomic_fraction=1/16,
                    min_points_per_chunk=500,raw_points=chunker.raw_count,clean_points=chunker.clean_count,
                    chunk_count=len(chunks),joint_generation=True,
                    bounds=[[x0,y0,z0],[x1,y1,z1]])
    write(folder/'source_contract.json',contract)
    result=copy.deepcopy(source)
    result.update(rows=rows,source_tsdf=str(mesh),scene_bounds=contract['bounds'],floor_z=z0,
                  chunk_policy=contract,chunk_contract=str(folder/'source_contract.json'))
    write(destination/'source.json',result)
    return result
