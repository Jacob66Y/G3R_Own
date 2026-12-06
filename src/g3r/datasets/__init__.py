import importlib

__attributes = {
    'FullSSBBox14Dataset': 'full_bbox14',
    'FullShapeBBox14Dataset': 'full_bbox14',
    'BBox12Balanced64': 'bbox12_balanced64',
    'ObservedBalanced64': 'observed_balanced64',
    'ObservedBalanced32': 'observed_balanced32',
    'ObservedChunks32': 'observed_chunks32',
    'GlobalTokenBalanced32': 'global_token_balanced32',
    'RetentionComposition64': 'retention_composition64',
    'CenteredShared64': 'centered_shared64',
    'FlexiDualGridDataset': 'flexi_dual_grid',
    'SparseVoxelPbrDataset': 'sparse_voxel_pbr',
    'SparseStructureLatent': 'sparse_structure_latent',
    'RoomCameraConditionedSparseStructureLatent': 'sparse_structure_latent',
    'ObjectBBoxConditionedSparseStructureLatent': 'object_bbox_sparse_structure',
    'ObjectBBoxTSDFConditionedSparseStructureLatent': 'object_bbox_tsdf_sparse_structure',
    'ObjectBBoxTSDFUnmaskedV5': 'object_bbox_tsdf_unmasked_v5',
    'ObjectBBoxTSDFObservedV6': 'object_bbox_tsdf_obs_v6',
    'ObjectBBoxTSDFMixedDepthV6': 'object_bbox_tsdf_mixed_depth_v6',
    'ObjectBBoxConditionedSLatShape': 'object_bbox_structured_latent_shape',
    'SLat': 'structured_latent',
    'SLatShape': 'structured_latent_shape',
    'RoomCameraConditionedSLatShape': 'structured_latent_shape',
    'SLatPbr': 'structured_latent_svpbr',
    'RoomCameraConditionedSLatPbr': 'structured_latent_svpbr',
    'ShapeShared64Composition': 'shape_shared64',
}

__submodules = []

__all__ = list(__attributes.keys()) + __submodules


def __getattr__(name):
    if name not in globals():
        if name in __attributes:
            module_name = __attributes[name]
            module = importlib.import_module(f".{module_name}", __name__)
            globals()[name] = getattr(module, name)
        elif name in __submodules:
            module = importlib.import_module(f".{name}", __name__)
            globals()[name] = module
        else:
            raise AttributeError(f"module {__name__} has no attribute {name}")
    return globals()[name]
