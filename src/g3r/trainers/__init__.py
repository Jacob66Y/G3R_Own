import importlib

__attributes = {
    'FullSSBBox14Trainer': 'flow_matching.full_bbox14',
    'FullShapeBBox14Trainer': 'flow_matching.full_bbox14',
    'BBox12ConcatTrainer': 'flow_matching.bbox12_concat',
    'ObservedConcatTrainer': 'flow_matching.observed_concat',
    'ObservedFreshLoRATrainer': 'flow_matching.observed_fresh_lora',
    'GlobalTokenBalancedTrainer': 'flow_matching.global_token_balanced',
    'Centered64FlowMatchingCFGTrainer': 'flow_matching.centered64_flow_matching',
    'BasicTrainer': 'basic',
    'SparseStructureVaeTrainer': 'vae.sparse_structure_vae',
    'ShapeVaeTrainer': 'vae.shape_vae',
    'PbrVaeTrainer': 'vae.pbr_vae',
    'FlowMatchingTrainer': 'flow_matching.flow_matching',
    'FlowMatchingCFGTrainer': 'flow_matching.flow_matching',
    'CameraConditionedFlowMatchingCFGTrainer': 'flow_matching.flow_matching',
    'ObjectBBoxConditionedFlowMatchingCFGTrainer': 'flow_matching.flow_matching',
    'ObjectBBoxTSDFConditionedFlowMatchingCFGTrainer': 'flow_matching.object_bbox_tsdf_flow_matching',
    'ObjectBBoxTSDFObservedFlowMatchingCFGTrainer': 'flow_matching.object_bbox_tsdf_obs_flow_matching',
    'ObjectBBoxTSDFMixedDepthFlowMatchingCFGTrainer': 'flow_matching.object_bbox_tsdf_mixed_depth_flow_matching',
    'SparseFlowMatchingTrainer': 'flow_matching.sparse_flow_matching',
    'SparseFlowMatchingCFGTrainer': 'flow_matching.sparse_flow_matching',
    'CameraConditionedSparseFlowMatchingCFGTrainer': 'flow_matching.sparse_flow_matching',
    'ObjectBBoxConditionedSparseFlowMatchingCFGTrainer': 'flow_matching.sparse_flow_matching',
    'DinoV3FeatureExtractor': 'flow_matching.mixins.image_conditioned',
    'ShapeCentered64Trainer': 'flow_matching.shape_centered64',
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
