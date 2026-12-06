import importlib

__attributes = {
    'FullSSBBox14Concat': 'bbox14_full',
    'FullShapeBBox14Concat': 'bbox14_full',
    'SparseStructureBBox12Concat64FlowModel': 'sparse_structure_bbox12_concat64',
    'SparseStructureObservedConcat64FlowModel': 'sparse_structure_observed_concat64',
    'SparseStructureObservedConcatFlowModel': 'sparse_structure_observed_concat',
    'SparseStructureCentered64FlowModel': 'sparse_structure_centered64_flow',
    'SparseStructureEncoder': 'sparse_structure_vae',
    'SparseStructureDecoder': 'sparse_structure_vae',
    'SparseStructureFlowModel': 'sparse_structure_flow',
    'SparseStructureBBoxTSDF3DConditionFlowModel': 'sparse_structure_bbox_tsdf_flow',
    'SparseStructureBBoxTSDFObservedFlowModel': 'sparse_structure_bbox_tsdf_obs_flow',
    'SLatFlowModel': 'structured_latent_flow',
    'ElasticSLatFlowModel': 'structured_latent_flow',
    'SparseUnetVaeEncoder': 'sc_vaes.sparse_unet_vae',
    'SparseUnetVaeDecoder': 'sc_vaes.sparse_unet_vae',
    'FlexiDualGridVaeEncoder': 'sc_vaes.fdg_vae',
    'FlexiDualGridVaeDecoder': 'sc_vaes.fdg_vae',
    'ShapeTSDFObservedFlowModel': 'shape_tsdf_observed_flow',
    'TextureTSDFObservedFlowModel': 'texture_tsdf_observed_flow',
    'ShapeCentered64FlowModel': 'shape_centered64_flow',
    'ElasticShapeCentered64FlowModel': 'shape_centered64_flow',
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


def from_pretrained(path: str, **kwargs):
    """
    Load a model from a pretrained checkpoint.

    Args:
        path: The path to the checkpoint. Can be either local path or a Hugging Face model name.
              NOTE: config file and model file should take the name f'{path}.json' and f'{path}.safetensors' respectively.
        **kwargs: Additional arguments for the model constructor.
    """
    import json
    import os

    from safetensors.torch import load_file
    from ..utils.local_models import resolve_local_model_ref

    path = resolve_local_model_ref(path)
    is_local = os.path.exists(f"{path}.json") and os.path.exists(f"{path}.safetensors")

    if is_local:
        config_file = f"{path}.json"
        model_file = f"{path}.safetensors"
    else:
        if os.path.isabs(path):
            raise FileNotFoundError(
                f"Local model checkpoint is incomplete or missing for '{path}'. "
                f"Expected both '{path}.json' and '{path}.safetensors'."
            )
        from huggingface_hub import hf_hub_download

        path_parts = path.split("/")
        repo_id = f"{path_parts[0]}/{path_parts[1]}"
        model_name = "/".join(path_parts[2:])
        config_file = hf_hub_download(repo_id, f"{model_name}.json")
        model_file = hf_hub_download(repo_id, f"{model_name}.safetensors")

    with open(config_file, "r") as f:
        config = json.load(f)
    model = __getattr__(config["name"])(**config["args"], **kwargs)
    model.load_state_dict(load_file(model_file), strict=False)

    return model
