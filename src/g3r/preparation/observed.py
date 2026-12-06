from pathlib import Path
def helper(work=None):
    from . import ss_coordinates
    from g3r.utils.encoder_refs import DEFAULT_SHAPE_ENCODER
    ss_coordinates.verify_encoder_architecture(dict(models_root='/',shape_encoder=str(DEFAULT_SHAPE_ENCODER)))
    return ss_coordinates,Path(ss_coordinates.__file__)
