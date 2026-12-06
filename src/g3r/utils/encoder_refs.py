"""Local encoder references shared by preparation and round-trip utilities."""
import json,os
from pathlib import Path
_paths=json.loads(os.environ.get('G3R_PATHS_JSON','{}'))
_models=Path(_paths.get('models_root',os.environ.get('G3R_MODELS_ROOT','models')))
DEFAULT_SHAPE_ENCODER=Path(_paths.get('shape_encoder',_models/'trellis/shape_enc_next_dc_f16c32_fp16/ckpts/shape_enc_next_dc_f16c32_fp16'))
DEFAULT_SS_ENCODER=Path(_paths.get('ss_encoder',_models/'trellis/ss_enc_conv3d_16l8_fp16/ckpts/ss_enc_conv3d_16l8_fp16'))
