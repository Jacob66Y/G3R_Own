"""Map the exposed video detector controls to the BoxFusion YAML schema."""

import json
import math
from pathlib import Path

import yaml


def write_profile(path, options):
    """Keep the image's tuning profile and overlay explicitly supplied controls."""
    default_path = Path(__file__).with_name('boxfusion-profile.yaml')
    profile = yaml.safe_load(default_path.read_text()) if default_path.is_file() else {}
    if not isinstance(profile, dict):
        raise ValueError('The default BoxFusion profile must be a mapping.')

    for name, section, field in (
        ('score_threshold', 'detection', 'score_thresh'),
        ('nms_threshold', 'box_fusion', 'nms_threshold'),
    ):
        if name in options:
            value = options[name]
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'{name} must be between zero and one.')
            profile.setdefault(section, {})[field] = value

    if 'fusion_iterations' in options:
        iterations = options['fusion_iterations']
        if type(iterations) is not int or not 1 <= iterations <= 100:
            raise ValueError('fusion_iterations must be an integer from 1 to 100.')
        profile.setdefault('box_fusion', {})['iters'] = iterations
    if 'fusion_enabled' in options:
        enabled = options['fusion_enabled']
        if type(enabled) is not bool:
            raise ValueError('fusion_enabled must be true or false.')
        profile.setdefault('box_fusion', {})['use'] = enabled

    # A JSON object is also a YAML mapping and works with --config-overrides.
    path = Path(path)
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(profile, indent=2, allow_nan=False) + '\n')
    pending.replace(path)
    return path
