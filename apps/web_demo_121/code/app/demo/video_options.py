"""Shared video option validation for the HTTP app and GPU runner."""

import math


ROUTES = {
    'glob3r_refine': 'Glob3R + Depth Refine',
    'glob3r_da3': 'Glob3R + DA3',
    'colmap_da3': 'COLMAP + DA3',
}

# Defaults, accepted ranges and steps are also used to build the browser form.
FIELDS = {
    'fps': dict(label='Frames per second', default=3.0, min=.25, max=12, step=.25),
    'max_frames': dict(label='Frame limit', default=125, min=6, max=1800, step=1),
    'frame_interval': dict(label='Every N source frames', default=10, min=1, max=1000, step=1),
    'range_start': dict(label='Range start seconds', default=0, min=0, max=100000, step=.1),
    'range_end': dict(label='Range end seconds', default=0, min=0, max=100000, step=.1),
    'window_size': dict(label='Glob3R window size', default=5, min=2, max=8, step=1),
    'num_points': dict(label='Tracking point budget', default=384, min=64, max=1024, step=1),
    'tracking_conf': dict(label='Track confidence', default=.78, min=0, max=1, step=.01),
    'loop_closure': dict(label='Loop closure', default=True),
    'loop_conf': dict(label='Loop confidence', default=.58, min=0, max=1, step=.01),
    'ba': dict(label='Bundle adjustment', default='extra',
               choices={'off': 'Off', 'standard': 'Standard', 'extra': 'Extra iterations'}),
    'depth_refine': dict(label='Refine depth with BA', default=True),
    'da3_resolution': dict(label='DA3 processing resolution', default=504, min=224, max=560, step=14),
    'da3_window': dict(label='DA3 frames per window', default=20, min=8, max=24, step=1),
    'da3_confidence_percentile': dict(label='Low-confidence cutoff percentile',
                                      default=0.0, min=0, max=90, step=1),
    'colmap_matcher': dict(label='COLMAP feature matching', default='sequential',
                           choices={'sequential': 'Sequential with exhaustive fallback', 'exhaustive': 'Exhaustive'}),
    'colmap_overlap': dict(label='COLMAP sequential overlap', default=12, min=4, max=30, step=1),
    'colmap_max_image_size': dict(label='COLMAP maximum image side', default=960, min=480, max=1600, step=1),
}

BOX_FIELDS = {
    'gap': dict(label='Detect every Nth keyframe', default=5, min=1, max=60, step=1),
    'score_threshold': dict(label='CuTR confidence', default=.5, min=0, max=1, step=.01),
    'nms_threshold': dict(label='NMS IoU', default=.1, min=0, max=1, step=.01),
    'fusion_iterations': dict(label='Fusion iterations', default=20, min=1, max=100, step=1),
    'fusion_enabled': dict(label='Optimize fused boxes', default=True),
}


def validate_fields(raw, fields):
    if not isinstance(raw, dict):
        raise ValueError('Reconstruction options must be a JSON object.')
    unknown = raw.keys() - fields.keys()
    if unknown:
        raise ValueError('Unknown option: ' + ', '.join(sorted(unknown)))
    values = {}
    for name, field in fields.items():
        default = field['default']
        value = raw.get(name, default)
        if 'choices' in field:
            if not isinstance(value, str) or value not in field['choices']:
                raise ValueError(f"{field['label']} must be one of {', '.join(field['choices'])}.")
        elif isinstance(default, bool):
            if type(value) is not bool:
                raise ValueError(f"{field['label']} must be on or off.")
        else:
            valid_type = type(value) is int if isinstance(default, int) else type(value) in (int, float)
            if not valid_type or not field['min'] <= value <= field['max'] or not math.isfinite(value):
                raise ValueError(f"{field['label']} must be between {field['min']} and {field['max']}.")
        values[name] = value
    return values


def validate_options(raw=None):
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError('Reconstruction options must be a JSON object.')
    route = raw.get('route', 'glob3r_refine')
    if not isinstance(route, str) or route not in ROUTES:
        raise ValueError('Select a supported video reconstruction route.')
    values = validate_fields({k: v for k, v in raw.items() if k not in {'route', 'boxfusion'}}, FIELDS)
    if route.startswith('glob3r') and values['max_frames'] <= values['window_size']:
        raise ValueError('Frame limit must exceed the Glob3R window size.')
    if values['da3_resolution'] % 14:
        raise ValueError('DA3 processing resolution must be a multiple of 14.')
    return dict(route=route, **values, boxfusion=validate_fields(raw.get('boxfusion', {}), BOX_FIELDS))
