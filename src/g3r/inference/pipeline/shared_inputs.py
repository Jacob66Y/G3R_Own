"""Explicit read-only preparation references; never redirect output writes."""
from pathlib import Path
from .common import read

SCHEMA = 'prepared_inputs_v1'
ALLOWED = {'cache/global_ss.pt', 'cache/global_shape.pt', 'cache/global_texture.pt',
           'cache/observed_latents', 'camera_records.json', 'fusion.json', 'tsdf_mesh.ply'}


def input_path(case_dir, relative):
    case_dir = Path(case_dir)
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Input reference must be relative to its case')
    marker = case_dir.parents[1] / 'shared_inputs.json'
    if not marker.is_file():
        return case_dir / relative
    record = read(marker)
    if record.get('schema') != SCHEMA or record.get('read_only') is not True:
        raise ValueError('Invalid shared preparation reference: ' + str(marker))
    name = relative.as_posix()
    if not any(name == prefix or name.startswith(prefix + '/') for prefix in ALLOWED):
        raise ValueError('Not an immutable preparation input: ' + name)
    source = Path(record.get('global_source_case') or record['source_case']) if name in {'cache/global_ss.pt','cache/global_shape.pt','cache/global_texture.pt'} else Path(record['source_case'])
    if not source.is_absolute() or source == case_dir:
        raise ValueError('Invalid shared input source')
    return source / relative
