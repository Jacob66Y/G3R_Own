"""Combine static GLBs without decoding geometry or recompressing textures.

Only indices and buffer offsets change. Original binary payloads, transforms,
materials, UVs, and encoded images are retained. Unsupported references fail
closed instead of producing a plausible but incomplete room.
"""
import copy
import json
from pathlib import Path
import shutil
import struct


def inspect_glb(path):
    path = Path(path)
    with path.open('rb') as stream:
        magic, version, total = struct.unpack('<4sII', stream.read(12))
        if magic != b'glTF' or version != 2 or total != path.stat().st_size:
            raise ValueError(f'Invalid GLB header: {path}')
        size, kind = struct.unpack('<II', stream.read(8))
        if kind != 0x4e4f534a:
            raise ValueError('First GLB chunk must be JSON')
        document = json.loads(stream.read(size))
        binary_offset, binary_size = stream.tell(), 0
        if stream.tell() < total:
            binary_size, kind = struct.unpack('<II', stream.read(8))
            binary_offset = stream.tell()
            if kind != 0x004e4942 or binary_offset + binary_size != total:
                raise ValueError('Unsupported GLB chunks')
        if len(document.get('buffers', [])) > 1:
            raise ValueError('Expected at most one embedded buffer')
        if document.get('buffers'):
            buffer = document['buffers'][0]
            if 'uri' in buffer or not 0 <= binary_size-buffer['byteLength'] <= 3:
                raise ValueError('GLB buffer length/URI mismatch')
        elif binary_size:
            raise ValueError('Binary payload without a buffer declaration')
    return document, binary_offset, binary_size


def merge_glbs(parts, output):
    """parts: ordered (stable component name, path) pairs, including empties."""
    arrays = ['bufferViews', 'accessors', 'images', 'samplers', 'textures', 'materials', 'meshes', 'nodes']
    merged = dict(asset=dict(version='2.0', generator='GenRecon lossless static GLB assembly'),
                  scene=0, scenes=[dict(nodes=[])], **{key: [] for key in arrays})
    payloads, binary_size = [], 0
    for name, path in parts:
        source, offset, size = inspect_glb(path)
        source = copy.deepcopy(source)
        # These require additional reference remapping and are absent from the
        # inference exporter. Reject them explicitly rather than dropping them.
        if source.get('animations') or source.get('skins') or source.get('cameras') or source.get('extensions'):
            raise ValueError('Only static inference GLBs without top-level extensions are supported')
        extensions = set(source.get('extensionsUsed', [])) | set(source.get('extensionsRequired', []))
        if extensions - {'KHR_texture_transform', 'KHR_materials_unlit', 'KHR_materials_ior'}:
            raise ValueError(f'Unsupported GLB extensions: {extensions}')
        for key in ['extensionsUsed', 'extensionsRequired']:
            if key in source:
                merged[key] = sorted(set(merged.get(key, [])) | set(source[key]))
        bases = {key: len(merged[key]) for key in arrays}
        for view in source.get('bufferViews', []):
            if view.get('buffer', 0) != 0 or view.get('extensions'):
                raise ValueError('Unsupported buffer view')
            old_offset = view.get('byteOffset', 0)
            if old_offset < 0 or old_offset+view['byteLength'] > size:
                raise ValueError('Buffer view outside binary payload')
            view['buffer'] = 0
            view['byteOffset'] = binary_size+old_offset
        for accessor in source.get('accessors', []):
            if 'bufferView' in accessor:
                accessor['bufferView'] += bases['bufferViews']
            for item in accessor.get('sparse', {}).values():
                if isinstance(item, dict) and 'bufferView' in item:
                    item['bufferView'] += bases['bufferViews']
        for image in source.get('images', []):
            if 'uri' in image or 'bufferView' not in image:
                raise ValueError('Expected embedded texture images')
            image['bufferView'] += bases['bufferViews']
        for texture in source.get('textures', []):
            for key, array in [('sampler', 'samplers'), ('source', 'images')]:
                if key in texture:
                    texture[key] += bases[array]
        def texture_references(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    if key.endswith('Texture') and isinstance(child, dict) and 'index' in child:
                        child['index'] += bases['textures']
                    texture_references(child)
            elif isinstance(value, list):
                for child in value:
                    texture_references(child)
        for material in source.get('materials', []):
            texture_references(material)
        for mesh in source.get('meshes', []):
            for primitive in mesh['primitives']:
                if primitive.get('extensions'):
                    raise ValueError('Compressed/extended primitives are unsupported')
                for key in primitive['attributes']:
                    primitive['attributes'][key] += bases['accessors']
                if 'indices' in primitive:
                    primitive['indices'] += bases['accessors']
                if 'material' in primitive:
                    primitive['material'] += bases['materials']
                for target in primitive.get('targets', []):
                    for key in target:
                        target[key] += bases['accessors']
        for i, node in enumerate(source.get('nodes', [])):
            if 'skin' in node or 'camera' in node or node.get('extensions'):
                raise ValueError('Unsupported node references')
            if 'mesh' in node:
                node['mesh'] += bases['meshes']
            if 'children' in node:
                node['children'] = [v+bases['nodes'] for v in node['children']]
            node['name'] = f'{name}/{i}/{node.get("name", "node")}'
        roots = source.get('scenes', [dict(nodes=[])])[source.get('scene', 0)].get('nodes', [])
        merged['scenes'][0]['nodes'].extend(v+bases['nodes'] for v in roots)
        for key in arrays:
            merged[key].extend(source.get(key, []))
        payloads.append((Path(path), offset, size))
        binary_size += size
        assert binary_size % 4 == 0
    if binary_size:
        merged['buffers'] = [dict(byteLength=binary_size)]
    merged = {key: value for key, value in merged.items() if value != []}
    encoded = json.dumps(merged, separators=(',', ':'), ensure_ascii=True).encode()
    encoded += b' ' * (-len(encoded) % 4)
    total = 20+len(encoded)+(8+binary_size if binary_size else 0)
    if total >= 2**32:
        raise ValueError('Combined GLB exceeds the 4 GiB format limit')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix+'.tmp')
    with temporary.open('wb') as stream:
        stream.write(struct.pack('<4sII', b'glTF', 2, total))
        stream.write(struct.pack('<II', len(encoded), 0x4e4f534a))
        stream.write(encoded)
        if binary_size:
            stream.write(struct.pack('<II', binary_size, 0x004e4942))
            for path, offset, size in payloads:
                with path.open('rb') as source:
                    source.seek(offset)
                    # The single BIN chunk is the last chunk, verified above.
                    shutil.copyfileobj(source, stream, length=8 << 20)
        assert stream.tell() == total
    temporary.replace(output)
    return dict(path=str(output), bytes=total, components=len(payloads),
                geometries=len(merged.get('meshes', [])), binary_payloads_preserved=True)
