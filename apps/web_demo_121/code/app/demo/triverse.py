"""Send each generated object to Triverse texture-model and use that mesh.

Trellis is conditioned on the 3D box and DINO features. The reference image is a
crop of the original photo: the same box is projected through the inference
camera that belongs to that photo. Video runs pick the registered view where
that projection is largest and the box front is not hidden by nearer depth.

The textured mesh replaces the generated one, including a remesh. It is uploaded
in the reference camera frame. On the way back, orientation is left alone: one
uniform scale matches the original bounding size, and the center is moved back.
The camera transform is then inverted, so the object keeps its scene pose.
"""
import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from .geometry import CORNERS, read, write

API = os.environ.get('TRIVERSE_API_BASE', 'https://api.triverse.ai/api/v1').rstrip('/')
# Cloudflare rejects urllib's default agent with HTTP 403 / error 1010.
USER_AGENT = 'Mozilla/5.0'
# texture-model is unreliable above 1.2M polygons. Try Triverse remesh first;
# if that task fails, quadric-decimate locally and then texture.
TEXTURE_FACE_LIMIT = 1_200_000
REMESH_TARGET = 1_000_000
DECIMATE_TARGET = 1_000_000
EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.count_nonzero(CORNERS[i] - CORNERS[j]) == 1]


def artifact_stem(sample_id):
    stem = re.sub(r'[^A-Za-z0-9_.-]+', '-', str(sample_id)).strip('-')
    if not stem:
        raise ValueError('Missing object id.')
    return stem[:120]


def placed_file(run, sample_id):
    return Path(run) / 'triverse' / f'{artifact_stem(sample_id)}_placed.glb'


def box_corners(box):
    center = np.asarray(box['perturbed_center_xyz_m'], float)
    size = np.asarray(box['perturbed_size_local_xyz_m'], float)
    rotation = np.asarray(box['perturbed_rotation_matrix_local_to_world'], float)
    return CORNERS * size @ rotation.T + center, center, size, rotation


def silhouette(corners, world_to_camera, intrinsics, near=1e-3):
    """Project the visible edges of a box. Returns image points and camera-space corners."""
    pose = np.asarray(world_to_camera, float)
    camera = corners @ pose[:3, :3].T + pose[:3, 3]
    intrinsic = np.asarray(intrinsics, float)
    samples = []
    for i, j in EDGES:
        start, end = camera[i], camera[j]
        if start[2] < near and end[2] < near:
            continue
        if start[2] < near or end[2] < near:
            hit = start + (near - start[2]) / (end[2] - start[2]) * (end - start)
            start, end = (hit, end) if start[2] < near else (start, hit)
        for point in (start, end):
            pixel = intrinsic @ point
            samples.append(pixel[:2] / pixel[2])
    if not samples:
        return None, camera
    return np.asarray(samples, float), camera


def front_center(center, size, rotation, world_to_camera):
    pose = np.asarray(world_to_camera, float)
    axes = pose[:3, :3] @ np.asarray(rotation, float)
    center_camera = pose[:3, :3] @ np.asarray(center, float) + pose[:3, 3]
    axis = int(np.argmax(np.abs(axes[2])))
    sign = float(np.sign(axes[2, axis]) or 1)
    return center_camera - sign * 0.5 * float(size[axis]) * axes[:, axis]


def occlusion_weight(front, intrinsics, depth, depth_scale, size):
    if depth is None or front[2] <= 1e-4:
        return 1.0
    pixel = np.asarray(intrinsics, float) @ front
    u, v = pixel[:2] / pixel[2]
    height, width = depth.shape
    if not (0 <= u < width and 0 <= v < height):
        return 0.15
    observed = float(depth[int(v), int(u)]) * float(depth_scale)
    if not np.isfinite(observed) or observed <= 0:
        return 1.0
    if observed < front[2] - max(0.05 * float(np.max(size)), 1e-4):
        return 0.05
    return 1.0


def crop_pixels(image, pixels, pad=0.10):
    width, height = image.size
    low, high = pixels.min(0), pixels.max(0)
    span = np.maximum(high - low, 1)
    low, high = low - pad * span, high + pad * span
    x0, y0 = int(np.floor(low[0])), int(np.floor(low[1]))
    x1, y1 = int(np.ceil(high[0])), int(np.ceil(high[1]))
    if x1 - x0 < 32:
        extra = (34 - (x1 - x0)) // 2
        x0 -= extra
        x1 += extra
    if y1 - y0 < 32:
        extra = (34 - (y1 - y0)) // 2
        y0 -= extra
        y1 += extra
    x0, y0 = int(np.clip(x0, 0, width - 1)), int(np.clip(y0, 0, height - 1))
    x1, y1 = int(np.clip(x1, x0 + 1, width)), int(np.clip(y1, y0 + 1, height))
    return image.crop((x0, y0, x1, y1)), [x0, y0, x1, y1]


def choose_view(box, cameras, depths):
    """Pick the photo whose projected box is the largest unoccluded region."""
    corners, center, size, rotation = box_corners(box)
    best = None
    for camera in cameras:
        pixels, _ = silhouette(corners, camera['world_to_camera'], camera['intrinsics_rgb_pixels'])
        if pixels is None:
            continue
        width, height = int(camera['width']), int(camera['height'])
        visible_low = np.maximum(pixels.min(0), 0)
        visible_high = np.minimum(pixels.max(0), [width, height])
        span = visible_high - visible_low
        if np.any(span <= 1):
            continue
        area = float(span[0] * span[1])
        full = max(float(np.prod(np.maximum(pixels.max(0) - pixels.min(0), 1))), 1.0)
        front = front_center(center, size, rotation, camera['world_to_camera'])
        weight = occlusion_weight(front, camera['intrinsics_rgb_pixels'], depths.get(camera.get('depth')), camera.get('depth_scale', 1), size)
        score = area * (area / full) * weight
        if best is None or score > best[0]:
            best = (score, camera, pixels)
    if best is None:
        label = box.get('label') or box.get('node_id')
        raise RuntimeError(f'{label} does not project into any input view. Move the box in front of a camera.')
    return best[1], best[2], float(best[0])


def upload_frame(vertices, world_to_camera):
    """Camera view of the mesh, then a uniform fit into a unit box.

    OpenCV axes become glTF (X right, Y up, looking down -Z) so the crop and the
    mesh share a view. The returned values invert this exactly.
    """
    pose = np.asarray(world_to_camera, float)
    camera = np.asarray(vertices, float) @ pose[:3, :3].T + pose[:3, 3]
    gltf = np.column_stack([camera[:, 0], -camera[:, 1], -camera[:, 2]])
    center = (gltf.min(0) + gltf.max(0)) * 0.5
    extent = float((gltf.max(0) - gltf.min(0)).max())
    if extent <= 1e-8:
        raise RuntimeError('Generated object has no physical extent.')
    return (gltf - center) / extent, pose, center, extent


def _bbox(points):
    points = np.asarray(points, float)
    low, high = points.min(0), points.max(0)
    return float((high - low).max()), (low + high) * 0.5


def world_from_upload(uploaded, pose, center, extent):
    gltf = np.asarray(uploaded, float) * extent + center
    camera = np.column_stack([gltf[:, 0], -gltf[:, 1], -gltf[:, 2]])
    return (camera - pose[:3, 3]) @ pose[:3, :3]


def write_glb(path, vertices, faces):
    """GLB with the given coordinates and an identity node. No axis conversion."""
    vertices = np.asarray(vertices, '<f4')
    indices = np.asarray(faces, '<u4').reshape(-1)
    blob = vertices.tobytes() + indices.tobytes()
    header = {
        'asset': {'version': '2.0'},
        'scene': 0,
        'scenes': [{'nodes': [0]}],
        'nodes': [{'mesh': 0}],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0}, 'indices': 1}]}],
        'accessors': [
            {'bufferView': 0, 'componentType': 5126, 'count': len(vertices), 'type': 'VEC3',
             'min': vertices.min(0).astype(float).tolist(), 'max': vertices.max(0).astype(float).tolist()},
            {'bufferView': 1, 'componentType': 5125, 'count': int(indices.size), 'type': 'SCALAR'},
        ],
        'bufferViews': [
            {'buffer': 0, 'byteOffset': 0, 'byteLength': int(vertices.nbytes), 'target': 34962},
            {'buffer': 0, 'byteOffset': int(vertices.nbytes), 'byteLength': int(indices.nbytes), 'target': 34963},
        ],
        'buffers': [{'byteLength': len(blob)}],
    }
    payload = json.dumps(header, separators=(',', ':')).encode()
    payload += b' ' * ((4 - len(payload) % 4) % 4)
    binary = blob + bytes((4 - len(blob) % 4) % 4)
    total = 12 + 8 + len(payload) + 8 + len(binary)
    path = Path(path)
    with path.open('wb') as stream:
        stream.write(np.array([0x46546C67, 2, total], '<u4').tobytes())
        stream.write(np.array([len(payload), 0x4E4F534A], '<u4').tobytes())
        stream.write(payload)
        stream.write(np.array([len(binary), 0x004E4942], '<u4').tobytes())
        stream.write(binary)


def placement(returned, original_world, world_to_camera):
    """Map normalized upload-frame points back onto the generated object.

    One uniform scale matches the bounding size of the mesh that was uploaded.
    The center moves with it. Rotation is not estimated.
    """
    uploaded, pose, center, extent = upload_frame(original_world, world_to_camera)
    src_extent, src_center = _bbox(returned)
    dst_extent, dst_center = _bbox(uploaded)
    factor = dst_extent / max(src_extent, 1e-8)

    def apply(points):
        fitted = (np.asarray(points, float) - src_center) * factor + dst_center
        world = world_from_upload(fitted, pose, center, extent)
        if not np.isfinite(world).all():
            raise RuntimeError('Size alignment produced non-finite coordinates.')
        return world

    return apply, float(factor)


def place_vertices(returned, original_world, world_to_camera):
    apply, scale = placement(returned, original_world, world_to_camera)
    return apply(returned), scale


def _texture_image(material):
    for name in ('baseColorTexture', 'image'):
        image = getattr(material, name, None)
        if image is not None:
            return image
    return None


def _sample_texture(image, uv, factor):
    rgb = np.asarray(image.convert('RGB'), np.float32) / 255
    height, width = rgb.shape[:2]
    x = np.mod(uv[:, 0], 1) * max(width - 1, 1)
    y = (1 - np.mod(uv[:, 1], 1)) * max(height - 1, 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.clip(x0 + 1, 0, width - 1), np.clip(y0 + 1, 0, height - 1)
    x0, y0 = np.clip(x0, 0, width - 1), np.clip(y0, 0, height - 1)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    sampled = rgb[y0, x0] * (1 - fx) * (1 - fy) + rgb[y0, x1] * fx * (1 - fy) + rgb[y1, x0] * (1 - fx) * fy + rgb[y1, x1] * fx * fy
    return sampled * factor


def vertex_colors(mesh):
    visual = mesh.visual
    if getattr(visual, 'kind', None) == 'texture' and getattr(visual, 'uv', None) is not None:
        image = _texture_image(visual.material)
        if image is None:
            return None
        factor = np.asarray(getattr(visual.material, 'baseColorFactor', [255, 255, 255, 255])[:3], float)
        if factor.max() > 1:
            factor = factor / 255
        uv = np.asarray(visual.uv, float)
        if len(uv) != len(mesh.vertices):
            return None
        return np.clip(_sample_texture(image, uv, factor), 0, 1)
    if getattr(visual, 'kind', None) == 'vertex':
        return np.asarray(visual.vertex_colors, float)[:, :3] / 255
    return None


def mesh_parts(path):
    import trimesh
    loaded = trimesh.load(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [mesh for mesh in loaded.dump(concatenate=False) if isinstance(mesh, trimesh.Trimesh) and len(mesh.faces)]
    elif isinstance(loaded, trimesh.Trimesh) and len(loaded.faces):
        meshes = [loaded]
    else:
        meshes = []
    if not meshes:
        raise RuntimeError(f'{Path(path).name} has no mesh.')
    return meshes


def place_textured(source, original_world, world_to_camera, destination):
    """Write the textured result in the generated object's inference frame."""
    import trimesh
    parts = mesh_parts(source)
    returned = np.concatenate([np.asarray(mesh.vertices, float) for mesh in parts])
    apply, scale = placement(returned, original_world, world_to_camera)
    scene = trimesh.Scene()
    for index, mesh in enumerate(parts):
        placed = mesh.copy()
        placed.vertices = apply(mesh.vertices)
        scene.add_geometry(placed, node_name=f'part{index}', geom_name=f'part{index}')
    scene.export(destination)
    return scale


def load_placed(run, sample_id):
    import trimesh
    path = placed_file(run, sample_id)
    if not path.is_file():
        raise RuntimeError(f'Missing Triverse mesh for {sample_id}.')
    parts = mesh_parts(path)
    if len(parts) == 1:
        return parts[0]
    return trimesh.util.concatenate(parts)


def preview_colors(mesh):
    rgb = vertex_colors(mesh)
    if rgb is None:
        rgb = np.full((len(mesh.vertices), 3), 0.75)
    return np.rint(np.clip(rgb, 0, 1) * 255).astype('u1')


class Client:
    def __init__(self, key):
        import threading
        self.key = key
        self.sent = []
        self.lock = threading.Lock()

    def _headers(self, content_type=None):
        headers = {'Authorization': f'Bearer {self.key}', 'Accept': 'application/json'}
        if content_type:
            headers['Content-Type'] = content_type
        return headers

    def _json(self, method, path, payload=None, timeout=120):
        data = None if payload is None else json.dumps(payload).encode()
        content = 'application/json' if payload is not None else None
        request = urllib.request.Request(API + path, data=data, headers=self._headers(content), method=method)
        return self._read(request, timeout)

    def _read(self, request, timeout):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode('utf-8', 'replace')[:800]
            raise RuntimeError(f'Triverse request failed ({error.code}): {detail}') from error
        except urllib.error.URLError as error:
            raise RuntimeError(f'Triverse request failed: {error.reason}') from error
        if not body:
            return {}
        parsed = json.loads(body)
        if isinstance(parsed, dict) and parsed.get('code') not in (None, 0):
            raise RuntimeError(parsed.get('message') or 'Triverse request failed.')
        return parsed.get('data', parsed) if isinstance(parsed, dict) else parsed

    def _slot(self):
        while True:
            with self.lock:
                now = time.time()
                self.sent = [stamp for stamp in self.sent if now - stamp < 60]
                if len(self.sent) < 8:
                    self.sent.append(now)
                    return
                wait = 60 - (now - self.sent[0]) + 0.3
            print(f'Waiting {wait:.0f}s for the Triverse upload limit.', flush=True)
            time.sleep(max(0, wait))

    def upload_image(self, png):
        self._slot()
        boundary = '----GenRecon' + uuid.uuid4().hex
        body = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="object.png"\r\nContent-Type: image/png\r\n\r\n').encode() + png + f'\r\n--{boundary}--\r\n'.encode()
        request = urllib.request.Request(API + '/upload/image', data=body, headers=self._headers(f'multipart/form-data; boundary={boundary}'), method='POST')
        data = self._read(request, 120)
        if 'file_key' not in data:
            raise RuntimeError('Triverse image upload did not return a file key.')
        return data['file_key']

    def upload_model(self, path):
        self._slot()
        issued = self._json('POST', '/upload/presigned-upload-url', {'filename': Path(path).name})
        if 'upload_url' not in issued or 'file_key' not in issued:
            raise RuntimeError('Triverse model upload did not return an upload URL.')
        request = urllib.request.Request(issued['upload_url'], data=Path(path).read_bytes(), headers={'Content-Type': 'model/gltf-binary'}, method='PUT')
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode('utf-8', 'replace')[:800]
            raise RuntimeError(f'Triverse model upload failed ({error.code}): {detail}') from error
        return issued['file_key']

    def texture(self, image_key, model_key, faces, order_id, texture_size):
        limit = int(np.clip(int(faces), 1000, 1_500_000))
        data = self._json('POST', '/tasks/texture-model', {
            'image_file': image_key, 'model_file': model_key, 'model_version': 'v2',
            'polygon_limit': limit, 'texture_size': int(texture_size), 'client_order_id': order_id,
        }, timeout=120)
        if 'task_uuid' not in data:
            raise RuntimeError('Triverse did not return a texture task id.')
        return data['task_uuid']

    def remesh(self, model_key, order_id, target_faces=REMESH_TARGET):
        data = self._json('POST', '/tasks/model-remesh', {
            'model_file': model_key,
            'target_face_count': int(np.clip(int(target_faces), 1000, 1_500_000)),
            'face_type': 'triangle',
            'export_format': 'glb',
            'client_order_id': order_id,
        }, timeout=120)
        if 'task_uuid' not in data:
            raise RuntimeError('Triverse did not return a remesh task id.')
        return data['task_uuid']

    def wait(self, task_uuid, timeout=1200, stall_seconds=None):
        deadline = time.time() + timeout
        time.sleep(2)
        unchanged = 0.0
        last = None
        while True:
            data = self._json('GET', f'/tasks/{task_uuid}', timeout=60)
            status = data.get('status')
            progress = data.get('progress', 0)
            print(f'Triverse {task_uuid} {status} {progress}%', flush=True)
            if status == 'SUCCESS':
                url = result_model_url(data)
                if not url:
                    raise RuntimeError('Triverse finished without a textured model URL.')
                return url, data
            if status in ('FAILED', 'CANCELLED'):
                error = data.get('error') or {}
                message = error.get('message', status) if isinstance(error, dict) else status
                suggestion = error.get('suggestion', '') if isinstance(error, dict) else ''
                raise RuntimeError(f'Triverse texture {status}: {message} {suggestion}'.strip())
            marker = (status, progress)
            unchanged = unchanged + 5 if marker == last else 0
            last = marker
            if stall_seconds and unchanged >= stall_seconds:
                raise TimeoutError(f'Triverse task {task_uuid} stalled at {status} {progress}%.')
            if time.time() > deadline:
                raise TimeoutError(f'Triverse texture {task_uuid} did not finish within {timeout // 60} minutes.')
            time.sleep(5)

    def download(self, url, path):
        request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT, 'Accept': '*/*'})
        path = Path(path)
        temporary = path.with_suffix(path.suffix + '.partial')
        try:
            with urllib.request.urlopen(request, timeout=300) as response, temporary.open('wb') as stream:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    stream.write(chunk)
        except urllib.error.HTTPError as error:
            detail = error.read().decode('utf-8', 'replace')[:200]
            if temporary.exists():
                temporary.unlink()
            raise RuntimeError(f'Could not download the textured model ({error.code}). {detail}') from error
        temporary.replace(path)


def fit_extent(source, target):
    """Uniform scale and translation onto target's bounding box. No rotation."""
    src_extent, src_center = _bbox(source)
    dst_extent, dst_center = _bbox(target)
    factor = dst_extent / max(src_extent, 1e-8)
    return (np.asarray(source, float) - src_center) * factor + dst_center, float(factor)


def result_model_url(data):
    """Public model URL from either the legacy field or the assets list."""
    output = data.get('output') or {}
    for key in ('textured_model_url', 'model_url', 'geometry_model_url'):
        urls = output.get(key)
        if isinstance(urls, str):
            urls = [urls]
        if urls:
            return urls[0]
    for asset in output.get('assets') or []:
        if not isinstance(asset, dict) or asset.get('type') not in (None, 'model'):
            continue
        for key in ('download_url', 'url'):
            if asset.get(key):
                return asset[key]
    return None


def _depths(cameras):
    loaded = {}
    for camera in cameras:
        path = camera.get('depth')
        if path and path not in loaded and Path(path).is_file():
            loaded[path] = np.load(path, allow_pickle=False, mmap_mode='r')
    return loaded


def _order_id(run_name, sample_id):
    suffix = uuid.uuid4().hex[:8]
    token = re.sub(r'[^A-Za-z0-9_-]+', '-', f'{run_name}-{sample_id}').strip('-')
    keep = 64 - len(suffix) - 1
    return f'{token[:keep].strip("-")}-{suffix}'[:64]


def remesh_within_limit(client, upload_path, reference_vertices, destination, stem, run_name):
    """Remesh an over-limit mesh, then put that topology back on the upload pose."""
    print(f'Triverse {stem} has too many faces for texture-model. Remeshing to {REMESH_TARGET:,} triangles.', flush=True)
    model_key = client.upload_model(upload_path)
    task_uuid = client.remesh(model_key, _order_id(run_name, stem + '-remesh'))
    print(f'Triverse remesh {stem} task {task_uuid}', flush=True)
    url, _payload = client.wait(task_uuid, stall_seconds=90)
    raw_path = destination / f'{stem}_remesh.glb'
    client.download(url, raw_path)
    parts = mesh_parts(raw_path)
    returned = np.concatenate([np.asarray(mesh.vertices, float) for mesh in parts])
    src_extent, src_center = _bbox(returned)
    dst_extent, dst_center = _bbox(reference_vertices)
    factor = dst_extent / max(src_extent, 1e-8)
    aligned_path = destination / f'{stem}_remesh_aligned.glb'
    vertices = []
    faces = []
    offset = 0
    for mesh in parts:
        fitted = (np.asarray(mesh.vertices, float) - src_center) * factor + dst_center
        vertices.append(fitted)
        faces.append(np.asarray(mesh.faces, np.int64) + offset)
        offset += len(fitted)
    write_glb(aligned_path, np.concatenate(vertices), np.concatenate(faces))
    face_count = int(sum(len(mesh.faces) for mesh in parts))
    print(f'Triverse remesh {stem}: {face_count:,} faces, size scale {factor:.4f}, pose unchanged.', flush=True)
    return aligned_path, face_count


def _face_count(path):
    return int(sum(len(part.faces) for part in mesh_parts(path)))


def decimate_within_limit(upload_path, destination, stem, target_faces=DECIMATE_TARGET):
    """Quadric-decimate an upload-frame mesh when Triverse remesh does not return one."""
    import fast_simplification
    import trimesh
    output = destination / f'{stem}_decimate.glb'
    if output.is_file():
        count = _face_count(output)
        if 0 < count <= TEXTURE_FACE_LIMIT:
            print(f'{stem} reusing local decimation: {count:,} faces.', flush=True)
            return output, count
    loaded = trimesh.load(upload_path, process=False, force='mesh')
    loaded.merge_vertices()
    points = np.asarray(loaded.vertices, np.float64)
    triangles = np.asarray(loaded.faces, np.int32)
    target = min(int(target_faces), len(triangles) - 1)
    print(f'{stem} local decimation from {len(triangles):,} to {target:,} triangles.', flush=True)
    simplified, faces = fast_simplification.simplify(points, triangles, target_count=target, agg=7.0)
    if len(faces) > TEXTURE_FACE_LIMIT:
        simplified, faces = fast_simplification.simplify(points, triangles, target_count=target, agg=10.0)
    if len(faces) > TEXTURE_FACE_LIMIT:
        raise RuntimeError(f'{stem} local decimation still has {len(faces):,} faces.')
    write_glb(output, simplified, faces)
    print(f'{stem} local decimation: {len(faces):,} faces.', flush=True)
    return output, int(len(faces))


def mesh_for_texture(client, model_path, uploaded, destination, stem, run_name, face_count):
    """Return an upload-frame mesh at or below TEXTURE_FACE_LIMIT."""
    if face_count <= TEXTURE_FACE_LIMIT:
        return model_path, int(face_count)
    aligned = destination / f'{stem}_remesh_aligned.glb'
    decimated = destination / f'{stem}_decimate.glb'
    for path in (aligned, decimated):
        if path.is_file():
            count = _face_count(path)
            if 0 < count <= TEXTURE_FACE_LIMIT:
                print(f'{stem} reusing {path.name}: {count:,} faces.', flush=True)
                return path, count
    print(f'{stem} has {face_count:,} faces, above {TEXTURE_FACE_LIMIT:,}. Trying Triverse remesh.', flush=True)
    try:
        path, count = remesh_within_limit(client, model_path, uploaded, destination, stem, run_name)
        if count <= TEXTURE_FACE_LIMIT:
            return path, count
        print(f'Triverse remesh {stem} returned {count:,} faces, still above the texture limit.', flush=True)
    except Exception as error:
        print(f'Triverse remesh {stem} failed: {error} Falling back to local decimation.', flush=True)
    return decimate_within_limit(model_path, destination, stem)


def _texture_size():
    value = int(os.environ.get('TRIVERSE_TEXTURE_SIZE', '2048'))
    if value not in (1024, 2048, 4096):
        raise RuntimeError('TRIVERSE_TEXTURE_SIZE must be 1024, 2048, or 4096.')
    return value


def api_key():
    key = os.environ.get('TRIVERSE_API_KEY', '').strip()
    if key:
        return key
    candidates = [os.environ.get('TRIVERSE_API_KEY_FILE', ''),
                  '/data/genrecon-src/.triverse_api_key',
                  '/opt/genrecon-demo/.triverse_api_key']
    for item in candidates:
        path = Path(item) if item else None
        if path and path.is_file():
            key = path.read_text().strip()
            if key:
                return key
    return ''


def texture_objects(job, run):
    key = api_key()
    if not key:
        raise RuntimeError('Set TRIVERSE_API_KEY before reconstruction. Each object is textured with its projected photo.')
    from scripts.midi_single50_20261118 import workflow as w
    w.OUT = run
    plan = read(w.root('000', 'shape') / 'cases/scene/plan.json')
    cameras = read(run / 'sources/000/geometry.json')['source']['camera_records']
    if not cameras:
        raise RuntimeError('This run has no camera to project object boxes.')
    stage = w.root('000', 'shape') / 'cases/scene/stages/configured'
    destination = run / 'triverse'
    destination.mkdir(parents=True, exist_ok=True)
    depths = _depths(cameras)
    client = Client(key)
    size = _texture_size()
    rows = [row for row in plan['rows'] if row['kind'] == 'object']
    done = []
    pending = []
    for index, row in enumerate(rows, start=1):
        sample = row['sample_id']
        output_path = placed_file(run, sample)
        receipt_path = destination / f'{artifact_stem(sample)}.json'
        label = (row.get('box') or {}).get('label') or sample
        if output_path.is_file() and receipt_path.is_file() and read(receipt_path).get('status') == 'success':
            print(f'Triverse {label} already textured.', flush=True)
            done.append(read(receipt_path))
        else:
            pending.append((index, row))
    parallel = max(1, int(os.environ.get('TRIVERSE_PARALLEL', '4')))
    print(f'Triverse running {len(pending)} objects, {parallel} at a time.', flush=True)

    def texture_one(index, row):
        sample = row['sample_id']
        stem = artifact_stem(sample)
        receipt_path = destination / f'{stem}.json'
        output_path = placed_file(run, sample)
        label = (row.get('box') or {}).get('label') or sample
        mesh_path = stage / 'cache' / sample / 'inverse_exponential' / 'mesh_world.ply'
        if not mesh_path.is_file():
            raise RuntimeError(f'{label} has no generated mesh to texture.')
        import trimesh
        mesh = trimesh.load(mesh_path, process=False, force='mesh')
        if not len(mesh.faces):
            raise RuntimeError(f'{label} generated an empty mesh.')
        camera, pixels, score = choose_view(row['box'], cameras, depths)
        with Image.open(camera['rgb']) as photo:
            image = photo.convert('RGB')
            if image.size != (int(camera['width']), int(camera['height'])):
                raise RuntimeError(f"View {camera.get('frame', camera.get('index'))} does not match its camera size.")
            crop, window = crop_pixels(image, pixels)
        crop_path = destination / f'{stem}_crop.png'
        crop.save(crop_path)
        uploaded, _, _, _ = upload_frame(np.asarray(mesh.vertices), camera['world_to_camera'])
        model_path = destination / f'{stem}_upload.glb'
        write_glb(model_path, uploaded, mesh.faces)
        last_error = None
        for attempt in range(3):
            previous = read(receipt_path) if receipt_path.is_file() else {}
            task_uuid = previous.get('task_uuid')
            receipt = dict(sample_id=sample, label=label, view_index=int(camera.get('index', 0)),
                           frame=camera.get('frame'), crop=window, score=score, faces=int(len(mesh.faces)),
                           attempt=attempt + 1)
            try:
                if not (task_uuid and previous.get('status') not in ('success', 'failed')):
                    texture_path, texture_faces = mesh_for_texture(
                        client, model_path, uploaded, destination, stem, run.name, len(mesh.faces))
                    image_key = client.upload_image(crop_path.read_bytes())
                    model_key = client.upload_model(texture_path)
                    task_uuid = client.texture(image_key, model_key, texture_faces, _order_id(run.name, sample), size)
                    receipt.update(task_uuid=task_uuid, status='running')
                    write(receipt_path, receipt)
                print(f'Triverse {index}/{len(rows)} {label}: view {receipt["view_index"]} crop {window} task {task_uuid} attempt {attempt + 1}', flush=True)
                url, _payload = client.wait(task_uuid)
                result_path = destination / f'{stem}_textured.glb'
                client.download(url, result_path)
                scale = place_textured(result_path, np.asarray(mesh.vertices), camera['world_to_camera'], output_path)
                receipt.update(task_uuid=task_uuid, status='success', size_scale=scale, textured_url=url, placed=output_path.name)
                write(receipt_path, receipt)
                return receipt
            except Exception as error:
                last_error = error
                receipt.update(task_uuid=task_uuid, status='failed', error=str(error))
                write(receipt_path, receipt)
                print(f'Triverse {label} attempt {attempt + 1} failed: {error}', flush=True)
        raise RuntimeError(f'{label} failed after 3 attempts: {last_error}')

    from concurrent.futures import ThreadPoolExecutor, as_completed
    failures = []
    with ThreadPoolExecutor(max_workers=min(parallel, max(1, len(pending)))) as pool:
        futures = {pool.submit(texture_one, index, row): row for index, row in pending}
        for future in as_completed(futures):
            row = futures[future]
            label = (row.get('box') or {}).get('label') or row['sample_id']
            try:
                done.append(future.result())
            except Exception as error:
                failures.append(f'{label}: {error}')
    if failures:
        raise RuntimeError('Triverse failed for ' + '; '.join(failures))
    write(destination / 'manifest.json', dict(complete=True, objects=done, texture_size=size, parallel=parallel,
                                              geometry='textured mesh replaces the generated one; uniform size alignment, original pose'))
