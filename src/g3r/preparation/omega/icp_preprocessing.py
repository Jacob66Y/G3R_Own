"""Trace the inspected VGGT-Omega crop/resize/center-padding pixel geometry.

PIL resize uses pixel-center mapping: u' = sx*(u-left+0.5)-0.5+pad_left.
Depth values are never multiplied by the raster resize factor.
"""
from pathlib import Path
import numpy as np
from PIL import Image


def preprocessing_records(paths, mode='balanced', image_resolution=512, patch_size=16):
    if mode not in ('balanced', 'max_size') or image_resolution <= 0 or patch_size <= 0 or image_resolution % patch_size:
        raise ValueError('Invalid VGGT preprocessing settings')
    records = []
    for path in paths:
        with Image.open(path) as image:
            w, h = image.size
        left = top = 0
        cw, ch = w, h
        if h / w < 0.5:
            cw = min(w, max(1, int(round(h / 0.5))))
            left = max((w - cw) // 2, 0)
        elif h / w > 2.0:
            ch = min(h, max(1, int(round(w * 2.0))))
            top = max((h - ch) // 2, 0)
        aspect = ch / cw
        if mode == 'balanced':
            tokens = (image_resolution // patch_size) ** 2
            wp = np.sqrt(tokens / aspect)
            hp = tokens / wp
            rh = max(1, int(np.round(hp))) * patch_size
            rw = max(1, int(np.round(wp))) * patch_size
        elif aspect >= 1:
            rh = image_resolution
            rw = max(patch_size, int(np.round((image_resolution/aspect)/patch_size))*patch_size)
        else:
            rw = image_resolution
            rh = max(patch_size, int(np.round((image_resolution*aspect)/patch_size))*patch_size)
        records.append(dict(image=str(Path(path).resolve()), original_wh=[w, h],
                            crop_xyxy=[left, top, left+cw, top+ch], resized_wh=[rw, rh]))
    if not records:
        raise ValueError('No images')
    hmax = max(r['resized_wh'][1] for r in records)
    wmax = max(r['resized_wh'][0] for r in records)
    for r in records:
        rw, rh = r['resized_wh']
        l, t, right, bottom = r['crop_xyxy']
        pl, pt = (wmax-rw)//2, (hmax-rh)//2
        sx, sy = rw/(right-l), rh/(bottom-t)
        a = [[sx, 0, pl-sx*l+(sx-1)/2],
             [0, sy, pt-sy*t+(sy-1)/2], [0, 0, 1]]
        r.update(padding_ltrb=[pl, pt, wmax-rw-pl, hmax-rh-pt],
                 processed_hw=[hmax, wmax], original_to_processed=a,
                 rgb_resize='PIL BICUBIC', reference_resize='PIL NEAREST',
                 pixel_mapping='pixel centers; u_out=sx*(u_in-crop_left+0.5)-0.5+pad_left')
    return records


def content_mask(record):
    h, w = record['processed_hw']
    rw, rh = record['resized_wh']
    pl, pt, _, _ = record['padding_ltrb']
    mask = np.zeros((h, w), bool)
    mask[pt:pt+rh, pl:pl+rw] = True
    return mask


def map_original(array, record, *, is_mask=False):
    source = np.asarray(array)
    w, h = record['original_wh']
    if source.shape != (h, w):
        raise ValueError(f'Reference/mask original raster mismatch: {source.shape} != {(h,w)}')
    if is_mask and source.dtype != np.bool_:
        raise ValueError('Original validity mask must be bool')
    pl, pt, _, _ = record['padding_ltrb']
    rw, rh = record['resized_wh']
    # Nearest mapping preserves both metric Z values and depth discontinuities.
    image = Image.fromarray(source.astype(np.uint8 if is_mask else np.float32))
    mapped = np.asarray(image.crop(tuple(record['crop_xyxy'])).resize((rw, rh), Image.Resampling.NEAREST))
    output = np.zeros(tuple(record['processed_hw']), dtype=bool if is_mask else np.float32)
    output[pt:pt+rh, pl:pl+rw] = mapped
    return output


def map_intrinsic(k, record):
    source = np.asarray(k, np.float64)
    if source.shape != (3, 3) or not np.isfinite(source).all():
        raise ValueError('Expected finite original 3x3 K')
    return np.asarray(record['original_to_processed']) @ source


def validate_prediction_layout(depth, confidence, views, height, width):
    if tuple(depth.shape) != (1, views, height, width, 1):
        raise ValueError(f'Expected VGGT depth [1,V,H,W,1], got {tuple(depth.shape)}')
    if tuple(confidence.shape) != (1, views, height, width):
        raise ValueError(f'Expected VGGT depth_conf [1,V,H,W], got {tuple(confidence.shape)}')
    # Explicit dimensions preserve singleton V/H/W; no unconditional squeeze.
    return depth[0, :, :, :, 0], confidence[0]
