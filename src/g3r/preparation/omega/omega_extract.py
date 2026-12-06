"""Child launched in the already installed VGGT_NOISE_PYTHON environment."""
import argparse
from pathlib import Path
import sys
import torch
from .common import HERE,LAYERS,existing,read,atomic_pt


def main():
    p=argparse.ArgumentParser();p.add_argument('--request',required=True);a=p.parse_args();r=read(a.request)
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'features/omega_vendor'))
    from vggt_omega.models.vggt_omega import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera
    from .icp_preprocessing import preprocessing_records
    cfg=r['inference_config'];paths=r['paths']
    records=preprocessing_records(paths,cfg['preprocessing_mode'],cfg['image_resolution'])
    keys=('original_wh','crop_xyxy','resized_wh','padding_ltrb','processed_hw','original_to_processed')
    if len(records)!=len(r['preprocessing']) or any(any(new[k]!=old[k] for k in keys) for new,old in zip(records,r['preprocessing'])):
        raise ValueError('Preprocessing differs from existing ICP source')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('Omega needs the existing BF16 CUDA runtime')
    torch.set_num_threads(2);torch.manual_seed(int(cfg['inference_seed']))
    model=VGGTOmega().eval().requires_grad_(False)
    state=torch.load(existing(r['checkpoint']),map_location='cpu',weights_only=True,mmap=True)
    model.load_state_dict(state,strict=True);del state;model.cuda()
    images=load_and_preprocess_images(paths,mode=cfg['preprocessing_mode'],image_resolution=cfg['image_resolution']);h,w=images.shape[-2:]
    with torch.inference_mode():
        with torch.autocast('cuda',dtype=torch.bfloat16):layers,prefix=model.aggregator(images[None].cuda())
        if prefix!=17:raise ValueError('Unexpected Omega prefix')
        with torch.autocast('cuda',enabled=False):e,k=encoding_to_camera(model.camera_head(layers,patch_token_start=prefix),(h,w))
        selected={str(i):layers[i][0,r['selected_indices'],prefix:].cpu().bfloat16().contiguous() for i in LAYERS}
        if any(x.shape!=(len(r['selected_indices']),(h//16)*(w//16),2048) or not torch.isfinite(x).all() for x in selected.values()):
            raise ValueError('Invalid Omega selected layer shapes/values')
        atomic_pt(r['output'],dict(layers=selected,image_hw=[h,w],raw_w2c=e[0].cpu().float(),raw_K=k[0].cpu().float()))
    print('[Omega features complete]',len(paths),'joint views; saved',len(r['selected_indices']),'views',flush=True)


if __name__=='__main__':main()
