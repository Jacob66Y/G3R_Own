"""Read the committed ICP sidecar without fitting a new alignment."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .common import existing, read, sha, stamp, HERE
from .cameras import homogeneous, validate_cameras

DEFAULT_SIDECAR=None



def sidecar_digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def committed(directory):
    path=directory/'metadata.json';value=read(path)
    if (directory/'COMPLETE').read_text().strip()!=sidecar_digest(value):
        raise ValueError('Incomplete/changed sidecar: '+str(directory))
    return value


def index_sidecar(root,scene_ids,qc_policy):
    root=existing(root); manifest=root/'direct_inputs/manifest.json'
    by_scene={}
    for scene in read(manifest)['scenes']:
        sid=scene['scene_id']
        if sid in by_scene:raise ValueError('Duplicate sidecar scene')
        by_scene[sid]=scene
    missing=set(scene_ids)-set(by_scene)
    if missing:raise ValueError('Missing ICP input scenes: '+str(sorted(missing)[:20]))
    qcpath=root/'checks/post_icp_camera_qc_20261016/frame_reports.jsonl'
    qc={sid:{} for sid in scene_ids}
    if qc_policy=='exclude':
        with qcpath.open() as stream:
            for line in stream:
                row=json.loads(line);sid=row['scene_id']
                if sid not in qc:continue
                key=str(row['frame_id'])
                if key in qc[sid]:raise ValueError('Duplicate camera QC frame')
                qc[sid][key]=dict(source_index=row['source_index'],qc_status=row['qc_status'],
                    transform_consistent=row.get('transform_consistent'),camera_file=row['camera_file'])
    dependencies=[dict(fingerprint=stamp(manifest),sha256=sha(manifest))]
    if qc_policy=='exclude':dependencies.append(dict(fingerprint=stamp(qcpath),sha256=sha(qcpath)))
    return {sid:dict(scene=by_scene[sid],qc=qc[sid]) for sid in scene_ids},dependencies


def load_scene(c,sid,entry,verify_rgb=False):
    root=existing(c['icp_root']);raw=root/'raw'/sid;result=root/'results'/sid
    rm=committed(raw);meta=committed(result)
    frames=entry['scene']['frames'];ids=[str(f['frame_id']) for f in frames]
    if not ids or len(ids)!=len(set(ids)) or rm['frame_ids']!=ids or meta['frame_ids']!=ids:
        raise ValueError('ICP/raw/input frame IDs or order mismatch: '+sid)
    if (rm['scene_id']!=sid or meta['scene_id']!=sid or rm['inference_group']!=ids
        or meta['camera_mode']!='predicted' or meta['depth_unit']!='meter'
        or meta['world_frame']!='SAGE Blender scene world'):
        raise ValueError('Wrong ICP identity, joint view group, camera mode, unit or world')
    if meta['raw_metadata_sha256']!=sha(raw/'metadata.json') or meta['preprocessing']!=rm['preprocessing']:
        raise ValueError('ICP result belongs to a different raw prediction')
    if rm['model']['checkpoint_sha256']!=c['models']['omega']['sha256'] or meta['model']!=rm['model']:
        raise ValueError('ICP source checkpoint/model mismatch')
    expected_sources=c['omega_source_sha256']
    if rm['model']['source_sha256']!=expected_sources:
        raise ValueError('ICP model source differs from the feature extractor')
    cam_path=result/'aligned_predicted_cameras.npz';raw_cam=raw/'predicted_cameras.npz'
    if sha(raw_cam)!=rm['files']['predicted_cameras.npz']:raise ValueError('Changed raw cameras')
    with np.load(cam_path,allow_pickle=False) as f:
        if f['frame_ids'].astype(str).tolist()!=ids:raise ValueError('Aligned camera frame order mismatch')
        e=homogeneous(torch.from_numpy(f['world_to_camera'].copy()).float());k=torch.from_numpy(f['intrinsic'].copy()).float()
    with np.load(raw_cam,allow_pickle=False) as f:
        raw_e=homogeneous(torch.from_numpy(f['world_to_camera'].copy()).float())
        raw_k=torch.from_numpy(f['intrinsic'].copy()).float()
    validate_cameras(e,k);validate_cameras(raw_e,raw_k)
    selected=np.load(result/'S_selected.npy',allow_pickle=False)
    if selected.shape!=(4,4) or not np.isfinite(selected).all() or not np.allclose(selected[3],[0,0,0,1]):
        raise ValueError('Invalid selected ICP transform')
    scale=float(np.cbrt(np.linalg.det(selected[:3,:3])))
    if scale<=0:raise ValueError('Invalid ICP scale')
    rotation=selected[:3,:3]/scale
    if scale<=0 or not np.allclose(rotation@rotation.T,np.eye(3),atol=1e-5):raise ValueError('Invalid ICP Sim(3)')
    expected=raw_e.double().clone();r=torch.tensor(rotation,dtype=torch.float64);t=torch.tensor(selected[:3,3],dtype=torch.float64)
    expected[:,:3,:3]=raw_e[:,:3,:3].double()@r.T
    expected[:,:3,3]=scale*raw_e[:,:3,3].double()-expected[:,:3,:3]@t
    if not torch.allclose(e.double(),expected,atol=2e-4,rtol=1e-5) or not torch.equal(k,raw_k):
        raise ValueError('Saved aligned camera is not raw camera transformed by S_selected')
    gt_path=result/'gt_cameras.npz'
    with np.load(gt_path,allow_pickle=False) as f:
        if f['frame_ids'].astype(str).tolist()!=ids:raise ValueError('GT camera frame order mismatch')
        gt_e=homogeneous(torch.from_numpy(f['world_to_camera'].copy()).float())
    paths=[]
    for f in frames:
        p=Path(f['rgb']);p=p if p.is_absolute() else root/'direct_inputs'/p
        paths.append(existing(p))
    if len(rm['preprocessing'])!=len(ids) or len(rm['rgb_sha256'])!=len(ids):raise ValueError('Incomplete RGB metadata')
    for p,record,checksum in zip(paths,rm['preprocessing'],rm['rgb_sha256']):
        if existing(record['image'])!=p:raise ValueError('RGB path/order differs from raw inference')
        if verify_rgb and sha(p)!=checksum:raise ValueError('RGB differs from raw inference: '+str(p))
    eligible=[]
    for i,fid in enumerate(ids):
        if c['camera_qc_policy']=='keep':eligible.append(True);continue
        row=entry['qc'].get(fid)
        if row is None or row['source_index']!=i or existing(row['camera_file'])!=cam_path.resolve():
            raise ValueError('Missing/misaligned final camera QC')
        eligible.append(row['qc_status']=='passed' and row['transform_consistent'] is not False)
    refs=[raw/'metadata.json',raw/'COMPLETE',raw_cam,result/'metadata.json',result/'COMPLETE',cam_path,result/'S_selected.npy',gt_path]
    return dict(frame_ids=ids,paths=[str(p) for p in paths],preprocessing=rm['preprocessing'],
        inference_config=rm['inference_config'],raw_w2c=raw_e,raw_K=raw_k,w2c=e,K=k,gt_w2c=gt_e,
        eligible=torch.tensor(eligible),selection=meta['selection'],selected_transform=selected.tolist(),
        dependencies=[stamp(p) for p in refs+paths],camera_path=str(cam_path),rgb_sha256=rm['rgb_sha256'])
