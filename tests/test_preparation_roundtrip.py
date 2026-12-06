"""A temporary source-cache sample must reach the canonical training reader unchanged."""
from argparse import Namespace
from pathlib import Path
import tempfile
import numpy as np
from PIL import Image
import torch
from g3r.preparation.bbox12 import common,launch,worker
from g3r.preparation.bbox12.geometry import SCHEMA,backend_identity
from g3r.preparation.bbox12.sample_reader import load_sample

def test_prepare_resume_finalize_and_native_reader():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);cache=root/'cache';control=root/'control'
        image=root/'rgb.png';Image.new('RGB',(8,8)).save(image)
        bbox=dict(cube_rotation_matrix_local_to_world=np.eye(3).tolist(),cube_side_m=1.,cube_center_xyz_m=[0,0,0])
        common_shared=dict(sample_id='a',scene_id='s',bbox_to_world=np.eye(4),bbox=bbox,positive_bboxes=[],negative_bboxes=[])
        old=root/'target_shared.pt';native=root/'native_shared.pt';target=root/'target.pt'
        torch.save(dict(common_shared,schema=common.TARGET_SCHEMA,resolution=32,contract_hash='target'),old)
        torch.save(dict(common_shared,schema=common.NATIVE_SCHEMA,resolution=64,contract_hash='native'),native)
        latent=torch.randn(8,16,16,16);glob=torch.ones(4096,1024,dtype=torch.bfloat16)
        torch.save(dict(schema=common.TARGET_SCHEMA,sample_id='a',contract_hash='target',target_policy='structure_only',retained_object_ids=[],ss_latent=latent,global_features=glob),target)
        sources={}
        for index,source in enumerate(common.SOURCES):
            path=root/(source+'.pt');sources[source]=str(path)
            torch.save(dict(schema=common.NATIVE_SCHEMA,sample_id='a',source=source,contract_hash='native',resolution=64,truncation_m=.025,tsdf=np.full((64,)*3,index*.1,np.float32),observation=np.ones((64,)*3,np.uint8)),path)
        row=dict(sample_id='a',scene_id='s',kind='chunk',pool='trainval',split='train',image=str(image),shared=str(old),target=str(target))
        pair=dict(target=row,native=dict(shared=str(native),sources=sources))
        contract=dict(schema=SCHEMA,output=str(cache),control=str(control),nodes=1,target_contract_hash='target',native_contract_hash='native',backend=backend_identity(),code_hashes=common.code_hashes(),source_manifests=[])
        common.atomic_json(control/'contract.json',contract);common.atomic_json(cache/'dataset_contract.json',contract)
        common.jsonl(control/'jobs/s.jsonl',[pair]);common.atomic_json(control/'jobs/s.sha.json',dict(sha256=common.sha(control/'jobs/s.jsonl')))
        common.atomic_json(control/'node_0_jobs.json',['s']);common.atomic_json(control/'inventory.json',dict(counts={'trainval_chunk':1}))
        worker.process_scene(control,'s')
        saved=common.read(control/'receipts/s.json');exported=next(common.lines(saved['manifest']))
        before=common.fingerprint(exported['geometry'])
        _,_,resumed=worker.process_sample(pair,contract)
        assert resumed and common.fingerprint(exported['geometry'])==before
        for index,source in enumerate(common.SOURCES):
            sample=load_sample(exported,source)
            assert sample['bbox_tsdf'].shape==(14,64,64,64)
            torch.testing.assert_close(sample['x_0'],latent)
            torch.testing.assert_close(sample['cond_3D'],glob.float())
            torch.testing.assert_close(sample['bbox_tsdf'][12],torch.full((64,)*3,index*.1))
            assert (sample['bbox_tsdf'][13]==1).all()
        common.atomic_json(control/'nodes/0/complete.json',dict(complete=True,contract_hash=common.digest(contract)))
        launch.finalize(Namespace(control=control,node_rank=0))
        assert common.read(cache/'complete.json')['counts']=={'trainval_chunk':1}
