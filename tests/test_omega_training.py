import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
import g3r.training.omega.storage as storage
from g3r.training.omega.storage import Stager,require_ssd
from g3r.preparation.omega.common import atomic_json,atomic_pt,digest,sha,stamp,SCHEMA
from g3r.preparation.omega.conditioning import ExpandedAggregator,aggregate_crop
from g3r.training.omega.data import Sampler,Dataset
from g3r.training.omega.model import build

ROOT=Path(__import__('g3r.training.omega.model',fromlist=['__file__']).__file__).parent


class Tests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(71)
    def test_sampler_exact_quota_and_resume(self):
        pools=[np.arange(1,501),np.arange(501,801)];s=Sampler(pools)
        kinds=[]
        for step in range(5):
            batch=s.batch(step);self.assertEqual(len(batch),64);self.assertEqual(len(set(batch)),64)
            kinds.append(sum(x>=501 for x in batch))
        self.assertEqual(kinds,[26,26,24,26,26]);self.assertEqual(sum(kinds),128)
        state=copy.deepcopy(s.state_dict());expected=[s.batch(i) for i in range(5,15)]
        other=Sampler(pools);other.load_state_dict(state)
        self.assertEqual(expected,[other.batch(i) for i in range(5,15)])

    def test_reject_network_and_rotating_filesystems(self):
        for fs,rotation in [('nfs4',[0]),('overlay',[0]),('ext4',[1]),('xfs',[])]:
            with patch('g3r.training.omega.storage.mount_info',return_value=dict(fstype=fs,rotational=rotation)):
                with self.assertRaises(ValueError):require_ssd('/tmp')
        with patch('g3r.training.omega.storage.mount_info',return_value=dict(fstype='xfs',rotational=[0])):require_ssd('/tmp')

    def test_only_approved_ssd_nfs_export_is_accepted(self):
        mount=dict(fstype='nfs',source=storage.SSD_NFS_SOURCE,target='/opt/ssd',rotational=[])
        for fs in ('nfs','nfs4'):
            with patch('g3r.training.omega.storage.mount_info',return_value={**mount,'fstype':fs}):
                require_ssd('/opt/ssd/datasets/new/features.pt')
                require_ssd('/opt/ssd/runtime/host/ss/cache')
                with self.assertRaises(ValueError):require_ssd('/mnt/5pb01/data')
                with self.assertRaises(ValueError):require_ssd('/opt/ssd-other/data')
        for change in (dict(source='10.138.121.62:/nvmenfs200T'),dict(source='10.138.121.61:/afs'),dict(target='/mnt/afs')):
            with patch('g3r.training.omega.storage.mount_info',return_value={**mount,**change}):
                with self.assertRaises(ValueError):require_ssd('/opt/ssd/datasets')

    def test_staging_single_writer_and_sqlite_no_advisory_locks(self):
        from g3r.preparation.omega.common import lock
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with lock(root/'stage.lock.d'):
                with self.assertRaisesRegex(RuntimeError,'Writer lock exists'):
                    with lock(root/'stage.lock.d'):self.fail('Second writer acquired lock')
                original=storage.sqlite3.connect
                with patch('g3r.training.omega.storage.sqlite3.connect',wraps=original) as opened:
                    db=storage.connect(root/'stage.sqlite')
                    self.assertIn('?nolock=1',opened.call_args.args[0])
                    self.assertTrue(opened.call_args.kwargs['uri'])
                self.assertEqual(db.execute('PRAGMA journal_mode').fetchone()[0],'delete')
                storage.new_tables(db)
                db.execute('INSERT INTO meta VALUES(?,?)',('test','committed'));db.commit();db.close()
            with storage.connect(root/'stage.sqlite',True) as db:
                self.assertEqual(db.execute('SELECT value FROM meta').fetchone()[0],'committed')

    def test_stager_copies_only_allowed_new_files_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp,patch('g3r.training.omega.storage.require_ssd',return_value={}):
            root=Path(tmp);new=root/'new';new.mkdir();old=root/'old';old.mkdir();dest=root/'ssd'
            (new/'a').write_bytes(b'feature'*100);(old/'b').write_bytes(b'old target')
            s=Stager(dest,[new]);s.local=lambda _:False;s.add(stamp(new/'a'),sha(new/'a'));s.db.commit()
            with self.assertRaisesRegex(ValueError,'Old input'):s.add(stamp(old/'b'))
            s.copy();row=s.db.execute('SELECT dest,local FROM files').fetchone();mtime=Path(row[0]).stat().st_mtime_ns
            self.assertEqual(Path(row[0]).read_bytes(),(new/'a').read_bytes());s.copy();self.assertEqual(Path(row[0]).stat().st_mtime_ns,mtime)
            Path(row[0]).write_bytes(b'corrupt')
            with self.assertRaises(ValueError):s.copy()

    def test_finalized_staging_and_repeat_preserve_index_identity(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp,patch('g3r.training.omega.storage.require_ssd',return_value={}),patch.object(Stager,'local',return_value=False):
            root=Path(tmp);source=root/'source';source.mkdir();dest=root/'ssd'
            contract=dict(schema=SCHEMA,channels=9216,layers=[4,11,17,23],hidden=1024,dino_root='/models/dino',models={'dino':[]})
            atomic_json(source/'contract.json',contract)
            for name in ('features.pt','bbox.npz','rgb.png','ss.pt','shape.pt'):(source/name).write_bytes(name.encode())
            atomic_json(source/'features.receipt.json',dict(complete=True,contract_hash=digest(contract),outputs=[stamp(source/'features.pt')],sha256=sha(source/'features.pt')))
            rows=[]
            for kind in ('object','chunk'):
                rows.append(dict(schema=SCHEMA,pool='trainval',sample_id=kind,scene_id='s',kind=kind,split='train',bbox_fingerprint=stamp(source/'bbox.npz'),image_fingerprint=stamp(source/'rgb.png'),ss_target={'fingerprint':stamp(source/'ss.pt')},shape_target={'fingerprint':stamp(source/'shape.pt')},scene_features=str(source/'features.pt')))
            manifests={}
            for name in ('ss','shape'):
                p=source/(name+'.jsonl');p.write_text(''.join(json.dumps(dict(row,stage=name))+'\n' for row in rows));manifests[name]=dict(path=str(p),sha256=sha(p))
            atomic_json(source/'complete.json',dict(complete=True,schema=SCHEMA,contract_hash=digest(contract),samples=2,scenes=1,manifests=manifests))
            a=SimpleNamespace(source=str(source),ssd=str(dest),map=[],recent_shape=str(root/'recent'),plan_only=False)
            storage.stage(a);identity=sha(dest/'stage.sqlite');ready=sha(dest/'ready.json')
            storage.stage(a);self.assertEqual(identity,sha(dest/'stage.sqlite'));self.assertEqual(ready,sha(dest/'ready.json'))

    def test_model_full_dimensions(self):
        c=json.loads((ROOT/'ss_recipe_base.json').read_text())
        for stage in ('ss','shape'):
            with torch.device('meta'):m=build(stage,c)
            self.assertEqual(m.condition_mlps[0][0].in_features,9344)
            self.assertEqual(m.cond_channels,1024)
            self.assertEqual(m.aggregator.channels,9216)
            self.assertTrue(all(p.requires_grad and p.dtype==torch.float32 for p in m.parameters()))
            self.assertFalse(any('lora_' in n for n,_ in m.named_parameters()))

    def test_actual_forward_backward_both_stages(self):
        # Real dense/sparse transformer forward at reduced backbone width, real
        # expanded feature width, and compact injected CNN/aggregator for CPU cost.
        # Tests below separately exercise the lifting and CNN sampling gradients.
        from g3r.modules.sparse import SparseTensor
        c=json.loads((ROOT/'ss_recipe_base.json').read_text())
        c['models']['denoiser']['args'].update(model_channels=24,num_heads=2,num_blocks=1,mlp_ratio=2,dtype='float32')
        for stage in ('ss','shape'):
            m=build(stage,c)
            # Avoid hundreds of MB of aggregator parameters for this backbone test.
            del m.aggregator;del m.bbox_tsdf_encoder
            combined=torch.randn(4096 if stage=='ss' else 5,9344,requires_grad=True)
            m.condition=lambda sample,keep:combined*keep
            torch.nn.init.normal_(m.condition_mlps[0][-1].weight,std=.05)
            torch.nn.init.normal_(m.out_layer.weight,std=.05)
            image=torch.randn(1,4,1024);t=torch.ones(1)
            if stage=='ss':x=torch.randn(1,8,16,16,16)
            else:x=SparseTensor(feats=torch.randn(5,32),coords=torch.tensor([[0,i,0,0] for i in range(5)],dtype=torch.int32))
            y=m(x,t,image,{},torch.tensor(1.));y.square().mean().backward()
            self.assertTrue(torch.isfinite(y).all());self.assertGreater(combined.grad.abs().sum().item(),0)
            self.assertTrue(all(p.grad is not None for p in m.parameters()))

    def test_lifting_frozen_inputs_train_both_mlps_and_qc(self):
        m=ExpandedAggregator(6,8);torch.nn.init.normal_(m.feature_mlp[-1].weight,std=.1)
        patches=torch.randn(2,1024,6)
        camera=dict(w2c=torch.eye(4).repeat(2,1,1),K=torch.tensor([[.5,0,.5],[0,.5,.5],[0,0,1.]]).repeat(2,1,1),view_valid=torch.tensor([True,False]),patch_valid=torch.ones(2,1024,dtype=torch.bool))
        grid=dict(resolution=16,dims_xyz=(16,16,16),origin_chunk0=torch.zeros(3),world_to_chunk0=torch.eye(4))
        world=torch.tensor([[.1,.1,.5],[.2,.2,.6]])
        result,_=aggregate_crop(m,patches,camera,grid,world,dict(width=1.,length=1.),block=3)
        changed=patches.clone();changed[1]*=100
        alternate,_=aggregate_crop(m,changed,camera,grid,world,dict(width=1.,length=1.),block=3)
        torch.testing.assert_close(result,alternate)
        camera['view_valid']=torch.tensor([True,True])
        result,_=aggregate_crop(m,patches,camera,grid,world,dict(width=1.,length=1.),block=3)
        result.square().sum().backward()
        for mlp in (m.feature_mlp,m.weight_mlp):
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in mlp.parameters()))
            self.assertGreater(sum(p.grad.abs().sum().item() for p in mlp.parameters()),0)
        self.assertFalse(patches.requires_grad)

    def test_condition_path_updates_aggregator_cnn_and_transformer(self):
        from g3r.models.sparse_structure_centered64_flow import BBoxTSDFConditionEncoder64
        from g3r.modules.sparse import SparseTensor
        c=json.loads((ROOT/'ss_recipe_base.json').read_text())
        c['models']['denoiser']['args'].update(model_channels=24,num_heads=2,num_blocks=1,mlp_ratio=2,dtype='float32')
        for stage in ('ss','shape'):
            m=build(stage,c);m.aggregator=ExpandedAggregator(6,8)
            m.bbox_tsdf_encoder=BBoxTSDFConditionEncoder64(12,4,128)
            if stage=='shape':m.bbox_tsdf_encoder.downsample.stride=(1,1,1)
            m.condition_mlps[0][0]=torch.nn.Linear(134,24)
            torch.nn.init.normal_(m.condition_mlps[0][-1].weight,std=.03)
            torch.nn.init.normal_(m.aggregator.feature_mlp[-1].weight,std=.03)
            torch.nn.init.normal_(m.out_layer.weight,std=.03)
            n=4096 if stage=='ss' else 5
            sample=dict(patches=torch.randn(2,1024,6),bbox=torch.randn(12,64,64,64),coords=torch.tensor([[i,1,2] for i in range(5)]),
                world=torch.tensor([[.1,.1,.5]]).repeat(n,1),dimensions=dict(width=1.,length=1.),
                grid=dict(resolution=16,dims_xyz=(16,16,16),origin_chunk0=torch.zeros(3),world_to_chunk0=torch.eye(4)),
                camera=dict(w2c=torch.eye(4).repeat(2,1,1),K=torch.tensor([[.5,0,.5],[0,.5,.5],[0,0,1.]]).repeat(2,1,1),view_valid=torch.ones(2,dtype=torch.bool)))
            x=torch.randn(1,8,16,16,16) if stage=='ss' else SparseTensor(feats=torch.randn(5,32),coords=torch.tensor([[0,i,1,2] for i in range(5)],dtype=torch.int32))
            before=m.aggregator.feature_mlp[-1].weight.detach().clone();opt=torch.optim.AdamW(m.parameters(),lr=.001)
            y=m(x,torch.ones(1),torch.randn(1,4,1024),sample,torch.tensor(1.));y.square().mean().backward()
            for prefix in ('aggregator.feature_mlp','aggregator.weight_mlp','bbox_tsdf_encoder','condition_mlps','blocks'):
                grads=[p.grad for name,p in m.named_parameters() if name.startswith(prefix)]
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
                self.assertGreater(sum(g.abs().sum().item() for g in grads),0,prefix)
            opt.step();self.assertFalse(torch.equal(before,m.aggregator.feature_mlp[-1].weight))
            self.assertEqual(m.condition(sample,torch.tensor(0.)).count_nonzero(),0)

    def test_released_initialization_merges_lora_and_expands_only_aggregator(self):
        from g3r.training.omega.model import initialize
        from torch import nn
        class Small(nn.Module):
            num_blocks=1
            def __init__(self):
                super().__init__();self.layers=nn.ModuleList([nn.Linear(4,3) for _ in range(5)]);self.aggregator=ExpandedAggregator(9,7)
        m=Small();old=ExpandedAggregator(3,7);state={};expected={}
        for key,v in m.state_dict().items():
            if key.startswith('aggregator.'):continue
            state[key]=torch.randn_like(v)
            if key.endswith('.weight'):
                prefix=key[:-6];a=torch.randn(8,4);b=torch.randn(3,8)
                state[prefix+'lora_A']=a;state[prefix+'lora_B']=b;expected[key]=state[key]+2*b@a
        state.update({'aggregator.'+k:v for k,v in old.state_dict().items()})
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'init.pt';torch.save(state,p);initialize(m,p)
            for key,v in expected.items():torch.testing.assert_close(m.state_dict()[key],v)
            x=torch.randn(2,3,9);mask=torch.ones(2,3,dtype=torch.bool)
            torch.testing.assert_close(m.aggregator(x,mask)[:,:3],old(x[:,:,:3],mask))
            state.pop('layers.0.lora_A');torch.save(state,p)
            with self.assertRaises(ValueError):initialize(m,p)

    def test_ssd_reader_after_source_removed(self):
        with tempfile.TemporaryDirectory() as tmp,patch('g3r.training.omega.storage.require_ssd',return_value={}),patch('g3r.training.omega.data.require_ssd',return_value={}):
            root=Path(tmp);source=root/'source';source.mkdir();dest=root/'ssd';contract={'schema':SCHEMA};ch=digest(contract)
            cam=dict(w2c=torch.eye(4)[None],K=torch.eye(3)[None],patch_valid=torch.ones(1,1024,dtype=torch.bool))
            scene=dict(schema=SCHEMA,scene_id='scene',contract_hash=ch,patches=torch.zeros(1,1024,9216,dtype=torch.bfloat16),cameras=dict(gt=cam,omega={**cam,'view_valid':torch.tensor([True])}),grids={'16':{},'32':{}},dimensions={'width':1,'length':1})
            feature=source/'features.pt';atomic_pt(feature,scene)
            atomic_pt(source/'ss.pt',{'ss_latent':torch.zeros(8,16,16,16)})
            atomic_pt(source/'shape.pt',dict(coords=torch.tensor([[1,2,3]],dtype=torch.int32),feats=torch.zeros(1,32)))
            np.savez(source/'bbox.npz',bbox_to_world=np.eye(4,dtype=np.float32),bbox12=np.zeros((12,64,64,64),dtype=np.float32))
            Image.new('RGB',(16,16)).save(source/'rgb.png')
            s=Stager(dest,[source]);s.local=lambda _:False
            for name in ('features.pt','ss.pt','shape.pt','bbox.npz','rgb.png'):s.add(stamp(source/name))
            row=dict(sample_id='object',scene_id='scene',kind='object',split='train',schema=SCHEMA,bbox_path=str(source/'bbox.npz'),image=str(source/'rgb.png'),bbox_to_world=np.eye(4).tolist(),scene_features=str(feature),ss_target=dict(path=str(source/'ss.pt'),key=['ss_latent']),shape_target=dict(path=str(source/'shape.pt'),coords_key='coords',feats_key='feats'))
            for i,kind in enumerate(('object','chunk'),1):s.db.execute('INSERT INTO samples VALUES(?,?,?,?)',(i,kind,kind,json.dumps({**row,'kind':kind,'sample_id':kind})))
            s.db.commit();s.copy();s.db.close()
            atomic_json(dest/'ready.json',dict(index_sha256=sha(dest/'stage.sqlite'),source=dict(contract_hash=ch)))
            import shutil
            shutil.rmtree(source)
            for stage in ('ss','shape'):
                dataset=Dataset(dest,stage);sample=dataset.sample(1)
                self.assertEqual(sample['patches'].shape,(1,1024,9216));self.assertEqual(sample['bbox'].shape,(12,64,64,64))
                self.assertTrue(all(str(dest) in p[0] for p in dataset.paths.values()))

if __name__=='__main__':unittest.main()
