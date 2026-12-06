"""Exact 16 chunks +16 objects and18:6:8 source counts per global update."""
import hashlib,json,math
from pathlib import Path
import torch
from torch.utils.data import Dataset
from ..utils.data_utils import ResumableSampler
from .observed64_sample import load_sample,SCHEMA
SOURCES=('vggt','arkit','gt')

class BalancedSourceSampler(ResumableSampler):
    def __init__(self,dataset,batch_size_per_gpu,seed=20261027):
        super().__init__(dataset,seed=seed)
        self.local_batch=int(batch_size_per_gpu);self.global_batch=self.local_batch*self.world_size
        if self.global_batch!=32:raise ValueError('This recipe requires global batch32')
        self.quota=(18,6,8);self.kind_quota=(16,16)
        self.num_samples=len(dataset)//self.world_size;self.total_size=len(dataset)
    def __iter__(self):
        if self.idx%self.local_batch:raise ValueError('Resume must be at optimizer batch boundary')
        steps=len(self.dataset)//32;needed=steps*16;seq=[]
        for kind in (0,1):
            values=[];g=torch.Generator().manual_seed(self.seed+self.epoch*1000000007+kind*9173)
            pool=self.dataset.kind_indices[kind]
            while len(values)<needed:values.extend(pool[i] for i in torch.randperm(len(pool),generator=g).tolist())
            seq.append(values)
        for batch in range(self.idx//self.local_batch,steps):
            g=torch.Generator().manual_seed((self.seed+self.epoch*1000000007+batch*1000003)%(2**63-1))
            tickets=[]
            for kind in (0,1):
                sources=torch.repeat_interleave(torch.arange(3),torch.tensor([9,3,4]))
                sources=sources[torch.randperm(16,generator=g)]
                tickets.extend((seq[kind][batch*16+i],int(sources[i]),bool(torch.rand((),generator=g)<self.dataset.mesh_drop_probability)) for i in range(16))
            perm=torch.randperm(32,generator=g).tolist()
            for i in range(self.local_batch):yield tickets[perm[self.rank*self.local_batch+i]]
    def state_dict(self):
        return dict(super().state_dict(),contract=self.dataset.contract_hash,local_batch=self.local_batch,world_size=self.world_size,seed=self.seed,mesh_drop_probability=self.dataset.mesh_drop_probability)
    def load_state_dict(self,s):
        expected=self.state_dict()
        for k in ('contract','local_batch','world_size','seed','mesh_drop_probability'):
            if s.get(k)!=expected[k]:raise ValueError('Sampler resume mismatch: '+k)
        super().load_state_dict(s)

class ObservedBalanced64(Dataset):
    def __init__(self,roots,image_size=512,source_ratio=(9,3,4),mesh_drop_probability=0.05,mixture_seed=20261027):
        if tuple(source_ratio)!=(9,3,4) or mesh_drop_probability!=0.05 or image_size!=512:raise ValueError('Required9:3:4, 5% mesh drop,512RGB')
        self.source_ratio=tuple(source_ratio);self.mesh_drop_probability=0.05;self.mixture_seed=mixture_seed;self.value_range=(0.,1.)
        self.manifest=Path(roots);c=json.loads(self.manifest.read_text());self.contract_hash=hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()
        if c['schema']!='observed_balanced64_pool_v1':raise ValueError('Wrong pool schema')
        self.rows=[];self.kind_indices=[[],[]];seen=set()
        for part in c['parts']:
            print('[manifest] Reading',part['kind'],'target rows:',part['rows'],flush=True)
            p=Path(part['manifest']);st=p.stat()
            if st.st_size!=part['fingerprint']['size'] or st.st_mtime_ns!=part['fingerprint']['mtime_ns']:raise ValueError('Manifest changed')
            before=len(self.rows)
            with p.open() as f:
                for line in f:
                    if not line.strip():continue
                    r=json.loads(line)
                    if r['schema']!=SCHEMA or r['pool']!='trainval' or r['split'] not in ('train','val') or r['kind']!=part['kind'] or r['sample_id'] in seen or set(r['sources'])!=set(SOURCES):raise ValueError('Invalid/duplicate/test row')
                    seen.add(r['sample_id']);self.kind_indices[int(r['kind']=='chunk')].append(len(self.rows));self.rows.append(r)
                    if (len(self.rows)-before)%50000==0:print('[manifest]',part['kind'],'target rows read:',len(self.rows)-before,flush=True)
            if len(self.rows)-before!=part['rows']:raise ValueError('Count mismatch')
            native_path=Path(part['native_manifest']);st=native_path.stat();fp=part['native_fingerprint']
            if (st.st_size,st.st_mtime_ns)!=(fp['size'],fp['mtime_ns']):raise ValueError('Native64 manifest changed')
            lookup={self.rows[i]['sample_id']:i for i in range(before,len(self.rows))}
            print('[manifest] Joining',part['kind'],'native64 rows:',len(lookup),flush=True)
            with native_path.open() as f:
                for line in f:
                    if not line.strip():continue
                    native=json.loads(line)
                    if native['schema']!='sage_centered_shared64_v1' or native['kind']!=part['kind'] or set(native['sources'])!=set(SOURCES):raise ValueError('Invalid native64 row/source coverage')
                    index=lookup.pop(native['sample_id'],None)
                    if index is None:raise ValueError('Extra/duplicate native64 sample')
                    current=self.rows[index]
                    if any(current[k]!=native[k] for k in ('scene_id','kind','split','pool','image')):raise ValueError('Changed native64 identity/split/RGB')
                    current.update(native_shared=native['shared'],sources=native['sources'],
                                   native_contract_hash=c['native_contract'],target_contract_hash=c['cache_contract'])
                    if len(lookup)%50000==0:print('[manifest]',part['kind'],'native64 rows remaining:',len(lookup),flush=True)
            if lookup:raise ValueError('Missing native64 samples')
            for path,fp in ((p,part['fingerprint']),(native_path,part['native_fingerprint'])):
                st=path.stat()
                if (st.st_size,st.st_mtime_ns)!=(fp['size'],fp['mtime_ns']):raise ValueError('Manifest changed during join')
            print('[manifest]',part['kind'],'join complete:',len(self.rows)-before,flush=True)
        if not all(self.kind_indices):raise ValueError('Both pools required')
        self.virtual_size=math.ceil(2*max(map(len,self.kind_indices))/32)*32
    def __len__(self):return self.virtual_size
    def __getitem__(self,ticket):
        idx,source,drop=ticket if isinstance(ticket,tuple) else (ticket%len(self.rows),2,False)
        row=self.rows[idx];data=load_sample(row,SOURCES[source])
        if drop:
            data['bbox_tsdf'][7:9].fill_(1.0)
        data.update(_depth_source=torch.tensor(source),_mesh_dropped=torch.tensor(bool(drop)),_kind=torch.tensor(int(row['kind']=='chunk')))
        return data
    def make_training_sampler(self,batch_size_per_gpu):return BalancedSourceSampler(self,batch_size_per_gpu,self.mixture_seed)
    def __str__(self):return f'ObservedBalanced64: objects={len(self.kind_indices[0])}, chunks={len(self.kind_indices[1])}, exact16+16,18:6:8, mesh drop0.05'
