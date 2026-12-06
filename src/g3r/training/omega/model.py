"""Full SS/shape DiT with trained 9216-wide lifting and bbox-only CNN."""
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from g3r.models.sparse_structure_flow import SparseStructureFlowModel
from g3r.models.structured_latent_flow import SLatFlowModel
from g3r.models.sparse_structure_centered64_flow import BBoxTSDFConditionEncoder64
from g3r.modules.utils import manual_cast
from g3r.preparation.omega.conditioning import ExpandedAggregator,aggregate_crop


class OmegaCondition:
    def setup_condition(self,block=128):
        self.aggregation_block=block
        self.aggregator=ExpandedAggregator()
        self.bbox_tsdf_encoder=BBoxTSDFConditionEncoder64(12,64,128)
        if self.resolution==32:self.bbox_tsdf_encoder.downsample.stride=(1,1,1)
        self.proj_linears=None
        self.condition_mlps=nn.ModuleList([nn.Sequential(nn.Linear(9344,self.model_channels),nn.SiLU(),
            nn.Linear(self.model_channels,self.model_channels),nn.SiLU(),nn.Linear(self.model_channels,self.model_channels)) for _ in self.blocks])
        for mlp in self.condition_mlps:nn.init.zeros_(mlp[-1].weight);nn.init.zeros_(mlp[-1].bias)
        self.float().requires_grad_(True)

    def condition(self,sample,keep):
        lifted,_=aggregate_crop(self.aggregator,sample['patches'],sample['camera'],sample['grid'],sample['world'],sample['dimensions'],block=self.aggregation_block)
        # Mask after the CNN as well: unconditional samples must not retain learned biases.
        bbox=checkpoint(self.bbox_tsdf_encoder,sample['bbox'][None],use_reentrant=False)
        if self.resolution==16:bbox=bbox.flatten(2).transpose(1,2)[0]
        else:
            i,j,k=sample['coords'].long().unbind(1);bbox=bbox[0,:,i,j,k].T
        return torch.cat((lifted.to(self.dtype),bbox.to(self.dtype)),dim=-1)*keep


class SS(OmegaCondition,SparseStructureFlowModel):
    def forward(self,x,t,image,sample,keep):
        combined=self.condition(sample,keep)[None]
        h=self.input_layer(x.flatten(2).transpose(1,2))
        if self.pe_mode=='ape':h=h+self.pos_emb[None]
        t=self.t_embedder(t)
        if self.share_mod:t=self.adaLN_modulation(t)
        h,t,image=(manual_cast(v,self.dtype) for v in (h,t,image*keep))
        for mlp,block in zip(self.condition_mlps,self.blocks):
            h=h+checkpoint(mlp,combined,use_reentrant=False)
            h=block(h,t,image,self.rope_phases)
        h=self.out_layer(F.layer_norm(h.float(),h.shape[-1:]))
        return h.transpose(1,2).reshape(1,self.out_channels,16,16,16)


class Shape(OmegaCondition,SLatFlowModel):
    def forward(self,x,t,image,sample,keep):
        combined=self.condition(sample,keep)
        h=manual_cast(self.input_layer(x),self.dtype)
        t=self.t_embedder(t)
        if self.share_mod:t=self.adaLN_modulation(t)
        t,image=manual_cast(t,self.dtype),manual_cast(image*keep,self.dtype)
        if self.pe_mode=='ape':h=h+manual_cast(self.pos_embedder(h.coords[:,1:]),self.dtype)
        for mlp,block in zip(self.condition_mlps,self.blocks):
            h=h+h.replace(checkpoint(mlp,combined,use_reentrant=False));h=block(h,t,image)
        return self.out_layer(h.replace(F.layer_norm(h.feats.float(),h.feats.shape[-1:]))).feats


def build(stage,config,aggregation_block=128):
    args=dict(config['models']['denoiser']['args'])
    args={k:v for k,v in args.items() if not k.startswith('spatial_condition_')}
    args.update(use_checkpoint=True,resolution=16 if stage=='ss' else 32,in_channels=8 if stage=='ss' else 32,out_channels=8 if stage=='ss' else 32)
    model=(SS if stage=='ss' else Shape)(**args);model.setup_condition(aggregation_block);return model


@torch.no_grad()
def initialize(model,path):
    state=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    expected=model.state_dict();used=set();pairs=0
    fresh=('aggregator.','bbox_tsdf_encoder.','condition_mlps.')
    if any(k.startswith(('bbox_tsdf_encoder.','condition_mlps.')) for k in state):
        raise ValueError('Use the original released GenRecon initializer; new training resumes only its own complete checkpoints')
    for key,target in expected.items():
        if key.startswith(fresh):continue
        if key not in state or state[key].shape!=target.shape:raise ValueError('Released backbone mismatch: '+key)
        value=state[key].float();used.add(key)
        if key.endswith('.weight'):
            prefix=key[:-6];a,b=prefix+'lora_A',prefix+'lora_B'
            if a in state or b in state:
                if a not in state or b not in state or state[a].shape[0]!=8 or state[b].shape[1]!=8:raise ValueError('Wrong LoRA pair: '+key)
                value=value+2*(state[b].float()@state[a].float());used.update((a,b));pairs+=1
        target.copy_(value)
    if pairs!=model.num_blocks*5:raise ValueError('Wrong released LoRA count')
    old={k[len('aggregator.'):]:v for k,v in state.items() if k.startswith('aggregator.')}
    model.aggregator.initialize_dino(old)
    unexpected=[k for k in state if k not in used and not k.startswith(('aggregator.','projection.','proj_linears.'))]
    if unexpected:raise ValueError('Unexpected checkpoint keys: '+str(unexpected[:8]))
    print('[initialize] all released backbone tensors loaded; LoRA merged; DINO aggregator expanded; fresh bbox12 CNN and 9344-input injection MLPs',flush=True)
