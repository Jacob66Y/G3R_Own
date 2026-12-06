"""Trainable conditioning building block, called INSIDE the DDP model forward.

No cached aggregation, TSDF, observation mask or predicted-depth visibility.
Backbones stay outside the training graph. CNN/injection remain stage-specific.
"""
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .cameras import patch_projection


class ExpandedAggregator(nn.Module):
    def __init__(self, channels=9216, hidden=1024):
        super().__init__()
        self.channels = channels
        self.feature_mlp = nn.Sequential(nn.Linear(3*channels,hidden),nn.ReLU(),
            nn.Linear(hidden,hidden),nn.ReLU(),nn.Linear(hidden,channels))
        self.weight_mlp = nn.Sequential(nn.Linear(3*channels,hidden),nn.ReLU(),nn.Linear(hidden,1))
        nn.init.zeros_(self.feature_mlp[-1].weight)
        nn.init.zeros_(self.feature_mlp[-1].bias)

    def forward(self, features, valid):
        # [views, points, channels]. FP32 statistics; smaller broadcast projections.
        if features.ndim != 3 or features.shape[-1] != self.channels or valid.shape != features.shape[:2]:
            raise ValueError('Wrong projected feature dimensions')
        mask = valid[...,None]
        f = features.float().masked_fill(~mask,0)
        count = mask.sum(0,keepdim=True).clamp_min(1)
        mean = f.sum(0,keepdim=True)/count
        variance = (f.square().sum(0,keepdim=True)/count-mean.square()).clamp_min(0)
        def run(mlp):
            weight,bias = mlp[0].weight,mlp[0].bias
            d = self.channels
            h = F.linear(f,weight[:,:d],bias)+F.linear(mean,weight[:,d:2*d])+F.linear(variance,weight[:,2*d:])
            for layer in mlp[1:]: h = layer(h)
            return h
        correction,logits = run(self.feature_mlp),run(self.weight_mlp).float()
        logits = logits.masked_fill(~mask,-1e9)
        weights = logits.softmax(0)*mask
        return mean[0]+(correction.float()*weights).sum(0)

    @torch.no_grad()
    def initialize_dino(self, old):
        """Retain the released 1024-channel correction; Omega starts as its mean.

        Pass only old aggregator.state_dict(). Unknown/refinement keys fail closed.
        """
        state = self.state_dict(); old_d = old['feature_mlp.4.bias'].numel()
        if set(old) != set(state) or old_d > self.channels:
            raise ValueError('Expected plain two-MLP IBR aggregator state')
        for name,target in state.items():
            source = old[name]
            if name in ('feature_mlp.0.weight','weight_mlp.0.weight'):
                if source.shape != (target.shape[0],3*old_d): raise ValueError('Hidden width mismatch')
                target.zero_()
                for i in range(3):target[:,i*self.channels:i*self.channels+old_d].copy_(source[:,i*old_d:(i+1)*old_d])
            elif name == 'feature_mlp.4.weight':
                target.zero_(); target[:old_d].copy_(source)
            elif name == 'feature_mlp.4.bias':
                target.zero_(); target[:old_d].copy_(source)
            else:
                if target.shape != source.shape:raise ValueError('Hidden width mismatch: '+name)
                target.copy_(source)
        self.load_state_dict(state,strict=True)


def interpolation_plan(grid,world,dimensions):
    device = world.device
    transform = grid['world_to_chunk0'].to(device=device,dtype=torch.float32)
    origin = grid['origin_chunk0'].to(device=device,dtype=torch.float32)
    q = ((world.float()@transform[:3,:3].T+transform[:3,3])-origin)*grid['resolution']-.5
    maximum = world.new_tensor(grid['dims_xyz'],dtype=torch.float32)-1
    q = q.clone(); q[(world[:,2]>=0)&(q[:,2]<0),2] = 0
    upper = world.new_tensor([dimensions['width'],dimensions['length'],2.7])
    valid = ((world>=0)&(world<=upper)).all(1)&((q>=0)&(q<=maximum)).all(1)
    q = torch.minimum(q.clamp_min(0),maximum)
    lo = q.floor().long(); fraction = q-lo.float(); keys=[];weights=[]
    dims = grid['dims_xyz']
    for x in (0,1):
        for y in (0,1):
            for z in (0,1):
                offset = lo.new_tensor([x,y,z]); ijk = torch.minimum(lo+offset,maximum.long())
                keys.append(ijk[:,0]*dims[1]*dims[2]+ijk[:,1]*dims[2]+ijk[:,2])
                weights.append(torch.where(offset.bool(),fraction,1-fraction).prod(1)*valid)
    return torch.stack(keys),torch.stack(weights),valid


def lattice_points(keys,grid):
    dims = grid['dims_xyz']
    xyz = torch.stack([keys//(dims[1]*dims[2]),keys//dims[2]%dims[1],keys%dims[2]],-1).float()
    local = (xyz+.5)/grid['resolution']+grid['origin_chunk0'].to(keys.device)
    matrix = torch.linalg.inv(grid['world_to_chunk0'].to(device=keys.device,dtype=torch.float32))
    return local@matrix[:3,:3].T+matrix[:3,3]


def aggregate_crop(aggregator,patches,cameras,grid,world,dimensions,block=128,use_checkpoint=True):
    """Deduplicate the eight lattice corners; project/aggregate in bounded blocks.

    Inputs must share a device; caller selects one camera branch per sample.
    Nonreentrant checkpointing retains parameter gradients for frozen inputs.
    Geometry and interpolation use FP32 even under the model's BF16 autocast.
    """
    if block < 1:raise ValueError('block must be positive')
    device = patches.device
    with torch.autocast(device.type,enabled=False):
        keys,weights,valid = interpolation_plan(grid,world,dimensions)
        unique,inverse = torch.unique(keys.reshape(-1),sorted=True,return_inverse=True)
        points = lattice_points(unique,grid)
    def one(p):
        with torch.autocast(device.type,enabled=False):
            ids,mask = patch_projection(p,cameras['w2c'],cameras['K'])
        views = torch.arange(len(patches),device=device)[:,None]
        if 'view_valid' in cameras:mask = mask & cameras['view_valid'][:,None]
        if 'patch_valid' in cameras:mask = mask & cameras['patch_valid'][views,ids]
        return aggregator(patches[views,ids],mask)
    values = []
    for p in points.split(block):
        values.append(checkpoint(one,p,use_reentrant=False) if use_checkpoint and torch.is_grad_enabled() else one(p))
    field = torch.cat(values)
    inverse = inverse.reshape_as(keys)
    # Avoid materializing [8,points,9216]; one differentiable gather per corner.
    result = sum(field[inverse[i]]*weights[i,:,None] for i in range(8))
    return result,valid
