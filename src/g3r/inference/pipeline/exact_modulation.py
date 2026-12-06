"""Experimental dense transformer pointwise fusion with BF16 rounding kept.

Each intermediate is rounded to the input dtype at the same place as the
original eager operation. LayerNorm, attention and MLP computations are intact.
Not enabled by the production/benchmark runner until trajectory validation.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['COUNT'])
def _scale_shift(X,SCALE,SHIFT,Y,COUNT,CHANNELS:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    c=i%CHANNELS
    x=tl.load(X+i,i<COUNT,0).to(tl.float32)
    scale=tl.load(SCALE+c).to(tl.float32)
    shift=tl.load(SHIFT+c).to(tl.float32)
    one_plus=(1.+scale).to(SCALE.dtype.element_ty).to(tl.float32)
    product=(x*one_plus).to(Y.dtype.element_ty).to(tl.float32)
    tl.store(Y+i,product+shift,i<COUNT)


@triton.jit(do_not_specialize=['COUNT'])
def _gate_residual(H,GATE,X,Y,COUNT,CHANNELS:tl.constexpr,PRODUCT_FLOAT:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    h=tl.load(H+i,i<COUNT,0).to(tl.float32)
    gate=tl.load(GATE+i%CHANNELS).to(tl.float32)
    x=tl.load(X+i,i<COUNT,0).to(tl.float32)
    if PRODUCT_FLOAT:product=h*gate
    else:product=(h*gate).to(tl.bfloat16).to(tl.float32)
    tl.store(Y+i,x+product,i<COUNT)


def scale_shift(x,scale,shift):
    assert x.ndim==3 and x.shape[0]==1 and x.is_contiguous()
    assert scale.dtype==shift.dtype and scale.stride(-1)==shift.stride(-1)==1
    assert x.dtype in [torch.bfloat16,torch.float32] and scale.dtype in [torch.bfloat16,torch.float32]
    y=torch.empty_like(x,dtype=torch.promote_types(x.dtype,scale.dtype))
    _scale_shift[(triton.cdiv(x.numel(),1024),)](x,scale,shift,y,x.numel(),x.shape[-1],1024,enable_fp_fusion=False)
    return y


def gate_residual(h,gate,x):
    assert h.shape==x.shape and h.ndim==3 and h.shape[0]==1 and h.is_contiguous() and x.is_contiguous()
    assert gate.stride(-1)==1 and all(v.dtype in [torch.bfloat16,torch.float32] for v in [h,gate,x])
    product_type=torch.promote_types(h.dtype,gate.dtype)
    y=torch.empty_like(x,dtype=torch.promote_types(product_type,x.dtype))
    _gate_residual[(triton.cdiv(x.numel(),1024),)](h,gate,x,y,x.numel(),x.shape[-1],product_type==torch.float32,1024,enable_fp_fusion=False)
    return y


def forward(block,x,mod,context,phases=None):
    if block.share_mod:
        shift_msa,scale_msa,gate_msa,shift_mlp,scale_mlp,gate_mlp=(block.modulation+mod).type(mod.dtype).chunk(6,dim=1)
    else:
        shift_msa,scale_msa,gate_msa,shift_mlp,scale_mlp,gate_mlp=block.adaLN_modulation(mod).chunk(6,dim=1)
    h=scale_shift(block.norm1(x),scale_msa,shift_msa)
    h=block.self_attn(h,phases=phases)
    x=gate_residual(h,gate_msa,x)
    h=block.cross_attn(block.norm2(x),context)
    x=x+h
    h=scale_shift(block.norm3(x),scale_mlp,shift_mlp)
    h=block.mlp(h)
    return gate_residual(h,gate_mlp,x)


def install(model):
    from g3r.modules.transformer.modulated import ModulatedTransformerCrossBlock
    originals={}
    for block in model.modules():
        if isinstance(block,ModulatedTransformerCrossBlock):
            originals[block]=block._forward
            block._forward=lambda x,mod,context,phases=None,block=block:forward(block,x,mod,context,phases)
    def restore():
        for block,original in originals.items():block._forward=original
    return restore,len(originals)
