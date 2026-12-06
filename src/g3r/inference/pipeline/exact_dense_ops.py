"""Opt-in pointwise candidates; keep BF16 rounding at eager boundaries."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['COUNT'])
def _lora_sum(BASE,DELTA,OUT,COUNT,SCALE:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    b=tl.load(BASE+i,i<COUNT,0).to(tl.float32)
    d=tl.load(DELTA+i,i<COUNT,0).to(tl.float32)
    d=(d*SCALE).to(DELTA.dtype.element_ty).to(tl.float32)
    tl.store(OUT+i,b+d,i<COUNT)


def lora_sum(base,delta,scale):
    assert base.shape==delta.shape and base.is_contiguous() and delta.is_contiguous()
    assert base.dtype==delta.dtype and base.dtype in [torch.bfloat16,torch.float32]
    out=torch.empty_like(base)
    _lora_sum[(triton.cdiv(base.numel(),1024),)](base,delta,out,base.numel(),scale,1024,enable_fp_fusion=False)
    return out


@triton.jit(do_not_specialize=['COUNT'])
def _rope(X,PHASE,Y,COUNT,HEADS:tl.constexpr,DIM:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    pair=i//2
    position=pair//(HEADS*(DIM//2))
    channel_pair=pair%(DIM//2)
    phase_index=position*(DIM//2)+channel_pair
    real=tl.load(X+pair*2,i<COUNT,0).to(tl.float32)
    imag=tl.load(X+pair*2+1,i<COUNT,0).to(tl.float32)
    pr=tl.load(PHASE+phase_index*2,i<COUNT,0)
    pi=tl.load(PHASE+phase_index*2+1,i<COUNT,0)
    value=tl.where(i%2==0,real*pr-imag*pi,real*pi+imag*pr)
    tl.store(Y+i,value,i<COUNT)


def rotary(x,phases):
    assert x.ndim==4 and x.is_contiguous() and phases.is_contiguous()
    assert phases.dtype==torch.complex64 and x.dtype in [torch.bfloat16,torch.float32]
    # Actual dense SS phases are [1,L,D/2] or [L,D/2].
    assert phases.numel()==x.shape[0]*x.shape[1]*x.shape[3]//2
    out=torch.empty_like(x)
    _rope[(triton.cdiv(x.numel(),1024),)](x,torch.view_as_real(phases),out,x.numel(),x.shape[2],x.shape[3],1024,enable_fp_fusion=True)
    return out


def install_lora_sum(model):
    import torch.nn.functional as F
    originals={}
    for layer in model.modules():
        if not hasattr(layer,'_inference_lora_delta'):continue
        originals[layer]=layer.forward
        def forward(x,layer=layer):
            return lora_sum(layer._original_forward(x),F.linear(x,layer._inference_lora_delta),layer.scaling)
        layer.forward=forward
    def restore():
        for layer,original in originals.items():layer.forward=original
    return restore,len(originals)


def install_rope():
    from g3r.modules.attention.rope import RotaryPositionEmbedder
    original=RotaryPositionEmbedder.apply_rotary_embedding
    RotaryPositionEmbedder.apply_rotary_embedding=staticmethod(rotary)
    def restore():RotaryPositionEmbedder.apply_rotary_embedding=staticmethod(original)
    return restore


@triton.jit(do_not_specialize=['COUNT'])
def _scale_shift_to_bf16(X,SCALE,SHIFT,Y,COUNT,CHANNELS:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(X+i,i<COUNT,0)
    scale=tl.load(SCALE+i%CHANNELS).to(tl.float32)
    shift=tl.load(SHIFT+i%CHANNELS).to(tl.float32)
    one_plus=(1.+scale).to(SCALE.dtype.element_ty).to(tl.float32)
    # X is FP32: keep both original arithmetic intermediates FP32. Only
    # combine the final autocast required by the immediately following linear.
    tl.store(Y+i,x*one_plus+shift,i<COUNT)


def scale_shift_to_linear(x,scale,shift):
    from .exact_modulation import scale_shift
    if x.dtype!=torch.float32:return scale_shift(x,scale,shift).to(torch.bfloat16)
    assert x.ndim==3 and x.shape[0]==1 and x.is_contiguous()
    assert scale.dtype==shift.dtype and scale.stride(-1)==shift.stride(-1)==1
    out=torch.empty_like(x,dtype=torch.bfloat16)
    _scale_shift_to_bf16[(triton.cdiv(x.numel(),1024),)](x,scale,shift,out,x.numel(),x.shape[-1],1024,enable_fp_fusion=False)
    return out


def install_linear_input_cast(model):
    from g3r.modules.transformer.modulated import ModulatedTransformerCrossBlock
    from .exact_modulation import gate_residual
    originals={}
    def forward(block,x,mod,context,phases=None):
        assert torch.is_autocast_enabled() and torch.get_autocast_dtype('cuda')==torch.bfloat16
        if block.share_mod:
            shifts=(block.modulation+mod).type(mod.dtype).chunk(6,dim=1)
        else:shifts=block.adaLN_modulation(mod).chunk(6,dim=1)
        shift_msa,scale_msa,gate_msa,shift_mlp,scale_mlp,gate_mlp=shifts
        h=scale_shift_to_linear(block.norm1(x),scale_msa,shift_msa)
        h=block.self_attn(h,phases=phases)
        x=gate_residual(h,gate_msa,x)
        h=block.cross_attn(block.norm2(x).to(torch.bfloat16),context)
        x=x+h
        h=scale_shift_to_linear(block.norm3(x),scale_mlp,shift_mlp)
        h=block.mlp(h)
        return gate_residual(h,gate_mlp,x)
    for block in model.modules():
        if isinstance(block,ModulatedTransformerCrossBlock):
            originals[block]=block._forward
            block._forward=lambda x,mod,context,phases=None,block=block:forward(block,x,mod,context,phases)
    def restore():
        for block,original in originals.items():block._forward=original
    return restore
