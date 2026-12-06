"""Experimental inference-only pointwise fusion, preserving norm reductions.

Keep PyTorch's original float32 L2 reduction to avoid changing its summation
order. Fuse only division, learned scaling, constant scaling and output cast.
This module is not enabled by the normal inference path.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _post_norm(X, NORM, GAMMA, Y, COUNT: tl.constexpr, LENGTH: tl.constexpr,
               HEADS: tl.constexpr, DIM: tl.constexpr, S0: tl.constexpr,
               S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr,
               SCALE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    channel = i % DIM
    head = i // DIM % HEADS
    token = i // (DIM * HEADS) % LENGTH
    batch = i // (DIM * HEADS * LENGTH)
    x = tl.load(X + batch*S0 + token*S1 + head*S2 + channel*S3, i < COUNT, 0).to(tl.float32)
    norm = tl.load(NORM + i // DIM, i < COUNT, 1)
    gamma = tl.load(GAMMA + head*DIM + channel)
    value = tl.div_rn(x, norm)
    value = value * gamma
    value = value * SCALE
    tl.store(Y + i, value, i < COUNT)


def rms_forward(module, x):
    assert x.ndim == 4 and x.is_cuda
    assert module.gamma.is_contiguous() and module.gamma.dtype == torch.float32
    denominator = torch.linalg.vector_norm(x.float(), ord=2, dim=-1, keepdim=True).clamp_min(1e-12)
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _post_norm[(triton.cdiv(x.numel(), 1024),)](
        x, denominator, module.gamma, out, x.numel(), x.shape[1], x.shape[2], x.shape[3],
        *x.stride(), module.scale, 1024, enable_fp_fusion=False)
    return out


def install(model):
    from g3r.modules.attention.modules import MultiHeadRMSNorm
    originals = {}
    for module in model.modules():
        if isinstance(module, MultiHeadRMSNorm):
            originals[module] = module.forward
            module.forward = lambda x, module=module: rms_forward(module, x)
    def restore():
        for module, forward in originals.items():
            module.forward = forward
    return restore, len(originals)
