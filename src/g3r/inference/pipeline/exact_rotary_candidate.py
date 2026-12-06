"""Diagnostic rotary fusion with explicit complex-product rounding orders.

No inference path enables this module. A matching arithmetic order and full
model trajectory audit are required before use.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _rotate(X, P, Y, N: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
            REAL: tl.constexpr, IMAG: tl.constexpr, B: tl.constexpr):
    j = tl.program_id(0) * B + tl.arange(0, B)
    pair = j // 2; position = pair // (H * (D // 2))
    p = position * (D // 2) + pair % (D // 2)
    a = tl.load(X + pair * 2, j < N, 0).to(tl.float32)
    b = tl.load(X + pair * 2 + 1, j < N, 0).to(tl.float32)
    c = tl.load(P + p * 2, j < N, 0)
    d = tl.load(P + p * 2 + 1, j < N, 0)
    if REAL == 0:
        re = a * c - b * d
    elif REAL == 1:
        re = libdevice.fma_rn(a, c, -(b * d))
    else:
        re = libdevice.fma_rn(-b, d, a * c)
    if IMAG == 0:
        im = a * d + b * c
    elif IMAG == 1:
        im = libdevice.fma_rn(a, d, b * c)
    else:
        im = libdevice.fma_rn(b, c, a * d)
    tl.store(Y + j, tl.where(j % 2 == 0, re, im), j < N)


def rotary(x, phases, real_order, imag_order):
    assert x.ndim == 4 and x.is_contiguous() and phases.is_contiguous()
    assert phases.dtype == torch.complex64
    assert phases.numel() == x.shape[0] * x.shape[1] * x.shape[3] // 2
    y = torch.empty_like(x)
    _rotate[(triton.cdiv(x.numel(), 1024),)](x, torch.view_as_real(phases), y,
        x.numel(), x.shape[2], x.shape[3], real_order, imag_order, 1024, enable_fp_fusion=False)
    return y


def install(real_order, imag_order):
    from g3r.modules.attention.rope import RotaryPositionEmbedder
    previous = RotaryPositionEmbedder.apply_rotary_embedding
    RotaryPositionEmbedder.apply_rotary_embedding = staticmethod(lambda x, phases: rotary(x, phases, real_order, imag_order))
    def restore():
        RotaryPositionEmbedder.apply_rotary_embedding = staticmethod(previous)
    return restore


def install_model(model):
    """Limit rotary replacement to this frozen model's self-attention layers."""
    from g3r.modules.attention.modules import MultiHeadAttention, scaled_dot_product_attention
    from g3r.modules.attention.rope import RotaryPositionEmbedder
    restores = {}
    for module in model.modules():
        if not isinstance(module, MultiHeadAttention) or module._type != 'self' or not module.use_rope:
            continue
        previous = module.forward; restores[module] = previous
        def forward(x, context=None, phases=None, _module=module, _previous=previous):
            if x.shape[0] != 1 or not _module.qk_rms_norm or _module.attn_mode != 'full':
                return _previous(x, context=context, phases=phases)
            batch, length, _ = x.shape
            qkv = _module.to_qkv(x).reshape(batch, length, 3, _module.num_heads, -1)
            q, k, v = qkv.unbind(dim=2)
            q, k = _module.q_rms_norm(q), _module.k_rms_norm(k)
            assert phases is not None
            q, k = rotary(q, phases, 1, 1), rotary(k, phases, 1, 1)
            h = scaled_dot_product_attention(q, k, v).reshape(batch, length, -1)
            return _module.to_out(h)
        module.forward = forward
    def restore():
        for module, previous in restores.items():
            module.forward = previous
    return restore
