"""Experimental dense head-128 norm with the installed PyTorch reduction order.

Reduce.cuh uses four lane-strided accumulators and ascending shuffle offsets
for these many-row, length-128 float32 reductions. Other shapes fall back.
Never enabled automatically; real full-trajectory validation is required.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _norm(X, G, Y, ROWS: tl.constexpr, L: tl.constexpr, H: tl.constexpr,
          S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr,
          SCALE: tl.constexpr, RB: tl.constexpr):
    row = tl.program_id(0) * RB + tl.arange(0, RB)
    lane = tl.arange(0, 32)
    base = row // (L * H) * S0 + row // H % L * S1 + row % H * S2
    a = tl.load(X + base[:, None] + lane[None, :] * S3, row[:, None] < ROWS, 0).to(tl.float32)
    b = tl.load(X + base[:, None] + (lane[None, :] + 32) * S3, row[:, None] < ROWS, 0).to(tl.float32)
    c = tl.load(X + base[:, None] + (lane[None, :] + 64) * S3, row[:, None] < ROWS, 0).to(tl.float32)
    d = tl.load(X + base[:, None] + (lane[None, :] + 96) * S3, row[:, None] < ROWS, 0).to(tl.float32)
    value = ((a * a + b * b) + c * c) + d * d
    for offset in tl.static_range(5):
        other = tl.inline_asm_elementwise(
            "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;", constraints="=f,f,r",
            args=[value, 1 << offset], dtype=tl.float32, is_pure=True, pack=1)
        value = value + other
    total = tl.max(value, 1)[:, None]
    denom = tl.maximum(libdevice.sqrt_rn(total), 1.e-12)
    channel = tl.arange(0, 128)
    x = tl.load(X + base[:, None] + channel[None, :] * S3, row[:, None] < ROWS, 0).to(tl.float32)
    gamma = tl.load(G + row[:, None] % H * 128 + channel[None, :])
    out = (tl.div_rn(x, denom) * gamma) * SCALE
    tl.store(Y + row[:, None] * 128 + channel[None, :], out, row[:, None] < ROWS)


def forward(module, x):
    assert x.ndim == 4 and x.shape[-1] == 128 and x.numel() // 128 >= 512
    assert x.dtype in [torch.float32, torch.bfloat16]
    assert module.gamma.dtype == torch.float32 and module.gamma.is_contiguous()
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    rows = x.numel() // 128
    _norm[(triton.cdiv(rows, 4),)](x, module.gamma, out, rows, x.shape[1], x.shape[2],
        *x.stride(), module.scale, 4, num_warps=4, enable_fp_fusion=False)
    return out


def install(model):
    from g3r.modules.attention.modules import MultiHeadRMSNorm
    restores = {}
    for module in model.modules():
        if isinstance(module, MultiHeadRMSNorm):
            previous = module.forward; restores[module] = previous
            def run(x, _module=module, _previous=previous):
                if x.ndim == 4 and x.shape[-1] == 128 and x.numel() // 128 >= 512:
                    return forward(_module, x)
                return _previous(x)
            module.forward = run
    def restore():
        for module, previous in restores.items():
            module.forward = previous
    return restore
