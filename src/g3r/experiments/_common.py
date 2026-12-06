"""Shared TinyExp accelerator, seeding, gradient clipping, and EMA helpers."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
import inspect
import random
from typing import Any

import numpy as np
import torch

from tinyexp.exceptions import UnknownAcceleratorTypeError
from tinyexp.tiny_engine.accelerator import AcceleratorProtocol


def _construct_accelerator(cls: type, mixed_precision: str) -> AcceleratorProtocol:
    params = inspect.signature(cls.__init__).parameters
    if "mixed_precision" in params:
        return cls(mixed_precision=mixed_precision)
    return cls()


@dataclass
class AcceleratorCfg:
    """Backend selector implementing TinyExp's ``AcceleratorProtocol``."""

    accelerator: str = "ddp"  # cpu | ddp | fsdp | hf
    mixed_precision: str = "bf16"  # none | fp16 | bf16 (or "no" for hf)

    def build_accelerator(self) -> AcceleratorProtocol:
        if self.accelerator == "cpu":
            from tinyexp.tiny_engine.accelerator import CPUAccelerator

            mp = "none" if self.mixed_precision == "no" else self.mixed_precision
            return _construct_accelerator(CPUAccelerator, mp)
        if self.accelerator == "ddp":
            from tinyexp.tiny_engine.accelerator import DDPAccelerator

            mp = "none" if self.mixed_precision == "no" else self.mixed_precision
            return _construct_accelerator(DDPAccelerator, mp)
        if self.accelerator == "fsdp":
            from tinyexp.tiny_engine.accelerator import FSDPAccelerator

            mp = "none" if self.mixed_precision == "no" else self.mixed_precision
            return _construct_accelerator(FSDPAccelerator, mp)
        if self.accelerator == "hf":
            from tinyexp.tiny_engine.accelerator import HFAccelerator

            mp = "no" if self.mixed_precision == "none" else self.mixed_precision
            return _construct_accelerator(HFAccelerator, mp)
        raise UnknownAcceleratorTypeError(self.accelerator)


def autocast_ctx(accelerator: Any, mixed_precision: str) -> AbstractContextManager[None]:
    if hasattr(accelerator, "autocast"):
        return accelerator.autocast()
    if mixed_precision in ("bf16", "fp16") and accelerator.device.type == "cuda":
        dtype = torch.bfloat16 if mixed_precision == "bf16" else torch.float16
        return torch.autocast(device_type="cuda", dtype=dtype)
    return nullcontext()


def optimizer_step(accelerator: Any, optimizer: torch.optim.Optimizer) -> None:
    if hasattr(accelerator, "optimizer_step"):
        accelerator.optimizer_step(optimizer)
    else:
        optimizer.step()


def reduce_tensor(accelerator: Any, tensor: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    if hasattr(accelerator, "reduce"):
        return accelerator.reduce(tensor, reduction=reduction)
    if reduction == "mean" and hasattr(accelerator, "reduce_mean"):
        return accelerator.reduce_mean(tensor)
    if reduction == "sum" and hasattr(accelerator, "reduce_sum"):
        return accelerator.reduce_sum(tensor)
    return tensor


def set_seed(seed: int, rank: int = 0) -> None:
    worker_seed = int(seed) + int(rank)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(worker_seed)


def clip_gradients(accelerator: AcceleratorProtocol, parameters: Any, max_norm: float) -> float:
    if max_norm <= 0:
        return 0.0
    if hasattr(accelerator, "clip_grad_norm_"):
        grad_norm = accelerator.clip_grad_norm_(parameters, max_norm)
    else:
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm)
    return float(grad_norm)


def init_ema(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def update_ema(ema: dict[str, torch.Tensor], model: torch.nn.Module, rate: float) -> None:
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                ema[k].lerp_(v, 1.0 - rate)
            else:
                ema[k].copy_(v)
