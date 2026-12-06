"""Cache the unchanged LoRA matrix product for frozen inference weights."""
import torch
import torch.nn.functional as F


def install(model):
    originals = {}
    for linear in model.modules():
        if not isinstance(linear, torch.nn.Linear) or not hasattr(linear, 'lora_A'):
            continue
        assert not linear.training and not any(p.requires_grad for p in linear.parameters())
        originals[linear] = linear.forward
        with torch.autocast('cuda', dtype=torch.bfloat16):
            delta = linear.lora_B @ linear.lora_A
        linear.register_buffer('_inference_lora_delta', delta, persistent=False)
        def forward(x, linear=linear):
            return linear._original_forward(x) + F.linear(x, linear._inference_lora_delta) * linear.scaling
        linear.forward = forward
    def restore():
        for linear, forward in originals.items():
            linear.forward = forward
            del linear._inference_lora_delta
    return restore, len(originals)
