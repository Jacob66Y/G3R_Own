"""Merge released GenRecon rank8/alpha16 LoRA, strictly load every flow tensor."""
import torch

NEW_PREFIXES = ('bbox_tsdf_encoder.', 'condition_mlps.')
IGNORED_PREFIXES = ('aggregator.', 'projection.', 'proj_linears.')


def merged_released_state(model, state):
    if any(k.startswith(NEW_PREFIXES) for k in state):
        raise ValueError('Initialization requires the original released GenRecon checkpoint')
    expected = model.state_dict()
    required = {k for k in expected if not k.startswith(NEW_PREFIXES)}
    result = {}
    used = set()
    pairs = 0
    for key in sorted(required):
        if key not in state or state[key].shape != expected[key].shape:
            raise ValueError('Missing/mismatched released backbone tensor: '+key)
        value = state[key].float()
        used.add(key)
        if key.endswith('.weight'):
            prefix = key[:-len('weight')]
            a, b = prefix+'lora_A', prefix+'lora_B'
            if a in state or b in state:
                if a not in state or b not in state or state[a].shape[0] != 8 or state[b].shape[1] != 8:
                    raise ValueError('Released LoRA must have complete rank8 pairs: '+key)
                delta = state[b].float() @ state[a].float()
                if delta.shape != value.shape:
                    raise ValueError('LoRA merge shape mismatch: '+key)
                value = value + 2.0*delta  # alpha16 / rank8
                used.update((a,b)); pairs += 1
        result[key] = value
    unexpected = [k for k in state if k not in used and not k.startswith(IGNORED_PREFIXES)]
    if unexpected or pairs != model.num_blocks*5:
        raise ValueError(f'Wrong released backbone/LoRA: unexpected={unexpected[:8]}, pairs={pairs}')
    return result
