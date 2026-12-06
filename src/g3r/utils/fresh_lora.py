"""Import released GenRecon base/projections without importing or merging LoRA."""

NEW_PREFIXES = ('bbox_tsdf_encoder.', 'bbox_tsdf_projections.', 'global_token_blend.')


def fresh_lora_state(model, state):
    expected = model.state_dict()
    if any(k.startswith(NEW_PREFIXES) for k in state):
        raise ValueError('Initializer must be the original released GenRecon SS checkpoint')
    required = {k for k in expected if not k.startswith(NEW_PREFIXES) and '.lora_' not in k}
    missing = required - set(state)
    extra = set(state) - set(expected)
    mismatch = [k for k in set(state) & set(expected) if state[k].shape != expected[k].shape]
    if missing or extra or mismatch:
        raise ValueError(f'Initializer mismatch: missing={sorted(missing)[:5]}, '
                         f'extra={sorted(extra)[:5]}, shapes={mismatch[:5]}')
    # Never fold B@A into W. Keep constructor-initialized A and zero B untouched.
    return {k: v for k, v in state.items() if '.lora_' not in k}
