"""Strict released initialization: retain LoRA, replace the global projections."""
NEW_PREFIXES = ('bbox_tsdf_encoder.', 'condition_mlps.')


def released_concat_state(model, state):
    expected = model.state_dict()
    if any(k.startswith(NEW_PREFIXES + ('global_token_blend.', 'bbox_tsdf_projections.')) for k in state):
        raise ValueError('Use the original released GenRecon SS checkpoint')
    required = {k for k in expected if not k.startswith(NEW_PREFIXES)}
    replaced = {f'proj_linears.{i}.{suffix}' for i in range(model.num_blocks)
                for suffix in ('weight', 'bias')}
    missing = (required | replaced) - state.keys()
    extra = state.keys() - (required | replaced)
    bad_shapes = [k for k in required & state.keys() if state[k].shape != expected[k].shape]
    for i in range(model.num_blocks):
        for suffix, shape in [('weight', (model.model_channels, model.cond_channels)),
                              ('bias', (model.model_channels,))]:
            key = f'proj_linears.{i}.{suffix}'
            if key in state and tuple(state[key].shape) != shape:
                bad_shapes.append(key)
    if missing or extra or bad_shapes:
        raise ValueError(f'Released checkpoint mismatch: missing={sorted(missing)[:5]}, '
                         f'extra={sorted(extra)[:5]}, shapes={bad_shapes[:5]}')
    return {k: v for k, v in state.items() if k in required}
