"""Experimental sparse flow batching with separate per-sample conditioning.

Opt-in joint/object inference candidate. CPU-backed joint caches bound GPU
residency to one CFG branch while preserving cached tensor values exactly.
"""
import torch
from g3r.modules.sparse import SparseTensor, sparse_cat


def combine(values):
    if isinstance(values[0], SparseTensor):
        return sparse_cat(values, dim=0)
    return torch.cat(values, dim=0)


def move(value, device):
    if isinstance(value, SparseTensor):
        return SparseTensor(value.feats.to(device), value.coords.to(device))
    return value.to(device)


class BatchedSparseCandidate:
    def __init__(self, model, conditions, examples, extras, cpu_cache=False, recompute_projections=False):
        if cpu_cache and recompute_projections:
            raise ValueError('Select CPU caching or projection recomputation, not both')
        self.model = model
        self.batch = len(examples)
        self.cpu_cache = cpu_cache
        self.restores = {}
        self.condition = {k: combine([c[k] for c in conditions]) for k in conditions[0]}
        self.extra = {k: combine([e[k] for e in extras]) for k in extras[0]}
        if cpu_cache:
            self.condition = {k: move(v, 'cpu') for k, v in self.condition.items()}
            self.extra = {k: move(v, 'cpu') for k, v in self.extra.items()}
        modules = list(model.proj_linears) + list(getattr(model, 'bbox_tsdf_projections', []))
        projections = list(modules) if recompute_projections else []
        if recompute_projections:
            modules = []
        modules += [b.cross_attn.to_kv for b in model.blocks]
        for name in ['bbox_tsdf_encoder', 'global_token_blend']:
            if hasattr(model, name):
                modules.append(getattr(model, name))
        captured = []
        captured_inputs = []
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for condition, example, extra in zip(conditions, examples, extras):
                outputs = {}
                inputs = {}
                hooks = [m.register_forward_hook(lambda mod, inp, out: outputs.__setitem__(mod, out.detach())) for m in modules]
                hooks += [m.register_forward_hook(lambda mod, inp, out: inputs.__setitem__(mod, tuple(v.detach() for v in inp))) for m in projections]
                try:
                    model(example, torch.full((1,), 750., device='cuda'), condition, **extra)
                finally:
                    for hook in hooks:
                        hook.remove()
                assert set(outputs) == set(modules)
                assert set(inputs) == set(projections)
                if cpu_cache:
                    outputs = {m: move(v, 'cpu') for m, v in outputs.items()}
                captured.append(outputs)
                captured_inputs.append(inputs)
        self.cached_outputs = {m: combine([c[m] for c in captured]) for m in modules}
        for module in self.cached_outputs:
            self.restores[module] = module.forward
        self.temporal_patches = {}
        for module in projections:
            original = module.forward; self.restores[module] = original
            arguments = [values[module] for values in captured_inputs]
            def projection(*unused, _original=original, _arguments=arguments, **kwargs):
                # Original per-sample GEMM shapes and input tensors; only its
                # constant output storage is omitted from the persistent cache.
                return combine([_original(*values) for values in _arguments])
            self.temporal_patches[module] = projection
        temporal = [model.t_embedder]
        temporal += [b.adaLN_modulation for b in model.blocks if hasattr(b, 'adaLN_modulation')]
        if hasattr(model, 'adaLN_modulation'):
            temporal.append(model.adaLN_modulation)
        for module in temporal:
            original = module.forward
            self.restores[module] = original
            def single_time(value, _original=original, _batch=self.batch):
                output = _original(value[:1])
                return output.expand(_batch, *output.shape[1:])
            self.temporal_patches[module] = single_time

    def activate(self):
        for module, output in self.cached_outputs.items():
            value = move(output, 'cuda') if self.cpu_cache else output
            module.forward = lambda *args, _out=value, **kwargs: _out
        for module, forward in self.temporal_patches.items():
            module.forward = forward

    def forward_tensor_time(self, states, time):
        try:
            self.activate()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                condition = {k: move(v, 'cuda') for k, v in self.condition.items()} if self.cpu_cache else self.condition
                extra = {k: move(v, 'cuda') for k, v in self.extra.items()} if self.cpu_cache else self.extra
                return self.model(states, time, condition, **extra)
        finally:
            self.close()

    def __call__(self, states, time):
        return self.forward_tensor_time(states, torch.full((self.batch,), time * 1000, device='cuda'))

    def close(self):
        for module, original in self.restores.items():
            module.forward = original


class GuidedSparseBatch:
    """Present the original sampler with independently cached CFG branches."""
    def __init__(self, model, positive, negative, noises, extras, guidance, cpu_cache=False, recompute_projections=False):
        self.resolution = model.resolution
        self.positive = BatchedSparseCandidate(model, positive, noises, extras, cpu_cache=cpu_cache,
                                             recompute_projections=recompute_projections)
        self.positive.close()
        self.negative = None
        if guidance != 1:
            self.negative = BatchedSparseCandidate(model, negative, noises, extras, cpu_cache=cpu_cache,
                                                 recompute_projections=recompute_projections)
            self.negative.close()
        self.pos = self.positive.condition
        self.neg = self.negative.condition if self.negative else {k: combine([c[k] for c in negative]) for k in negative[0]}

    def __call__(self, states, time, condition, **kwargs):
        if condition is self.pos:
            branch = self.positive
        elif condition is self.neg and self.negative is not None:
            branch = self.negative
        else:
            raise ValueError('Unknown sparse batch guidance condition')
        return branch.forward_tensor_time(states, time)

    def close(self):
        self.positive.close()
        if self.negative is not None:
            self.negative.close()
