"""Generate textures while reusing verified, fixed SS and shape endpoints."""
import gc
import os

import torch

from .common import config, manifest, read, seed, timed, write
from .features import load, save
from .stages import Worker, cache
from .performance import cleanup
from g3r.modules.sparse import SparseTensor
from g3r.pipelines.samplers.multi_diff_orchestrator import MultiDiffusionOrchestrator
from pathlib import Path


def validate_reference_partition(reference, sample_ids, methods):
    """Allow pipelining only after every dependency of this partition is done."""
    reference=Path(reference);case=reference/'cases/scene'
    rows=read(case/'plan.json')['rows'];wanted=set(sample_ids)
    selected=[r for r in rows if r['sample_id'] in wanted]
    assert len(wanted)==len(sample_ids)==len(selected) and selected
    kinds={r['kind'] for r in selected};assert len(kinds)==1
    if 'structure_chunk' in kinds:
        assert wanted=={r['sample_id'] for r in rows if r['kind']=='structure_chunk'}, 'Joint room cannot be partitioned'
    for row in selected:
        name=('object_' if row['kind']=='object' else 'chunk_')+row['component_id']
        ss=read(case/name/'ss_summary.json');assert ss['complete']
        assert (case/'cache/ss_predictions'/(row['sample_id']+'.pt')).is_file()
        for method in methods:
            assert read(case/'stages/configured'/name/f'summary_{method}.json')['complete']
            if row['kind']=='structure_chunk':
                assert (case/'stages/configured/room'/method/'endpoints.pt').is_file()
            elif ss['occupied'][method]:
                assert (case/'stages/configured/cache'/row['sample_id']/method/'endpoints.pt').is_file()
    return selected


class TextureWorker(Worker):
    def __init__(self, case, family, smoke=False, completed_reference_samples=None):
        self.reference = Path(config()['shape_reference']).resolve()
        if completed_reference_samples is None:
            assert read(self.reference / 'infer_complete.json')['complete']
        else:
            from .common import selected_methods
            validate_reference_partition(self.reference,completed_reference_samples,selected_methods())
        source = read(self.reference / 'manifest.json')
        for stage in ['ss', 'shape']:
            assert source['models'][stage] == manifest()['models'][stage], stage
        assert config()['stages'] == 'ss_shape_texture' and not smoke
        self.reference_case = self.reference / 'cases/scene'
        super().__init__(case, family, smoke)
        assert read(self.reference_case / 'plan.json') == self.plan
        self.reuse_checks = []

    @torch.inference_mode()
    def objects(self):
        if int(os.environ.get('GENRECON_SPARSE_BATCH_SIZE','1')) > 1:
            from .batched_objects import prepare
            prepare(self, fixed_shapes=True)
        for row in self.plan['rows']:
            if row['kind'] != 'object':
                continue
            for method in self.methods:
                out = self.out / ('object_' + row['component_id'])
                root = self.out / 'cache' / row['sample_id'] / method
                source = self.reference_case / 'stages/configured/cache' / row['sample_id'] / method / 'endpoints.pt'
                if (out / f'summary_{method}.json').exists():
                    continue
                if not len(self.support(row, method)):
                    self.empty(row, method, 'empty_SS')
                    continue
                original = load(source)
                shape = SparseTensor(original['shape'].cuda(), original['coords'].cuda())
                endpoint = root / 'endpoints.pt'
                if endpoint.exists():
                    saved = load(endpoint)
                    assert torch.equal(saved['coords'], original['coords'])
                    assert torch.equal(saved['shape'], original['shape'])
                    texture = SparseTensor(saved['texture'].cuda(), saved['coords'].cuda())
                else:
                    pos, neg = self.condition(row, original['coords'][:, 1:], 'texture')
                    noise = self.object_noise(row, 'texture', pos)
                    assert torch.equal(noise.coords, shape.coords)
                    params = self.params('texture')
                    extra = dict(concat_cond=shape)
                    branches = [pos, neg] if params['guidance_strength'] != 1 else [pos]
                    restore = cache(self.models['texture'], branches, [noise] * len(branches), [extra] * len(branches))
                    try:
                        with timed('texture_sample', sample=row['sample_id'], method=method), torch.autocast('cuda', dtype=torch.bfloat16):
                            texture = self.samplers['texture'].sample(self.models['texture'], noise, cond=pos, neg_cond=neg,
                                                                    **params, **extra, verbose=False).samples
                    finally:
                        restore()
                    assert torch.isfinite(texture.feats).all()
                    save(endpoint, dict(coords=original['coords'], shape=original['shape'], texture=texture.feats.float().cpu()))
                    del pos, neg, noise, extra, branches
                raw_shape = shape * self.norm['shape'][0] + self.norm['shape'][1]
                raw_texture = texture * self.norm['texture'][0] + self.norm['texture'][1]
                from .decoded_shape_reuse import decode as decode_shape_reuse
                with timed('shape_decode_fixed_latent', sample=row['sample_id'], method=method):
                    (meshes, subs), reuse = decode_shape_reuse(self.shape_decoder, raw_shape, source,
                        lambda: self.shape_decoder(raw_shape, return_subs=True), consume=True)
                if reuse is not None:
                    write(root / 'decoded_shape_reuse.json', reuse)
                mesh = meshes[0]
                if len(mesh.faces):
                    with timed('texture_decode', sample=row['sample_id'], method=method):
                        vox = self.tex_decoder(raw_texture, guide_subs=subs) * .5 + .5
                    with timed('texture_export', sample=row['sample_id'], method=method):
                        self.export_volume(root, mesh, vox, [-.5] * 3, row['bbox_to_world'])
                        self.deliver(row, method, root, joint=False)
                    del vox
                else:
                    self.empty(row, method, 'empty_decoded_shape')
                del original, shape, texture, raw_shape, raw_texture, meshes, subs, mesh
                cleanup()

    @torch.inference_mode()
    def room_sample(self):
        from .ss_helpers import relative
        allrows = [r for r in self.plan['rows'] if r['kind'] == 'structure_chunk']
        lookup = {r['sample_id']: r for r in allrows}
        for method in self.methods:
            path = self.out / 'room' / method / 'endpoints.pt'
            source = self.reference_case / 'stages/configured/room' / method / 'endpoints.pt'
            original = load(source)
            if path.exists():
                continue
            rows = [lookup[s] for s in original['rows']]
            if not rows:
                save(path, dict(rows=[], empty=True))
                continue
            shapes = [SparseTensor(v.cuda(), c.cuda()) for v, c in zip(original['shape'], original['coords'])]
            rel = relative(rows)
            conditions = [self.condition(r, c[:, 1:], 'texture') for r, c in zip(rows, original['coords'])]
            pos, neg = map(list, zip(*conditions))
            alloff = torch.stack(relative(allrows)).cpu().mul(32).round().long()
            low = alloff.min(0).values
            dims = alloff.max(0).values - low + 32
            canvas = torch.randn(int(dims.prod()), 32, generator=torch.Generator().manual_seed(
                seed(config()['seed'], self.case['scene'], 'joint', 'texture'))).cuda()
            offsets = {r['sample_id']: o for r, o in zip(allrows, alloff)}
            noises = []
            for r, p in zip(rows, pos):
                c = p['cond_3D'].coords
                q = c[:, 1:].long() + (offsets[r['sample_id']] - low).cuda()
                k = (q[:, 0] * int(dims[1]) + q[:, 1]) * int(dims[2]) + q[:, 2]
                noises.append(SparseTensor(canvas[k], c))
            orch = MultiDiffusionOrchestrator(self.samplers['texture'])
            orch._initialize_noise = lambda noise, relative, resolution: noise
            with timed('texture_joint_sample', method=method), torch.autocast('cuda', dtype=torch.bfloat16):
                extras=[dict(concat_cond=s) for s in shapes]
                if os.environ.get('GENRECON_CACHE_JOINT_CONDITIONS','0')=='1' or int(os.environ.get('GENRECON_SPARSE_BATCH_SIZE','1'))>1:
                    from .stages import sample_joint
                    textures = sample_joint(orch,self.models['texture'],noises,pos,neg,rel,
                                            extras,self.params('texture'))
                else:
                    textures = orch.sample(self.models['texture'],noises,pos,neg,rel,
                                           chunk_kwargs=extras,**self.params('texture'),verbose=True)
            assert all(torch.isfinite(t.feats).all() for t in textures)
            save(path, dict(rows=original['rows'], coords=original['coords'], shape=original['shape'],
                            texture=[t.feats.float().cpu() for t in textures]))
            del shapes, conditions, pos, neg, canvas, noises, textures
            gc.collect()
            torch.cuda.empty_cache()

    def verify_reused_shapes(self):
        checks = []
        # Verification needs only saved occupancy, not model/worker state.
        # Any occupied SS voxel implies a nonempty max-pooled shape support.
        occupied = {}
        for row in self.plan['rows']:
            if row['kind'] != 'object':
                continue
            relative = Path('cache/ss_predictions') / (row['sample_id'] + '.pt')
            assert (self.dest / relative).resolve() == (self.reference_case / relative).resolve(), 'SS predictions must be shared'
            occupied[row['sample_id']] = load(self.dest / relative)['occupancy']
        for method in self.methods:
            paths = [Path('room') / method / 'endpoints.pt']
            paths += [Path('cache') / row['sample_id'] / method / 'endpoints.pt'
                      for row in self.plan['rows'] if row['kind'] == 'object' and bool(occupied[row['sample_id']][method].any())]
            for path in paths:
                a = load(self.reference_case / 'stages/configured' / path)
                b = load(self.out / path)
                if a.get('empty'):
                    assert b.get('empty')
                    continue
                if 'rows' in a:
                    assert a['rows'] == b['rows']
                    for key in ['coords', 'shape']:
                        assert len(a[key]) == len(b[key])
                        assert all(torch.equal(x, y) for x, y in zip(a[key], b[key]))
                else:
                    assert torch.equal(a['coords'], b['coords']) and torch.equal(a['shape'], b['shape'])
                checks.append(str(path))
        write(self.out / 'fixed_shape_verification.json', dict(complete=True, source=str(self.reference),
              shape_endpoints_bitwise_equal=True, ss_predictions_shared=True, checked_endpoints=checks))
