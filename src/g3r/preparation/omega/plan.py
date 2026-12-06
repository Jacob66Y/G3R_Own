"""Freeze input identities and deterministic two-node scene assignments."""
from collections import defaultdict
from pathlib import Path
from .common import *
from .targets import encoder_prefix
from .icp import index_sidecar

OMEGA_SHA='c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934'


def bbox_contract(cache):
    cache=existing(cache); c=read(cache/'dataset_contract.json'); done=read(cache/'complete.json')
    if (done.get('complete') is not True or done['contract_hash']!=digest(c)
        or done['schema']!='sage_bbox12_signed64_v1' or c['schema']!=done['schema']
        or done['condition_shape']!=[14,64,64,64] or c['bbox_resolution']!=64
        or c['bbox_channels']!=12 or c['total_channels']!=14 or c['negative_dilation']!=0
        or c['profile']!='signed_surface_crop_normalized' or c['sources']!=['gt','arkit','vggt']):
        raise ValueError('Requires finalized old signed bbox12/native64 cache')
    target=read(existing(Path(c['target_cache'])/'dataset_contract.json'))
    native=read(existing(Path(c['native_cache'])/'dataset_contract.json'))
    if (digest(target)!=c['target_contract_hash'] or digest(native)!=c['native_contract_hash']
        or target['retention']!='remove_all_objects_v1' or target['base_contract_hash']!=digest(native)
        or native['side_range']!=[2.7,3.0] or native['z_center']!=1.35 or native['schema']!='sage_centered_shared64_v1'):
        raise ValueError('Target crop/retention contract differs from old full training')
    parts=[]
    for kind in ('object','chunk'):
        path=cache/'splits'/(kind+'s')/'trainval.jsonl'
        checksum=sha(path)
        if checksum!=done['manifests'][kind+'s/trainval']:raise ValueError('Changed bbox manifest')
        parts.append(dict(kind=kind,path=str(path),sha256=checksum,count=done['counts']['trainval_'+kind]))
    return c,target,parts


def input_models(a):
    omega=existing(a.omega_checkpoint)
    print('[verify] Omega checkpoint SHA256 (once at init)',flush=True)
    if sha(omega)!=OMEGA_SHA:raise ValueError('Expected pinned Omega-1B-512 checkpoint')
    dino=existing(a.dino); cfg=read(dino/'config.json')
    if cfg['hidden_size']!=1024 or cfg['patch_size']!=16 or cfg['num_register_tokens']!=4:
        raise ValueError('Expected DINOv3 ViT-L/16 with four register tokens')
    files=sorted(p for p in dino.rglob('*') if p.is_file() and p.suffix in ('.json','.safetensors','.bin'))
    if not any(p.suffix in ('.safetensors','.bin') for p in files):raise ValueError('Missing DINO weights')
    prefix=encoder_prefix(a.models_root)
    encoder=[dict(fingerprint=stamp(p),sha256=sha(p)) for p in (prefix.with_suffix('.json'),prefix.with_suffix('.safetensors'))]
    return dict(omega=dict(fingerprint=stamp(omega),sha256=OMEGA_SHA),
                dino=[dict(fingerprint=stamp(p),sha256=sha(p)) for p in files],encoder=encoder)


def same_encoder(root,models):
    prefix=encoder_prefix(root)
    for p,expected in zip((prefix.with_suffix('.json'),prefix.with_suffix('.safetensors')),models['encoder']):
        if existing(p)!=existing(expected['fingerprint']['path']) and sha(p)!=expected['sha256']:
            raise ValueError('Shape reuse cache uses different encoder weights/config')


def initialize(a):
    verify_code()
    out=write_path(a.output); out.mkdir(parents=True,exist_ok=True)
    with lock(out/'init.lock.d'):
        if (out/'contract.json').exists():
            raise ValueError('Plan already initialized. Use run/finalize to resume; use a different output for a changed plan.')
        bc,tc,parts=bbox_contract(a.cache); models=input_models(a)
        c=dict(schema=SCHEMA,bbox_cache=str(existing(a.cache)),bbox_contract=digest(bc),parts=parts,
            clean_root=str(existing(tc['clean_root'])),original_control=str(existing(tc['base_control'])),
            omega_checkpoint=str(existing(a.omega_checkpoint)),dino_root=str(existing(a.dino)),models_root=str(existing(a.models_root)),
            models=models,nodes=2,workers_per_node=a.workers,channels=CHANNELS,layers=list(LAYERS),hidden=1024,
            icp_root=str(existing(a.icp_root)),omega_python=str(Path(a.omega_python).absolute()),
            omega_python_fingerprint=stamp(a.omega_python),camera_qc_policy=a.camera_qc,
            omega_source_sha256={str(p.relative_to(Path(__file__).resolve().parents[2]/'features/omega_vendor')):sha(p) for p in sorted((Path(__file__).resolve().parents[2]/'features/omega_vendor/vggt_omega').rglob('*.py'))},
            cameras=['gt','omega_icp_selected'],camera_probability_omega=.5,
            target_policy='structure_only_chunks_unchanged_objects',allow_encode_missing=a.encode_missing,
            scene_limit=a.limit_scenes,code_sha256=sha(HERE/'SHA256SUMS'),recent_shape=None,reuse_shape=None)
        candidates={}
        if a.reuse_shape and (Path(a.reuse_shape)/'complete.json').is_file():
            root=existing(a.reuse_shape); rc=read(root/'dataset_contract.json'); done=read(root/'complete.json')
            if not done['complete'] or done['contract_hash']!=digest(rc):raise ValueError('Invalid old shape finalization')
            if rc['shape_output_resolution']!=512 or rc['shape_latent_resolution']!=32:raise ValueError('Wrong shape resolution')
            same_encoder(rc['models_root'],models)
            c['reuse_shape']=dict(root=str(root),contract_hash=digest(rc),manifests=[])
            for kind in ('objects','chunks'):
                path=root/'splits'/kind/'trainval.jsonl'
                checksum=sha(path)
                if 'manifests' in done and done['manifests'].get(kind+'/trainval')!=checksum:
                    raise ValueError('Shape reuse manifest checksum mismatch')
                c['reuse_shape']['manifests'].append(dict(fingerprint=stamp(path),sha256=checksum))
                for row in lines(path):
                    if row['pool']!='trainval' or row['split'] not in ('train','val'):raise ValueError('Test leakage in shape reuse')
                    if row['sample_id'] in candidates:raise ValueError('Duplicate shape candidate')
                    candidates[row['sample_id']]=dict(path=row['shape'],contract_hash=digest(rc),
                        scene_id=row['scene_id'],kind=row['kind'],split=row['split'])
        if a.recent_shape and (Path(a.recent_shape)/'contract.json').is_file():
            root=existing(a.recent_shape); rc=read(root/'contract.json'); same_encoder(rc['models_root'],models)
            if rc['target_policy']!='structure_only_chunks_unchanged_objects' or rc['resolution']!=32 or rc['geometry_resolution']!=512:
                raise ValueError('Recent shape target contract mismatch')
            c['recent_shape']=dict(root=str(root),contract_hash=digest(rc))
        groups=defaultdict(list); seen=set()
        for part in parts:
            count=0
            for row in lines(part['path']):
                count+=1
                sid=safe_id(row['scene_id']); identity=safe_id(row['sample_id'])
                if identity in seen or row['pool']!='trainval' or row['split'] not in ('train','val') or row['kind']!=part['kind']:
                    raise ValueError('Duplicate identity, pool/kind mismatch, or test leakage')
                if row['contract_hash']!=digest(bc):raise ValueError('BBox row contract mismatch')
                seen.add(identity); candidate=candidates.get(identity); cs=[]
                if candidate:
                    if any(candidate[k]!=row[k] for k in ('scene_id','kind','split')):raise ValueError('Reuse identity mismatch')
                    cs.append(candidate)
                groups[sid].append(dict(row,shape_candidates=cs))
            if count!=part['count']:raise ValueError('BBox manifest count mismatch')
        scenes=sorted(groups)
        if a.limit_scenes:scenes=scenes[:a.limit_scenes]
        if not scenes:raise ValueError('Empty preparation plan')
        icp_entries,icp_deps=index_sidecar(c['icp_root'],scenes,a.camera_qc)
        c['icp_index_dependencies']=icp_deps
        for sid in scenes:atomic_json(out/'icp_inputs'/f'{sid}.json',icp_entries[sid])
        c['icp_jobs_sha256']={sid:sha(out/'icp_inputs'/f'{sid}.json') for sid in scenes}
        samples=0
        for sid in scenes:
            atomic_json(out/'jobs'/f'{sid}.json',groups[sid]); samples+=len(groups[sid])
        inv=dict(scenes=scenes,samples=samples,assignments={str(n):scenes[n::2] for n in range(2)})
        atomic_json(out/'inventory.json',inv)
        c['inventory_sha256']=sha(out/'inventory.json')
        c['jobs_sha256']={sid:sha(out/'jobs'/f'{sid}.json') for sid in scenes}
        atomic_json(out/'contract.json',c)
        print('[PLAN READY]',len(scenes),'scenes',samples,'samples; existing target latents reused after validation',flush=True)
        print('[storage upper estimate] shared features:',round(len(scenes)*32*1024*9216*2/2**40,2),'TiB; no duplicated SS/shape feature cache',flush=True)
