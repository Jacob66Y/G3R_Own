import hashlib,json
from pathlib import Path
def read(p):return json.loads(Path(p).read_text())
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def stamp(p):
    p=Path(p);s=p.stat();return dict(path=str(p),size=s.st_size,mtime_ns=s.st_mtime_ns)
def atomic(p,x):
    p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def composition(cache):
    from g3r.datasets.bbox12_io.common import sha
    cache=Path(cache).absolute()
    complete=read(cache/'complete.json');c=read(cache/'dataset_contract.json')
    if (complete.get('complete') is not True or complete['contract_hash']!=digest(c)
            or complete['schema']!='sage_bbox12_signed64_v1' or c['schema']!=complete['schema']
            or complete['condition_shape']!=[14,64,64,64]):
        raise ValueError('Finalize signed bbox12/native64 preparation first')
    if (c['bbox_resolution']!=64 or c['total_channels']!=14 or c['bbox_channels']!=12
            or c['negative_dilation']!=0 or c['profile']!='signed_surface_crop_normalized'
            or c['sources']!=['gt','arkit','vggt']):
        raise ValueError('Wrong bbox12 data contract')
    tc=read(Path(c['target_cache'])/'dataset_contract.json')
    nc=read(Path(c['native_cache'])/'dataset_contract.json')
    if (digest(tc)!=c['target_contract_hash'] or digest(nc)!=c['native_contract_hash']
            or tc['retention']!='remove_all_objects_v1' or tc['base_contract_hash']!=digest(nc)
            or nc['side_range']!=[2.7,3.0] or nc['z_center']!=1.35
            or nc['schema']!='sage_centered_shared64_v1'):
        raise ValueError('Requires corrected centered crops and 100% object removal targets')
    parts=[]
    for kind in ('object','chunk'):
        p=cache/'splits'/(kind+'s')/'trainval.jsonl';count=complete['counts']['trainval_'+kind]
        if count<=0:raise ValueError('Empty '+kind+' pool')
        checksum=sha(p)
        if checksum!=complete['manifests'][kind+'s/trainval']:raise ValueError('Manifest changed since finalization')
        parts.append(dict(kind=kind,manifest=str(p),rows=count,fingerprint=stamp(p),sha256=checksum))
    return dict(schema='bbox12_balanced64_pool_v1',parts=parts,cache_contract=digest(c),condition_resolution=64,
        condition_channels=14,kind_ratio_chunks_objects=[4,6],kind_schedule_objects_chunks=[[19,13],[19,13],[20,12],[19,13],[19,13]],
        source_quota=[18,6,8],mesh_drop_probability=0.05)
