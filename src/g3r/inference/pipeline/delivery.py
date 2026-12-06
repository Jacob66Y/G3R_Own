"""Required final room/object/scene meshes, included in inference wall time."""
from pathlib import Path
import time

from .common import read, write
from .glb_merge import merge_glbs
from .ply_merge import merge_plys


def assemble(root, methods, stages, *, subsets=('room','objects','scene'),
             include_geometry=True, include_texture=True, receipt='complete.json'):
    if not subsets or not set(subsets) <= {'room','objects','scene'}:
        raise ValueError('Unknown or empty delivery subsets')
    if not include_geometry and not (include_texture and stages=='ss_shape_texture'):
        raise ValueError('Delivery must contain geometry or textures')
    root=Path(root);case=root/'cases/scene';stage=case/'stages/configured'
    rows=read(case/'plan.json')['rows'];output=root/'delivery'
    started=time.perf_counter();artifacts=[]
    components=[(('object_' if row['kind']=='object' else 'chunk_')+row['component_id'],row) for row in rows]
    # Completion is checked before writing any scene-level success receipt.
    for name,row in components:
        assert read(case/name/'ss_summary.json')['complete']
        if stages!='ss':
            for method in methods:assert read(stage/name/f'summary_{method}.json')['complete']
    for method in methods:
        for subset in subsets:
            selected=[(name,row) for name,row in components if subset=='scene' or
                      (row['kind']=='object')==(subset=='objects')]
            ss_paths=[case/name/f'ss_{method}.ply' for name,row in selected if row['kind']=='object']
            if subset!='objects' and any(row['kind']=='structure_chunk' for row in rows):ss_paths.insert(0,case/f'room_ss_{method}.ply')
            if include_geometry:
                artifacts.append(merge_plys(ss_paths,output/f'{subset}_ss_{method}.ply'))
            if stages=='ss':continue
            paths=[]
            for name,row in selected:
                path=stage/'cache'/row['sample_id']/method/'mesh_world.ply'
                if not path.exists():
                    assert read(stage/name/f'summary_{method}.json').get('empty')
                    path=stage/name/f'shape_{method}.ply'
                paths.append(path)
            if include_geometry:
                artifacts.append(merge_plys(paths,output/f'{subset}_shape_{method}.ply'))
            if stages=='ss_shape_texture' and include_texture:
                artifacts.append(merge_glbs([(name,stage/name/f'texture_{method}.glb') for name,row in selected],
                                           output/f'{subset}_texture_{method}.glb'))
    result=dict(complete=True,elapsed_seconds=time.perf_counter()-started,methods=methods,stages=stages,
                objects=sum(r['kind']=='object' for r in rows),chunks=sum(r['kind']=='structure_chunk' for r in rows),
                lossless_component_assembly=True,artifacts=artifacts,subsets=list(subsets),
                includes_geometry=include_geometry,includes_texture=include_texture and stages=='ss_shape_texture')
    write(output/receipt,result)
    return result
