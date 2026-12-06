"""Portable dependency-ordered inference over one immutable prepared scene."""
import argparse,os
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--variant',choices=('result3','result4'),default='result4')
    p.add_argument('--through',choices=('ss','shape'),default='shape')
    a=p.parse_args();prepared=a.prepared.absolute();out=a.output.absolute()
    if out==prepared or out.is_relative_to(prepared):raise ValueError('Use a new output outside immutable preparation')
    if not (prepared/'prepare_complete.json').is_file():raise ValueError('Prepared scene is incomplete')
    os.environ.update(GENRECON_PIPELINE_OUT=str(out),G3R_PREPARED=str(prepared),G3R_CHUNK_VARIANT=a.variant)
    from . import context as c
    from . import conditions as g
    from g3r.inference.pipeline.common import read,write
    cfg=read(prepared/'resolved_config.json')
    if cfg['resolution']!=64:raise ValueError('Evaluated chunk-first inference requires native64 conditions')
    plan=read(prepared/'cases/scene/plan.json')
    for row in plan['rows']:
        row['original_preparation']=row['preparation'];row['spatial_condition']=str(Path(row['preparation'])/'spatial_condition_64.pt')
    c.initialize('scene','ss',plan)
    if any(r['kind']=='structure_chunk' for r in plan['rows']):g.ss('scene','chunks')
    g.object_conditions('scene')
    if any(r['kind']=='object' for r in plan['rows']):g.ss('scene','objects')
    g.shape_conditions('scene')
    if a.through!='ss':
        from .shape import shape
        shape('scene',6,105,'all',methods=[c.METHOD])
    write(out/'complete.json',dict(complete=True,variant=a.variant,through=a.through,source=str(prepared)))

if __name__=='__main__':main()
