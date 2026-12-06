import os
from pathlib import Path
from g3r.inference.pipeline.common import read,write,sha
METHOD='inverse_exponential'
METHODS=[METHOD]
OUT=Path(os.environ.get('GENRECON_PIPELINE_OUT','outputs/chunk-first'))
PREPARED=Path(os.environ.get('G3R_PREPARED','outputs/prepared'))
CHUNK_SHAPE_NEGATIVE=os.environ.get('G3R_CHUNK_VARIANT','result4')=='result4'
def prepared(index=None):return PREPARED
def root(index,stage):return OUT/'runtime'/stage
def predictions(index=None):return root(index,'ss')/'cases/scene/cache/ss_predictions'
def runtime(*args,**kwargs):return root(None,'shape')
def ssroot(*args,**kwargs):return root(None,'ss')
def setup(path,tag):
    from g3r.inference.pipeline.fast_pipeline import bind
    bind(path,tag,4)


def initialize(index,stage,plan):
    from g3r.inference.pipeline import cli
    target=root(index,stage);prep=prepared(index);cfg=read(prep/'resolved_config.json')
    cfg.update(output=str(target),method='inverse',stages='ss' if stage=='ss' else 'ss_shape')
    write(target/'config.json',cfg);cli.initialize(cfg,'prepare')
    write(target/'manifest.json',cli.build_manifest(cfg,read(prep/'manifest.json')['cases'][0]))
    write(target/'cases/scene/plan.json',plan)
    write(target/'shared_inputs.json',dict(schema='prepared_inputs_v1',read_only=True,source_case=str(prep/'cases/scene')))
    write(target/'prepare_complete.json',dict(complete=True,source=str(prep),fresh_predictions=True))
    cli.initialize(cfg,'infer');return target
