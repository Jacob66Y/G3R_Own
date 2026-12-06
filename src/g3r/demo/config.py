import json,os,sys
from pathlib import Path
PATHS=json.loads(os.environ.get('G3R_PATHS_JSON','{}'))
BASE=Path(os.environ.get('G3R_PROJECT_ROOT',Path.cwd()))
PROJECT=BASE
ENVS=Path(os.environ.get('G3R_ENVS_ROOT','/nonexistent'))
HERE=Path(__file__).resolve().parent
DATA=Path(os.environ.get('G3R_DEMO_DATA',str(Path(PATHS.get('output',BASE/'outputs'))/'demo')))
def asset(key):
    if key not in PATHS:raise ValueError('Missing demo local path: '+key)
    return Path(PATHS[key])
MOGE=asset('moge_checkpoint');CUTR=asset('cutr_checkpoint')
SS=asset('ss_checkpoint');SHAPE=asset('shape_checkpoint')
SS_CONFIG=HERE.parent/'inference/pipeline/ss-model.json'
SHAPE_CONFIG=HERE.parent/'inference/pipeline/shape-model.json'
