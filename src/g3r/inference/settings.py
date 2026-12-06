import json,os
from pathlib import Path
from g3r.cli.main import resolve
from g3r.storage.safety import check_path
def read_config(path):
    check_path(path)
    value=json.loads(Path(path).read_text());paths=json.loads(os.environ.get('G3R_PATHS_JSON','{}'))
    if Path(path).name=='defaults.json':
        import re
        def partial(v):
            if isinstance(v,dict):return {k:partial(x) for k,x in v.items()}
            if isinstance(v,list):return [partial(x) for x in v]
            if isinstance(v,str):return re.sub(r'\$\{paths\.([^}]+)\}',lambda m:str(paths.get(m[1],m[0])),v)
            return v
        return partial(value)
    return resolve(value,paths)
