"""Lightweight configuration and command dispatch; no tensor imports here.

Every maintained model declares its supported workflows and checkpoint
identities in ``g3r/resources/models/<name>.json``.  Select one with
``g3r -m <name> ...``, ``g3r <command> ... --model <name>`` or ``G3R_MODEL``.
There is no implicit default model and no cross-model fallback.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import sys

RESOURCES = Path(__file__).resolve().parents[1] / 'resources'
MODELS = RESOURCES / 'models'
GROUPS = ('prepare', 'train', 'infer', 'evaluate', 'demo')

def models():
    """All registered model descriptors keyed by name, in stable order."""
    result = {}
    for path in sorted(MODELS.glob('*.json')):
        record = json.loads(path.read_text())
        if record.get('name') != path.stem:
            raise ValueError(f'Model registry {path.name} declares name {record.get("name")!r}')
        result[record['name']] = record
    return result

def variant(name=None):
    """Descriptor of one model (``name`` or ``G3R_MODEL``)."""
    name = name or os.environ.get('G3R_MODEL')
    registry = models()
    if not name:
        raise ValueError('Select a model with -m/--model or G3R_MODEL; available: ' + ', '.join(registry))
    if name not in registry:
        raise ValueError(f'Unknown model {name!r}; available: ' + ', '.join(registry))
    return registry[name]

def read(path):
    from g3r.storage.safety import check_path
    check_path(path)
    p = Path(path)
    if p.suffix == '.json':
        return json.loads(p.read_text())
    try:
        import yaml
    except ImportError:
        raise ValueError('YAML requires pip install g3r[config]; JSON works without it') from None
    return yaml.safe_load(p.read_text())

def resolve(value, paths):
    if isinstance(value, dict):return {k:resolve(v, paths) for k,v in value.items()}
    if isinstance(value, list):return [resolve(v, paths) for v in value]
    if not isinstance(value, str):return value
    def replace(match):
        key=match.group(1)
        if key not in paths:raise ValueError('Missing local path: '+key)
        return str(paths[key])
    return re.sub(r'\$\{paths\.([^}]+)\}', replace, value)

def supported(registry, group):
    lines=[]
    for name,record in registry.items():
        workflows=', '.join(record['commands'].get(group,{}))
        if workflows:lines.append(f'{name}: {workflows}')
    return '; '.join(lines) or 'unavailable for every model'

def parser(registry):
    # allow_abbrev=False: unknown backend flags (e.g. --mode) pass through untouched.
    p=argparse.ArgumentParser(prog='g3r', allow_abbrev=False,
        description='G3R research workflows. Models: '+', '.join(f'{n} ({r["architecture"]})' for n,r in registry.items()))
    p.add_argument('-m','--model', default=None, help='Model registry name (or set G3R_MODEL)')
    common=argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    common.add_argument('--model', default=argparse.SUPPRESS, help='Model registry name (same as the global -m)')
    sub=p.add_subparsers(dest='command', required=True)
    sub.add_parser('research', help='Manage experiments, plans, runs, resume and promotion evidence')
    for group in GROUPS:
        q=sub.add_parser(group, parents=[common], allow_abbrev=False, help='Supported: '+supported(registry,group))
        q.add_argument('workflow', nargs='?', default='default')
        q.add_argument('--config', type=Path)
        q.add_argument('--paths', type=Path)
        q.add_argument('--show-config', action='store_true')
        q.add_argument('--dry-run', action='store_true')
        q.add_argument('--backend-help', action='store_true')
    sub.add_parser('models', allow_abbrev=False, help='List registered models and their workflows')
    q=sub.add_parser('doctor', parents=[common], allow_abbrev=False);q.add_argument('--hardware', action='store_true')
    q=sub.add_parser('checkpoint', parents=[common], allow_abbrev=False);q.add_argument('action', choices=('list','verify','inspect'))
    q.add_argument('--id');q.add_argument('--path',type=Path);q.add_argument('--sha256')
    return p

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'research':
        from g3r.research.cli import main as research_main
        return research_main(argv[1:])
    registry=models()
    p=parser(registry)
    a,extra=p.parse_known_args(argv)
    try:
        from g3r.storage.safety import install_guard,check_path
        install_guard()
        selected=a.model or os.environ.get('G3R_MODEL')
        if a.command=='models':
            if extra:raise ValueError('Unknown arguments: '+str(extra))
            print(json.dumps({n:dict(architecture=r['architecture'],commands=r['commands']) for n,r in registry.items()},indent=2));return
        if a.command=='doctor':
            if extra:raise ValueError('Unknown arguments: '+str(extra))
            shown={selected:variant(selected)} if selected else registry
            result=dict(models={n:r['commands'] for n,r in shown.items()},python=sys.version.split()[0],source=str(RESOURCES.parent),aoss='blocked',dependencies={n:importlib.util.find_spec(n) is not None for n in ('torch','numpy','scipy','yaml','safetensors','spconv','flash_attn')})
            if a.hardware:
                import torch
                result['cuda_available']=torch.cuda.is_available();result['cuda_devices']=torch.cuda.device_count()
            print(json.dumps(result,indent=2));return
        if a.command=='checkpoint':
            if extra:raise ValueError('Unknown arguments: '+str(extra))
            if a.action=='list':
                shown={selected:variant(selected)} if selected else registry
                print(json.dumps({n:r.get('checkpoints',{}) for n,r in shown.items()} if not selected else shown[selected].get('checkpoints',{}),indent=2));return
            if not a.path:raise ValueError('--path is required')
            check_path(a.path)
            if a.action=='verify':
                expected=a.sha256
                if not expected and a.id:expected=variant(selected).get('checkpoints',{}).get(a.id,{}).get('sha256')
                if not expected:raise ValueError('Provide --sha256 or a registered --model/--id with a known hash')
                h=hashlib.sha256()
                with a.path.open('rb') as stream:
                    for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
                if h.hexdigest()!=expected:raise ValueError('Checkpoint SHA256 mismatch')
                print('Checkpoint SHA256 verified: '+h.hexdigest());return
            import torch
            state=torch.load(a.path,map_location='cpu',weights_only=True,mmap=True)
            print(json.dumps({k:list(x.shape) if hasattr(x,'shape') else type(x).__name__ for k,x in state.items()},indent=2));return
        v=variant(selected)
        workflow=v['commands'].get(a.command,{}).get(a.workflow)
        if workflow is None:
            hosts=[n for n,r in registry.items() if a.workflow in r['commands'].get(a.command,{})]
            hint=('; provided by: '+', '.join(hosts)) if hosts else ''
            raise ValueError(f"{a.command} {a.workflow} is unsupported by model {v['name']}; no model fallback is available{hint}")
        cfg=read(a.config) if a.config else {'args':[]}
        paths=read(a.paths).get('paths',{}) if a.paths else {}
        cfg=resolve(cfg,paths)
        if not isinstance(cfg,dict) or not isinstance(cfg.get('args',[]),list):raise ValueError('Config must contain an args list')
        if any(not isinstance(s,(str,int,float)) for s in cfg.get('args',[])):raise ValueError('Each backend argument must be a scalar')
        env={k:str(x) for k,x in cfg.get('environment',{}).items()}
        if any(not k.startswith(('G3R_','GENRECON_','CUDA_','OMP_','MKL_','PYTORCH_','SPCONV_')) for k in env):raise ValueError('Unsupported environment key')
        for item in [*paths.values(),*cfg.get('args',[]),*env.values(),*extra]:
            if isinstance(item,str) and item.startswith('/'):check_path(item)
        args=[str(x) for x in cfg.get('args',[])]+extra
        if a.command=='train' and a.workflow in ('ss','shape') and (not args or args[0]!=a.workflow):args.insert(0,a.workflow)
        if a.backend_help:args=['--help']
        plan=dict(model=v['name'],module=workflow,args=args,environment=env)
        if a.show_config or a.dry_run:print(json.dumps(plan,indent=2));return
        from g3r.storage.code import verify
        os.environ['G3R_CODE_SHA256']=verify()
        os.environ.update(env)
        os.environ['G3R_MODEL']=v['name']
        os.environ['G3R_PATHS_JSON']=json.dumps(paths)
        # Propagate this installed source tree to child interpreters (DDP/prep workers).
        source=str(RESOURCES.parents[1]);os.environ['PYTHONPATH']=source+os.pathsep+os.environ.get('PYTHONPATH','')
        os.environ.setdefault('G3R_PROJECT_ROOT',str(Path.cwd()))
        os.environ.setdefault('G3R_WRITE_ROOT',str(paths.get('write_root',Path.cwd()/'outputs')))
        os.environ.setdefault('GENRECON_PIPELINE_OUT',str(paths.get('output',Path.cwd()/'outputs'/v['name'])))
        sys.argv=[workflow,*args]
        runpy.run_module(workflow,run_name='__main__')
    except (ValueError,FileNotFoundError,PermissionError) as error:
        p.error(str(error))

if __name__=='__main__':main()
