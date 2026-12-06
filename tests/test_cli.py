import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
from g3r.cli.main import models,resolve,variant
from g3r.storage.safety import check_path

ROOT=Path(__file__).resolve().parents[1]

def call(*args,env=None):
    environment={k:v for k,v in os.environ.items() if k!='G3R_MODEL'}
    environment.update(env or {})
    return subprocess.run([sys.executable,'-m','g3r',*args],text=True,capture_output=True,env=environment)

def test_help_without_torch():
    r=call('--help');assert r.returncode==0;assert 'checkpoint' in r.stdout
    for name in models():assert name in r.stdout
    script="import sys;from g3r.cli.main import main;sys.argv=['g3r','doctor'];main();assert 'torch' not in sys.modules"
    assert subprocess.run([sys.executable,'-c',script],capture_output=True).returncode==0

def test_resolution():
    assert resolve({'a':['--output','${paths.out}']},{'out':'/tmp/new'})=={'a':['--output','/tmp/new']}
    with pytest.raises(ValueError):resolve('${paths.missing}',{})

@pytest.mark.parametrize('path',['/mnt/aoss/x','/oss_jiarui/a','/mnt/aoss/../aoss/x'])
def test_bucket_blocked(path):
    with pytest.raises(PermissionError):check_path(path)

def test_registry_names_and_modules():
    registry=models()
    assert set(registry)=={'evaluated','bbox14-concat-fullft','omega-features-fullft'}
    for name,record in registry.items():
        assert variant(name)['name']==name
        for group in record['commands'].values():
            for module in group.values():
                path=ROOT/'src'/Path(*module.split('.'))
                assert path.with_suffix('.py').is_file() or (path/'__main__.py').is_file() or (path/'__init__.py').is_file(),module

def test_model_is_required():
    r=call('infer');assert r.returncode!=0;assert 'Select a model' in r.stderr
    with pytest.raises(ValueError):variant('missing-model')

def test_model_selection_forms():
    plans=[call('-m','evaluated','infer','ordinary','--dry-run'),
           call('infer','ordinary','--model','evaluated','--dry-run'),
           call('infer','ordinary','--dry-run',env={'G3R_MODEL':'evaluated'})]
    for r in plans:
        assert r.returncode==0,r.stderr
        plan=json.loads(r.stdout);assert plan['model']=='evaluated';assert plan['module']=='g3r.inference.ordinary'

def test_no_inference_fallback():
    for name,record in models().items():
        if 'infer' not in record['commands']:
            r=call('-m',name,'infer');assert r.returncode!=0;assert 'unsupported' in r.stderr

def test_unknown_backend_flags_pass_through():
    r=call('-m','evaluated','infer','ordinary','--dry-run','--mode','x')
    assert r.returncode==0,r.stderr;assert json.loads(r.stdout)['args'][-2:]==['--mode','x']

def test_packaged_configs_resolve():
    for name in models():
        configs=sorted((ROOT/'configs'/name).rglob('*.json'))
        assert (ROOT/'configs'/name/'paths.example.yaml').is_file()
        for config in configs:
            data=json.loads(config.read_text())
            assert isinstance(data,dict),config
