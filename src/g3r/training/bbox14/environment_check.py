"""Offline deployment diagnostics; no data preparation or training is launched."""
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def require_path(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    print('[env path]', path, '->', path.resolve(), flush=True)
    return path


def check_import(name):
    print('[env importing]', name, flush=True)
    module = importlib.import_module(name)
    print('[env import OK]', name, getattr(module, '__file__', ''), flush=True)
    return module


def check_prep(models_root):
    # A fresh process is essential: preparation has its own pinned runtime.
    # Preparation imports the same consolidated backbone in a fresh process.
    worker = check_import('g3r.preparation.shape_targets.legacy_worker')
    prefix = worker.encoder_prefix(models_root)
    require_path(prefix.with_suffix('.json'))
    require_path(prefix.with_suffix('.safetensors'))
    helper = check_import('g3r.preparation.voxelize')
    if not callable(helper.o_voxel.convert.mesh_to_flexible_dual_grid):
        raise RuntimeError('Deployed O-Voxel lacks the required converter')
    check_import('g3r.modules.sparse.conv.conv_flex_gemm')
    print('[env shape prep OK] imports and encoder files; encoding not executed', flush=True)


def check_environment(args, checkpoint):
    print('[env Python]', sys.executable, sys.version.split()[0], flush=True)
    for key in ('TOOLS_ROOT', 'PREP_EXTRA_SITE', 'SAGE_CUDA_ROOT', 'TMPDIR',
                'HF_HOME', 'TORCH_EXTENSIONS_DIR'):
        if key in os.environ:
            require_path(os.environ[key])
    require_path(checkpoint)
    require_path(args.dino/'config.json')
    for path in sorted(args.dino.glob('*.safetensors')):
        require_path(path)
    for name in ('complete.json', 'dataset_contract.json',
                 'splits/objects/trainval.jsonl', 'splits/chunks/trainval.jsonl'):
        require_path(args.cache/name)
    contract = json.loads((args.cache/'dataset_contract.json').read_text())
    for key in ('target_cache', 'native_cache'):
        require_path(Path(contract[key])/'dataset_contract.json')
    if args.stage == 'shape':
        target = json.loads((Path(contract['target_cache'])/'dataset_contract.json').read_text())
        require_path(target['clean_root'])
        require_path(Path(target['base_control'])/'jobs')
        if (args.reuse_shape_cache/'complete.json').is_file():
            require_path(args.reuse_shape_cache/'complete.json')
        else:
            print('[env] optional shape reuse cache absent; targets will be prepared', flush=True)
    torch = check_import('torch')
    print('[env PyTorch]', torch.__version__, 'CUDA build', torch.version.cuda, flush=True)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 8:
        raise RuntimeError('Exactly eight visible CUDA GPUs required')
    if not torch.distributed.is_nccl_available():
        raise RuntimeError('This PyTorch build lacks NCCL')
    for i in range(8):
        props = torch.cuda.get_device_properties(i)
        print('[env GPU]', i, props.name, round(props.total_memory/2**30, 1), 'GiB', flush=True)
    check_import('g3r.models.bbox14_full')
    check_import('g3r.datasets.full_bbox14')
    check_import('g3r.trainers.flow_matching.full_bbox14')
    if args.stage == 'shape':
        check_import('flash_attn.flash_attn_interface')
        check_import('g3r.modules.sparse.conv.conv_flex_gemm')
        subprocess.run([sys.executable, '-u', '-m','g3r.training.bbox14.environment_check',
                        '--prep', str(args.models_root)], check=True)
    print('[ENV OK] imports, GPU visibility and input paths passed; '
          'run --smoke for kernels, full-model memory and eight-GPU execution', flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--prep':
        raise SystemExit('Use run_remote.sh {ss,shape} --check-env')
    check_prep(sys.argv[2])
