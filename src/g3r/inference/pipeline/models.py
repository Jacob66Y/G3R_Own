import copy,importlib
import torch
from easydict import EasyDict
from .common import *
from .features import load
_FLOW_CACHE={}
_DECODER_CACHE={}
_SHARED_FLOW_STATES={}
_IPC_PRODUCER_STATES={}

def export_shared_flow_states():
 """Keep producer tensors alive until every spawned consumer has exited."""
 global _IPC_PRODUCER_STATES
 for key,model in _FLOW_CACHE.items():
  if model.training or any(p.requires_grad for p in model.parameters()):raise ValueError('Only frozen inference weights may be shared')
  state=model.state_dict()
  if not all(v.is_cuda for v in state.values()):raise ValueError('Share weights immediately after GPU initialization')
  _IPC_PRODUCER_STATES[key]=state
 return dict(_IPC_PRODUCER_STATES)

def install_shared_flow_states(states):
 """CUDA IPC transfers tensor handles; each process constructs private modules."""
 if os.environ.get('GENRECON_META_LOAD','0')!='1':raise ValueError('Shared weights require meta construction')
 if _FLOW_CACHE:raise ValueError('Install shared weights before building worker models')
 if not all(v.is_cuda for state in states.values() for v in state.values()):raise ValueError('Expected CUDA IPC tensors')
 _SHARED_FLOW_STATES.update(states)

def persistent():return os.environ.get('GENRECON_PERSIST_MODELS','0')=='1'

def materialize_constants(model,device):
 """Recreate constructor constants omitted from checkpoints, using CPU math."""
 for module in model.modules():
  location=type(module).__module__
  if location=='g3r.modules.cond_3D.sparse_projection' and module.subvoxel_offsets.is_meta:
   with torch.device('cpu'):
    reference=type(module)(module.grid_res,module.img_patch_res,module.refinement_factor,module.global_img_tokens)
   module.subvoxel_offsets=reference.subvoxel_offsets.to(device)
  if location in ['g3r.modules.attention.rope','g3r.modules.sparse.attention.rope'] and module.freqs.is_meta:
   with torch.device('cpu'):reference=type(module)(module.head_dim,module.dim,module.rope_freq)
   module.freqs=reference.freqs
  if location=='g3r.modules.cond_3D.projection' and module.coords_homg.is_meta:
   # Dense Projection does not retain grid_res/refinement separately; its
   # coordinates depend only on their product (the cube root of num_voxels).
   size=round(module.num_voxels**(1/3));assert size**3==module.num_voxels
   with torch.device('cpu'):reference=type(module)(size,module.img_patch_res,use_camera=module.use_camera,global_img_tokens=module.global_img_tokens)
   module.coords_homg=reference.coords_homg
  for name,value in vars(module).items():
   if isinstance(value,torch.Tensor) and value.is_meta:
    raise ValueError('Unmaterialized constructor tensor: '+location+'.'+name)

def materialize_checkpoint(model,weights,device='cuda'):
 """Populate a meta skeleton with the exact dtypes of the legacy constructor."""
 expected=model.state_dict()
 if set(expected)!=set(weights):raise ValueError('Checkpoint keys differ from the complete model state')
 values={}
 for key,template in expected.items():
  value=weights[key]
  if value.shape!=template.shape:raise ValueError('Checkpoint tensor shape mismatch: '+key)
  values[key]=value.to(device=device,dtype=template.dtype)
 model.load_state_dict(values,strict=True,assign=True)
 materialize_constants(model,device)
 remaining=[name for name,value in list(model.named_parameters())+list(model.named_buffers()) if value.is_meta]
 if remaining:raise ValueError('Unmaterialized model buffers: '+str(remaining))
 return model

def decoder(path,resolution=None):
 from g3r import models
 key=(str(path),resolution)
 if persistent() and key in _DECODER_CACHE:return _DECODER_CACHE[key].cuda()
 result=models.from_pretrained(path).eval().requires_grad_(False).cuda()
 if resolution is not None:result.set_resolution(resolution)
 if persistent():_DECODER_CACHE[key]=result
 return result

def build(stage):
 from g3r import models
 from g3r.utils.model_wrapper_utils import build_single_model
 from g3r.pipelines.setup_utils import coerce_model_to_bfloat16,align_model_dtype_modules
 m=manifest();entry=m['models'][stage];cfg=copy.deepcopy(entry['config']);family=entry['family']
 execution=dict(fused_qk=stage=='ss' and os.environ.get('GENRECON_FUSED_QK_SCALE','0')=='1',
                fused_modulation=stage=='ss' and os.environ.get('GENRECON_FUSED_MODULATION','0')=='1',
                linear_input_cast=stage=='ss' and os.environ.get('GENRECON_FUSED_LINEAR_INPUT','0')=='1',
                exact_head_norm=stage=='ss' and os.environ.get('GENRECON_EXACT_HEAD_NORM','0')=='1',
                exact_rotary=stage=='ss' and os.environ.get('GENRECON_EXACT_ROTARY','0')=='1',
                cached_lora=stage=='ss' and os.environ.get('GENRECON_CACHE_LORA','0')=='1')
 key=json.dumps(dict(model=entry,execution=execution),sort_keys=True)
 if persistent() and key in _FLOW_CACHE:
  cached=_FLOW_CACHE[key]
  shared=_SHARED_FLOW_STATES.get(key,_IPC_PRODUCER_STATES.get(key))
  if shared is not None and any(p.device.type!='cuda' for p in cached.parameters()):
   # Room decoding offloads flows. Reattach the retained producer allocations
   # instead of creating private GPU copies when the next scene starts.
   materialize_checkpoint(cached,shared)
  return cached.cuda()
 if stage=='ss' and config()['resolution']==64:
  from .centered64 import SparseStructureCentered64FlowModel
  models.SparseStructureCentered64FlowModel=SparseStructureCentered64FlowModel
 cfg['args']['dtype']='bfloat16'
 if stage=='ss' and cfg['args'].get('spatial_condition_input_resolution',32)!=config()['resolution']:raise ValueError('Checkpoint architecture resolution differs from data')
 with timed(stage+'_model_load',checkpoint=entry['checkpoint']):
  if os.environ.get('GENRECON_META_LOAD','0')=='1':
   with torch.device('meta'):model=build_single_model(EasyDict(cfg))
   weights=_SHARED_FLOW_STATES[key] if key in _SHARED_FLOW_STATES else load(entry['checkpoint'])
   materialize_checkpoint(model,weights);del weights
   if key in _SHARED_FLOW_STATES:print('[SHARED FROZEN FLOW]',stage,family,flush=True)
  else:
   model=build_single_model(EasyDict(cfg));weights=load(entry['checkpoint']);model.load_state_dict(weights,strict=True);del weights
  if family=='released':coerce_model_to_bfloat16(model);align_model_dtype_modules(model)
  model.eval().requires_grad_(False).cuda()
 if any(getattr(module,'use_checkpoint',False) for module in model.modules()):
  # Standalone flow audits need the same dependency as decoder-backed runs.
  importlib.import_module('torch.utils.checkpoint')
 if execution['fused_qk']:
  from .exact_pointwise import install
  install(model)
 if execution['cached_lora']:
  from .cached_lora import install
  install(model)
 if execution['fused_modulation']:
  from .exact_modulation import install
  install(model)
 if execution['linear_input_cast']:
  from .exact_dense_ops import install_linear_input_cast
  install_linear_input_cast(model)
 if execution['exact_head_norm']:
  from .exact_rms_candidate import install
  install(model)
 if execution['exact_rotary']:
  from .exact_rotary_candidate import install_model
  install_model(model)
 if persistent():_FLOW_CACHE[key]=model
 return model
