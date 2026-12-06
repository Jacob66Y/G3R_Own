"""Two entry points: prepare config.json; infer config.json."""
import argparse,copy,fcntl,json,os,subprocess,sys
from pathlib import Path
from .common import *
from .storage_contract import equivalent

def defaults():
 d=read(PACKAGE/'defaults.json')
 return dict(dataset='sage10k',scene='b4e27201',bbox_source='gt',depth_source='gt',resolution=64,output=str(ROOT/'results/inference_pipeline/sage_gt32'),global_views=32,fusion_views=None,voxel_m=.005,method='inverse',stages='ss_shape_texture',seed=20261019,ss_steps=12,shape_steps=12,texture_steps=12,ss_cfg=1.,shape_cfg=7.5,texture_cfg=7.5,ss_checkpoint=d['SS_checkpoint'],ss_config=None,shape_family='trained',texture_family='trained',shape_checkpoint=d['checkpoints']['trained']['shape']['path'],texture_checkpoint=d['checkpoints']['trained']['texture']['path'])

def resolve(path):
 given=read(path);cfg=defaults();cfg.update(given)
 if cfg.get('ss_condition_schema') not in (None,'observed9'):raise ValueError('This branch supports evaluated observed9 conditioning only')
 valid=set(defaults())|{'source_manifest','boxes_manifest','depth_manifest','sample_ids','max_objects','max_chunks','fusion_indices','global_indices','shape_config','texture_config','vggt_manifest','vggt_cache','boxfusion_manifest','boxfusion_variant','prepared_tsdf_manifest','shape_reference','chunk_only','object_crop_scale','ss_condition_schema','bbox12_condition_directory','tsdfobs2_condition_directory','object_ablation_only','global_input_case','immutable_input_case'}
 if cfg.get('ss_condition_schema') not in (None,'observed9'):raise ValueError('Unknown SS condition schema')
 if cfg.get('ss_condition_schema')=='bbox12_signed64_v1' and not cfg.get('bbox12_condition_directory'):raise ValueError('BBox12 requires explicit immutable conditions')
 if cfg.get('ss_condition_schema')=='tsdfobs2_native64_v1' and not cfg.get('tsdfobs2_condition_directory'):raise ValueError('TSDFobs2 requires explicit immutable conditions')
 if set(given)-valid:raise ValueError('Unknown config keys: '+str(set(given)-valid))
 if 'chunk_only' in cfg and not isinstance(cfg['chunk_only'],bool):raise ValueError('chunk_only must be boolean')
 if cfg.get('vggt_manifest'):
  pack=read(cfg['vggt_manifest'])
  if pack.get('schema')=='vggt_preparation_256_v2':
   if not pack.get('complete') or pack['scene']!=cfg['scene'] or pack['dataset']!=cfg['dataset']:raise ValueError('VGGT 256 parent pack mismatch')
   cache=cfg.get('vggt_cache')
   if cache not in pack['variants']:raise ValueError('Choose vggt_cache: fps8, fps32, or all256')
   pack=read(pack['variants'][cache])
   if pack.get('image_cache')!=cache or pack['fusion_indices']!=pack['global_indices'] or pack['fusion_indices']!=pack['local_image_indices']:raise ValueError('VGGT cache uses inconsistent condition views')
  if pack.get('schema')!='vggt_preparation_v1' or not pack.get('complete') or pack['scene']!=cfg['scene'] or pack['dataset']!=cfg['dataset']:raise ValueError('VGGT preparation scene/dataset/schema mismatch')
  selected=dict(source_manifest=pack['source_manifest'],depth_manifest=pack['depth_manifest'],depth_source='vggt_omega',fusion_indices=pack['fusion_indices'],global_indices=pack['global_indices'],fusion_views=len(pack['fusion_indices']),global_views=len(pack['global_indices']),voxel_m=pack['voxel_m'],prepared_tsdf_manifest=pack['fusion_manifest'])
  for key,value in selected.items():
   if key in given and not equivalent(given[key],value):raise ValueError('Config conflicts with VGGT preparation: '+key)
   cfg[key]=value
 if cfg.get('boxfusion_manifest'):
  pack=read(cfg['boxfusion_manifest']);variant=cfg.get('boxfusion_variant','min0p05_max1p5')
  if pack.get('smoke'):raise ValueError('A BoxFusion smoke result is not a complete scene preparation')
  if pack.get('schema')!='boxfusion_preparation_v1' or not pack.get('complete') or pack['scene']!=cfg['scene'] or pack['dataset']!=cfg['dataset']:raise ValueError('BoxFusion preparation scene/dataset/schema mismatch')
  if variant not in pack['variants']:raise ValueError('Unknown BoxFusion variant: '+variant)
  if 'boxes_manifest' in given and not equivalent(given['boxes_manifest'],pack['variants'][variant]):raise ValueError('Conflicting boxes manifests')
  if 'bbox_source' in given and given['bbox_source']!='boxfusion':raise ValueError('BoxFusion pack requires bbox_source=boxfusion')
  cfg.update(bbox_source='boxfusion',boxfusion_variant=variant,boxes_manifest=pack['variants'][variant])
  if not cfg.get('source_manifest'):cfg['source_manifest']=pack['source_manifest']
 for key,choices in dict(dataset=['sage10k','scannetpp','sccream','front3d'],bbox_source=['gt','boxfusion','perturbed_gt','manual_review'],depth_source=['gt','vggt_omega','arkit'],resolution=[32,64],method=['direct','inverse','both'],stages=['ss','ss_shape','ss_shape_texture'],shape_family=['released','trained'],texture_family=['released','trained']).items():
  if cfg[key] not in choices:raise ValueError(f'{key} must be one of {choices}')
 if cfg['bbox_source']=='manual_review' and not cfg.get('boxes_manifest'):raise ValueError('manual_review requires an explicit boxes_manifest')
 for key in ['ss_steps','shape_steps','texture_steps','global_views']:
  if not isinstance(cfg[key],int) or cfg[key]<1:raise ValueError(key+' must be a positive integer')
 if cfg['voxel_m']<=0 or cfg['voxel_m']>.025:raise ValueError('voxel_m must be in (0, .025]')
 import math
 if 'object_crop_scale' in cfg:
  value=cfg['object_crop_scale']
  if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<1:raise ValueError('object_crop_scale must be finite and >= 1')
 for key in ['ss_cfg','shape_cfg','texture_cfg']:
  if not isinstance(cfg[key],(int,float)) or not math.isfinite(cfg[key]) or cfg[key]<0:raise ValueError(key+' must be finite and nonnegative')
 if cfg['fusion_views'] is not None and (not isinstance(cfg['fusion_views'],int) or cfg['fusion_views']<1):raise ValueError('fusion_views must be null or positive')
 for key in ['max_objects','max_chunks']:
  if cfg.get(key) is not None and (not isinstance(cfg[key],int) or cfg[key]<0):raise ValueError(key+' must be nonnegative')
 d=read(PACKAGE/'defaults.json')
 if not cfg.get('ss_config'):cfg['ss_config']=str(PACKAGE/'ss-model.json') if cfg['resolution']==64 else d['SS_config']
 for stage in ['shape','texture']:
  if stage+'_checkpoint' not in given:cfg[stage+'_checkpoint']=d['checkpoints'][cfg[stage+'_family']][stage]['path']
 cfg['output']=str(Path(cfg['output']).expanduser().resolve())
 if cfg.get('shape_reference'):
  cfg['shape_reference']=str(Path(cfg['shape_reference']).expanduser().resolve())
  if cfg['stages']!='ss_shape_texture':raise ValueError('shape_reference requires ss_shape_texture')
 return cfg

def initialize(cfg,phase):
 global OUT
 from . import common
 OUT=Path(cfg['output']);common.OUT=OUT;OUT.mkdir(parents=True,exist_ok=True)
 # Contract excludes inference settings when validating preparation reuse.
 data_keys=['dataset','scene','bbox_source','depth_source','resolution','global_views','fusion_views','voxel_m','seed','source_manifest','boxes_manifest','depth_manifest','sample_ids','max_objects','max_chunks','fusion_indices','global_indices','vggt_manifest','vggt_cache','boxfusion_manifest','boxfusion_variant','prepared_tsdf_manifest','chunk_only','object_crop_scale']
 contract={k:cfg[k] for k in data_keys if k in cfg}
 if cfg['bbox_source']=='boxfusion':
  from .data import BOXFUSION_COORDINATE_CONVENTION
  contract['object_coordinate_convention']=BOXFUSION_COORDINATE_CONVENTION
 for k in ['source_manifest','boxes_manifest','depth_manifest','vggt_manifest','boxfusion_manifest','prepared_tsdf_manifest']:
  if cfg.get(k):contract[k+'_sha256']=sha(cfg[k])
 code={p.name:sha(p) for p in PACKAGE.glob('*.py')}
 path=OUT/'data_contract.json'
 if path.exists() and not equivalent(read(path),contract):raise ValueError('Different preparation contract; use a new output directory')
 if phase=='prepare' and (OUT/'prepared_reference.json').exists():raise ValueError('This is a prepared-data fork; run infer directly. Prepare a fresh directory to change data.')
 if phase=='prepare' and (OUT/'inference_contract.json').exists() and not equivalent(read(OUT/'inference_contract.json'),cfg):raise ValueError('This directory already contains inference; fork it for changed inference settings')
 if phase=='infer':
  if not (OUT/'prepare_complete.json').exists():raise ValueError('Run prepare first')
  receipt=OUT/'inference_contract.json'
  if receipt.exists() and not equivalent(read(receipt),cfg) and (OUT/'cases/scene/cache/ss_predictions').exists():raise ValueError('Different inference options; use fork command to reference prepared data in a new output directory')
 write(path,contract);write(OUT/'resolved_config.json',cfg);write(OUT/'code_fingerprint.json',code)
 return OUT

def build_manifest(cfg,case):
 from .checkpoint_hash import checkpoint_sha
 d=read(PACKAGE/'defaults.json');models={}
 stages=['ss']+(['shape'] if cfg['stages']!='ss' else [])+(['texture'] if cfg['stages']=='ss_shape_texture' else [])
 for stage in stages:
  family='trained' if stage=='ss' else cfg[stage+'_family'];path=cfg[stage+'_checkpoint']
  if not Path(path).is_file():raise FileNotFoundError(path)
  conf=read(cfg[stage+'_config']) if cfg.get(stage+'_config') else d['configs'][family][stage]
  conf=conf['models']['denoiser'] if 'models' in conf else conf
  if stage=='ss' and conf['args'].get('spatial_condition_input_resolution',32)!=cfg['resolution']:raise ValueError('SS config and spatial resolution mismatch; native64 needs a trained64 checkpoint and matching config')
  models[stage]=dict(family=family,checkpoint=str(Path(path).resolve()),sha256=checkpoint_sha(path),config=conf)
 return dict(pipeline=d['pipeline'],models=models,cases=[case],blend=BLEND)

def stage_main(stage):
 import torch
 torch.set_num_threads(int(os.environ.get('GENRECON_PREP_THREADS','8')));torch.backends.cuda.matmul.allow_tf32=False
 if torch.cuda.device_count()!=1:raise RuntimeError('Expose exactly one GPU using CUDA_VISIBLE_DEVICES')
 cfg=config();case=manifest()['cases'][0]
 from .performance import execution_settings
 write(OUT/'execution_settings.json',execution_settings())
 write(OUT/'hardware.json',dict(visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),device_count=torch.cuda.device_count(),device_name=torch.cuda.get_device_name(0),total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,torch=torch.__version__))
 torch.cuda.reset_peak_memory_stats()
 with timed(stage):
  if stage=='depth':
   from .data import prepare_depths
   prepare_depths(case)
  elif stage=='fusion':
   from .data import fuse
   fuse(case)
  elif stage=='fixed':
   from .geometry import fixed
   fixed(case['scene'])
  elif stage=='geometry':
   from .geometry import geometry
   geometry(case)
  elif stage=='features':
   from .features import conditions
   conditions(case)
  elif stage=='encode':
   from .ss import encode
   encode(case)
  elif stage=='ss':
   from .ss import main
   main(case)
  elif stage=='shape_texture':
   from .stages import main
   main(case)
 write(OUT/'memory'/f'{stage}.json',dict(max_memory_allocated_bytes=torch.cuda.max_memory_allocated(),max_memory_reserved_bytes=torch.cuda.max_memory_reserved(),device_total_bytes=torch.cuda.get_device_properties(0).total_memory))
 write(OUT/'receipts'/f'{stage}.json',dict(complete=True))

def execute(cfg,phase,in_process=False):
 phase_started=time.perf_counter()
 root=Path(cfg['output']);root.mkdir(parents=True,exist_ok=True)
 with (root/'pipeline.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  initialize(cfg,phase)
  if phase=='prepare':
   from .data import source
   from . import data
   data.OUT=root
   if not (root/'sources'/f"{cfg['scene']}.json").exists():
    with timed('source_inventory'):s=source(cfg);write(root/'sources'/f"{cfg['scene']}.json",s)
   else:s=read(root/'sources'/f"{cfg['scene']}.json")
   n=len(s['camera_records']);fi=cfg.get('fusion_indices',uniform(n,cfg['fusion_views'] or n));gi=cfg.get('global_indices',uniform(n,cfg['global_views']))
   for ids in [fi,gi]:
    if not ids or len(ids)!=len(set(ids)) or any(not isinstance(i,int) or i<0 or i>=n for i in ids):raise ValueError('Invalid view indices')
   case=dict(id='scene',scene=cfg['scene'],prediction=None,fusion_indices=fi,global_indices=gi)
   (root/'cases/scene').mkdir(parents=True,exist_ok=True)
  else:case=read(root/'manifest.json')['cases'][0]
  m=build_manifest(cfg,case) if phase=='infer' else dict(pipeline=read(PACKAGE/'defaults.json')['pipeline'],cases=[case],blend=BLEND)
  previous=read(root/'manifest.json') if (root/'manifest.json').exists() else {}
  if phase=='infer' and previous.get('models') and previous['models']!=m['models'] and (root/'receipts/ss.json').exists():raise ValueError('Checkpoint contents changed; use a new run directory')
  if phase=='prepare' and previous.get('models'):m['models']=previous['models']
  write(root/'manifest.json',m)
  if phase=='infer':write(root/'inference_contract.json',cfg)
  stages=['depth','fusion','fixed','geometry','features'] if phase=='prepare' else ([] if cfg['method']=='direct' else ['encode'])+['ss']+(['shape_texture'] if cfg['stages']!='ss' else [])
  env=dict(os.environ,GENRECON_PIPELINE_OUT=str(root),PYTHONUNBUFFERED='1',OMP_NUM_THREADS=os.environ.get('GENRECON_PREP_THREADS','8'),MKL_NUM_THREADS=os.environ.get('GENRECON_PREP_THREADS','8'),OPENBLAS_NUM_THREADS=os.environ.get('GENRECON_PREP_THREADS','8'))
  logs=root/'logs';logs.mkdir(exist_ok=True)
  for stage in stages:
   if (root/'receipts'/f'{stage}.json').exists():print('[CACHED]',stage,flush=True);continue
   if in_process:
    stage_main(stage)
    continue
   command=[str(PYTHON),'-m','g3r.inference.pipeline.cli','_stage',stage]
   with (logs/f'{stage}.log').open('a') as log:
    process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    for line in process.stdout:print(line,end='',flush=True);log.write(line);log.flush()
    if process.wait():raise RuntimeError(f'{stage} failed; see {logs/stage}.log')
  write(root/f'{phase}_complete.json',dict(complete=True,output=str(root/'cases/scene'),stages=stages,elapsed_seconds=time.perf_counter()-phase_started))
  print(f'{phase} complete: {root}',flush=True)

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
 for name in ['prepare','infer','validate']:
  q=sub.add_parser(name);q.add_argument('config')
 q=sub.add_parser('init');q.add_argument('config');q.add_argument('--dataset',choices=['sage10k','scannetpp','sccream','front3d'],default='sage10k');q.add_argument('--scene',default='b4e27201')
 q=sub.add_parser('_stage');q.add_argument('stage',choices=['depth','fusion','fixed','geometry','features','encode','ss','shape_texture'])
 q=sub.add_parser('fork');q.add_argument('prepared');q.add_argument('output')
 a=p.parse_args()
 if a.command=='init':
  cfg=defaults();cfg.update(dataset=a.dataset,scene=a.scene,bbox_source='gt' if a.dataset=='sage10k' else 'boxfusion',output=str(ROOT/'results/inference_pipeline'/f'{a.scene}_32'))
  if Path(a.config).exists():raise FileExistsError(a.config)
  write(a.config,cfg);print(a.config)
 elif a.command=='_stage':stage_main(a.stage)
 elif a.command=='fork':
  import shutil
  source=Path(a.prepared).resolve();target=Path(a.output).resolve()
  if not (source/'prepare_complete.json').exists():raise ValueError('Source preparation incomplete')
  target.mkdir(parents=True,exist_ok=False)
  # Share only immutable prepared inputs, never inference outputs or receipts.
  for name in ['sources','fixed']: (target/name).symlink_to(source/name,target_is_directory=True)
  (target/'cases/scene/cache').mkdir(parents=True)
  src=source/'cases/scene';dst=target/'cases/scene'
  for name in ['inputs','global_ss.pt','global_shape.pt','global_texture.pt']:(dst/'cache'/name).symlink_to(src/'cache'/name)
  for name in ['plan.json','camera_records.json','tsdf_mesh.ply','fusion.json']:(dst/name).symlink_to(src/name)
  for name in ['data_contract.json','prepare_complete.json','manifest.json']:shutil.copyfile(source/name,target/name)
  write(target/'prepared_reference.json',dict(source=str(source),read_only=True))
  cfg=read(source/'resolved_config.json');cfg['output']=str(target);write(target/'config.json',cfg);print(target/'config.json')
 else:
  cfg=resolve(a.config)
  if a.command=='validate':print(json.dumps(cfg,indent=2))
  else:execute(cfg,a.command)
if __name__=='__main__':main()
