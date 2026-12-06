import copy,gc,json,os,time
from pathlib import Path
import numpy as np
from g3r.demo.config import PROJECT,SS,SHAPE as SH,SS_CONFIG,SHAPE_CONFIG as SH_CONFIG
from g3r.inference.pipeline.common import read,write,sha
OUT=Path(os.environ.get('GENRECON_PIPELINE_OUT','outputs/single-image'))
ROOT=OUT
METHOD='inverse_exponential'
_FEATURE_EXTRACTORS={}
def root(index,stage):return OUT/'runtime'/f'{int(index):03d}'/stage
def prepared(index):return OUT/'prepared'/f'{int(index):03d}'
def predictions(index):return root(index,'ss')/'cases/scene/cache/ss_predictions'
def bind():return __import__(__name__,fromlist=[''])


def prepare(key):
    from g3r.inference.pipeline import cli,data,geometry,common
    from g3r.inference.pipeline.fast_pipeline import bind as pipeline_bind
    from g3r.preparation.fusion import fuse
    from g3r.geometry.height import layout,clip_depth_z,height_interval
    global ROOT
    ROOT=OUT
    workflow=bind();target=ROOT/'sources'/key;prep=workflow.prepared(key)
    if (ROOT/'receipts'/key/'prepare.json').exists():return
    fit=read(target/'geometry.json');source=fit['source'];record=source['camera_records'][0]
    bounds=np.asarray(fit['bounds']);depth=np.load(record['depth'])
    clipped,clip=clip_depth_z(depth,record['intrinsics_depth_pixels'],record['world_to_camera'],height_interval(bounds,'centered'))
    np.save(target/'depth_normalized_clipped.npy',clipped)
    record['depth']=str(target/'depth_normalized_clipped.npy')
    write(target/'depth_manifest.json',dict(scene=source['scene'],dataset='front3d',depth_source='moge3',pixel_convention='boundary',camera_records=[record]))
    if not (target/'fusion.json').exists():
        fusion=fuse([record],[0],target);fusion['source']='moge3';write(target/'fusion.json',fusion)
    if not (target/'source.json').exists():source=layout(source,target,[0],bounds,'centered')
    cfg=cli.defaults()
    cfg.update(dataset='front3d',scene=source['scene'],output=str(prep),bbox_source='manual_review',depth_source='moge3',
        boxes_manifest=str(target/'boxes.json'),source_manifest=str(target/'source.json'),
        depth_manifest=str(target/'depth_manifest.json'),prepared_tsdf_manifest=str(target/'fusion.json'),
        fusion_indices=[0],global_indices=[0],fusion_views=1,global_views=1,object_crop_scale=read(ROOT/'boxes.json').get('viewer_edit',{}).get('object_crop_scale',1.1),
        resolution=64,method='inverse',stages='ss_shape',seed=20261019,ss_steps=12,shape_steps=12,
        ss_cfg=1.,shape_cfg=7.5,ss_checkpoint=workflow.SS,ss_config=workflow.SS_CONFIG,
        shape_checkpoint=workflow.SH,shape_config=workflow.SH_CONFIG,shape_family='trained')
    cli.initialize(cfg,'prepare');pipeline_bind(prep,'prepare',4)
    source=data.source(cfg);write(prep/'sources'/(source['scene']+'.json'),source)
    case=dict(id='scene',scene=source['scene'],prediction=None,fusion_indices=[0],global_indices=[0])
    write(prep/'manifest.json',dict(pipeline=read(Path(__import__('g3r.inference.pipeline.common',fromlist=['PACKAGE']).PACKAGE)/'defaults.json')['pipeline'],cases=[case],blend=common.BLEND))
    data.prepare_depths(case);data.fuse(case);geometry.fixed(source['scene']);geometry.geometry(case)
    plan=read(prep/'cases/scene/plan.json')
    assert plan['global_feature_indices']==[0] and len(plan['camera_records'])==1
    assert sum(r['kind']=='object' for r in plan['rows'])==len(source['detector_boxes'])
    write(ROOT/'receipts'/key/'prepare.json',dict(complete=True,objects=len(source['detector_boxes']),
        chunks=sum(r['kind']=='structure_chunk' for r in plan['rows']),depth_clip=clip,updated_unix=time.time()))


def features(index):
    from g3r.inference.pipeline.fast_pipeline import bind
    from g3r.inference.pipeline import features as f,common
    from g3r.trainers.flow_matching.mixins.image_conditioned import DinoV3FeatureExtractor
    prep=prepared(index);bind(prep,'features',4)
    pipe=common.manifest()['pipeline'];pipe=pipe.get('args',pipe)
    model_name=pipe['image_cond_model']['args']['model_name']
    persistent=os.environ.get('MIDI_PERSIST_FEATURES')=='1'
    key=(model_name,512)
    extractor=_FEATURE_EXTRACTORS.get(key) if persistent else None
    if extractor is None:
        extractor=DinoV3FeatureExtractor(model_name=model_name,image_size=512)
        if persistent:_FEATURE_EXTRACTORS[key]=extractor
    f.conditions(common.manifest()['cases'][0],required_stages=['ss','shape'],feature_extractor=extractor)
    write(prep/'prepare_complete.json',dict(complete=True,spatial_resolutions=[32,64],global_stages=['ss','shape']))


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


def encode(index):
    from g3r.inference.pipeline.fast_pipeline import bind
    from g3r.inference.pipeline import ss,common
    bind(prepared(index),'encode',4);ss.encode(common.manifest()['cases'][0])

def guided(index,operation):
    from g3r.inference.chunk_first import conditions as g
    from g3r.inference.chunk_first import context as c
    index=f'{int(index):03d}'
    for module in (c,g):
        module.OUT=OUT;module.root=root;module.prepared=prepared;module.predictions=predictions;module.initialize=initialize
    g.CHUNK_SHAPE_NEGATIVE=True
    if operation=='chunks':
        plan=read(prepared(index)/'cases/scene/plan.json')
        for row in plan['rows']:
            row['original_preparation']=row['preparation'];row['spatial_condition']=str(Path(row['preparation'])/'spatial_condition_64.pt')
        initialize(index,'ss',plan)
        if any(r['kind']=='structure_chunk' for r in plan['rows']):g.ss(index,'chunks')
    elif operation=='shape':
        from g3r.inference.chunk_first import shape as s
        s.runtime=lambda *a,**kw:root(index,'shape');s.ssroot=lambda *a,**kw:root(index,'ss')
        s.shape(index,6,105,'objects',methods=[METHOD])
    else:getattr(g,operation)(index)
