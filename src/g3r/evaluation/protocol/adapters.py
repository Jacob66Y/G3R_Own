"""Read-only GenRecon result adapter. Generic methods use the same JSON schema."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .runner import read, write


def sage_gt(source, structure=None):
    layout=Path(source['source_layout']);room=read(layout)['rooms'][0]
    if structure is None:
        structure=Path(__file__).resolve().parents[2]/'results/behavior_comparison_20261015/evaluation'/source['scene']/'structure.ply'
    if not Path(structure).is_file():
        raise FileNotFoundError('Provide --structure with the GT structural mesh in the same world coordinate frame')
    objects=[]
    for i,obj in enumerate(room['objects']):
        rotation=Rotation.from_euler('xyz',[obj.get('rotation',{}).get(k,0) for k in 'xyz'],degrees=True).as_matrix()
        position=np.array([obj['position'][k] for k in 'xyz'])
        size=np.array([obj['dimensions'][k] for k in ('width','length','height')])
        transform=np.eye(4);transform[:3,:3]=rotation;transform[:3,3]=position
        bbox=np.eye(4);bbox[:3,:3]=rotation*size;bbox[:3,3]=position+rotation@np.array([0,0,size[2]/2])
        part=dict(path=str(layout.parent/'objects'/(obj['source_id']+'.ply')),to_world=transform.tolist())
        objects.append(dict(id=f'object_{i:03d}',category=obj['type'],source_id=obj['id'],
                            bbox_to_world=bbox.tolist(),parts=[part],bbox_source='GT_layout_annotation'))
    return dict(room_parts=[str(Path(structure).resolve())]+[p for obj in objects for p in obj['parts']],
                structure_parts=[str(Path(structure).resolve())],objects=objects)


def genrecon(run, name, branch):
    run=Path(run).resolve();plan=read(run/'cases/scene/plan.json');manifest=read(run/'manifest.json')
    config=read(run/'resolved_config.json');stage=run/'cases/scene/stages/configured'
    room_mesh=stage/'room'/branch/'mesh_world.ply'
    if not room_mesh.exists(): raise FileNotFoundError(f'Jointly decoded shape required: {room_mesh}; SS voxels are not evaluated as meshes')
    object_parts=[]
    for row in plan['rows']:
        if row['kind']!='object':continue
        summary=stage/('object_'+row['component_id'])/('summary_'+branch+'.json')
        if not summary.exists(): raise FileNotFoundError(f'Incomplete inference result: {summary}')
        data=read(summary)
        if not data.get('complete'): raise ValueError(f'Incomplete inference result: {summary}')
        if not data.get('empty',False): object_parts.append(data['full_mesh'])
    case=manifest['cases'][0];used=set(case['fusion_indices']+case['global_indices'])
    used.update(r['selected_view']['registered_camera_index'] for r in plan['rows'] if r.get('selected_view'))
    method=dict(name=name,room_parts=[str(room_mesh)]+object_parts,object_parts=object_parts,
                conditioning_camera_ids=sorted(used),provenance=dict(run=str(run),branch=branch,
                models=manifest['models'],inference_config=config,joint_structure_used_once=True))
    actual_camera_file=run/'cases/scene/camera_records.json'
    if actual_camera_file.exists():
        actual={int(r['index']):r for r in read(actual_camera_file)}
        method['input_cameras']=[dict(actual[i],id=f'input_{i:06d}') for i in sorted(used)]
        method['input_camera_provenance']=str(actual_camera_file)
        method['post_icp']=True
    source_file=run/'sources'/(config['scene']+'.original.json')
    if not source_file.exists():
        source_file=run/'sources'/(config['scene']+'.json')
        source=read(source_file)
        # Resolve original GT/recorded cameras, never evaluate with VGGT-refined cameras.
        if source.get('source_manifest'): source_file=Path(source['source_manifest'])
    return method,read(source_file),config


def build(args):
    if len(args.run)!=len(args.name) or len(args.run)!=len(args.branch):
        raise ValueError('Supply matching --run, --name and --branch entries in the same order')
    methods=[];configs=[];source=None
    for run,name,branch in zip(args.run,args.name,args.branch):
        method,current,config=genrecon(run,name,branch)
        if source is not None and current['scene']!=source['scene']: raise ValueError('Compare methods on one common scene')
        source=current;methods.append(method);configs.append(config)
    dataset=configs[0]['dataset']
    if args.targets:
        target_path=Path(args.targets).resolve();target=read(target_path)
        # Target files use absolute paths, making a frozen pack portable by editing a single file.
        gt=target['gt'];envelope=target['envelope'];cameras=target.get('cameras',source['camera_records'])
    elif dataset=='sage10k':
        gt=sage_gt(source,args.structure);envelope=dict(type='gt_aabb',scale=1.2)
        cameras=source['camera_records']
    else:
        raise ValueError('For ScanNet++/SCCREAM provide --targets with GT room/instances, GT boxes and observation envelope')
    if 'object_mesh' in args.scopes:
        if not args.object_mappings:
            raise ValueError('object_mesh requires --object-mappings: explicit GT instance correspondence, not inferred from detector IDs')
        mappings=read(args.object_mappings)
        if set(mappings)!=set(args.name): raise ValueError('Object mapping method names must match --name entries')
        for method in methods: method['object_meshes']=mappings[method['name']]
    used=set(str(i) for method in methods for i in method['conditioning_camera_ids'])
    cameras=[dict(c,id=str(c.get('id',c.get('index')))) for c in cameras]
    cameras=[c for c in cameras if c['id'] not in used]
    if args.views and len(cameras)>args.views:
        cameras=[cameras[i] for i in np.linspace(0,len(cameras)-1,args.views,dtype=int)]
    partial=any(c.get('max_chunks') is not None or c.get('max_objects') is not None or c.get('sample_ids') for c in configs)
    cfg=dict(scene=source['scene'],dataset=dataset,output=str(Path(args.evaluation_output).resolve()),
             coverage='partial_scene_smoke' if partial else 'full_scene',
             gt=gt,methods=methods,envelope=envelope,cameras=cameras,scopes=args.scopes,
             samples=200000,seed=19,object_bbox_scale=1.1,evaluate_2d=not args.geometry_only,
             perceptual=not args.no_perceptual,depth_range_m=[0,10],
             resolution=args.resolution or ([876,584] if dataset=='scannetpp' else [512,512]),
             protocol_extensions=['SAGE/SCCREAM use the synthetic AABB envelope only if explicitly selected.',
                                  'object_scene: both full scenes cropped to 1.1x GT OBB, retaining all content.',
                                  'object_mesh: explicit separate object meshes against isolated GT objects; 3D only.'])
    if not getattr(args,'legacy_protocol',False):
        from .observed_runner import PROTOCOL
        if any(not m.get('input_cameras') for m in methods):
            raise ValueError('Actual inference camera_records.json is required for input visibility; supply a generic config with input_cameras, or explicitly use --legacy-protocol')
        cfg['protocol']=PROTOCOL
        cfg['protocol_extensions'] += ['Rigid scene ICP shared by room and objects; GT-referenced selected-input visibility on both surfaces.',
                                      'Object scene 2D retains full-scene occlusion context.']
    write(args.config,cfg)
    print(f'{args.config}: {len(methods)} methods, {len(gt["objects"])} GT objects, {len(cameras)} held-out cameras, {cfg["coverage"]}')
