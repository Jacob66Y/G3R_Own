"""Local browser demo API. Two jobs may run; one heavy GPU stage at a time."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from http.client import HTTPConnection, HTTPException as RunnerHTTPError
import io
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import uuid
from urllib.parse import unquote
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from .config import DATA, HERE, ENVS, PROJECT
from .geometry import read, write, validate_boxes, refit_floor
from .video_clip import frame_indices, probe_video, write_selected_frames
from .video_options import BOX_FIELDS, FIELDS, ROUTES, validate_options

POOL=ThreadPoolExecutor(max_workers=2,thread_name_prefix='gpu-queue')
GUARD=threading.RLock();ACTIVE={};PENDING=set()
# Diffusion, depth, detection and export each load a GPU model. Condition files do not.
GPU_HEAVY=threading.Semaphore(1)
HEAVY_STAGES={'depth','detect','prepare','chunks','objects','generate','export'}
BUSY={'queued','running'}
MAX_UPLOAD=20*1024*1024
MAX_VIDEO_UPLOAD=250*1024*1024
VIDEO_SOCKET = Path(os.environ.get('G3R_VIDEO_SOCKET', '/run/g3r-video/runner.sock'))
VIDEO_ATTEMPT = re.compile(r'video-pipeline-([a-f0-9]{12})')


class VideoRunnerConnection(HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(10)
        self.sock.connect(str(VIDEO_SOCKET))
        self.sock.settimeout(self.timeout)


def job_path(identity):
    if not re.fullmatch('[a-f0-9]{12}',identity):raise HTTPException(404,'Unknown upload')
    path=DATA/'jobs'/identity
    if not path.is_dir():raise HTTPException(404,'Unknown upload')
    return path


def status(path, **fields):
    with GUARD:
        current=read(path/'status.json') if (path/'status.json').exists() else {}
        current.update(fields,updated_at=time.time());write(path/'status.json',current)


def available(path):
    if read(path/'status.json').get('state') in BUSY:raise HTTPException(409,'This upload already has a queued or running task.')


def analyze_video(path):
    from .video import make_video_scene

    attempt = 'video-pipeline-' + uuid.uuid4().hex[:12]
    output = path / attempt
    status(path, state='running', stage='video_pipeline', video_attempt=attempt, current_run=None)
    upload = read(path/'upload.json')
    options = validate_options(upload.get('video_options'))
    # The external video worker still uses the older option list.
    for extra in ('frame_interval', 'range_start', 'range_end'):
        options.pop(extra, None)
    payload = dict(input=str(path/'input.mp4'), output=str(output),
                   mode=upload.get('video_mode', 'full'), options=options)
    if payload['mode'] == 'detect':
        payload.update(source_job=upload['source_job'], source_attempt=upload['source_attempt'])
    connection = VideoRunnerConnection('localhost', timeout=7200)
    try:
        connection.request('POST', '/run', json.dumps(payload), {'Content-Type': 'application/json'})
        response = connection.getresponse()
        result = json.loads(response.read())
    except (OSError, RunnerHTTPError, ValueError) as error:
        raise RuntimeError(f'Video runner connection failed: {error}') from error
    finally:
        connection.close()
    if response.status != 200 or not result.get('ok'):
        raise RuntimeError(result.get('detail') or 'Video analysis failed. Open the job log for details.')
    status(path, stage='video_scene')
    pipeline = read(output/'status.json')
    manifest_path = pipeline.get('boxfusion_input_manifest')
    make_video_scene(path, output, rgbd_manifest=Path(manifest_path) if manifest_path else None, options=options)


def pipeline_progress(path, state):
    attempt = VIDEO_ATTEMPT.fullmatch(state.get('video_attempt', ''))
    if not attempt:
        return {}
    file = path/attempt.group()/'status.json'
    if not file.is_file():
        return {}
    value = read(file)
    return dict(stage=value.get('stage'),
                geometry_ready=bool(value.get('boxfusion_input_manifest')),
                stages=[{k: item[k] for k in ('stage', 'returncode', 'elapsed_seconds') if k in item}
                        for item in value.get('stages', [])])


def original_video(path):
    source = path/'source.mp4'
    return source if source.is_file() else path/'input.mp4'


def selection_for(probe, options):
    indices = frame_indices(probe, float(options.get('range_start', 0) or 0),
                            float(options.get('range_end', 0) or 0), int(options.get('frame_interval', 1) or 1))
    if len(indices) < 6:
        raise ValueError('The selected range includes fewer than 6 frames. Use a smaller interval or a longer range.')
    if len(indices) > 1800:
        raise ValueError('The selected range includes more than 1800 frames. Increase the interval or shorten the range.')
    return indices


def start_video(path, options, mode):
    """Sample the chosen time range, then queue reconstruction of this job."""
    upload = read(path/'upload.json')
    source = original_video(path)
    if not source.is_file():
        raise HTTPException(404, 'This scene has no uploaded video.')
    probe = upload.get('video_probe') or probe_video(source)
    if mode == 'full':
        indices = selection_for(probe, options)
        sampled = path/'input.sampled.mp4'
        write_selected_frames(source, sampled, probe, indices)
        sampled.replace(path/'input.mp4')
        options = dict(options, fps=12, max_frames=len(indices))
    elif not (path/'input.mp4').is_file():
        os.link(source, path/'input.mp4')
    options = validate_options(options)
    upload.update(video_options=options, video_mode=mode, video_probe=probe)
    write(path/'upload.json', upload)
    with GUARD:
        available(path)
        if len(PENDING) >= 8:
            raise HTTPException(429, 'The GPU queue is full.')
        write(path/'status.json', dict(id=path.name, state='uploaded', stage='uploaded', input_kind='video',
                                       video_options=options, video_mode=mode, video_probe=probe,
                                       parent_job=upload.get('parent_job')))
        enqueue(path, 'video')
    return dict(id=path.name, frames=options.get('max_frames'))


def new_video_job(source, upload):
    if len(PENDING) >= 8:
        raise HTTPException(429, 'The GPU queue is full.')
    identity = uuid.uuid4().hex[:12]
    path = DATA/'jobs'/identity
    path.mkdir(parents=True)
    try:
        os.link(source, path/'source.mp4')
        if upload.get('video_options'):
            os.link(source, path/'input.mp4')
        write(path/'upload.json', upload)
        write(path/'status.json', dict(id=identity, state='uploaded', stage='uploaded', input_kind='video',
                                       video_options=upload.get('video_options'),
                                       video_probe=upload.get('video_probe'),
                                       video_mode=upload.get('video_mode', 'full'),
                                       parent_job=upload.get('parent_job')))
        if upload.get('video_options'):
            enqueue(path, 'video')
    except Exception:
        if identity not in PENDING:
            shutil.rmtree(path)
        raise
    return dict(id=identity, probe=upload.get('video_probe'))


def worker(path,stage,run=None):
    heavy=stage in HEAVY_STAGES
    if heavy:GPU_HEAVY.acquire()
    try:_run_worker(path,stage,run)
    finally:
        if heavy:GPU_HEAVY.release()


def _run_worker(path,stage,run=None):
    env_name={'depth':'moge3','detect':'boxfusion'}.get(stage,'genrecon')
    env=os.environ.copy();env.update(PYTHONPATH=os.pathsep.join([str(HERE),str(PROJECT)]),
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',
        GENRECON_SHARED_OUTPUT_ROOT=str(run or path),GENRECON_SPARSE_BATCH_SIZE='1',
        GENRECON_CACHE_OBJECT_CONDITIONS='1',GENRECON_CACHE_JOINT_CONDITIONS='1',
        GENRECON_LINK_SS_INPUTS='1',GENRECON_AUTOTUNE_MERGE_ONLY='1',MIDI_PERSIST_FEATURES='1')
    # Different torch/CUDA builds must resolve their own environment's libraries.
    runtime=ENVS/env_name
    cache=DATA/'cache'/env_name;cache.mkdir(parents=True,exist_ok=True)
    env.update(XDG_CACHE_HOME=str(cache),TRITON_CACHE_DIR=str(cache/'triton'),
        TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'),CUDA_CACHE_PATH=str(cache/'cuda'),
        TORCH_EXTENSIONS_DIR=str(cache/'torch_extensions'),
        FLEX_GEMM_AUTOTUNE_CACHE_PATH=str(cache/'flex_gemm'))
    env['PATH']=str(runtime/'bin')+':'+env.get('PATH','')
    env['LD_LIBRARY_PATH']=str(runtime/'lib')+':/usr/local/nvidia/lib64:/usr/local/cuda/lib64'
    command=[str(runtime/'bin/python'),'-m','demo.worker',stage,str(path)]
    if run:command+=['--run',str(run)]
    status(path,state='running',stage=stage)
    log=(run or path)/'worker.log'
    with log.open('a') as stream:
        stream.write(f'\n--- {stage} {time.ctime()} ---\n');stream.flush()
        process=subprocess.Popen(command,cwd=PROJECT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        with GUARD:ACTIVE[path.name]=process
        try:
            code=process.wait(timeout=7200)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            raise RuntimeError(f'{stage} exceeded its two-hour limit.')
        finally:
            with GUARD:ACTIVE.pop(path.name,None)
    if code:raise RuntimeError(f'{stage} failed (exit {code}). Open the job log for details.')


def task(path, kind, run=None):
    try:
        if kind=='video':
            GPU_HEAVY.acquire()
            try:analyze_video(path)
            finally:GPU_HEAVY.release()
        elif kind=='analyze':
            worker(path,'depth')
            try:worker(path,'detect')
            except Exception as error:
                scene=read(path/'scene.json');scene['detector']=dict(available=False,error=str(error));write(path/'scene.json',scene)
        else:
            for phase in ['inputs','prepare','chunks','object_conditions','objects','shape_conditions','generate','export']:
                worker(path,phase,run)
            write(run/'status.json',dict(state='complete'))
        outcome = dict(state='complete',stage='complete',result_run=run.name) if run else dict(state='ready',stage='edit_boxes')
    except Exception as error:
        outcome = dict(state='error',stage='failed',error=str(error))
    with GUARD:
        try:
            status(path, **outcome)
            if run and outcome['state']=='error':
                write(run/'status.json',dict(state='error',error=outcome['error']))
        finally:
            PENDING.discard(path.name)


def enqueue(path, kind, run=None):
    with GUARD:
        if len(PENDING)>=8:raise HTTPException(429,'The GPU queue is full. Try again after a job finishes.')
        PENDING.add(path.name);status(path,state='queued',stage=kind,error=None)
        POOL.submit(task,path,kind,run)


@asynccontextmanager
async def lifespan(app):
    (DATA/'jobs').mkdir(parents=True,exist_ok=True)
    for path in (DATA/'jobs').glob('*/status.json'):
        if read(path).get('state') in BUSY:status(path.parent,state='error',stage='interrupted',error='Server restarted during this task. Analyze again or start a new reconstruction revision.')
    yield
    with GUARD:
        for process in ACTIVE.values():process.terminate()
    POOL.shutdown(wait=False,cancel_futures=True)

app=FastAPI(title='GenRecon demo',lifespan=lifespan)

@app.exception_handler(ValueError)
async def value_error(request,error):return JSONResponse(status_code=422,content={'detail':str(error)})

@app.get('/api/health')
def health():
    return dict(ok=True,queued=len(PENDING),cuda_runtime='NVIDIA GPU required',version='1.2',
                video_input=VIDEO_SOCKET.is_socket(),max_video_upload_bytes=MAX_VIDEO_UPLOAD)

@app.get('/api/video/options')
def video_options():
    return dict(routes=ROUTES, fields=FIELDS, boxfusion=BOX_FIELDS, defaults=validate_options())

@app.post('/api/upload')
async def upload(request:Request):
    content=bytearray()
    async for chunk in request.stream():
        content.extend(chunk)
        if len(content)>MAX_UPLOAD:raise HTTPException(413,'Images must be 20 MB or smaller.')
    try:
        image=Image.open(io.BytesIO(content));image.verify()
        image=ImageOps.exif_transpose(Image.open(io.BytesIO(content))).convert('RGB')
        if min(image.size)<64 or image.width*image.height>50_000_000:raise ValueError('Use an image at least 64 pixels per side and at most 50 megapixels.')
        image.thumbnail((1536,1536),Image.Resampling.LANCZOS)
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError):raise HTTPException(422,'Cannot decode this image.')
    with GUARD:
        if len(PENDING)>=8:raise HTTPException(429,'The GPU queue is full.')
        identity=uuid.uuid4().hex[:12];path=DATA/'jobs'/identity;path.mkdir(parents=True)
        image.save(path/'input.png');write(path/'upload.json',dict(name=request.headers.get('x-file-name','Uploaded image')[:160],size=image.size))
        write(path/'status.json',dict(id=identity,state='uploaded',stage='uploaded'))
        enqueue(path,'analyze')
    return dict(id=identity)

@app.post('/api/upload/video')
async def upload_video(request: Request):
    if not VIDEO_SOCKET.is_socket():
        raise HTTPException(503, 'Video processing is unavailable.')
    DATA.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=DATA, prefix='.video-upload-', suffix='.mp4', delete=False) as video:
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_VIDEO_UPLOAD:
                raise HTTPException(413, 'Videos must be 250 MB or smaller.')
            video.write(chunk)
        if not size:
            raise HTTPException(422, 'Upload a video file.')
        video.flush()
        stored = Path(video.name)
    try:
        probe = await asyncio.to_thread(probe_video, stored)
        with GUARD:
            if len(PENDING) >= 8:
                raise HTTPException(429, 'The GPU queue is full.')
            identity = uuid.uuid4().hex[:12]
            path = DATA/'jobs'/identity
            path.mkdir(parents=True)
            os.link(stored, path/'source.mp4')
            upload = dict(name=request.headers.get('x-file-name', 'Uploaded video')[:160], size=size,
                          input_kind='video', video_probe=probe)
            write(path/'upload.json', upload)
            write(path/'status.json', dict(id=identity, state='ready', stage='choose_sampling', input_kind='video',
                                           video_probe=probe))
    finally:
        stored.unlink(missing_ok=True)
    return dict(id=identity, probe=probe)

@app.get('/manifest.json')
def manifest():
    scenes=[]
    for path in sorted((DATA/'jobs').glob('*/scene.json'),key=lambda p:p.stat().st_mtime,reverse=True):
        scene=read(path)
        route=scene.get('options', {}).get('route')
        scenes.append(dict(id=path.parent.name,title=scene['title'],route=ROUTES.get(route),
                           file=f'api/assets/{path.parent.name}/scene.json'))
    return dict(scenes=scenes)

@app.get('/api/jobs')
def jobs():return [read(p) for p in sorted((DATA/'jobs').glob('*/status.json'))]

@app.get('/api/jobs/{identity}')
def job_status(identity:str):
    path = job_path(identity)
    state = read(path/'status.json')
    if state.get('input_kind') == 'video':
        state['pipeline'] = pipeline_progress(path, state)
    return state

@app.post('/api/jobs/{identity}/video')
async def rerun_video(identity: str, request: Request):
    path = job_path(identity)
    if not VIDEO_SOCKET.is_socket():
        raise HTTPException(503, 'Video processing is unavailable.')
    payload = await request.json()
    if not isinstance(payload, dict):
        raise ValueError('Expected a video reconstruction request.')
    mode = payload.get('mode', 'full')
    if mode not in ('full', 'detect'):
        raise ValueError('Select full reconstruction or BoxFusion.')
    if mode == 'full' and read(path/'status.json').get('stage') == 'choose_sampling':
        return await asyncio.to_thread(start_video, path, payload.get('options', {}), mode)
    if not original_video(path).is_file():
        raise HTTPException(404, 'This scene has no uploaded video.')
    upload = read(path/'upload.json')
    settings = payload.get('options', {})
    source_params = {}
    if mode == 'detect':
        state = read(path/'status.json')
        attempt = VIDEO_ATTEMPT.fullmatch(state.get('video_attempt', ''))
        # A detector-only revision keeps referencing the original registered RGB-D.
        if upload.get('video_mode') == 'detect':
            parent = job_path(upload['source_job'])
            attempt = VIDEO_ATTEMPT.fullmatch('video-pipeline-' + upload['source_attempt'])
        else:
            parent = path
        if not attempt or not pipeline_progress(parent, {'video_attempt': attempt.group()}).get('geometry_ready'):
            raise HTTPException(409, 'This video has no registered poses and depth yet.')
        if not isinstance(settings, dict):
            raise ValueError('Reconstruction options must be a JSON object.')
        settings = {**validate_options(upload.get('video_options')), 'boxfusion': settings.get('boxfusion', {})}
        source_params = dict(source_job=parent.name, source_attempt=attempt[1])
        options = validate_options(settings)
        with GUARD:
            return new_video_job(original_video(path), dict(name=upload['name'], size=upload['size'], input_kind='video',
                                              video_mode=mode, parent_job=identity, video_options=options,
                                              video_probe=upload.get('video_probe'), **source_params))
    with GUARD:
        created = new_video_job(original_video(path), dict(name=upload['name'], size=upload['size'], input_kind='video',
                                          video_mode=mode, parent_job=identity, video_probe=upload.get('video_probe')))
    return await asyncio.to_thread(start_video, job_path(created['id']), settings, mode)

@app.post('/api/jobs/{identity}/analyze')
def analyze(identity:str):
    path=job_path(identity)
    with GUARD:
        available(path)
        is_video = read(path/'upload.json').get('input_kind') == 'video'
        if is_video and (path/'scene.json').is_file():
            raise HTTPException(409, 'This video already has point cloud and boxes. Start a new reconstruction revision.')
        enqueue(path,'video' if is_video else 'analyze')
    return dict(queued=True)

@app.get('/api/boxes/{identity}')
def boxes(identity:str):
    path=job_path(identity)
    if (path/'reviewed_boxes.json').exists():return read(path/'reviewed_boxes.json')
    if (path/'scene.json').exists():return read(path/'scene.json')['boxes']
    raise HTTPException(404,'Depth has not finished yet.')

@app.post('/api/boxes/{identity}')
async def save_boxes(identity:str,request:Request):
    path=job_path(identity);value=await request.json();validate_boxes(value)
    with GUARD:
        available(path)
        if value.get('scene')!=read(path/'scene.json')['boxes']['scene']:raise ValueError('Boxes belong to a different scene.')
        write(path/'reviewed_boxes.json',value)
        revision=f'revisions/{uuid.uuid4().hex[:12]}.json';write(path/revision,value)
    return dict(file=revision)

@app.post('/api/jobs/{identity}/floor')
async def floor(identity:str,request:Request):
    path=job_path(identity);value=await request.json()
    with GUARD:
        available(path)
        scene = read(path/'scene.json')
        if scene.get('input_kind') == 'video':
            from .video import refit_video_floor

            index = value.get('view_index', scene.get('primary_view_index', 0))
            if type(index) is not int or not 0 <= index < len(scene['views']):
                raise ValueError('Select a video keyframe.')
            return refit_video_floor(path, value.get('polygons'), index)
        result=refit_floor(path,value.get('polygons'))
    return result

@app.post('/api/jobs/{identity}/proposals')
async def proposals(identity:str,request:Request):
    path=job_path(identity);value=await request.json();threshold=float(value.get('threshold',.4))
    if not 0<=threshold<=1:raise ValueError('Threshold must be between zero and one.')
    with GUARD:
        available(path)
        if not (path/'proposals.json').exists():raise HTTPException(404,'Box proposals are unavailable. Add boxes manually.')
        return dict(objects=[p for p in read(path/'proposals.json')['objects'] if p['score']>=threshold][:64])

@app.post('/api/jobs/{identity}/reconstruct')
async def reconstruct(identity:str,request:Request):
    path=job_path(identity);value=await request.json();review=value['boxes'];validate_boxes(review)
    if not review['objects'] and not value.get('include_room'):raise ValueError('Add at least one object box or enable room reconstruction.')
    with GUARD:
        available(path)
        if not (path/'scene.json').is_file():
            raise HTTPException(409, 'Wait for the point cloud and box proposals before reconstructing.')
        scene=read(path/'scene.json')
        if review.get('scene')!=scene['boxes']['scene']:raise ValueError('Boxes belong to a different scene.')
        if len(PENDING)>=8:raise HTTPException(429,'GPU queue is full.')
        run=path/'runs'/uuid.uuid4().hex[:12];run.mkdir(parents=True)
        write(run/'boxes.json',review);write(run/'scene_snapshot.json',scene);write(path/'reviewed_boxes.json',review)
        if scene.get('input_kind') == 'video':
            shutil.copyfile(path/'video_views.json', run/'video_views.json')
        write(run/'options.json',dict(include_room=bool(value.get('include_room')),seed=20261019,ss_steps=12,shape_steps=12,texture_steps=12))
        status(path,current_run=run.name);enqueue(path,'reconstruct',run)
    return dict(run=run.name)

@app.get('/api/assets/{identity}/frames/{index}.png')
def video_frame(identity: str, index: int):
    path = job_path(identity) / 'frames' / f'{index}.png'
    if index < 0 or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)

@app.get('/api/assets/{identity}/depth/{index}.{extension}')
def video_depth(identity: str, index: int, extension: str):
    job = job_path(identity)
    if index < 0 or extension not in ('png', 'npy') or not (job/'video_views.json').is_file():
        raise HTTPException(404)
    if extension == 'png':
        path = job/'depth'/f'{index}.png'
    else:
        cameras = read(job/'video_views.json')['camera_records']
        if index >= len(cameras):
            raise HTTPException(404)
        path = Path(cameras[index]['depth']).resolve()
        if not path.is_relative_to((DATA/'jobs').resolve()) or path.suffix != '.npy':
            raise HTTPException(404)
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, filename=f'depth-{index}.npy' if extension == 'npy' else None)

@app.get('/api/assets/{identity}/point-cloud.ply')
def video_cloud(identity: str):
    job = job_path(identity)
    attempt = read(job/'status.json').get('video_attempt', '')
    if not re.fullmatch(r'video-pipeline-[a-f0-9]{12}', attempt) or not (job/'scene.json').is_file():
        raise HTTPException(404)
    path = job / attempt / 'predicted_cloud.ply'
    if not path.is_file():
        raise HTTPException(404)
    route = read(job/'status.json').get('video_options', {}).get('route', 'glob3r_refine')
    name = 'colmap-da3-point-cloud.ply' if route == 'colmap_da3' else 'glob3r-point-cloud.ply'
    return FileResponse(path, filename=name)

@app.get('/api/assets/{identity}/cameras.json')
def video_cameras(identity: str):
    job = job_path(identity)
    if not (job/'video_views.json').is_file():
        raise HTTPException(404)
    scene = read(job/'scene.json')
    records = []
    for view in scene['views']:
        camera = view['camera']
        records.append(dict(index=view['index'], source_index=view['source_index'],
                            timestamp_seconds=view.get('timestamp_seconds'), width=view['width'], height=view['height'],
                            camera_to_world=camera['camera_to_world'],
                            intrinsics_rgb_pixels=camera['intrinsics_rgb_pixels']))
    return JSONResponse(dict(coordinate_frame=scene['coordinate_frame'], pixel_convention='boundary', views=records),
                        headers={'Content-Disposition': 'attachment; filename="cameras.json"'})

@app.get('/api/assets/{identity}/{name}')
def asset(identity:str,name:str):
    if name not in {'input.png','scene.json','points.bin'}:raise HTTPException(404)
    path=job_path(identity)/name
    if not path.is_file():raise HTTPException(404)
    return FileResponse(path,headers={'Cache-Control':'no-store'})

@app.get('/api/results/{identity}/{run_id}/{name}')
def result(identity:str,run_id:str,name:str):
    if not re.fullmatch('[a-f0-9]{12}',run_id):raise HTTPException(404)
    if not (re.fullmatch('preview_[0-9]{3}.bin',name) or re.fullmatch(r'[A-Za-z0-9_.-]+_pbr\.glb',name) or name in {'manifest.json','full_resolution.zip','scene_textured_full.glb','scene_plain_full.glb','scene_semantic_full.glb','scene_textured_full.ply'}):raise HTTPException(404)
    path=job_path(identity)/'runs'/run_id/'exports'/name
    if not path.is_file():raise HTTPException(404)
    return FileResponse(path,filename=name if name.endswith(('.zip','.glb','.ply')) else None)

@app.get('/api/jobs/{identity}/log')
def log(identity:str):
    path=job_path(identity);state=read(path/'status.json');run=state.get('current_run')
    if run:
        file = path/'runs'/run/'worker.log'
    elif state.get('video_attempt'):
        file = path/state['video_attempt']/'worker.log'
    else:
        file = path/'worker.log'
    if not file.exists():return {'log':''}
    with file.open('rb') as stream:
        stream.seek(max(0,file.stat().st_size-40000));content=stream.read().decode('utf8',errors='replace')
    return {'log':content}

app.mount('/',StaticFiles(directory=HERE/'web',html=True),name='web')
