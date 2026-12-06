"""Local browser demo API. Single GPU queue; immutable reconstruction revisions."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import uuid
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from .config import DATA, HERE, ENVS, PROJECT
from .geometry import read, write, validate_boxes, refit_floor

POOL=ThreadPoolExecutor(max_workers=1,thread_name_prefix='gpu-queue')
GUARD=threading.RLock();ACTIVE={};PENDING=set()
BUSY={'queued','running'}
MAX_UPLOAD=20*1024*1024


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
    if read(path/'status.json').get('state') in BUSY:raise HTTPException(409,'This image already has a queued or running task.')


def worker(path,stage,run=None):
    env_name={'depth':'moge3','detect':'boxfusion'}.get(stage,'genrecon')
    env=os.environ.copy();env.update(PYTHONPATH=os.environ.get('PYTHONPATH',''),
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',
        GENRECON_SHARED_OUTPUT_ROOT=str(run or path),GENRECON_SPARSE_BATCH_SIZE='1',
        GENRECON_CACHE_OBJECT_CONDITIONS='1',GENRECON_CACHE_JOINT_CONDITIONS='1',
        GENRECON_LINK_SS_INPUTS='1',GENRECON_AUTOTUNE_MERGE_ONLY='1',MIDI_PERSIST_FEATURES='1')
    # Different torch/CUDA builds must resolve their own environment's libraries.
    interpreter=os.environ.get('G3R_'+env_name.upper()+'_PYTHON')
    if not interpreter:
        if env_name=='genrecon':interpreter=sys.executable
        elif os.environ.get('G3R_ENVS_ROOT'):interpreter=str(ENVS/env_name/'bin/python')
        else:raise ValueError('Configure G3R_'+env_name.upper()+'_PYTHON for '+stage)
    if not Path(interpreter).is_file():raise FileNotFoundError(interpreter)
    runtime=Path(interpreter).absolute().parent.parent
    env['PATH']=str(runtime/'bin')+':'+env.get('PATH','')
    env['LD_LIBRARY_PATH']=str(runtime/'lib')+':/usr/local/nvidia/lib64:/usr/local/cuda/lib64'
    command=[interpreter,'-m','g3r.demo.worker',stage,str(path)]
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
        if kind=='analyze':
            worker(path,'depth')
            try:worker(path,'detect')
            except Exception as error:
                scene=read(path/'scene.json');scene['detector']=dict(available=False,error=str(error));write(path/'scene.json',scene)
            status(path,state='ready',stage='edit_boxes',error=None)
        else:
            for phase in ['inputs','prepare','chunks','object_conditions','objects','shape_conditions','generate','export']:
                worker(path,phase,run)
            status(path,state='complete',stage='complete',result_run=run.name,error=None)
            write(run/'status.json',dict(state='complete'))
    except Exception as error:
        status(path,state='error',stage='failed',error=str(error))
        if run:write(run/'status.json',dict(state='error',error=str(error)))
    finally:
        with GUARD:PENDING.discard(path.name)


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

app=FastAPI(title='GenRecon single-image demo',lifespan=lifespan)

@app.exception_handler(ValueError)
async def value_error(request,error):return JSONResponse(status_code=422,content={'detail':str(error)})

@app.get('/api/health')
def health():return dict(ok=True,queued=len(PENDING),cuda_runtime='NVIDIA GPU required',version='1.0')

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

@app.get('/manifest.json')
def manifest():
    scenes=[]
    for path in sorted((DATA/'jobs').glob('*/scene.json'),key=lambda p:p.stat().st_mtime,reverse=True):
        scene=read(path);scenes.append(dict(id=path.parent.name,title=scene['title'],file=f'api/assets/{path.parent.name}/scene.json'))
    return dict(scenes=scenes)

@app.get('/api/jobs')
def jobs():return [read(p) for p in sorted((DATA/'jobs').glob('*/status.json'))]

@app.get('/api/jobs/{identity}')
def job_status(identity:str):return read(job_path(identity)/'status.json')

@app.post('/api/jobs/{identity}/analyze')
def analyze(identity:str):
    path=job_path(identity)
    with GUARD:available(path);enqueue(path,'analyze')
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
        if value.get('scene')!=read(path/'scene.json')['boxes']['scene']:raise ValueError('Boxes belong to a different image.')
        write(path/'reviewed_boxes.json',value)
        revision=f'revisions/{uuid.uuid4().hex[:12]}.json';write(path/revision,value)
    return dict(file=revision)

@app.post('/api/jobs/{identity}/floor')
async def floor(identity:str,request:Request):
    path=job_path(identity);value=await request.json()
    with GUARD:available(path);result=refit_floor(path,value.get('polygons'))
    return result

@app.post('/api/jobs/{identity}/proposals')
async def proposals(identity:str,request:Request):
    path=job_path(identity);value=await request.json();threshold=float(value.get('threshold',.4))
    if not 0<=threshold<=1:raise ValueError('Threshold must be between zero and one.')
    with GUARD:
        available(path)
        if not (path/'proposals.json').exists():raise HTTPException(404,'CuTR proposals are unavailable. Add boxes manually.')
        return dict(objects=[p for p in read(path/'proposals.json')['objects'] if p['score']>=threshold][:64])

@app.post('/api/jobs/{identity}/reconstruct')
async def reconstruct(identity:str,request:Request):
    path=job_path(identity);value=await request.json();review=value['boxes'];validate_boxes(review)
    if not review['objects'] and not value.get('include_room'):raise ValueError('Add at least one object box or enable room reconstruction.')
    with GUARD:
        available(path)
        if review.get('scene')!=read(path/'scene.json')['boxes']['scene']:raise ValueError('Boxes belong to a different image.')
        if len(PENDING)>=8:raise HTTPException(429,'GPU queue is full.')
        run=path/'runs'/uuid.uuid4().hex[:12];run.mkdir(parents=True)
        write(run/'boxes.json',review);write(path/'reviewed_boxes.json',review)
        write(run/'options.json',dict(include_room=bool(value.get('include_room')),seed=20261019,ss_steps=12,shape_steps=12,texture_steps=12))
        status(path,current_run=run.name);enqueue(path,'reconstruct',run)
    return dict(run=run.name)

@app.get('/api/assets/{identity}/{name}')
def asset(identity:str,name:str):
    if name not in {'input.png','scene.json','points.bin'}:raise HTTPException(404)
    path=job_path(identity)/name
    if not path.is_file():raise HTTPException(404)
    return FileResponse(path,headers={'Cache-Control':'no-store'})

@app.get('/api/results/{identity}/{run_id}/{name}')
def result(identity:str,run_id:str,name:str):
    if not re.fullmatch('[a-f0-9]{12}',run_id):raise HTTPException(404)
    if not (re.fullmatch('preview_[0-9]{3}.bin',name) or name in {'manifest.json','full_resolution.zip','scene_textured_full.glb','scene_plain_full.glb','scene_semantic_full.glb','scene_textured_full.ply'}):raise HTTPException(404)
    path=job_path(identity)/'runs'/run_id/'exports'/name
    if not path.is_file():raise HTTPException(404)
    return FileResponse(path,filename=name if name.endswith(('.zip','.glb','.ply')) else None)

@app.get('/api/jobs/{identity}/log')
def log(identity:str):
    path=job_path(identity);state=read(path/'status.json');run=state.get('current_run')
    file=path/'runs'/run/'worker.log' if run else path/'worker.log'
    if not file.exists():return {'log':''}
    with file.open('rb') as stream:
        stream.seek(max(0,file.stat().st_size-40000));content=stream.read().decode('utf8',errors='replace')
    return {'log':content}

app.mount('/',StaticFiles(directory=HERE/'web',html=True),name='web')
