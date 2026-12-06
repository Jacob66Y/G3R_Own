"""The frozen research runtime lives entirely INSIDE the distributed image."""
import os
from pathlib import Path
BASE = Path('/mnt/afs/yangjiarui')
PROJECT = BASE/'projects/GenRecon'
ENVS = BASE/'envs/miniconda3/envs'
HERE = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('DEMO_DATA', '/data'))
MOGE = Path('/mnt/aoss/midi_single50_20261118/models/moge-3-vitg/6ef26c5a4b4148dab5ccaacdb08b72dc66380475/model.pt')
CUTR = BASE/'projects/BoxFusion/models/cutr_rgbd.pth'
SS = BASE/'models/ss64_mixed_100k_20261019/genrecon_init/denoiser_ema0.9995_step0100000.pt'
SHAPE = BASE/'models/review7_newshape_20261104/shape_archive/shape64_chunks_objects_continue_1m_20261025_r2/ckpts/denoiser_ema0.9995_step0800000.pt'
SS_CONFIG = BASE/'inference_results/scannetpp_review54_benchmark_20261102/configs/models/SS-U06.json'
SHAPE_CONFIG = Path('/mnt/aoss/scannetpp_review54_benchmark_20261104/configs/models/SH-U105.json')
