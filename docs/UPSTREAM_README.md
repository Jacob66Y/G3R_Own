<p align="center">
  <img src="pages/assets/images/g3r_logo.png" alt="G3R Logo" width="220" />
</p>

<h1 align="center">G³R: Generative 3D Reconstruction via Antithetical Spatial Prompting</h1>

<p align="center">
  <strong>Jiarui Yang</strong><sup>2,3*</sup> &nbsp;·&nbsp;
  <strong>Haoran Sun</strong><sup>2*</sup> &nbsp;·&nbsp;
  <strong>Guibiao Liao</strong><sup>4,2</sup> &nbsp;·&nbsp;
  <strong>Mochu Xiang</strong><sup>4,2</sup> &nbsp;·&nbsp;
  <strong>Shenghua Gao</strong><sup>4,2</sup> &nbsp;·&nbsp;
  <strong>Yizhou Yu</strong><sup>4,2</sup> &nbsp;·&nbsp;
  <strong>Ping Tan</strong><sup>1,2</sup> &nbsp;·&nbsp;
  <strong>Heng Li</strong><sup>1,2†</sup>
</p>

<p align="center">
  <sup>1</sup>Hong Kong University of Science and Technology &nbsp;&nbsp;
  <sup>2</sup>Shenzhen Loop Area Institute (SLAI) &nbsp;&nbsp;
  <sup>3</sup>University of Toronto &nbsp;&nbsp;
  <sup>4</sup>The University of Hong Kong
</p>

<p align="center">
  <sub>* Equal contribution &nbsp;|&nbsp; † Corresponding author</sub>
</p>

<p align="center">
  <a href="https://hkust-sail.github.io/G3R">
    <img src="https://img.shields.io/badge/🌐%20Project%20Page-G³R-314452?style=for-the-badge" alt="Project Page">
  </a>
  <a href="#citation">
    <img src="https://img.shields.io/badge/📄%20Paper-arXiv-b31b1b?style=for-the-badge" alt="Paper">
  </a>
  <a href="apps/web_demo_121/README.md">
    <img src="https://img.shields.io/badge/🧊%20Web%20Demo-Interactive%203D-6EA39B?style=for-the-badge" alt="Web Demo">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/⚖️%20License-MIT-6E90B2?style=for-the-badge" alt="License">
  </a>
</p>

<p align="center">
  <img src="pages/assets/images/teaser.png" alt="G3R Teaser" width="100%" />
</p>

<p align="center">
  <em><strong>Unified in-situ object and background reconstruction with G³R.</strong> Given unposed multi-view RGB images, positive and negative 3D bounding boxes specify what to reconstruct and what to exclude. A single shared generator produces textured, scene-aligned objects and background without input instance masks.</em>
</p>

---

## 🔥 News

- **[2026-12]** Released the unified `g3r` Python package, [TinyExp](https://github.com/HKUST-SAIL/tinyexp) experiment entrypoints, interactive [Web Demo](apps/web_demo_121/README.md), and static [Project Page](pages/index.html).
- **[2026-12]** Paper and benchmark evaluations on **SCRREAM** and **ScanNet++** released!

---

## ✨ Highlights

- **🎯 Mask-Free Compositional 3D Reconstruction**: Eliminates brittle 2D/3D instance segmentation masks by training the occupancy prediction stage of a 3D generator to jointly separate and complete targets from unsegmented scene observations.
- **➕➖ Antithetical Spatial Prompting**: Uses coarse 3D bounding boxes as **positive prompts** (target to reconstruct) and **negative prompts** (neighboring objects to exclude), enabling clean separation even in cluttered real-world scenes.
- **🧩 Unified Leave-One-Out Generation**: A single shared generator reconstructs both individual objects and the remaining background (including walls, floors, and unboxed content) **in situ** in a common scene coordinate system — no separate object-pose estimation or post-hoc alignment required.
- **📐 Multi-View & Geometric Grounding**: Combines IBRNet-style aggregated DINOv3 multi-view features with a projective TSDF and binary observation mask from VGGT depth estimates, constraining visible geometry while completing occluded regions via the generative prior.
- **⚡ Fast Distilled Inference & Flexible Granularity**: DMD2 one-step distillation with optional noise inversion achieves **16.8s** normalized SS time for 20 scene chunks + 50 objects, while supporting on-the-fly merge/split granularity control and strong robustness to box jitter.

---

## 🧠 Method Overview

<p align="center">
  <img src="pages/assets/images/pipeline.png" alt="G3R Pipeline" width="100%" />
</p>

1. **Geometry & Prompts**: Given unposed RGB images, [VGGT](https://github.com/facebookresearch/vggt) estimates camera parameters and dense depths, and an off-the-shelf 3D detector (e.g., CuTR) provides coarse 3D bounding boxes $\mathcal{B}_{\text{obj}}$ alongside overlapping background chunks $\mathcal{B}_{\text{bg}}$.
2. **Spatially Aligned Conditioning**: For each local query volume $\Omega_k$, we fuse (i) a cached global multi-view **DINOv3** feature volume, (ii) a 2-channel **TSDF + observation mask** volume, and (iii) 12-channel **antithetical box features** (8 channels for the positive box $P_k^+$ and 4 channels for the nearest negative box $P_k^-$).
3. **Unified In-Situ Generation**: Built on [TRELLIS.2](https://github.com/microsoft/TRELLIS), the shared DiT generator reconstructs each object (positive = target box, negative = all other object boxes) and the background (synchronized multi-chunk denoising with all object boxes as negatives) directly in scene coordinates.

---

## 📊 Key Results

### Object-Level Reconstruction on SCRREAM (170 instances, 32 views)

| Category | Method | Seg. Mask | CD ↓ | F@2 ↑ | NC ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| *Object-centric* | MV-SAM3D | PR / GT | 0.0356 / 0.0287 | 0.5402 / 0.5899 | 0.7163 / 0.7433 |
| *Object-centric* | WorldSculpt | PR / GT | 0.0266 / 0.0297 | 0.6233 / 0.6469 | 0.7624 / 0.7722 |
| *Object-centric* | ShapeR | PR / GT | 0.0242 / 0.0216 | 0.6526 / 0.6765 | 0.7686 / 0.7814 |
| *Object-centric* | **G³R (Ours)** | **None** | **0.0168** | **0.7387** | **0.8114** |
| *Scene-centric* | GenRecon | None | 0.0586 | 0.3088 | 0.5117 |
| *Scene-centric* | GGGS | None | 0.0270 | 0.5999 | 0.6419 |
| *Scene-centric* | VGGT | None | 0.0219 | 0.6875 | 0.7045 |
| *Scene-centric* | **G³R (Ours, assembled)** | **None** | **0.0153** | **0.7719** | **0.8316** |

### Scene-Level Reconstruction (ScanNet++ & SCRREAM)

| Dataset | Method | Depth RMSE ↓ | Depth SqRel ↓ | Normal Ang. ↓ | 3D CD ↓ | F@10 ↑ | NC ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ScanNet++** | VGGT | 0.2696 | 0.1066 | 27.32° | 0.0617 | **0.8804** | 0.7355 |
| **ScanNet++** | GGGS | 0.3202 | 0.1726 | 37.24° | 0.1006 | 0.7971 | 0.6258 |
| **ScanNet++** | GenRecon | 0.2854 | 0.1097 | 18.66° | 0.0774 | 0.7497 | 0.7501 |
| **ScanNet++** | **G³R (Ours)** | **0.2149** | **0.0907** | **15.32°** | **0.0581** | 0.8557 | **0.8219** |
| **SCRREAM** | VGGT | 0.1197 | 0.0135 | 18.38° | 0.1483 | 0.7789 | 0.6945 |
| **SCRREAM** | GGGS | 0.1270 | 0.0125 | 40.13° | 0.1511 | 0.7958 | 0.5885 |
| **SCRREAM** | GenRecon | 0.1775 | 0.0273 | 15.57° | 0.1377 | 0.6076 | 0.6493 |
| **SCRREAM** | **G³R (Ours)** | **0.1011** | **0.0077** | **10.75°** | **0.0829** | **0.8098** | **0.8012** |

---

## 🛠️ Installation

### 1. Clone & Install `g3r`

```bash
git clone https://github.com/HKUST-SAIL/G3R.git
cd G3R
python -m pip install -e '.[config,tinyexp]'
```

`import g3r` loads subpackages lazily so lightweight imports and config inspection do not initialize PyTorch or CUDA.

### 2. Package Layout (`src/g3r/`)

| Layer | Subpackages under `g3r` |
| :--- | :--- |
| **Data & preprocessing** | `g3r.preparation`, `g3r.datasets`, `g3r.data`, `g3r.conditions`, `g3r.features`, `g3r.geometry` |
| **Core 3D backbone** | `g3r.models`, `g3r.modules`, `g3r.pipelines`, `g3r.representations`, `g3r.renderers`, `g3r.utils` |
| **Training** | `g3r.trainers`, `g3r.training` |
| **Inference & evaluation** | `g3r.inference`, `g3r.evaluation`, `g3r.visualization`, `g3r.demo` |
| **Infrastructure** | `g3r.storage`, `g3r.resources`, `g3r.cli` |

---

## 🚀 Usage & Maintained Models

All preparation, training, inference, and evaluation workflows are managed via [HKUST-SAIL/tinyexp](https://github.com/HKUST-SAIL/tinyexp) scripts under [`tinyexp/`](tinyexp/README.md).

### Maintained Models

| Model | Architecture | TinyExp Script | Docs & Configs |
| :--- | :--- | :--- | :--- |
| `evaluated` | Observed9 `SS-U06` (EMA100k) + `SH-U105` (EMA800k) + texture (EMA100k) | [`evaluated_infer_exp.py`](tinyexp/evaluated_infer_exp.py) | [MODEL.md](docs/models/evaluated/MODEL.md), `configs/evaluated/` |
| `bbox14-concat-fullft` | Full-parameter `bbox12 + TSDF + observation` concat SS & shape training | [`bbox14_train_exp.py`](tinyexp/bbox14_train_exp.py) | [MODEL.md](docs/models/bbox14-concat-fullft/MODEL.md), `configs/bbox14-concat-fullft/` |
| `omega-features-fullft` | Full-parameter `bbox12` with DINO + VGGT-Omega cached features (r3/r2) | [`omega_train_exp.py`](tinyexp/omega_train_exp.py) | [MODEL.md](docs/models/omega-features-fullft/MODEL.md), `configs/omega-features-fullft/` |

### Running Experiments

```bash
# 1. Inspect resolved dataclass configs without launching workers
python tinyexp/evaluated_infer_exp.py mode=help
python tinyexp/bbox14_train_exp.py mode=help train_cfg.stage=shape
python tinyexp/omega_train_exp.py mode=help
python tinyexp/evaluated_infer_exp.py mode=help

# 2. Dry-run plan resolution
python tinyexp/evaluated_infer_exp.py mode=dry_run
python tinyexp/bbox14_train_exp.py mode=dry_run train_cfg.stage=ss
python tinyexp/omega_train_exp.py mode=dry_run train_cfg.stage=ss

# 3. Real execution (copy configs/<model>/paths.example.yaml to local_only/)
python tinyexp/evaluated_infer_exp.py mode=infer_chunk_first paths_cfg.paths_file=local_only/evaluated.paths.local.yaml
python tinyexp/bbox14_train_exp.py mode=train train_cfg.stage=ss paths_cfg.paths_file=local_only/bbox14.paths.local.yaml
python tinyexp/omega_train_exp.py mode=train train_cfg.stage=ss paths_cfg.paths_file=local_only/omega.paths.local.yaml
```

---

## 🧊 Interactive Web Demo & Project Page

- **Interactive 3D Web Demo**: The deployed FastAPI + Uvicorn + Three.js interactive 3D box editor & scene/video reconstruction viewer (port `7860`) and its Docker setup (`Dockerfile` / `compose.yaml`) are in [`apps/web_demo_121/`](apps/web_demo_121/README.md).
- **Project Page**: A standalone static project page (with video showcase, dynamic benchmark visualizations, and interactive left-right comparison sliders) is located under [`pages/`](pages/index.html) and ready for manual deployment (e.g., GitHub Pages).

---

## 🧪 Verification (Docker)

```bash
docker build -t g3r-cpu-test:2026-12-06-tinyexp -f environments/cpu-test.Dockerfile environments
docker run --rm --network none -v "$PWD":/src:ro g3r-cpu-test:2026-12-06-tinyexp
```

- Source provenance is recorded in `docs/source_manifest.json`; consolidated code hashes are verified from `src/g3r/resources/code_sha256.json` (refresh with `python tools/update_manifests.py`).

---

## 📖 Citation

If you find G³R useful in your research, please consider citing:

```bibtex
@inproceedings{yang2027g3r,
  title     = {G$^3$R: Generative 3D Reconstruction via Antithetical Spatial Prompting},
  author    = {Yang, Jiarui and Sun, Haoran and Liao, Guibiao and Xiang, Mochu and Gao, Shenghua and Yu, Yizhou and Tan, Ping and Li, Heng},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2027}
}
```

---

## 🙏 Acknowledgements

G³R builds upon the open-source 3D vision community, including [TRELLIS.2](https://github.com/microsoft/TRELLIS), [GenRecon](https://github.com/HKUST-SAIL/GenRecon), [VGGT](https://github.com/facebookresearch/vggt), [DINOv3](https://github.com/facebookresearch/dinov2), [CuTR](https://github.com/apple/ml-cubifyanything), [SAGE-10k](https://arxiv.org/abs/2601.00000), and [TinyExp](https://github.com/HKUST-SAIL/tinyexp).

## 📜 License

This project is released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party code and dependency licenses.
