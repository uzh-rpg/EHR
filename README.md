<p align="center">
    <h1 align="center"> High-Speed Human Reconstruction with Events and Frames </h1>
</p>
<p align="center">
    Samuel Wallace*, Roberto Pellerito*, Davide Scaramuzza<br/>
    <i>* Equal contribution</i>
</p>
<p align="center">
    <i>Robotics and Perception Group, University of Zürich</i>
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2612.20969">
    <img src="https://img.shields.io/badge/Paper-arXiv-b31b1b.svg"/>
  </a>
  <a href="https://rpg.ifi.uzh.ch/">
    <img src="https://img.shields.io/badge/Project-Page-green.svg"/>
  </a>
  <a href="https://www.youtube.com/watch?v=_KoY53eMT4A">
    <img src="https://img.shields.io/badge/Video-YouTube-red.svg"/>
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-GPLv3-blue.svg"/>
  </a>
</p>
<p align="center">
  <a href="https://www.youtube.com/watch?v=_KoY53eMT4A">
    <img src="assets/thumbnail_yt_play.png" alt="High-Speed Human Reconstruction with Events and Frames" width="800"/>
  </a>
</p>

This is the official PyTorch implementation of [**High-Speed Human Reconstruction with Events and Frames (EHR)**](https://arxiv.org/pdf/2612.20969).

## Info

This repository contains the implementation for high-speed 3D human reconstruction from sparse intensity keyframes paired with asynchronous event streams. The pipeline combines:

- **Landmark & feature tracking with events** using [ETAP](https://github.com/uzh-rpg/ETAP) (`preprocess.py`);
- **B-spline trajectory smoothing** across high-rate event slices (`spline/`);
- **3D FLAME head reconstruction** at keyframes and hidden intermediate timestamps (`run_eft_spline_tracker.py`, `EFT_tracker.py`);
- **Optional 2D/3D contrast maximization** refinement using warped event streams (`--cm-weight`, `cm_analysis/`);
- **Quantitative evaluation, baselines, and visualization scripts** (`quantitative/`, `baselines/`, `scripts/`).

<p align="center">
  <img src="assets/teaser.png" alt="EHR Overview and Qualitative Results" width="800"/>
</p>

## Installation

Create a minimal conda environment and install the required packages:

```bash
conda create -n ehr python=3.10 -y
conda activate ehr
export PYTHONNOUSERSITE=1
```

Install PyTorch matching your CUDA/CPU setup (for example, CUDA 12.1):

```bash
python -m pip install --no-cache-dir \
  torch torchvision \
  --index-url https://download.pytorch.org/whl/cu121 \
  --extra-index-url https://pypi.org/simple
```

Install the core Python dependencies:

```bash
python -m pip install -r ETAP/requirements.txt
python -m pip install \
  numpy scipy opencv-python Pillow tqdm einops timm \
  mediapipe face-alignment trimesh scikit-image kornia yacs omegaconf wandb
```

## Pretrained Models & Weights

External checkpoints and licensed parametric models are not distributed with this repository. Update the paths in `config.json` (or place the files under `./models/` and `../data/ETAP/weights/`):

| Component | Default `config.json` Path | Source |
| :--- | :--- | :--- |
| ETAP (`ETAP_v1_cvpr25.pth`) | `../data/ETAP/weights/ETAP_v1_cvpr25.pth` | [uzh-rpg/ETAP](https://github.com/uzh-rpg/ETAP) |
| FLAME 2020 (`generic_model.pkl`, `landmark_embedding.npy`, `head_template.obj`, `FLAME_albedo_from_BFM.npz`) | `./models/FLAME2020/` & `./models/` | [FLAME](https://flame.is.tue.mpg.de/) & [FLAME-Head-Tracker](https://github.com/PeizhiYan/flame-head-tracker) |
| MediaPipe Face Landmarker (`face_landmarker.task`) | `./models/face_landmarker.task` | [MediaPipe Solutions](https://developers.google.com/mediapipe/solutions/vision/face_landmarker) |
| Face Parsing (`79999_iter.pth`) & Ear Landmarker (`ear_landmarker.pth`) | `./models/` | [FLAME-Head-Tracker](https://github.com/PeizhiYan/flame-head-tracker) |

## Repository Layout

```text
config.json                   # Default model and tracker configuration
preprocess.py                 # Stage 1: ETAP event tracking and B-spline fitting
run_eft_spline_tracker.py     # Stage 2: FLAME keyframe and intermediate mesh fitting
EFT_tracker.py                # Event-based FLAME tracker implementation
tracker_base.py               # FLAME head tracker base class
ETAP/                         # Event point tracker (uzh-rpg/ETAP)
spline/                       # B-spline trajectory fitting utilities
submodules/                   # FLAME, DECA, MICA, and face parsing modules
utils/                        # Projection, loss, matting, and 2D/3D contrast maximization utilities
baselines/                    # Linear interpolation baseline
cm_analysis/                  # Contrast maximization analysis and ablation scripts
quantitative/                 # Quantitative evaluation benchmarks and metrics
scripts/                      # Rendering, baseline, and visualization helper scripts
assets/                       # Video thumbnail and teaser figure
```

## Dataset Structure

Each sequence directory passed via `--data-dir` is expected to have the following layout:

```text
<data_dir>/
  imgs/
    000000.png
    ...
  events/
    events_all.npz            # arrays: x, y, t, p
  timestamps.txt              # optional per-frame timestamps (seconds)
```

## Usage

### 1. Preprocess (ETAP Tracking & B-Splines)

Extract event-tracked facial landmark trajectories and fit B-splines:

```bash
python preprocess.py \
  --data-dir /path/to/sequence \
  --config config.json \
  --output-name output \
  --device cuda:0
```

This writes per-interval ETAP tracks to `<data_dir>/output/ETAP/` and the spline cache to `<data_dir>/output/splines/spline_cache.pkl`.

### 2. Run 3D FLAME Reconstruction

Fit FLAME meshes at sparse keyframes and reconstruct intermediate frames using the event tracks:

```bash
python run_eft_spline_tracker.py \
  --data-dir /path/to/sequence \
  --config config.json \
  --output-name output \
  --keyframe-stride 8 \
  --num-intermediates 7 \
  --device cuda:0
```

To enable optional 3D contrast maximization refinement alongside landmark supervision, pass `--cm-weight` and `--cm-mode 3d`:

```bash
python run_eft_spline_tracker.py \
  --data-dir /path/to/sequence \
  --config config.json \
  --output-name output_cm \
  --keyframe-stride 8 \
  --num-intermediates 7 \
  --cm-weight 0.5 \
  --cm-mode 3d \
  --device cuda:0
```

### 3. Visualization & Quantitative Evaluation

- Render event overlays on reconstructed meshes: `viz_events_on_mesh.py`, `create_event_on_face_viz.py`, `create_event_stream_viz.py`.
- Run quantitative comparisons and benchmarks: see `quantitative/evaluate.py`, `quantitative/compare.py`, and `quantitative/benchmark_2d_landmarks.py`.

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{wallace2026ehr,
      title={High-Speed Human Reconstruction with Events and Frames},
      author={Samuel Francis Wallace and Roberto Pellerito and Davide Scaramuzza},
      year={2026},
      eprint={2612.20969},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.20969},
}
```
