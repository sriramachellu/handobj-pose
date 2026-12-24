# Hand-Object 6D Pose Estimation for AR & Robotic Grasping

A production-grade vision system that jointly estimates **hand pose** (21 3D joints) and **object 6D pose** (position + orientation) from RGB-D images, with grasp analysis, CUDA-accelerated point cloud processing, and real-time tracking. Built for Apple Vision Pro/ARKit spatial computing and Japanese robotics (Fanuc, Toyota, Honda) applications.

## Architecture

```
RGB-D Frame
    │
    ├──────────────────────┐
    ▼                      ▼
┌──────────────────┐  ┌──────────────────────┐
│  Hand Detection  │  │  Object Detection    │
│  (MediaPipe)     │  │  (YOLOv8 / Mask RCNN)│
│  21 keypoints    │  │  Instance masks       │
└────────┬─────────┘  └──────────┬───────────┘
         │                       │
         ▼                       ▼
┌──────────────────┐  ┌──────────────────────┐
│  Hand 3D Pose    │  │  Object 6D Pose      │
│  Depth Lifting   │  │  FoundationPose /    │
│  + Bone Refine   │  │  CosyPose / MegaPose │
└────────┬─────────┘  └──────────┬───────────┘
         │                       │
         │    ┌──────────────────┘
         │    ▼
         │  ┌──────────────────────┐
         │  │  ICP Refinement      │
         │  │  Multi-scale P2Plane │
         │  └──────────┬───────────┘
         │             │
         ▼             ▼
┌──────────────────────────────┐
│  Grasp Analysis              │
│  Contact detection + type    │
│  Force closure + quality     │
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│  Kalman Tracking             │
│  SE(3) state + Hungarian     │
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│  Visualization + Evaluation  │
│  Skeleton + 3D bbox + grasp  │
│  MPJPE / ADD-S / PCK         │
└──────────────────────────────┘
```

## Features

- **Hand Detection**: MediaPipe Hands with 21 joint keypoints, per-finger skeleton rendering, handedness classification
- **Hand 3D Pose**: Depth-based 2D→3D lifting with bone-length anatomical constraints and neural MLP refinement
- **Grasp Analysis**: 5 grasp types (power, precision, pinch, lateral, tripod), contact detection, force closure verification, quality scoring
- **Multi-backend Object Detection**: YOLOv8 instance segmentation and Mask R-CNN
- **Three Pose Estimators**: FoundationPose (render-and-compare), CosyPose (coarse-to-fine with 6D rotation), MegaPose (multi-hypothesis Fibonacci sampling)
- **CUDA Acceleration**: Custom C++ CUDA kernels for depth backprojection, bilateral filtering, nearest-neighbor search, normal estimation, voxel hashing — all with CPU fallbacks
- **Multi-scale ICP**: Point-to-point, point-to-plane, colored, and multi-scale registration via Open3D
- **6D Kalman Tracking**: Extended Kalman Filter over SE(3) with quaternion state and Hungarian data association
- **DexYCB Dataset**: Full loader for 1000 sequences of hand-object interaction with 21 YCB objects
- **Comprehensive Evaluation**: Hand metrics (MPJPE, PA-MPJPE, PCK, AUC) + Object metrics (ADD, ADD-S, rotation/translation error)
- **Docker + NVIDIA GPU**: Containerized pipeline with GPU pass-through

## Project Structure

```
├── configs/
│   └── default.yaml              # Complete pipeline configuration
├── src/
│   ├── detection/
│   │   ├── detector.py           # Base detector class
│   │   ├── yolov8_detector.py    # YOLOv8 instance segmentation
│   │   ├── mask_rcnn_detector.py # Mask R-CNN detector
│   │   └── hand_detector.py      # MediaPipe hand detector (21 joints)
│   ├── pose/
│   │   ├── pose_estimator.py     # Base pose estimator
│   │   ├── foundation_pose.py    # FoundationPose estimator
│   │   ├── cosypose.py           # CosyPose estimator
│   │   ├── megapose.py           # MegaPose estimator
│   │   ├── hand_pose.py          # Hand 3D pose (depth lifting + refinement)
│   │   └── grasp_analyzer.py     # Grasp type classification + analysis
│   ├── refinement/
│   │   └── icp_refiner.py        # ICP alignment (4 variants)
│   ├── cuda/
│   │   ├── kernels/              # CUDA C++ source (.cu)
│   │   └── cuda_ops.py           # Python wrapper with CPU fallbacks
│   ├── tracking/
│   │   └── kalman_tracker.py     # EKF tracker + Hungarian matching
│   ├── data/
│   │   ├── dexycb.py             # DexYCB dataset loader
│   │   ├── ycb_video.py          # YCB-Video dataset loader
│   │   ├── linemod.py            # LINEMOD dataset loader
│   │   └── bop.py                # BOP Challenge format loader
│   ├── visualization/
│   │   └── visualizer.py         # Hand skeleton + object pose + grasp overlay
│   ├── evaluation/
│   │   └── metrics.py            # Hand (MPJPE/PCK) + Object (ADD/ADD-S) metrics
│   └── pipeline.py               # 8-stage end-to-end orchestration
├── scripts/
│   ├── demo.py                   # Synthetic scene demo
│   ├── inference.py              # Run on real images
│   ├── evaluate.py               # Dataset evaluation
│   └── benchmark.py              # FPS/latency profiling
├── tests/                        # 32 unit tests
├── Dockerfile                    # NVIDIA CUDA 12.2 container
├── docker-compose.yml            # GPU-enabled services
├── pyproject.toml                # Package config (handobj-pose)
└── requirements.txt              # Python dependencies
```

## Quick Start

### Installation

```bash
git clone https://github.com/sriramachellu/handobj-pose.git
cd handobj-pose
pip install -e ".[dev]"

# Optional: run the CUDA kernels (needs an NVIDIA GPU)
pip install -e ".[dev,gpu]"
```

### Requirements

- Python 3.10+
- PyTorch 2.1+ with CUDA support
- Open3D 0.18+
- MediaPipe 0.10.9+
- NVIDIA GPU with CUDA 12.x (optional, CPU fallbacks available)

### Demo

```bash
# Run synthetic demo (no dataset required)
python -m scripts.demo

# Inference on real images
hopose-infer --rgb image.png --depth depth.png --config configs/default.yaml

# Evaluate on DexYCB
hopose-eval --dataset dexycb --data-root data/dexycb --output results/

# Benchmark FPS
hopose-bench --num-frames 500 --output results/benchmark.json
```

### Docker

```bash
docker compose build pose-estimator
docker compose run pose-estimator --rgb /app/data/rgb.png --depth /app/data/depth.png
```

## Pipeline Stages

| # | Stage | Module | Output |
|---|-------|--------|--------|
| 1 | Hand Detection | MediaPipe Hands | 21 keypoints (2D), handedness, confidence |
| 2 | Object Detection | YOLOv8 / Mask R-CNN | Bounding boxes, masks, class labels |
| 3 | Hand 3D Pose | Depth lifting + bone refinement + MLP | 21 joints (3D), bone lengths, finger curls |
| 4 | Object 6D Pose | FoundationPose / CosyPose / MegaPose | 3×3 rotation + 3D translation per object |
| 5 | ICP Refinement | Multi-scale point-to-plane ICP | Refined 6D poses |
| 6 | Grasp Analysis | Contact detection + classifier | Grasp type, quality, force closure |
| 7 | Tracking | Extended Kalman Filter + Hungarian | Consistent track IDs across frames |
| 8 | Visualization | OpenCV overlays | Skeleton, 3D bbox, grasp annotations |

## Grasp Types

| Type | Description | Detection Rule |
|------|-------------|----------------|
| **Power** | Full hand wrap (water bottle) | Palm + ≥8 finger contacts |
| **Precision** | Fingertips only (pen) | Fingertip contacts, no palm |
| **Pinch** | Thumb + index (coin) | Only thumb tip + index tip |
| **Lateral** | Thumb vs. index side (key) | Thumb tip + index side joints |
| **Tripod** | Thumb + index + middle (ball) | Three fingertip contacts |

## Evaluation Metrics

### Hand Pose

| Metric | Description |
|--------|-------------|
| **MPJPE** | Mean per-joint position error (mm) |
| **PA-MPJPE** | Procrustes-aligned MPJPE (shape accuracy) |
| **PCK@τ** | % of joints within threshold τ |
| **AUC** | Area under the PCK curve |

### Object Pose

| Metric | Description |
|--------|-------------|
| **ADD** | Average model point distance (asymmetric objects) |
| **ADD-S** | Average closest point distance (symmetric objects) |
| **Rotation Error** | Geodesic rotation distance (degrees) |
| **Translation Error** | Euclidean position error (meters) |

## CUDA Kernels

Custom CUDA C++ kernels in `src/cuda/kernels/`:

- `depth_to_pointcloud_kernel` — parallel depth backprojection (1 thread/pixel)
- `bilateral_filter_depth_kernel` — edge-preserving depth denoising
- `nearest_neighbor_kernel` — brute-force NN for ICP correspondences
- `estimate_normals_kernel` — surface normal estimation
- `voxel_hash_kernel` — hash-based voxel downsampling
- `transform_points_kernel` — rigid body point cloud transformation

All kernels include NumPy/SciPy/OpenCV CPU fallbacks when CuPy is unavailable.

## Datasets

| Dataset | Objects | Sequences | Use |
|---------|---------|-----------|-----|
| [DexYCB](https://dex-ycb.github.io/) | 21 YCB | 1,000 | Hand-object interaction |
| [YCB-Video](https://rse-lab.cs.washington.edu/projects/posecnn/) | 21 | 133K frames | Object pose benchmark |
| [LINEMOD](https://bop.felk.cvut.cz/datasets/) | 15 | ~18K | Single object pose |
| [BOP Challenge](https://bop.felk.cvut.cz/) | Varies | Varies | Standardized benchmark |

## Tech Stack

- **Deep Learning**: PyTorch, torchvision, Ultralytics YOLOv8
- **Hand Tracking**: Google MediaPipe Hands
- **3D Processing**: Open3D, trimesh, NumPy, SciPy
- **GPU Acceleration**: NVIDIA CUDA C++, CuPy, ONNX Runtime
- **Computer Vision**: OpenCV, scikit-learn
- **Deployment**: Docker, NVIDIA Container Toolkit

## Testing

```bash
pytest tests/ -v                              # 32 tests
pytest tests/ -v --cov=src --cov-report=html  # with coverage
```

## Target Applications

- **Apple Vision Pro / ARKit** — Spatial hand tracking for AR object manipulation
- **Toyota / Honda** — Autonomous driving 3D perception and LiDAR processing
- **Fanuc / SoftBank Robotics** — Industrial pick-and-place with grasp planning
- **Sony PlayStation VR** — Real-time hand + controller tracking

## License

MIT
