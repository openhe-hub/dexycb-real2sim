# dexycb-real2sim

DexYCB RGBD 视频 → Instant Policy 训练数据离线 pipeline. 拿 RGBD 录像出
两件东西:

- **手部 7-DOF EE pose** (rotation + position + binary gripper)
- **物体点云** (target object 切出来 + depth filter, 适合做 IP scene context)

设计目标是先在 DexYCB 上 prototype, 再迁移到 lab 实采.

## Pipeline overview

```
RGBD frames + intrinsics
  ├─► hand detector       ─► 21 keypoints (3D, camera frame)
  │      (MediaPipe / HaMeR)         │
  │                                  ▼
  │                           IP three-point mapping
  │                       (index_tip, thumb_tip, wrist)
  │                                  │
  │                                  ▼
  │                           7-DOF EE pose
  │                       (quat + position + gripper)
  │
  └─► object segmenter    ─► per-frame mask
         (Grounding DINO + SAM 2)    │
                                     ▼
                              lift_mask via depth + K
                                     │
                                     ▼
                              50mm depth filter
                                     │
                                     ▼
                              FPS 1024 sample
                                     │
                                     ▼
                          IP-ready per-object pcd
```

## Modules

### `dexycb_pipeline/` — real2sim core package

| 模块 | 职责 |
|---|---|
| `loader.py` | DexYCB frame iterator: color JPEG + aligned depth PNG + GT label npz + per-camera intrinsics |
| `detection.py` | `MediaPipeDetector` (Phase 0/1) + `HaMeRDetector` (Phase 2, MP bbox + HaMeR ViT-MANO 回归) |
| `mapping.py` | 21 keypoint → 7-DOF EE pose, IP appendix I 三点法 (index_tip - thumb_tip → x; midpoint - wrist → z; y = z×x) |
| `smoothing.py` | RotationSpline 平滑旋转 + low-pass 平滑 position |
| `pipeline.py` | per-(session, camera) 编排: loader → detector → mapping → smoothing → writer |
| `writer.py` | HDF5 schema (handpose, landmarks_3d, timesteps, eval block) |
| `scripts/` | CLI: `extract_pose.py` 单 pair / `batch_extract.py` 全 batch / `calibrate_thresholds.py` 阈值校准 |

### `configs/` — pipeline 配置

- `default.yaml` — smoothing / lifting / gripper / hamer / sam2 默认参数
- `calibrated.yaml` — `calibrate_thresholds.py` 自动校准产物 (Phase 0.5)

### `tools/` — phase 实验脚本

| 子目录 | 内容 |
|---|---|
| `phase1/` | MediaPipe baseline + 单 session 可视化 + per-frame keypoint err 分析 |
| `phase1_5/` | Synthetic noise sensitivity baseline (perfect detector + per-keypoint Gaussian) |
| `phase2/` | HaMeR batch aggregator + 4 个可视化 (3way EE pose / keypoint / mesh / dist plot) + MP-vs-HaMeR 对比 |
| `phase3/` | 物体分割: `run_sam2_seg.py` (click prompt) / `run_gd_sam2_seg.py` (Grounding DINO 全自动 prompt) / `eval_sam2_vs_gt.py` (IoU + chamfer + depth filter) / 双面板可视化 + per-frame plot |
| `sbatch/` | Slurm V100 模板 (HPC 上 batch 跑 SAM 2 / GD-SAM 2) |

### `docs/dexycb_pipeline.md`

1000+ 行的设计 + 实验日志 + 13 个踩过的坑. 每个 phase 都有数据表 + 决策理由 + 文件清单.

## Setup

```bash
python3.10 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

Phase 2 (HaMeR 手部) 额外:
- HaMeR repo + checkpoints (https://github.com/geopavlakos/hamer)
- chumpy: `pip install --no-build-isolation 'chumpy @ git+https://github.com/mattloper/chumpy'`
- MANO model `MANO_LEFT.pkl` / `MANO_RIGHT.pkl` (mano.is.tue.mpg.de 注册下载)

Phase 3 (SAM 2 + Grounding DINO 物体) 额外:
- SAM 2.1 (https://github.com/facebookresearch/sam2) + `sam2.1_hiera_large.pt` 898 MB ckpt
- `transformers>=4.40` (HuggingFace, 自动拉 `IDEA-Research/grounding-dino-tiny`)

## Usage

```bash
# Phase 0/1: GT or MediaPipe baseline (single pair)
python -m dexycb_pipeline.scripts.extract_pose \
    --session 20200709-subject-01/20200709_141754 \
    --camera 836212060125 \
    --source mediapipe \
    --dex-ycb-dir /path/to/dex-ycb-data \
    --config configs/default.yaml \
    --out outputs/

# Phase 2: HaMeR (batch over a subject)
python -m dexycb_pipeline.scripts.batch_extract \
    --source hamer \
    --dex-ycb-dir /path/to/dex-ycb-data \
    --subject 20200709-subject-01 \
    --config configs/default.yaml \
    --out outputs/

# Phase 3: SAM 2 with click prompt (DexYCB GT centroid as prompt)
python tools/phase3/run_sam2_seg.py \
    --session-dir /path/to/dex-ycb-data/SUBJECT/SESSION \
    --camera CAMERA_SERIAL \
    --sam2-root /path/to/sam2 \
    --out-dir outputs/phase3/sam2/

# Phase 3: Grounding DINO + SAM 2 (zero operator interaction, lab-ready)
python tools/phase3/run_gd_sam2_seg.py \
    --session-dir /path/to/dex-ycb-data/SUBJECT/SESSION \
    --camera CAMERA_SERIAL \
    --sam2-root /path/to/sam2 \
    --out-dir outputs/phase3/gd_sam2/ \
    --gd-prompt "a box . a can . a bottle . a drill . a tool . a cup . a sponge ."

# Eval against DexYCB GT seg (with 50mm depth filter)
python tools/phase3/eval_sam2_vs_gt.py \
    --session-dir /path/to/dex-ycb-data/SUBJECT/SESSION \
    --camera CAMERA_SERIAL \
    --sam2-mask outputs/phase3/sam2/SESSION_CAMERA_sam2.npz \
    --depth-filter-mm 50

# Optional: fold an existing SAM2/GD-SAM2 mask into the main H5
python -m dexycb_pipeline.scripts.extract_pose \
    --session SUBJECT/SESSION \
    --camera CAMERA_SERIAL \
    --source gt \
    --dex-ycb-dir /path/to/dex-ycb-data \
    --config configs/default.yaml \
    --sam2-mask outputs/phase3/sam2/SESSION_CAMERA_sam2.npz \
    --out outputs/

# Tests
pytest tests/ -v
```

## Output schema

每 `(session, camera, source)` 一个 HDF5: `outputs/h5/{source}/{session_id}_{serial}_{source}.h5`.

主要字段:

| Path | Shape | 含义 |
|---|---|---|
| `landmarks_3d/L3_metric` | `[T, 21, 3]` | 21 个手部关键点 (m, camera frame) |
| `landmarks_3d/valid` | `[T, 21]` | 有效掩膜 |
| `objects/seg` | `[T, H, W]` | 可选: SAM2/GD-SAM2 per-frame label mask |
| `objects/object_ids` | `[K]` | 可选: mask/pcd 中的物体 id |
| `objects/pcd_points` | `[T, K, P, 3]` | 可选: 每帧每物体 camera-frame 点云, NaN padding |
| `objects/pcd_valid` | `[T, K, P]` | 可选: `pcd_points` 的 padding mask |
| `objects/pcd_counts` | `[T, K]` | 可选: depth filter 后、padding 前的点数 |
| `handpose/quat_xyzw` | `[T, 4]` | EE 旋转 |
| `handpose/position` | `[T, 3]` | EE 位置 (m) |
| `handpose/gripper` | `[T]` | 0/1 二值 |
| `handpose/degraded` | `[T]` | 检测降级帧标记 |
| `timesteps/valid` | `[T]` | 该帧 EE pose 可用 |
| `eval/pos_err_m`, `eval/rot_err_deg` | `[T]` | (source ≠ gt 时) 跟 GT 的逐帧误差 |

完整 schema 见 `dexycb_pipeline/writer.py` 文件头注释.

Phase 3 物体点云的 H5 schema 还在设计中, 当前 `outputs/phase3/sam2/` /
`outputs/phase3/gd_sam2/` 下是 per-(session, camera) `.npz`:

| Key | Shape | 含义 |
|---|---|---|
| `seg` | `[T, H, W]` uint8 | per-frame mask, 像素值 = ycb_id |
| `prompted_obj_ids` | `[K]` | 实际 prompt 上的 ycb_id |
| `gd_boxes` (GD only) | `[K, 4]` | Grounding DINO 输出的初始 bbox |
| `click_xy` (legacy) | `[K, 2]` | click 模式的 prompt 坐标 |

## Demo videos

`outputs/phase{0..3}/` 下存了若干 demo 视频与 plot, 见各子目录. 重点:

- `phase2/phase2_3way_h264.mp4` — GT vs MediaPipe vs HaMeR 三套 EE pose 同帧叠加
- `phase2/phase2_mesh_h264.mp4` — HaMeR 778-vertex MANO mesh 渲染叠加
- `phase3/gd_sam2/gd_sam2_vs_gt_pcd_*_h264.mp4` — Grounding DINO + SAM 2 与 GT seg 双面板对比 (LEFT mask diff, RIGHT 3D pcd)

## Documentation

详细设计 + 实验日志 + 数字 + 踩坑见 [`docs/dexycb_pipeline.md`](docs/dexycb_pipeline.md).

CoppeliaSim 点云导入见 [`docs/simulator.md`](docs/simulator.md).
