# dexycb_pipeline — DexYCB RGBD → 7-DOF gripper trajectory 离线 pipeline

把 DexYCB（公开 RGBD hand-object 数据集）每帧的手部姿态提取成机器人末端
执行器的 7-DOF pose `[x, y, z, qx, qy, qz, qw, gripper]`，**离线 batch 处理**，
为后续在 NYU lab 录自己的数据 + 训 [Instant Policy](../../agent/tiago/docs/paper/instant_policy_2411.12633.pdf)
做完整 pipeline 的预先调试。

仓库根（远程）：`nyu-127:~/zhewen/robo/dexycb_pipeline/`
设计 plan：`~/.claude/plans/plan-misty-bird.md`

## TL;DR

```bash
ssh nyu-127
cd ~/zhewen/robo/dexycb_pipeline

# Phase 0: GT 路径 (用 DexYCB 自带 joint_3d 当"完美 detector")
.venv/bin/python -m dexycb_pipeline.scripts.extract_pose \
    --session 20200709-subject-01/20200709_141754 \
    --camera 836212060125 \
    --source gt \
    --config configs/default.yaml --override configs/calibrated.yaml \
    --out outputs/

# Phase 1: MediaPipe + RGBD lifting + smoothing + eval
.venv/bin/python -m dexycb_pipeline.scripts.extract_pose \
    --session 20200709-subject-01/20200709_141754 \
    --camera 836212060125 \
    --source mediapipe \
    --config configs/default.yaml --override configs/calibrated.yaml \
    --out outputs/

# Phase 2: HaMeR (MP bbox + transformer 3D regression, 跳 depth lifting)
.venv/bin/python -m dexycb_pipeline.scripts.extract_pose \
    --session 20200709-subject-01/20200709_141754 \
    --camera 836212060125 \
    --source hamer \
    --config configs/default.yaml --override configs/calibrated.yaml \
    --out outputs/

# 单测
.venv/bin/python -m pytest tests/ -v
```

## 设计取向

跟 `agent/tiago/hand_teleop_ui` (实时 webcam teleop) **不同 surface**：

| 维度 | tiago teleop | dexycb_pipeline |
|---|---|---|
| 时间 | 30Hz 实时 | 离线 batch |
| 视野 | 只能用过去 (causal) | 全序列可见 (bidirectional) |
| 平滑滤波 | OneEuroFilter (per-axis) | `scipy.signal.savgol_filter` |
| 旋转平滑 | per-frame `quat_slerp(prev, curr, α)` | `scipy.spatial.transform.RotationSpline` |
| degraded 帧 | carry-over 上一帧 R | mark + interpolate |
| gripper | 实时 hysteresis (4.5/6.0) | batch `medfilt + min_segment_len` |
| 输出 | WebSocket JSON @ 30Hz | HDF5 (one per session×camera×source) |

**只有几何映射跟 teleop 共享**（IP 论文 appendix I 三点法 + pinch ratio 公式），
其他全部因为离线条件重新设计。详见 `feedback_offline_vs_teleop.md` 这条
memory 的对照分析。

## 架构

```
┌──────────────────────────────────────────────────────────────────────┐
│ DexYCB data (本地无 toolkit 依赖, 自己 walk file 系统)               │
│   {SUBJECT}/{SESSION}/{CAMERA_SERIAL}/                                │
│     color_NNNNNN.jpg                                                   │
│     aligned_depth_to_color_NNNNNN.png      (uint16 mm, 18% 空洞)      │
│     labels_NNNNNN.npz                       (joint_3d/2d, pose_m,     │
│                                              pose_y, seg)             │
│   meta.yml + pose.npz                       (session-level)           │
│   calibration/intrinsics/{SERIAL}_640x480.yml                          │
│                                                                       │
│   loader.iter_frames(session_dir, serial) → Frame  (含 K_color, GT)   │
└──────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Detection                                                             │
│   - from_labels_npz(frame)        → DetectorOutput   (Phase 0)        │
│       L3 = labels.joint_3d (camera frame, meters, MANO 顺序)          │
│       per_kpt_valid = (L3 != [-1,-1,-1])  (DexYCB 用 -1 标 missing)   │
│                                                                       │
│   - MediaPipeAndLift(frame)       → DetectorOutput   (Phase 1)        │
│       cv2.imread(rgb) → mp.Hands.process()                            │
│       21 (u,v) → lift_uv_to_camera                                    │
│                                                                       │
│   - lift_uv_to_camera(u,v,depth_mm,seg,K,hand_label=255,nbhd=2)       │
│       5x5 邻域 hand-class depth 中值; <3 hand 像素时退化"任何>0 depth"│
│       使用 color intrinsics (depth 已 align 到 color frame)           │
└──────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Mapping (vendored from agent/tiago/hand_teleop_ui/server.py:209-289)  │
│   compute_ip_detect_R(L3) → R, degraded                                │
│       gripper_x = (L3[8] - L3[4]) / ‖·‖                  (jaws 开合)  │
│       z_raw    = (L3[4]+L3[8])/2 - L3[0]                 (palm→pinch) │
│       gripper_z = z_raw 减去其在 gripper_x 上的投影 → 归一            │
│       gripper_y = z × x                                                │
│       degraded = ‖z_proj‖/‖z_raw‖ < 0.30   (palm-axis ‖ thumb-index)  │
│                                                                       │
│   compute_pinch_ratio(L3) = ‖L3[4]-L3[8]‖ / ‖L3[12]-L3[16]‖           │
│       depth-invariant: 分子分母都是相邻指尖距离, perspective         │
│       foreshortening 抵消, 不依赖 camera distance.                    │
│                                                                       │
│   compute_position(L3) = (L3[4] + L3[8]) / 2     (pinch midpoint)     │
│                                                                       │
│   chirality_flip_if_left(R, mano_side):                                │
│       左手时翻 X + Z 轴 (det=+1 保持), 让 jaws-open 方向跟右手一致   │
└──────────────────────────────────────────────────────────────────────┘
        │
        ▼  (smoothing.enabled=true 时, Phase 1 默认 on)
┌──────────────────────────────────────────────────────────────────────┐
│ Smoothing (offline-only, bidirectional)                               │
│   smooth_positions:  CubicSpline gap-fill (interior invalid)          │
│                      + savgol_filter (window=15, polyorder=3)         │
│                      边界外 invalid 帧 → NaN (避免 detector 脏数据)    │
│   smooth_rotations:  RotationSpline (knots = valid 帧 stride=3 抽稀)   │
│                      自动处理 ±180° antipodal 跳变, 单位范数构造保证  │
│                      边界外 → identity 占位                           │
│   postproc_gripper:  np.interp 填补 invalid → medfilt(5)              │
│                      → threshold 在 mid = (thr_close+thr_open)/2      │
│                      → 短于 min_segment_len=10 帧的 binary run 丢弃   │
└──────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Eval (only when source=mediapipe AND paired GT H5 exists)             │
│   eval_run(mp, gt) → (pos_err_m[N], rot_err_deg[N])                   │
│       pos_err = ‖pos_mp - pos_gt‖ per frame                           │
│       rot_err = (R_mp * R_gt^-1).magnitude() per frame                │
│       valid_pair = mp.valid AND gt.valid; 否则 NaN                    │
└──────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│ Writer  →  outputs/h5/{source}/{session_id}_{serial}_{source}.h5      │
│   schema 见 dexycb_pipeline/writer.py 文件头注释                      │
│   /handpose 同时存 quat_xyzw (主) 和 quat_wxyz (副) 两份, 方便不同     │
│   下游消费                                                             │
└──────────────────────────────────────────────────────────────────────┘
```

## 关键设计决策

| 选择 | 原因 |
|---|---|
| **不依赖 dex-ycb-toolkit** | toolkit 的 `get_dataset()` 只支持 s0/s1/s2/s3 split, 没法干净过滤 (session, camera). 文件结构本身简单, 自己读 ~60 行 loader |
| **用 color intrinsics 反投 aligned_depth** | DexYCB 的 `aligned_depth_to_color_*.png` 已经 warp 到 color frame, 必须配 color K. 用 depth K 会有 5-10mm 系统偏差 |
| **`yaml.full_load` 读 intrinsics** | DexYCB 标定文件用 `!!python/tuple`, `safe_load` 不接受. meta.yml 没这个标签, 仍用 `safe_load` |
| **`scipy.spatial.transform.RotationSpline`, 不自己 log-SO(3)+savgol** | 自动处理 ±180° antipodal, 单位范数靠构造保证, 单一 library call. 跟 Plan agent 推荐一致 |
| **内部 quaternion 用 xyzw (scipy 原生)** | 免胶水代码; H5 同时存 wxyz 副表示方便不同消费方 |
| **degraded 帧 mark + interpolate, 不 carry-over** | 离线有未来信息, mark 后 spline 插值比 hold-prev 更准 |
| **gripper 用 batch postproc (medfilt + min_segment_len), 不 hysteresis** | 离线没 latency 约束, 可以全序列扫描清理 1-2 帧的孤立翻转 |
| **每 (session, camera, source) 一个 H5** | 便于并行、debug、rsync; 区别于 agent/tiago 的 sim_bridge 把 robot/cam/handpose 全塞进一个 H5 (那个是给 RLBench 录 demo 的, schema 跟 sim 强耦合) |
| **不写 pyproject.toml / setup.py** | 内部工具, `requirements.txt` + `python -m dexycb_pipeline.scripts.X` 够用 |
| **valid mask 全 pipeline 透传, 单一定义** | 一个 frame "valid" iff (mapping not degraded) AND (anchors `[0,4,8]` lifted) AND (ratio refs `[12,16]` lifted). 三个 smoothing 函数共用此 mask |

## 数据合约

### Frame (loader 输出)

```python
@dataclass
class Frame:
    frame_idx: int
    t_seconds: float                                # frame_idx / fps
    rgb_path: Path                                  # lazy, 调用方自己 cv2.imread
    depth_mm: np.ndarray                            # (480, 640) uint16, mm
    K_color: Tuple[float, float, float, float]     # (fx, fy, cx, cy)
    joint_3d_gt: np.ndarray                         # (21, 3) float32, camera frame meters
    joint_2d_gt: np.ndarray                         # (21, 2) float32, pixels
    seg: np.ndarray                                 # (480, 640) uint8, hand_label=255
    mano_side: str                                  # "right" | "left"
```

### DetectorOutput

```python
@dataclass
class DetectorOutput:
    L3: np.ndarray          # (21, 3) float64, camera frame meters
    valid: np.ndarray       # (21,) bool, per-keypoint
    degraded: bool          # detector-level degradation
```

### HDF5 schema (per output file)

```
/meta                        attrs: session_id, camera_serial,
                                    mapping="ip-detect",
                                    source ("gt"|"mediapipe"),
                                    num_frames, fps,
                                    fx, fy, cx, cy, mano_side
/timesteps/frame_idx[N]      int32
/timesteps/t_seconds[N]      float64
/timesteps/valid[N]          bool       # frame-level validity
/handpose/position[N,3]      float64    # smoothed (Phase 0 是 raw)
/handpose/quat_xyzw[N,4]     float64    # 主表示 (scipy 原生)
/handpose/quat_wxyz[N,4]     float64    # 副表示
/handpose/gripper[N]         uint8      # 0=open, 1=closed (post-processed)
/handpose/pinch_ratio[N]     float32    # raw pre-threshold
/handpose/degraded[N]        bool       # mapping ill-conditioned
/landmarks_3d/L3_metric[N,21,3] float64 # raw lifted (or GT) 3D, 未平滑
/landmarks_3d/valid[N,21]    bool       # per-keypoint
/eval/pos_err_m[N]           float64    # 仅 source=mediapipe + 配对 GT
/eval/rot_err_deg[N]         float64
```

## 阶段进展（截至 2026-05-01）

### Phase 0: GT 端到端

跑通 GT 路径 (`source=gt`, smoothing 默认 off): loader → from_labels_npz → mapping → writer。

跑了 `(20200709-subject-01/20200709_141754, cam 836212060125)`, 72 帧 / 2.4s @ 30fps:
- valid 63/72 (前 9 帧 GT 是 (-1,-1,-1) sentinel — 整段标 invalid)
- trajectory 是放置动作 (release): 手出现时已抓住罐头 (ratio=2.1, closed),
  pos_z 从 1.02m 降到 0.88m, t=0.8s 张开 (ratio=5.5+)
- 所有 mapping 不变量满足 (R 列正交, det=+1, 等), 12/12 单测过

**verification 文件**: `outputs/phase0/phase0_check.png`, `outputs/phase0/phase0_overlay_h264.mp4`

### Phase 0.5: gripper 阈值校准

用 10 个 GT H5 (subject-01 前 10 个 sessions, cam 836212060125) 聚合
`pinch_ratio` 直方图, 找两个 cluster 之间的 valley → `configs/calibrated.yaml`。

| 项 | 值 |
|---|---|
| n_files | 10 |
| n_frames (valid) | 690 |
| ratio range | [1.10, 6.68] |
| ratio median | 3.99 |
| **threshold_closed** | **4.11** |
| **threshold_open** | **5.11** |
| mid (deadband) | 4.61 |

之前 placeholder 5.25 偏高, 把已张开的帧仍归到 closed; 校准后 transition
从 frame 24 提前到 frame 20，跟视觉直觉一致。

`calibrated.yaml` 同时包含 `smoothing.enabled: true`, 作为 production 默认。

**verification 文件**: `outputs/phase0/threshold_histogram.png`

### Phase 1: MediaPipe + lifting + smoothing + eval

跑了 `source=mediapipe` 在同一个 (session, camera) 上, 配对 GT H5 自动算 eval:

| 指标 | 实测 | 验收界 |
|---|---|---|
| valid 帧 | 54/72 | — |
| **pos_err mean** | **5.45cm** | < 5cm (微超) |
| **pos_err median** | **4.90cm** | < 5cm (刚过) |
| **rot_err mean** | **101.5°** | < 15° (远超) |
| **rot_err median** | **112.8°** | < 15° (远超) |

**verification 文件**: `outputs/phase1/phase1_compare_h264.mp4`, `outputs/phase1/phase1_eval.png`

#### 关键发现：rotation 误差 root cause

诊断 best (10°) 和 worst (134°) 帧的 keypoint 偏差:

| 帧 | err | thumb_diff | index_diff | wrist_diff |
|---|---|---|---|---|
| 16 (best) | 10° | 73mm | 145mm | 29mm |
| 44 (worst) | 134° | 102mm | 11mm | 27mm |
| 49 | 67° | 99mm | 7mm | **212mm** |
| 60 | 114° | 104mm | 10mm | 36mm |

per-keypoint 全序列误差分布 (`scratch/keypoint_err.py`, 1269 valid kpt-pairs / 61 帧 × 21):

| keypoint | median (mm) | mean | p90 | max |
|---|---|---|---|---|
| wrist | 33.8 | 60 | 189 | 220 |
| **thumb_cmc → mcp → ip → tip** | **49.9 → 68.2 → 88.4 → 103.9** | 68 → 86 → 97 → 147 | 86–182 | 305 → 2723 |
| index_mcp / pip / dip / tip | 15.5 / 5.0 / 4.1 / 10.4 | 110 / 107 / 58 / 213 | ≤ 158 | 2.7m – 9.0m |
| middle (mcp → tip) | 4–18 | 8–32 | 12–22 | 132–395 |
| ring (mcp → tip) | 6–14 | 9–22 | 12–18 | 135–162 |
| pinky (mcp → tip) | 7–12 | 14–20 | 13–14 | 143–147 |
| **全聚合** | **11.0** | **53.9** | **101** | 9018 |

补充观察:

- **拇指整条链系统性偏差**: median 从 cmc 50mm 单调升到 tip 104mm. 不是 outlier
  帧问题, 全序列稳态都偏 — 整个拇指侧手掌链都在 hand-object 遮挡区, depth 骑
  劫到罐头表面, 越往尖偏越多.
- **食指 median 4–15mm 几乎完美, 但 mean 60–213mm**: 入场早期个别帧 (frame
  11/12/19) MediaPipe 误检到墙 / 罐头, max 飙到 9 米. valid mask 已经过滤了前
  9 帧 sentinel, 但这几帧漏网, 把 mean 拉高.
- **中 / 无名 / 小指 median 4–18mm, p90 ≤ 22mm**: 三根手指完全干净, 这部分手
  指基本没被 occlusion 影响, depth lifting 也准.
- wrist median 34mm 偏大, 同样是 depth-lift 在腕部边缘骑劫.

**Root cause**: 拇指整条链 (cmc → tip) 都处在 hand-object 遮挡区, MediaPipe 的
(u, v) 像素位置 OK, 但每个像素 depth 测的是 **罐头表面** (~80cm) 而不是真实
手指 (~93cm). naive depth lifting 把整条拇指链 lift 偏近 5–10cm, 越往尖偏越
多 (median 50 → 104mm). 抓取 / 释放瞬间 thumb_tip 是 mapping 的 X 轴 anchor,
偏差被放大到 R.

**为什么 position 还能用 (5cm)**:
```
position = (thumb_tip + index_tip) / 2     # 中点
```
thumb 偏 10cm + index 偏 ~1cm → 平均 ~5cm. **错误被 sum 抵消一半**.

**为什么 rotation 不能用 (113°)**:
```
gripper_x = (index_tip - thumb_tip) / ‖·‖  # 差
```
分母 ~5cm 小向量, 分子里 thumb 偏 10cm 直接占主导. X 轴方向偏 70°+, R
整体磁盘距离 100°+. **Differential 量本质上对噪声更敏感**.

→ 验证了 plan recon 阶段的预测: **单目 RGBD + naive depth lifting 在
hand-object 遮挡场景下 rotation 不可用**. 需要 detector 不依赖 depth lifting
直接给 3D, 即 HaMeR/WiLoR 这类基于 transformer 直接回归 MANO 的方法.

### Phase 1.5: Mapping noise-sensitivity baseline

回答 "HaMeR 装值不值得" 的 ROI 问题. 原计划是 `pose_m` → MANO forward 当
"perfect detector", 但实测 DexYCB 的 `joint_3d` 就是 `MANO_forward(pose_m, betas)`
输出 — Phase 0 已经用了, 重跑无新信息. 改做 **synthetic noise baseline**: 在
`L3_gt` 上加可控 per-keypoint Gaussian 噪声 → 复跑 mapping → 跟 unperturbed
mapping 输出对比. 同 session, 20 seeds 平均:

| 噪声条件 | pos_med (cm) | rot_med (°) | rot_p90 (°) | 模拟的 detector |
|---|---|---|---|---|
| uniform 5mm | 0.5 | **5.7** | 10.7 | HaMeR 理想 |
| uniform 10mm | 1.1 | **11.3** | 21.5 | HaMeR 实际目标 |
| uniform 20mm | 2.2 | **22.5** | 43.4 | 弱 detector |
| uniform 30mm | 3.3 | **32.7** | 66.2 | 更差 detector |
| thumb 100mm / 其余 5mm | 7.6 | 57.6 | 127.5 | 模拟 MP 当前 |
| thumb only 100mm / 其余 0 | 7.6 | 58.3 | 129.1 | 隔离 thumb 贡献 |
| MP empirical (per-kp median 当 σ) | 8.0 | 61.8 | 131.3 | Gaussian 复刻 MP |

读法:

- **Mapping rotation 约 1°/mm 线性** (5/10/20/30mm → 5.7/11.3/22.5/32.7°).
  HaMeR 落点 10-15mm → mapping rot 11-17°, 靠近 15° 接受界.
- **Thumb 单独支配 rotation**: `thumb_only_100` (58.3°) ≈ `thumb_100_other_5`
  (57.6°), 给其他 17 个 kps 加 5mm 只多 < 1°. 跟 per-keypoint 分析交叉验证.
- **MP empirical 预测 62° vs 实测 113° 有 50° gap**: synthetic Gaussian 用
  median 当 σ 严重低估 MP heavy-tail (per-frame max 9 米). 含义: HaMeR 之外
  **outlier frame filter** 也能挤一截, 跟 HaMeR 互补.
- **Position 比 rotation 鲁棒一个数量级**: thumb 100mm 噪声只产生 7.6cm pos
  误差 — `(thumb+index)/2` 的中点平均吸收一半噪声, 几何 differential 没.

**HaMeR ROI 结论**: 10-15mm 落点 + RotationSpline 双向平滑 (~30-50% 压缩)
→ 大概率推过 15° 接受界. **装**.

**verification 文件**: `outputs/phase1_5/perfect_detector_baseline.txt`,
脚本 `scratch/perfect_detector_baseline.py`

### Phase 2: HaMeR detector

接 [HaMeR](https://github.com/geopavlakos/hamer) (transformer RGB → 21 3D
keypoints) 替换 MediaPipe + depth lift, 跳过 depth lifting 整段, 直接验证
Phase 1.5 baseline 的预测.

**关键设计 — 用 MediaPipe 当 hand bbox 提供者, 跳过 HaMeR 官方 demo 的
Detectron2 + ViTPose 上游**: HaMeR demo 流程 (Detectron2 人体 bbox → ViTPose
2D pose → crop 手部 → HaMeR 3D head) 上游 ~6GB 依赖 + ~600ms/帧, mmcv==1.3.9
+ detectron2 还有版本兼容地雷. 我们 Phase 1 已用 MediaPipe Hands, 它出 21 个
2D landmarks, 取 min/max 即 hand bbox, 直接喂 HaMeR 自带的 `ViTDetDataset`
(自包含, 不依赖 detectron2) → HaMeR 3D head. 集成成本接近 WiLoR 端到端,
保留 HaMeR MIT license.

跑了 Phase 1 同 (session, camera) `(20200709-subject-01/20200709_141754,
cam 836212060125)`, 用同一个 GT H5 做 eval:

| 指标 | Phase 1 (MP+lift) | **Phase 2 (HaMeR)** | Phase 1.5 预测 (HaMeR 10mm) | 接受界 |
|---|---|---|---|---|
| valid 帧 | 54/72 | **60/72** | — | — |
| pos_err median | 4.90cm | **1.80cm** | 1.1cm | < 5cm ✓ |
| pos_err mean | 5.45cm | **1.96cm** | 1.1cm | < 5cm ✓ |
| pos_err max | — | 3.90cm | — | < 5cm ✓ |
| rot_err median | 112.8° | **4.25°** | 11.3° | < 15° ✓ |
| rot_err mean | 101.5° | **4.96°** | 13.0° | < 15° ✓ |
| rot_err max | — | 20.36° | — | (单帧, p90 远低) |

**rotation 从 113° → 4.25° (~26x 改善)**, 比 Phase 1.5 baseline 预测 (10-15mm
HaMeR 噪声 → 11-17° rot_med) 还好 — **反推 HaMeR 在 DexYCB hand-object 场景
实测精度 ~4mm uniform** (paper 落点 5-15mm, 在我们这个 session 表现优于
paper 数). 远超接受界 + valid 帧多 6 (HaMeR 在抓取瞬间不像 MP 那样崩).

**Phase 1.5 baseline 假设直接验证**: synthetic Gaussian 噪声 + mapping 是
mapping/smoothing/eval 的真实模型, 没有 hidden bug. HaMeR 实际比预测更好,
说明 baseline 的 σ=median 假设(忽略 heavy-tail)对 HaMeR 是悲观估计.

**verification 文件**: `outputs/h5/hamer/20200709_141754_836212060125_hamer.h5`
(含 eval/), 对比 `outputs/h5/mediapipe/` 下同名 mediapipe H5

#### 关键集成 trick: unproject 几何

HaMeR 输出 keypoints 在 hand-canonical frame (meters, MANO order), 加 `pred_cam`
(s, tx, ty) 经 `cam_crop_to_full` 转成 camera-frame translation. **关键:** HaMeR
默认 focal=5000 是它的训练 virtual camera, 我们覆盖成 DexYCB 实测 fx 才得到
metric 正确的 cam_t:

```python
focal = (fx + fy) / 2                                     # ← DexYCB 实测
cam_t = cam_crop_to_full(pred_cam, box_center, box_size,
                         img_size, focal_length=focal)    # ← 不用 5000
keypoints_cam = pred_keypoints_3d + cam_t

# Principal point 修正: HaMeR 假设 cx=W/2, DexYCB 实际 cx≠W/2
# u_real = focal * X_real/Z + cx_real,  u_HaMeR = focal * X/Z + W/2
# → X_real = X + (W/2 - cx_real) / focal * Z   (Y 同理)
keypoints_cam[:, 0] += (W/2 - cx) / focal * keypoints_cam[:, 2]
keypoints_cam[:, 1] += (H/2 - cy) / focal * keypoints_cam[:, 2]
```

不自己推几何 — `cam_crop_to_full` 是 HaMeR 官方 unproject; principal point 修正
是 W/2 vs cx_real 的简单 pinhole 投影补正. DexYCB 这两个修正 ~10mm/Z=1m, 不可
忽略.

**左手支持已加**: HaMeR 的 ViTDetDataset 在 right=0 时水平镜像 image 喂模型
(让 HaMeR 总当 "右手"). 翻回原图 frame 的处理 (照 demo.py): multiplier =
2*right - 1 (+1 right, -1 left), `pred_cam[:,1] *= multiplier` 反转 cam_t.X,
同时 `pred_keypoints_3d[:,0] *= multiplier` 镜像 canonical kp.X. **subject-01
50 left + 50 right; 单 session 测试 left 跟 right 同水平**, 但 batch 看 left
tail 仍偏长 (见下).

#### Phase 2 batch validation (subject-01 全 100 sessions × 8 cameras)

跑 `batch_extract.py --subject 20200709-subject-01 --cameras all` 双 batch:
GT 13.8min (800/800), HaMeR 100.6min (800/800), 0 errors. 776 pair 有完整 eval
(24 缺 GT 配对).

**Per-frame aggregate (44856 valid frames):**

| 指标 | median | mean | p90 | p99 | max |
|---|---|---|---|---|---|
| pos_err | **3.22cm** | 4.21cm | 8.67cm | 13.93cm | 109.51cm |
| rot_err | **5.97°**  | 10.33° | 22.09° | 72.33° | 178.83° |

**Per-pair median 分布 (776 pairs):**

| | p10 | p50 | p90 | max |
|---|---|---|---|---|
| pos_med (cm) | 1.37 | 3.15 | 8.58 | 68.81 |
| rot_med (°)  | 3.31 | 5.92 | 17.92 | 111.12 |

**接受界 (rot_med < 15° AND pos_med < 5cm):**

- rot_med < 15°: 663/776 (**85.4%**)
- pos_med < 5cm: 560/776 (**72.2%**)
- BOTH:           474/776 (**61.1%**)

**Mano-side 拆分** (左手 tail 比右手明显差, 中位数差不多):

| | n | rot p50 | rot p90 | pos p50 | pos p90 |
|---|---|---|---|---|---|
| right | 388 | 5.37° | 13.28° | 2.94cm | 8.95cm |
| left  | 394 | 6.78° | **23.68°** | 3.35cm | 8.11cm |

左手 rot p90 是右手 1.8x. worst-10 中 7/10 是左手 sessions. `HaMeRDetector`
左手镜像 (pred_cam.X + canonical kp.X 翻) 对部分 grasp/相机角度还有残留 sign
问题, 留作 v3 调试 (踩坑 #9).

**worst 5 pairs (rot_med 排序):**

| session | camera | mano | valid | rot_med | pos_med |
|---|---|---|---|---|---|
| 20200709_152332 | 836212060125 | left  | 43/74 | **111.12°** | 5.78cm |
| 20200709_145837 | 840412060917 | right | 25/74 | 74.94°  | **68.81cm** |
| 20200709_153011 | 836212060125 | left  | 34/72 | 68.63° | 6.37cm |
| 20200709_141754 | 932122061900 | right | 46/72 | 63.74° | **43.41cm** |
| 20200709_151110 | 932122060857 | left  | 65/74 | 61.90° | 1.09cm |

注: 20200709_141754 是 Phase 2 single-session 的 session, cam 836212060125 上
rot 4.25° / pos 1.80cm 完美; 同 session 换 cam 932122061900 → rot 64° / pos
43cm. 跟 mano_side 无关, 是**特定相机角度上 MP bbox 跑飞 / HaMeR 失败**.
单 session 多 cam 才暴露这种.

#### MP-vs-HaMeR head-to-head (full batch)

也对 Phase 1 的 `source=mediapipe` 跑了同 batch 配置 (775 pair, 74.2min),
两条 pipeline 用**完全相同的 mapping + smoothing**, 唯一变量是 detector:

| 指标 | MediaPipe + depth-lift (n=775) | HaMeR (n=782) | 改善 |
|---|---|---|---|
| rot_med per-pair (median) | **47.4°** | **5.94°** | **8.0x ↓** |
| pos_med per-pair (median) | **2.81cm** | **3.15cm** | 0.9x (MP 反而略好) |

**关键发现 — rotation 8x 改善, 但 position 几乎持平 (MP 微赢)**:

- **rotation**: MP 重心在 30-100° 区间 (拇指 depth hijack 直接搞挂 X 轴差分),
  HaMeR 紧密聚在 4-7°. **Phase 2 装 HaMeR 的核心动机就是 rotation**.
- **position**: 两者都 1-3cm 集中. **MP depth lift 在成功帧上有 mm 级精度**
  (直接读 depth sensor); HaMeR 单目 transformer 内禀 1-2cm Z 不确定.
  `position = (thumb + index) / 2` 中点平均吸收 thumb depth-hijack 噪声,
  所以位置精度 MP 也保得住.

**这正好验证了 Phase 1.5 baseline 的预测**: rotation 是 differential 量、对
detector 噪声 1°/mm 线性敏感; position 是 sum-平均量、对 thumb 局部噪声鲁棒.
"装 HaMeR" 的论据**不是 "全面碾压 MP"** — 是 **"rotation 上必须用、position
上 OK"**.

**verification 文件 (Phase 2 + batch)**:
- `outputs/phase2/phase2_dist.png` — rot/pos per-pair 直方图 (right vs left 上色, 仅 HaMeR)
- `outputs/phase2/mp_vs_hamer_dist.png` — MP vs HaMeR 全 batch density 对比
- `outputs/phase2/phase2_3way_h264.mp4` — GT + MP + HaMeR 三路 EE pose 叠加 (single session)
- `outputs/phase2/phase2_keypoints_h264.mp4` — HaMeR 21 keypoints + skeleton 叠 RGB (含 GT 对比)
- `outputs/phase2/phase2_mesh_h264.mp4` — HaMeR 778-vertex MANO mesh 渲染合成到 RGB
- `outputs/phase2/phase2_batch_summary.txt` — 776 pair 完整聚合输出
- `outputs/logs/batch_{gt,mediapipe,hamer}.log` — 三个 batch 运行日志
- 脚本: `scratch/aggregate_phase2.py` / `plot_phase2_dist.py` / `plot_mp_vs_hamer.py`
  / `make_3way_video.py` / `make_keypoint_video.py` / `make_mesh_video.py`

### Phase 3: 物体点云 (object pcd) + SAM 2 验证

Phase 0–2 把手部 7-DOF EE pose 跑到位之后, 给 Instant Policy 训练还差一块**物体
点云** (切掉手 + 背景桌面, 只保留被操作的 YCB 物体). DexYCB 自带完美 GT seg
(`labels_NNNNNN.npz/seg`, 像素值 = ycb_id, 手 = 255, 背景 = 0), 但**未来 lab
实采根本没有 GT seg**. Phase 3 的目的不是在 DexYCB 上偷懒拿 GT 出 pcd, 而是在
DexYCB 上**验证一条到了 lab 也能用的 seg 方案**, 用 GT 量化 IoU + chamfer
distance, 决定能否落地.

候选: **SAM 2** (Meta 2024 video object segmentation SOTA). 流程: operator 录完
回放第一帧, 给每个 object 点 1 下 (positive click) → SAM 2 video propagator
跨帧自动跟 → 拿到逐帧 mask → lift 到 pcd. 这步 operator 干预 (~5 秒)
**取代** 6D pose / FoundationPose / CAD scan 等更重的方案.

#### 实验 setup

- 跑在 NYUAD jubail HPC V100 32GB 节点 (nvidia 分区), 不在 nyu-127 — 那台 lab
  机器两块 GPU 都被占, jubail 当临时 burst.
- 路径: `/scratch/zl6890/Workspace/zhewen/{sam2, dex-ycb-data, dexycb_pipeline}/`
- conda env `dexycb` (Python 3.10, torch 2.5.1+cu121, opencv-python-headless
  4.10), SAM 2.1 large 224M params, ckpt `sam2.1_hiera_large.pt` 898MB
- 测试 session 集: 5 个代表性 session (subject-01, right + left, 3-5 obj 不等),
  共 613MB rsync 到 jubail
- smoke test 主要用 `20200709_141754` (right hand, 4 obj ycb_ids = [1, 5, 6, 15]),
  cam `836212060125`, 72 帧
- Auto-prompt: 第一帧 GT seg 算每 obj 像素中位坐标, 当 1 个 positive click 喂
  SAM 2 (lab 阶段这一步换成 operator UI 点)
- SAM 2 性能: propagate **1.8 fps on V100**, peak GPU **2.75GB** (V100 32GB
  用了不到 10%, 完全够 batch 跑全 100 sessions)

#### 第一轮: 无 depth filter 的裸 SAM 2 → pcd

跑 `scratch/run_sam2_seg.py` 出 mask, `scratch/eval_sam2_vs_gt.py` 跟 GT 算
2D IoU + 3D chamfer distance (lift 到 camera frame, mm). aggregate over 72 帧:

| obj_id | tag | mean IoU | p10 IoU | mean CD (mm) | p90 CD (mm) |
|---|---|---|---|---|---|
| 1 | TARGET | 0.7964 | 0.7166 | **24.22** | 44.74 |
| 5 |  | 0.9388 | 0.9377 | 1.92 | 3.19 |
| 6 |  | 0.7926 | 0.7735 | 4.61 | 12.12 |
| 15 |  | 0.9393 | 0.9370 | 5.05 | 8.22 |

aggregate (4 obj): mean IoU **0.8668**, mean CD **8.95mm**.

target ycb_1 那个 24mm chamfer 第一眼看像不可用 — IP 训练物体输入容差 5mm 量级,
24mm 直接超 4-5 倍.

#### 诊断: IoU 没崩, CD 崩了

写了两个可视化脚本定位:
- `scratch/make_sam2_vs_gt_video.py` — 双面板视频 (1120×570). LEFT (640×570):
  RGB + GT 边界 (cyan) + SAM 2 边界 (yellow) + diff 高亮 (red = SAM 多了,
  green = SAM 漏了) + per-obj IoU 实时 bar; RIGHT (480×570): 3D pcd
  scatter (isometric view, GT 灰底 + SAM 彩色, 已 50mm depth filter, target
  加大点) — 直接看下游 IP 真要拿的点云.
- `scratch/plot_sam2_per_frame.py` — per-frame IoU + chamfer 时序曲线.

发现规律:
- IoU 全程稳态 0.75–0.94, **视觉上 SAM mask 形状基本对**, 没有大面积错检.
- target ycb_1 在 frame 37–50 chamfer 突然飙到 100+mm (worst frame 39: **125mm**),
  但同时段 IoU 才 0.72–0.75 — IoU 几乎没动, chamfer 翻 5 倍.
- 物理含义: SAM mask 边界吸入 1–5% 远端 outlier 像素 (depth-hole 边缘 / 手腕 /
  桌面背景), 这些像素 lift 到 3D 后单点贡献 100mm 级偏差, 把整帧 chamfer mean
  拉飞.

**关键教训**: chamfer 的 mean 对 1% outlier 极其敏感, IoU 看着没事, 3D 直接
不能用. **必须用 per-frame 时序曲线 + vs-GT 对比视频联合诊断**, 光看 mean / p90
聚合数会误判.

#### 一行 fix: post-hoc depth filter

诊断结论是错的不是 mask, 是 lift 的少数 outlier 像素 depth 飘. 在
`lift_mask → pcd` 之后加一行:

```python
z = pts[:, 2]
keep = np.abs(z - np.median(z)) < D_mm * 1e-3
pts = pts[keep]
```

D_mm 阈值扫描:

| filter | target mean CD | target p90 CD | all mean CD | all p90 CD |
|---|---|---|---|---|
| 0 (off) | 24.22 | 44.74 | 8.95 | 16.56 |
| 100mm | 1.93 | 2.24 | 1.15 | 1.91 |
| **50mm (推荐)** | **1.81** | **2.21** | **1.05** | **1.85** |
| 30mm | 1.72 | 2.12 | 0.91 | 1.77 |

50mm 推荐而不是更小的 30mm: 给 30cm 级长物体 ±50mm 高度容差, 对小 obj 也安全
(median 是 robust statistic, 50mm 半区间不会切掉真表面). target chamfer 从
24.22mm → **1.81mm**, 全 obj p90 < 2mm — **远超 IP training 5mm 阈值**, 还
留 2× margin.

#### 多 session/camera 一致性验证

baseline (`141754_836`) 一个数据点不够说明跨 session/camera 稳, 跑了 4 个剩下的
session × 2 camera (frontal + side) = 8 个 (session, camera) pair, 所有 eval
都加 `--depth-filter-mm 50`:

| session | mano | n_obj | tgt | tgt CD cam 125 | tgt CD cam 857 |
|---|---|---|---|---:|---:|
| 142211 | right | 3 | 2 | 2.22 mm | 1.27 mm |
| 143531 | left | 5 | 5 | **0.50 mm** | 1.19 mm |
| 142022 | left | 5 | 1 | 0.90 mm | 1.36 mm |
| 152332 | left | 5 | 17 | **FAIL (nan)** | 1.23 mm |

**7/8 PASS** (target mean CD 0.5–2.2mm, 全部 < 5mm 阈值, 含 left/right + 3-5 obj +
不同 camera 视角). 跨 session/camera 高度一致, 没有"某种 case 系统性失败"的迹象.

**唯一 FAIL: `152332_125`**. 该 session 第一帧 (frame 0) 在该 camera 视角下,
target obj 17 几乎完全被其他物体 + 手遮挡, GT seg 里 obj 17 像素数小于 50,
`run_sam2_seg.py` 的 click 提取自动跳过它 → SAM 2 没收到 obj 17 的 prompt →
全段 obj 17 mask 为空 → IoU 0, CD nan. **同 session 别的相机 (cam 857)** 上
obj 17 第一帧可见, target CD 1.23mm 正常. 是单一相机视角的 init 问题, 不是
SAM 2 跟踪能力问题.

修法 (留给 producer): `run_sam2_seg.py` 看到第一帧 prompt obj 不可见时, 找第一个
GT/mask 可见的帧作为 init frame, 反向 propagate 回 frame 0. 或者 lab 阶段
operator 在 playback UI 拖到 obj 出现的帧再点 click.

非 target obj 的 `all_mean_CD` 在某些 cluttered session 不稳 (0.8 ~ 16mm), 主因
小 obj (gt_med_px 200–1000) propagate 漂走或吸入相邻物体. 但**这不影响 IP target
抓取物的几何**, 跟 pipeline 设计目标 (RGBD → EE pose, target obj pcd) 一致.

#### 自动 prompt: Grounding DINO 集成

上一节用 GT seg 中位坐标当 SAM 2 click prompt 验证了 target chamfer 1.81mm,
但 **lab 实采没 GT seg**, 这套 click 取法在 lab 不能直接用. 这一节把 prompt
来源换成全自动 — Grounding DINO (text-conditioned open-vocabulary detector)
检测第一帧 → bbox 喂 SAM 2 box prompt → propagate, 验证全自动方案在
DexYCB 上跟 GT-centroid baseline 是不是等价.

**集成 pipeline**:

```
frame 0 RGB + text prompt
  -> Grounding DINO (HuggingFace transformers `IDEA-Research/grounding-dino-tiny`, 172M params)
  N 个 bbox + class_text + score
  -> filter score > 0.20
  -> 跟 GT meta.ycb_ids 用 bbox-IoU 贪心配对 (DexYCB validation 用; lab 不需要)
  -> SAM 2 box prompt (代替 click prompt)
  -> propagate -> mask + 50mm depth filter -> pcd
```

**Setup**:

- 跟 SAM 2 同 jubail V100 32GB conda env `dexycb`, 多装 `transformers>=4.40`
- GD ckpt 用 HuggingFace `from_pretrained` 自动下载到 `~/.cache/huggingface/hub/`
  (172 MB)
- GD 推理 ~300ms / V100, peak GPU mem ~3.3GB (跟 SAM 2 一起跑)

**Prompt 演化 — 关键工程踩坑**:

第 1 次 prompt `"objects on the table . manipulable items . tools and containers ."`:
4 obj 只检出 1 个. 检测出的 label 出现 `'##lable'` (BERT subword token 残渣 —
`manipulable` 被 tokenizer 切成 `manipu` + `##lable`, GD ground 到 subword 上).
这种长 phrase prompt 在 GD 的 BERT-style tokenizer 下不 work.

第 2 次 prompt `"a box . a can . a bottle . a drill . a tool . a cup . a sponge ."`:
简短 noun phrase + 冠词 `a`, `.` 分隔, 每个对应 YCB-Video 21 类的常见 generic
noun. 4/4 ycb_ids 中检出 3 个, target match_iou 0.86, target CD 1.81mm 跟
baseline **完全一致**.

**关键经验**: GD 的 BERT-style tokenizer 对 long phrase 处理差, prompt 必须
**短 noun + `. ` 分隔**.

**9 pair 完整结果** (target obj 跟 GT-centroid baseline 对比, 都加 50mm depth
filter):

| session | cam | target | match_iou | GD target CD | baseline CD | obj match |
|---|---|---|---:|---:|---:|---:|
| 141754 | 125 | ycb_1 | 0.86 | 1.81 mm | 1.81 mm | 3/4 |
| 142211 | 125 | ycb_2 | 0.93 | 2.22 mm | 2.22 mm | 2/3 |
| 142211 | 857 | ycb_2 | 0.87 | 1.28 mm | 1.27 mm | 2/3 |
| 143531 | 125 | ycb_5 | 0.88 | 0.49 mm | 0.50 mm | 4/5 |
| 143531 | 857 | ycb_5 | 0.91 | 1.19 mm | 1.19 mm | 3/5 |
| 142022 | 125 | ycb_1 | 0.77 | 0.92 mm | 0.90 mm | 3/5 |
| 142022 | 857 | ycb_1 | 0.80 | 1.36 mm | 1.36 mm | 2/5 |
| 152332 | 125 | ycb_17 | — | FAIL | FAIL | 2/5 |
| 152332 | 857 | ycb_17 | 0.91 | 1.27 mm | 1.23 mm | 4/5 |

**8/9 pair target CD 跟 baseline 亚毫米级差距**, 唯一 FAIL (`152332_125`) 是
同一个 frame-0-occlusion case (跟 GT-centroid baseline 同样 FAIL, 不是 GD 引入
新失败). 修法跟 SAM 2 click 模式一样: fallback 到第一个可见帧 init + 反向
propagate.

**非 target obj 检出率约 60–80%**: 小物体 (像素 < 1500) 经常漏 — ycb_6 mustard
bottle 1005 像素, ycb_16/18/20 等. **这是 grounding-dino-tiny 本身的能力上限**,
换 base / 1.5-pro 有概率改善, 但要更多 GPU 时间.

**lab 部署对比**:

| 方案 | operator 干预 | target CD | 非 target obj 覆盖 |
|---|---|---|---|
| GT centroid (DexYCB only) | 0 | 1.8 mm | 100% |
| **GD auto** | **0** | **1.8 mm** | ~70% |
| Operator click | 5 sec/obj | ~1.8 mm | 100% |

**lab 默认走 GD auto, missed obj 时 operator 兜底点一下**.

**GD 集成关键决策**:

1. **target obj 用 GD 完全够用** — 跟 GT-centroid baseline 等价 (target CD 差
   < 0.05mm), 全自动 0 干预.
2. **非 target obj coverage 受 prompt + 模型大小限制** — 但 IP training 主要
   care target geometry, 不致命. operator 可对漏检 obj 兜底点击.
3. **GD label 是 garbage (常出现 `'a can a bottle a cup'` 这种合并 ground)** —
   但**不影响下游**: SAM 2 只看 box 几何不看 label, ycb 配对靠 bbox-IoU.
4. lab 阶段 operator 如果知道任务 (e.g. "拿起 drill") 可输入 task-aware prompt
   进一步提升 target detection.

**GD 集成相关文件**:

- `scratch/run_gd_sam2_seg.py` — GD detect + ycb 配对 + SAM 2 box prompt
- `scratch/sbatch_gd_sam2_one.sh` — V100 sbatch 模板, env vars `SESSION CAMERA PROMPT`
- `outputs/phase3/gd_sam2/` — mask npz (含 `gd_boxes / gd_labels / gd_scores` 字段)
- `outputs/phase3/eval_gd_sam2/` — eval log
- `outputs/phase3/gd_sam2_vs_gt_pcd_*_h264.mp4` — 9 个对比视频 (LEFT 含 SAM 2
  derived tracking bbox + frame 0 GD init bbox + label, RIGHT 3D pcd)

`scratch/make_sam2_vs_gt_video.py` 加了对 GD npz 的支持 (识别 `gd_boxes /
gd_labels / gd_scores` 字段, 显示 init bbox + tracking bbox + label string).
不影响 legacy SAM 2 click 模式.

#### 关键决策

- ✅ **SAM 2 + 50mm depth filter = lab 阶段可落地的 seg 方案**. 不用上
  FoundationPose / 6D pose / CAD scan 等重型 pipeline; SAM 2 + 一行 filter 已经
  能稳定到 sub-2mm chamfer.
- ✅ **Grounding DINO + SAM 2 box prompt = lab 阶段全自动 prompt 来源**.
  9 pair 实验 target CD 跟 GT-centroid baseline 亚毫米级差距; lab 默认 GD auto,
  漏检时 operator 兜底.
- ✅ Phase 3 producer (出 IP-ready pcd dataset) 可以**直接动手**, 不用先做
  SAM 替代研究 — 候选已经赢过验收界, 没必要继续比较.
- ✅ V100 fps 1.8 + 2.75GB GPU (SAM 2) + 3.3GB peak (含 GD) = 全 100
  session × 8 cam 大概率单 GPU 一晚跑完.

未来 lab 流程:

```
operator 录制 (RGBD)
  → playback UI 第一帧每个 obj 点 1 下 (~5s/obj)
  → SAM 2 video propagate
  → lift_mask + 50mm depth filter
  → 1024-point FPS subsample
  → IP-ready obj pcd
```

#### 踩过的坑 (Phase 3 专属)

详见下方 "踩过的坑" 章节的 #10–13:
- opencv-python 在 HPC 无 X libs 的 ImportError → headless 包
- SAM 2 video API 要求帧名 numerical 而 DexYCB 是 `color_NNNNNN.jpg` → symlink
- chamfer mean 被 1% outlier 拉高的诊断陷阱
- SAM 2 install 提示 `cannot import _C` (CUDA ext 未编译) 可忽略
- jubail slurm 二进制不在 PATH, 用 `/opt/slurm/default/bin/` 全路径

#### Phase 3 next step

- ✅ 5-session × 2-camera batch validation (上面表格) — **完成**, 7/8 PASS,
  50mm filter 跨 session/camera 稳定
- ✅ **GD auto prompt 验证** (上面 GD 子段 9 pair) — **完成**, 8/9 pair target CD
  跟 GT-centroid baseline 亚毫米级差距, 唯一 FAIL 同 SAM 2 click 模式
  (frame-0-occlusion). lab 全自动 prompt 来源敲定.
- 写 `dexycb_pipeline/object_pcd.py` (mask + depth filter + FPS 1024 subsample)
- 修 `run_sam2_seg.py` / `run_gd_sam2_seg.py` 的 frame-0-invisible auto-skip
  (152332_125 失败模式): fallback 到第一个可见帧 init + 反向 propagate. 修了就
  8/8 / 9/9 PASS.
- 加进 H5 schema: `/object_pcd/{obj_id}/points[N, 1024, 3]` + `/object_pcd/ycb_ids[K]`
- 然后才进 IP export (拼 hand 7-DOF + obj pcd)

**verification 文件**:
- `outputs/phase3/sam2/` — SAM 2 mask npz (per-frame, 跟 GT seg 同 schema)
- `outputs/phase3/sam2_vs_gt_*.mp4` — 诊断对比视频 (GT + SAM2 + diff overlay)
- `outputs/phase3/sam2_per_frame_*.png` — per-frame IoU + chamfer 曲线
- `outputs/phase3/eval_sam2/` — eval log (含 4 个 filter 阈值的 aggregate)
- `outputs/phase3/gd_sam2/` — GD + SAM 2 box prompt mask npz (含
  `gd_boxes / gd_labels / gd_scores` 字段)
- `outputs/phase3/eval_gd_sam2/` — GD pipeline eval log (9 pair × baseline 对照)
- `outputs/phase3/gd_sam2_vs_gt_pcd_*_h264.mp4` — 9 pair GD vs GT 对比视频
  (LEFT GD init bbox + SAM 2 tracking bbox + label, RIGHT 3D pcd)
- 脚本: `scratch/run_sam2_seg.py` / `eval_sam2_vs_gt.py` / `make_sam2_vs_gt_video.py`
  / `plot_sam2_per_frame.py` / `sbatch_sam2_smoke.sh` /
  `scratch/run_gd_sam2_seg.py` / `scratch/sbatch_gd_sam2_one.sh` (GD pipeline,
  V100 jubail 模板, env vars `SESSION CAMERA PROMPT`)

## 文件位置

```
~/zhewen/external/hamer/                              # HaMeR repo (Phase 2 依赖)
│   ├── _DATA/hamer_ckpts/checkpoints/hamer.ckpt      # 6 GB tar.gz 解压
│   ├── _DATA/data/mano/MANO_RIGHT.pkl                # 从 mano.is.tue.mpg.de 注册
│   └── _DATA/data/mano/MANO_LEFT.pkl                 #   下载 mano_v1_2.zip 取
~/zhewen/robo/dexycb_pipeline/                        # 远程项目根
├── requirements.txt                                  # 核心: numpy<2, scipy, h5py, opencv, mediapipe, pyyaml, matplotlib, Pillow, pytest
│                                                     # Phase 2 额外 (注释列出): torch+cu121, smplx==0.1.28, chumpy, pytorch-lightning, timm, pyrender, scikit-image, webdataset
├── README.md
├── docs/
│   └── dexycb_pipeline.md                           # 本文档
├── .venv/                                            # python3 -m venv (不入仓)
├── configs/
│   ├── default.yaml                                 # smoothing/lifting/gripper 默认参数
│   └── calibrated.yaml                              # 由 calibrate_thresholds.py 生成
├── dexycb_pipeline/
│   ├── __init__.py
│   ├── loader.py                                    # iter_frames + Frame dataclass
│   ├── detection.py                                 # from_labels_npz / MediaPipeAndLift / lift_uv_to_camera
│   ├── mapping.py                                   # IP appendix I (vendored), pinch ratio, chirality
│   ├── smoothing.py                                 # savgol / RotationSpline / postproc_gripper
│   ├── pipeline.py                                  # run_one + eval_run
│   ├── writer.py                                    # write_h5 + read_h5_as_run + RunOutputs
│   └── scripts/
│       ├── extract_pose.py                          # CLI 单 (session, camera, source) → 1 H5
│       ├── batch_extract.py                         # 多 sessions × cameras × sources
│       └── calibrate_thresholds.py                  # ratio histogram → calibrated.yaml
├── tests/
│   └── test_geometry.py                             # 12 tests: mapping invariants + lifting synthetic
└── outputs/                                          # 不入仓
    ├── h5/{gt,mediapipe,hamer}/                      # 800 + 1 + 800 H5, 按 source 分桶
    ├── phase0/                                        # phase0_check.png + overlay + threshold_histogram
    ├── phase1/                                        # phase1_compare + phase1_eval
    ├── phase1_5/                                      # perfect_detector_baseline.txt
    ├── phase2/                                        # phase2_dist + phase2_3way + batch_summary
    ├── phase3/                                        # SAM 2 mask npz + vs-GT 视频 + per-frame 曲线 + eval log
    │   ├── sam2/                                      # SAM 2 输出 mask npz (跟 GT seg 同 schema)
    │   ├── sam2_vs_gt_*.mp4                           # GT + SAM2 边界 + diff 高亮 视频
    │   ├── sam2_per_frame_*.png                       # per-frame IoU + chamfer 曲线
    │   ├── eval_sam2/                                 # 4 个 depth-filter 阈值的 aggregate
    │   ├── gd_sam2/                                   # GD + SAM 2 box prompt mask npz (含 gd_boxes/gd_labels/gd_scores)
    │   ├── eval_gd_sam2/                              # GD pipeline eval log (9 pair × baseline 对照)
    │   └── gd_sam2_vs_gt_pcd_*_h264.mp4               # 9 pair GD vs GT 对比视频 (init bbox + tracking bbox + 3D pcd)
    └── logs/                                          # batch_{gt,hamer}.log + sam2_smoke.log
```

Phase 3 相关 scratch 脚本 (jubail 上跑):
```
scratch/run_sam2_seg.py             # SAM 2 video propagate (click prompt), 输出 mask npz
scratch/run_gd_sam2_seg.py          # Grounding DINO detect + ycb 配对 + SAM 2 box prompt + propagate
scratch/eval_sam2_vs_gt.py          # IoU + chamfer + depth-filter 阈值扫描评估 (兼容 GD npz)
scratch/make_sam2_vs_gt_video.py    # 诊断可视化视频 (GT + SAM2 边界 + diff; 识别 gd_* 字段渲染 init/tracking bbox + label)
scratch/plot_sam2_per_frame.py      # per-frame IoU/chamfer 时序曲线
scratch/sbatch_sam2_smoke.sh        # SAM 2 click 模式 V100 sbatch 模板 (jubail nvidia 分区)
scratch/sbatch_gd_sam2_one.sh       # GD + SAM 2 V100 sbatch 模板 (env vars SESSION CAMERA PROMPT)
```

## 踩过的坑

### 1. DexYCB 用 `(-1, -1, -1)` 标 GT missing

最初 recon 只看了 frame 30 (中段), 看到 joint_3d 都是合理米单位就以为 "GT
永远 valid". 跑 Phase 0 才发现前 9 帧 (序列开头手还没进画面) 整 21 个
keypoints 全是 -1. 修在 `from_labels_npz`: `valid = (L3 != -1).any(axis=1)`.

### 2. intrinsics yml 含 `!!python/tuple`

`yaml.safe_load` 拒绝 python-specific 标签. 改用 `yaml.full_load` (有 sandbox,
比 `unsafe_load` 安全). `meta.yml` 没这个问题, 继续 `safe_load`.

### 3. opencv 4.10 → 4.13 自动升级

pip install 时 mediapipe 拉了 `opencv-contrib-python==4.13.*` 当依赖, 覆盖了我
显式 pin 的 `opencv-python==4.10.*`. cv2 实际版本是 4.13, 不影响功能 (只用了
`imread`/`cvtColor`). 想严格 pin 得用 constraint file 或 `--no-deps` 装 mediapipe.

### 4. mp4v 编码 VSCode 预览不了

`cv2.VideoWriter_fourcc(*"mp4v")` 写出来是 MPEG-4 Part 2, VSCode 内置 preview
要 H.264 (avc1). 解决: 用 ffmpeg 后处理:
```
ffmpeg -i out_mp4v.mp4 -c:v libx264 -pix_fmt yuv420p -movflags +faststart out_h264.mp4
```
未来如果生成视频是常规需求, 可以改 `make_video.py` 直接调 ffmpeg pipe.

### 5. invalid 帧 position raw 不全是 NaN

`MediaPipeAndLift` 在某些帧只 lift 出 anchors `[0, 4, 8]`, 其他 keypoints (如
ratio refs `[12, 16]`) lift 失败. 这时 `anchors_ok=True` 但 frame-level
`valid=False`. `compute_position(det.L3)` 仍会返回真实数值. 但其实这数值是
基于 MediaPipe 误检测 (e.g. 把墙误判成 wrist), pos_z 可达 3.58m.

修在 `smooth_positions`: 进入函数先 `out[~valid] = np.nan`, 然后 CubicSpline
只 gap-fill 在 valid range 内的 invalid 帧, 边界外保持 NaN.

### 6. mediapipe handedness 在第三视角下可能反

MediaPipe Hands 的 handedness 标签是给 selfie / 第一视角设计的. DexYCB 是第三
视角, MediaPipe "Right" 可能 = subject's "Left". 我们没基于 MP handedness
过滤帧, 改用 `frame.mano_side` (DexYCB GT) + `chirality_flip_if_left`. 实测
没影响 mapping (geometric 操作 keypoint 不依赖 handedness 标签).

### 7. HaMeR 集成: chumpy / webdataset / CACHE_DIR_HAMER

- **chumpy** (smplx==0.1.28 → MANO 加载需要) 的 setup.py 用了已废弃的 pip 内部
  API + 缺 `bdist_wheel`. 修: 先 `pip install wheel`, 再 `pip install
  --no-build-isolation 'chumpy @ git+https://github.com/mattloper/chumpy'`.
- **webdataset** 在 HaMeR `setup.py` 的 `extras_require['all']` (不是
  `install_requires`), 但 `hamer/datasets/__init__.py` 顶层 `import webdataset`.
  `pip install -e . --no-deps` 后还要单独 `pip install webdataset`.
- **CACHE_DIR_HAMER = "./_DATA"** 是相对 CWD 路径. 不在 hamer repo 根运行就
  找不到 ckpt + MANO. 解: detector `__init__` 里 monkey-patch
  `import hamer.configs as h; h.CACHE_DIR_HAMER = str(abs_root / "_DATA")`.
- **fetch_demo_data.sh 拉 6 GB tar.gz** (含 HaMeR ckpt + ViTPose ckpt + demo
  images), 不是 README 暗示的 ~500MB. 我们只用 hamer_ckpts 子目录.
- **numpy<2 约束** (chumpy 没适配 numpy 2.x). 装 chumpy 后 numpy 自动降到
  1.26, opencv-contrib-python 4.13 会报 "requires numpy>=2" 但运行 OK.

### 8. ViTDetDataset 的 debug print

HaMeR `hamer/datasets/vitdet_dataset.py:69` 有遗留 `print(f'{downsampling_factor=}')`,
每帧打一行. 不影响功能, 跑大批量时 stderr 重定向 `2>/dev/null` 或 grep -v
'downsampling' 过滤即可. 不 patch 上游.

### 9. 左手镜像残留 bug (Phase 2 batch tail)

Phase 2 batch (subject-01 全 100 sessions × 8 cam) 显示左手 rot p90 = 23.68°,
右手 13.28° (差 1.8x). 中位数差不多 (left 6.78° vs right 5.37°), 但 p90+ tail
明显, worst-10 中 7/10 是左手 sessions. 单 session 测试 left 时跟 right
同水平 (rot_med 3.78° vs 4.25°), 说明镜像主路对 — 但**特定 grasp 姿态/相机
角度下** `pred_cam[:,1] *= multiplier` + `pred_keypoints_3d[:,0] *= multiplier`
还有未捕获的 sign / 几何细节 (例如 ViTDetDataset 的 bbox flip 跟 cam_t 的
互动). 留作 v3:
1. 拿 worst-pair (e.g. 20200709_152332/836212060125 rot_med 111°) 单帧调试,
   对比 GT joint_3d_gt 跟 HaMeR 输出的 21 keypoints, 看哪些 X 该翻没翻.
2. 试只翻 cam_t 不翻 keypoints 的版本 (假设 HaMeR mesh 已经在 left frame).
3. 试用 `chirality_flip_if_left` 后处理 R 而非 keypoints 翻 X (mapping.py
   原本就为此写的).

### 10. opencv-python 在 HPC 上 ImportError: libGL.so.1

jubail 计算节点不装 X libs (`libGL.so.1` / `libglib2.0` 都没), 默认
`opencv-python==4.10.*` 链了系统 GL, import 直接 ImportError. 不要试图请管理员装,
改装 `opencv-python-headless==4.10.*` (pure FFmpeg + 无 GUI 依赖, 我们也只用
`imread` / `cvtColor` / `imencode`, 不需要 `imshow`). 跟 Phase 0 的坑 #3 形成
对比 — 那个是 mediapipe 拉 contrib 覆盖, 这个是无 GL 系统强制 headless.

### 11. SAM 2 video API 要求帧名必须 numerical

`sam2.build_sam.build_sam2_video_predictor` 的 `init_state(video_path=...)` 要求
目录里帧名形如 `00000.jpg / 00001.jpg / ...` (按字典序 = 时间序). DexYCB 是
`color_000000.jpg`, prefix 干扰排序 + 内部 frame index 计算. 解决: scratch
脚本里给目标 session 临时建 symlink 目录 `frames_link/00000.jpg → ../color_000000.jpg`,
跑完删掉. 不改 DexYCB 原数据.

### 12. Chamfer mean 数字陷阱: 1% outlier 拉飞

第一轮 SAM 2 → pcd 的 target ycb_1 mean CD 24mm, p90 CD 44mm, 看上去整段不可用.
但 IoU 同时段稳态 0.75–0.94, vs-GT 视频里 mask 形状肉眼看着对. 问题是 SAM
mask 边界 1–5% 像素吸到 depth-hole 边缘 / 手腕 / 桌面背景, lift 到 3D 后这些
点的 z 坐标整 1m 偏离, **单个 outlier 像素就能贡献 100mm 到 chamfer mean**.
教训: 评估 mask → pcd 质量, **必须 per-frame 时序图 + vs-GT 视频联看**, 光看
聚合 mean 会被少数 bad pixel 误导. 修复就一行 `|z - median(z)| < 50mm` filter,
target CD 24 → 1.81mm.

### 13. SAM 2 install: cannot import _C / slurm 路径

- **`cannot import _C`**: SAM 2 install log 末尾这行红字看着像装坏了, 实际是
  CUDA 自定义 op 没编译. SAM 2 主流程 (image encoder + memory + mask decoder)
  全是 pure PyTorch, 不依赖 `_C`. 官方 INSTALL.md 也写了"can be safely ignored".
  实测 mask 质量没有任何下降. 不要折腾去编译 (要 nvcc + 系统 cuda 12.x, jubail
  conda env 里搞不定).
- **jubail slurm 二进制不在 PATH**: `sbatch` / `squeue` / `sinfo` 都不在
  `$PATH`, 用全路径 `/opt/slurm/default/bin/sbatch xxx.sh` 跑.

### 14. SAM 2 第一帧 obj 不可见 → auto-skip 全段零 mask

`run_sam2_seg.py` 当前逻辑: 取 frame 0 GT seg 算每 obj 像素中位坐标, 像素数
< 50 的 obj 跳过 prompt. 后果: 该 obj 全段 SAM 2 mask 为空, IoU 0 / CD nan.
8 pair batch 里 `152332_125` 中招 — target obj 17 第一帧被遮挡到只有几个像素.
不是 SAM 2 跟踪能力问题 (同 session 别的 camera 上正常 IoU 0.68 / CD 1.23mm),
是 init 时机问题. 修法: prompt obj 在 frame 0 缺位时, 扫到第一个可见帧 init,
SAM 2 自带 reverse propagation API (`reverse=True`) 回头补 frame 0–N. lab 阶段
operator 用 UI 也是同样思路: 拖到 obj 出现的帧再点击.

### 15. Grounding DINO BERT subword token leak — long-phrase prompt 不能用

GD 用 BERT-style tokenizer 把 text prompt 切成 token, ground 阶段是 token 级
匹配 (不是 word 级). 第一次写 prompt 用了 `"objects on the table . manipulable
items . tools and containers ."` 这种长 phrase, 4 obj 只检出 1 个, 检测出的
label 里出现 `'##lable'` 字符串. 排查发现 `manipulable` 被 tokenizer 切成
`manipu` + `##lable` (`##` 是 BERT 续接 subword 标记), GD ground 到 subword
fragment 上, 输出 label 就是裸的 `'##lable'`. **结论**: prompt 必须用**短 noun
phrase + `. ` 分隔**, 比如 `"a box . a can . a bottle . a drill ."` — 短词
基本一个 token, 不会被切碎. 实测改完 4/4 ycb_ids 中 3 个被检出, target match_iou
0.86, target CD 跟 GT-centroid baseline 完全一致.

顺带: GD 的 label 输出经常出现合并 phrase (e.g. 某 box 的 label 是
`'a can a bottle a cup'`), 是 ground 到多 token span 导致的, **不影响下游** —
SAM 2 box prompt 只看 bbox 几何, ycb 配对靠 bbox-IoU. 不要试图从 label 文本
反推 ycb_id.

### 16. HuggingFace `from_pretrained` 在 snapshot 不完整时直接报 OSError

第一次 `AutoModel.from_pretrained("IDEA-Research/grounding-dino-tiny")` 在
jubail 上跑, 网络抖了一下: `config.json` / tokenizer 文件下下来了, 但
`model.safetensors` 没下完, 报 `OSError: Can't load the model for 'IDEA-Research/
grounding-dino-tiny'`. HF cache 一旦留了部分文件, 后续 `from_pretrained` 不会
自动续传, 直接拿坏 cache 失败. **修法**: 显式 `huggingface_hub.snapshot_download(
repo_id, allow_patterns=['*.json','*.safetensors','*.txt','*.bin'])` 强制完整
下载到 `~/.cache/huggingface/hub/`, 再走 `from_pretrained` 命中 cache. 之后
没再出问题.

## 扩展路线（v2+）

| 功能 | 思路 |
|---|---|
| ✅ **HaMeR detector** | **已完成 (Phase 2 + batch)**. 单 session: rot_med **4.25°** / pos_med **1.80cm** (vs MP 112.8°/4.90cm). subject-01 全 776 pairs per-frame: rot_med **5.97°** / pos_med **3.22cm**, 接受界 (rot<15° + pos<5cm) 通过率 **61.1%** (rot 单 85.4%). 左手 rot p90 23.7° vs 右手 13.3° — 左手镜像有残留 bug 待 v3 调 |
| ✅ **SAM 2 + depth filter 物体 seg/pcd** | **Phase 3 已完成方案验证**. SAM 2.1 large + 第一帧 1 click/obj + 50mm post-hoc depth filter, 跟 GT seg 对比: target obj chamfer **1.81mm**, 全 obj p90 **< 2mm** (远超 IP 5mm 阈值). V100 1.8 fps / 2.75GB peak. **下一步**: phase 3 producer (`object_pcd.py` + 5-session batch + H5 schema 加 `/object_pcd/{ycb_id}/points`) |
| ✅ **GD + SAM 2 box prompt 自动检测** | **Phase 3 GD 子段已验证**. Grounding DINO tiny (172M, HF `IDEA-Research/grounding-dino-tiny`) → bbox → SAM 2 box prompt → propagate. 9 pair (5 session × right/left × 2 camera) target CD 跟 GT-centroid baseline 亚毫米级差距 (8/9 等价, 1 FAIL = 同 frame-0-occlusion case). 关键经验: prompt 必须**短 noun + `. ` 分隔**, long-phrase 会被 BERT subword tokenizer 切碎 (出现 `'##lable'` 残渣). lab 默认全自动 GD, 漏检 obj 兜底 operator click |
| **Outlier-frame filter** | 跟 HaMeR 互补的低成本路径 (HaMeR 已在 hand-object 上很好, 这条优先级降低). Phase 1.5 显示 MP empirical Gaussian 预测 62° vs 实测 113° 有 50° gap = heavy-tail 帧 (frame 11/12/19 类入场误检). HaMeR 自身大幅减少这种 outlier, 但 batch 跑全 102 sessions 时若有 long-tail, 可补此 filter |
| **多视角 triangulation** | 8 个相机同步采, 反投到统一 world frame, 消除 monocular depth 噪声. plan 暂未列入因为 future lab 是单相机 setup |
| **遮挡帧 filter** | 通过 seg mask 检测哪些 keypoints 处在 hand-object 遮挡区, 把这些帧整体 mark invalid. 牺牲 valid 数, 但保留的帧质量更高 |
| **批量 multi-session 评估** | 现在只跑了 1 session × 1 camera 做 Phase 1 验证, 应扩到 subject-01 全 102 sessions × 8 cameras 看 pos/rot error 分布 |
| **导出 Instant Policy 训练格式** | Phase 2 trajectory + Phase 3 obj pcd 都验证完之后, 写 `ip_export.py` 把 HDF5 (含 `/handpose` + `/object_pcd`) 转 IP 论文期望的 npz/dataset 格式 |
| **真机 lab 数据接入** | loader 改成读 RealSense rosbag 或 `.bag.h5`. mapping/smoothing/writer 可直接复用. 期望 1 天内打通 |

## 相关文档

- `agent/tiago/hand_teleop_ui/server.py:209-289` —— vendored mapping (IP
  appendix I + pinch ratio); 修改时两边要同步
- `agent/tiago/docs/ui/hand_teleop_ui.md` —— teleop pipeline 风格的对照实现
- `agent/tiago/docs/sim/sim_bridge.md` —— teleop → CoppeliaSim 链路 (说明
  为什么我们 **不**复用它的 HDF5 schema)
- `agent/tiago/docs/paper/instant_policy_2411.12633.pdf` —— mapping 来源 paper
- `~/.claude/plans/plan-misty-bird.md` —— v1 实施 plan (已批准、已执行)
