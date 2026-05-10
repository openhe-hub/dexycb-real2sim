# Contact-aware gripper + selective HOI refine

本文档记录 `dexycb-real2sim` 里 contact-aware real2sim 的当前结论版。

核心结论:

1. **Contact gripper** 可以保留为主路径: 用 fingertip → object surface 最近距离
   + hysteresis state machine, 替换 `smoothing.postproc_gripper` 的
   `pinch_ratio` 阈值启发式.
2. **HOI refine 只能 selective**: 旧版 depth/seg pcd + unconditional
   `thr_open=80mm` 是负优化; 修复后用 DexYCB GT pose+CAD mesh surface +
   `20mm < min_dist < 80mm` gap trigger + non-contact delta 清零, 8-session
   Layer 1 平均从 **+10.27mm** 负优化变成 **-4.38mm** 改善.

实现原则:

- 不动 detection / mapping / IP 训练侧.
- H5 旧字段保持不动; refine 只追加 optional fields.
- 论文措辞必须保守: 可以说 selective contact refinement fixes large-gap
  failures and improves the 8-session average, 不能说所有 session 都提升.

推荐 ablation table:

| 档 | gripper | hand pose |
|---|---|---|
| baseline | pinch_ratio 阈值 (`smoothing.postproc_gripper`) | raw HaMeR |
| +contact gripper | fingertip-to-obj distance + hysteresis | raw HaMeR |
| +selective HOI refine | contact gripper | rigid SE(3) refined only on large-gap frames |

## 模块概览

| 路径 | 内容 |
|---|---|
| `dexycb_pipeline/contact.py` | `min_hand_obj_dist_per_frame` + `distance_to_gripper` (hysteresis state machine, 复用 `smoothing._filter_short_runs`) |
| `dexycb_pipeline/hoi.py` | `se3_exp` (Rodrigues), `apply_se3`, `nearest_point_loss` (L_contact, ReLU²), `signed_distance_loss` (L_pen, trimesh duck-type), `temporal_loss` (L_temp), `refine_window` (LBFGS strong_wolfe) |
| `dexycb_pipeline/scripts/refine_hoi.py` | CLI: 读 H5, 可重跑 HaMeR vertices 或直接用 H5 keypoints; contact surface 可选 depth/SAM2 pcd 或 DexYCB GT pose+CAD mesh vertices; 切 window 跑 `refine_window` + 写回 H5 |
| `tools/phase4/viz_gripper_compare.py` | 4 行时序图: pinch_ratio / min_dist / gripper_ratio / gripper_contact |
| `tools/phase4/viz_hoi_refine.py` | 6 行时序图: position raw vs refined / Δposition / ΔR / |δt| / hoi_loss stack / gripper signals |
| `configs/default.yaml` | + `contact:` section (source / thr_close / thr_open / min_seg_len / fingertip_kpts) |
| `dexycb_pipeline/{pipeline,writer}.py` | 接 `cfg.gripper_source` flag + 6 个新 H5 optional 字段 (`gripper_contact`, `min_hand_obj_dist`, `position_refined`, `quat_refined_xyzw`, `hoi_delta_se3`, `hoi_loss`) |

## H5 schema 增量

```
/handpose/gripper_contact[N]      uint8     可选, gripper_source=contact 时填
/handpose/min_hand_obj_dist[N]    float32   可选, fingertip→contact surface min L2 (m)
/handpose/position_refined[N,3]   float64   可选, refine_hoi.py 后处理写
/handpose/quat_refined_xyzw[N,4]  float64   可选, refine_hoi.py 后处理写
/handpose/hoi_delta_se3[N,6]      float32   debug, [omega(3), t(3)] per frame
/handpose/hoi_loss[N,3]           float32   debug, [L_c, L_p, L_t] per frame
```

旧字段 `position / quat_xyzw / gripper / pinch_ratio / degraded /
landmarks_3d / objects` 完全不动. 跑 `gripper_source=ratio` (default) +
不跑 refine_hoi.py 时, H5 跟 commit `3156fa7` 之前 bit-identical (md5sum
确认).

## Loss 公式

```
δθ_t = (δω_t, δt_t) ∈ se(3)              # 6 dof per frame, init 0
v_refined_t = exp(δω_t) · v_init_t + δt_t  # rigid SE(3) on hand vertex

L_contact(δθ) = mean over contact frames of mean over fingertip vertex of
                ReLU(d_min - thr_close)²   # ContactPose-style hinge

L_pen(δθ)     = mean over contact frames of mean over inside-mesh vertex of
                ‖h_refined - closest_surface_point‖²
                # signed distance via trimesh; 仅 GT pose+CAD 路径

L_temp(δθ)    = mean over t of ‖δθ_t - δθ_{t-1}‖²

L_total       = λ_c · L_contact + λ_p · L_pen + λ_t · L_temp
                推荐 Layer 1b: λ_c=1.0, λ_p=0.0, λ_t=0.1
```

LBFGS strong_wolfe, 20 step per window, T=8 stride=4 滑窗.

当前推荐 selective 写回策略:

```text
contact_mask = valid
             & detect_ok
             & (thr_refine_min < min_dist_pre < thr_open)

推荐 DexYCB Layer 1b:
  contact surface = GT pose+CAD mesh vertices
  hand source     = H5 L3_metric keypoints
  thr_refine_min  = 20mm
  thr_open        = 80mm
  zero non-contact delta before writing H5
```

## 旧版 depth-pcd demo 数字

早期 demo 用 depth/seg pcd 作为 contact surface, 只看 min-distance 诊断:

| session | T | valid | contact | pre min_dist | post min_dist | Δ | |δt| 中位数 | 穿透 vertex |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20200709_142211 | 72 | 65 | 55 | 70.76 mm | 11.92 mm | -58.84 mm | 70 mm | 0 → 0 |
| 20200709_145915 | 72 | 63 | 54 | 40.42 mm | 14.64 mm | -25.78 mm | 28 mm | 0 → 0 |

观察:
- 这些数字只说明 min-distance 被优化小了, **不能证明 hand pose 变准**.
- 后续 Layer 1 GT 验证证明: depth/seg pcd surface 会偏, unconditional refine 会把
  原本准的 HaMeR hand 拉坏.
- 旋转 |δω| 几乎全 0: 单 vertex/keypoint L_contact 对旋转信号弱, rigid SE(3)
  实际主要表现为整手平移.

可视化:
- `outputs/phase4/gripper_compare_142211_836_thr20-30.png` — 4 行 gripper 对比 (Step 2)
- `outputs/phase4/hoi_refine_142211_836_thr20-80_lp10.png` — 6 行 refine 诊断 (Step 7)

## 踩过的坑

### (a) softplus(d - thr) 不是 zero-floor — 把已经接触的手推 60mm

第一版 `nearest_point_loss` 用 `softplus(d - thr_close)`. softplus 在 0 处
≈ 0.69, 即使 d=0 (完全接触) loss 仍正, opt 继续 push d 朝 -∞. 实测在
142211 上把 thumb_tip 推到物体内部 60mm.

修: 换 ReLU² hinge — `clamp(d - thr, min=0)²`. d ≤ thr → loss 0, gradient 0,
opt 不动接触帧.

### (b) Mean over fingertip 邻域 vertex 把整手拉过 obj

第二版 `nearest_point_loss` 用 KDTree 选 thumb_tip + index_tip 各 K=8 邻域
vertex (16 vertex 总), mean 这些 vertex 的 ReLU² hinge. 但其中部分 vertex
在指尖背面 (远离 obj), d 总是 > thr → mean 永远有正 loss. SE(3) rigid
"想让所有 16 vertex 都贴 obj 表面" → 平移整手 50mm 把指尖背面 vertex 也
拉到 obj 附近, 结果指尖前面 vertex 已经穿过 obj 到对面 (d 变成 obj 另一侧
的距离, 仍 > 0).

K=4 / K=1 都试过, 同样问题 — 因为 thumb_tip 邻域 vertex 跟 thumb_tip
keypoint 几何上接近, K=1 vertex 跟 keypoint 等价.

修: SE(3) rigid 物理上不能让 thumb + index 同时贴 obj 不同表面 (那需要
articulated MANO). 接受 `--opt-kpts [4]` 默认只 thumb_tip 单点 contact loss.
Mean over 1 vertex = single distance. 物理上对应"thumb 接触 obj"的 grasp
信号, 跟 ContactPose / GRAB 单 fingertip 距离阈值一致.

### (c) SE(3) rigid 旋转对单点 L_contact 无 gradient

V_init 是单 vertex 时, R · v + t 在 t 维度的 gradient = identity, 在 ω 维度
的 gradient = ∂(R·v)/∂ω = -[v]× — 当 v 接近 origin (camera frame meters)
gradient 量级 ~0.01, 远小于 t 的 1.0. LBFGS 一致性偏向 t. 实测 |δω| ≈ 0.

这是 SE(3) rigid + single-vertex contact 的本质局限. 想 refine 旋转需要
multi-vertex (matching pair), 但同 (b) 物理上只能 articulated.

### (d) LBFGS strong_wolfe 在 piecewise loss 上 RuntimeError

`signed_distance_loss` 当 V_ref 跨过 obj 表面 (inside↔outside transition),
inside set 不连续, loss 阶跃. LBFGS strong_wolfe line search 找不到下降
方向 → RuntimeError.

修: `refine_window` `try/except RuntimeError`, 失败时 `converged=False` 但
保留最近成功 step 的 V_refined / delta_se3. 实测大多数 case opt 已经做了
有效 step, RuntimeError 在末尾 polish 阶段, 不影响结果. test 不卡
`res.converged`, 只断言 `|δt| > 0`.

### (e) trimesh signed_distance origin 退化

测试用的 fake sphere stub 的 `closest_point` 在原点 (norm=0) 退化 (除以 0
→ NaN). trimesh 真实 mesh 不会触发, 但 stub 必须 fallback 到固定方向
(`+x` 单位).

### (f) DexYCB ycb_id → folder 名映射

DexYCB seg / pose_y 用 ycb_id (1-21), 但 CAD 在 `models/{folder_name}/`
where folder 是 `002_master_chef_can` 之类的字符串. dex-ycb-toolkit 提供
`_YCB_CLASSES` mapping 但本项目不引 toolkit dep, 在 `refine_hoi.py` 里
hardcoded 21 个 entry.

### (g) HaMeR detect 失败帧的 NaN 传播

HaMeR 在 7/72 帧 detect 失败 (MediaPipe 没 bbox 或 ViTDet score 低), 输出
NaN. NaN 进入 `compute_ip_detect_R` 后产生 NaN R, `Rotation.from_matrix`
SVD 失败 throw `LinAlgError`.

修: `_recompute_ee_pose` pre-check `np.isnan(L3).any()` + R 输出 NaN 也 skip,
保留 identity R + NaN position. 已加 fix.

## Layer 1 验证: refined kpts vs DexYCB GT

跑完 7 step 之后做的第一层量化验证, 拿 DexYCB `frame.joint_3d_gt[21,3]`
(MANO-fit GT, camera frame meters) 跟 raw HaMeR L3_metric / refined kpts
逐 keypoint 算 L2 err.

工具:
- `tools/phase4/eval_hoi_vs_gt.py` — 单 session, 出 JSON + console table
- `tools/phase4/run_eval_layer1.sh` — batch 8 session refine + eval + 汇总
- 8 个 `outputs/phase4/eval_layer1/eval_<session>.json` — 完整数字

8 个 cam `836212060125` source=hamer session, refine 用
`--thr-close 0.020 --thr-open 0.080 --lambda-pen 10.0`:

| session | T | refine-active | wrist Δ | thumb_tip Δ | index_tip Δ | 21-mean Δ | active-frame 21-mean Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20200709_142211 | 72 | 60 | +52.56 | +53.91 | +56.86 | **+53.07** | +57.49 |
| 20200709_142853 | 74 | 62 | +27.25 | +27.49 | +28.01 | **+26.54** | +27.45 |
| 20200709_144658 | 74 | 28 | -13.03 | -12.37 | -13.60 | **-12.89 ↓** | -21.71 |
| 20200709_144929 | 72 | 44 | +0.20 | -1.01 | +1.75 | **-0.19** | -0.26 |
| 20200709_145446 | 74 | 54 | +24.92 | +21.35 | +27.74 | **+25.27** | +28.50 |
| 20200709_145915 | 72 | 60 | +24.44 | +24.04 | +23.86 | **+24.32** | +25.53 |
| 20200709_152332 | 74 | 0 | +0.00 | +0.00 | +0.00 | **+0.00** | n/a |
| 20200709_153506 | 74 | 58 | -32.91 | -33.27 | -32.33 | **-33.91 ↓** | -40.93 |
| **AVG** | | | **+10.43** | **+10.02** | **+11.54** | **+10.27** | **+10.87** |

(Δ in mm; >0 = refined 比 raw 离 GT 更远; ↓ = refine 减 GT err)

### 旧判定: depth-pcd HOI refine 在 DexYCB 上整体 net negative

- 平均所有 keypoint 的 GT err 增加 +10mm (from raw ~16mm to refined ~26mm)
- 5/8 session net negative (refine 把 HaMeR 准的 hand 拉远)
- 2/8 session net positive (144658, 153506: raw err 高 80+ mm, refine 同时
  拉近 obj 和 GT)
- 1/8 session refine inactive (152332: thumb_tip 全程离 obj > 80mm)
- 所有 21 keypoint Δ 均匀 (+25-33mm 范围) — 符合 SE(3) rigid 整手平移的预期,
  没有 articulated 改善

### 物理解释

HaMeR 本身 (raw err 16mm) 比 "thumb_tip 应贴 obj 表面" 这个 contact heuristic
更准. SAM2 出的 obj_pcd 表面位置有 30-70mm 误差累积 (depth filter + mask
边缘), refine 朝错位的 obj 表面拉手 → 恶化 GT err.

## Layer 1b 修复: mesh-contact + selective gap trigger

旧版负优化的主因不是 `L_contact` 公式本身, 而是 **contact surface 和 trigger
都太粗**:

- 142211 上 depth/seg pcd 看到 thumb→object 中位距离约 67mm, 但 GT pose+CAD
  mesh surface 只有约 13-20mm; depth pcd 把已经合理的 hand 拉向错位表面.
- `thr_open=80mm` 会把大量"只是离物体很远"的帧也当成 contact refine, 对
  HaMeR 已经准的 session 是负优化.
- window 内 `L_temp` 会把 delta 扩散到非 contact 帧, 所以 selective trigger 后
  还要在写回前把 non-contact delta 清零.

修复后的 Layer 1 路径:

```bash
PYTHONPATH=. .venv/bin/python -m dexycb_pipeline.scripts.refine_hoi \
  --hand-source h5-kpts \
  --contact-pcd-source mesh \
  --max-points 256 \
  --thr-close 0.020 \
  --thr-refine-min 0.020 \
  --thr-open 0.080 \
  --zero-noncontact-delta \
  --device cpu
```

含义:

- `h5-kpts`: 直接用 H5 里的 21 个 HaMeR keypoints 做 rigid SE(3), 不重跑
  HaMeR mesh, 不占 GPU.
- `mesh`: DexYCB 有 GT object pose + CAD 时, 用 posed CAD vertices 做 contact
  surface, 避免 depth/seg pcd 表面偏差.
- `20mm < min_dist < 80mm`: 已经在 20mm 接触带内的帧不动; 只修明显 gap.
- `zero-noncontact-delta`: temporal loss 只作为 contact window 内正则, 不把
  correction 写到未触发的帧.

8 个 cam `836212060125` source=hamer session, 新路径结果:

| session | T | refine-active | wrist Δ | thumb_tip Δ | index_tip Δ | 21-mean Δ | active-frame 21-mean Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20200709_142211 | 72 | 18 | +0.70 | +0.71 | +1.25 | **+0.65** | +2.33 |
| 20200709_142853 | 74 | 21 | +1.96 | +2.07 | +1.99 | **+1.98** | +5.66 |
| 20200709_144658 | 74 | 23 | -3.59 | -2.72 | -3.03 | **-3.63 ↓** | -5.05 |
| 20200709_144929 | 72 | 30 | +1.41 | +0.37 | +2.23 | **+0.90** | +1.41 |
| 20200709_145446 | 74 | 28 | +2.47 | +0.14 | +4.51 | **+2.99** | +5.67 |
| 20200709_145915 | 72 | 53 | +2.82 | +2.29 | +2.42 | **+2.53** | +3.01 |
| 20200709_152332 | 74 | 37 | -13.54 | -15.31 | -15.76 | **-15.27 ↓** | -17.75 |
| 20200709_153506 | 74 | 43 | -24.61 | -24.73 | -24.11 | **-25.16 ↓** | -40.95 |
| **AVG** | | | **-4.05** | **-4.65** | **-3.81** | **-4.38 ↓** | **-5.71 ↓** |

(Δ in mm; >0 = refined 比 raw 离 GT 更远; ↓ = refine 减 GT err)

### 新判定: 平均正优化, 但 per-session mixed

- 旧 depth-pcd path: AVG 21-mean Δ **+10.27mm** → 负优化.
- 新 mesh-contact + selective gap path: AVG 21-mean Δ **-4.38mm** → 平均改善.
- 改善主要来自 152332 / 153506 这类 raw HaMeR 与 object 有明显 gap 的 session.
- 142211 / 142853 / 144929 / 145446 / 145915 仍有 0.6-3.0mm 小幅恶化, 所以
  paper 里不能写成"所有 session 都提升"; 更准确说法是:
  **selective rigid contact refine fixes large-gap failures and improves the
  8-session average, while near-contact frames should be left unchanged.**

### 两个 caveat

1. **DexYCB 是 HaMeR 主场**: HaMeR 训练数据跟 DexYCB 同 distribution,
   raw err 才能压到 16mm. 在 lab 实采 (新相机角度 / 光照 / 手型) raw err
   通常 30-50mm, refine 那时**可能** net positive. 这个 plan 一开始就是冲
   lab 实采去的, DexYCB 只是 prototype. **lab 实采上重测是 follow-up 必做**.
2. **算法本身可用, 但必须 selective**: 新路径已经把平均 Δ 从 +10.27mm
   拉到 -4.38mm. 后续还能继续加 HaMeR confidence / inter-frame jitter /
   raw L3 自洽性 trigger, 减少小幅恶化 session.

### 对 paper 的影响

- **Contact gripper (Step 1-3)** 不依赖 hand pose 精度, 独立 binary 信号,
  Layer 1 数字不影响, 仍可写主 contribution.
- **HOI refine (Step 4-7)** 可以从"负优化"恢复为 selective ablation:
  新路径平均改善, 但 per-session mixed.
- abstract 仍不能 claim "joint HOI optimization improves all hand poses";
  可 claim "selective contact refinement reduces large hand-object gaps and
  improves average DexYCB keypoint error in our 8-session check".
- 跨 repo IP A/B 建议先跑 `contact gripper` 和 `selective HOI refine` 两档,
  不再跑旧 depth-pcd unconditional refine.

### Follow-up 该跑的实验

1. 在 lab 实采上跑 `contact gripper` vs `selective HOI refine` A/B (没 GT,
   但可看 IP success rate / replay stability).
2. 继续收紧 selective trigger: 用 HaMeR confidence / inter-frame jitter /
   raw L3 自洽性判断哪些大 gap 真的是 hand pose 错, 减少 142853 / 145446
   这类小幅恶化 session.
3. Lab 实采没有 GT CAD mesh 时, 需要重新评估 SAM2/depth pcd 的 surface bias;
   不应直接把 DexYCB mesh-contact 数字外推到 lab.

## 下一步 / 范围之外

- **下游 IP A/B 训练**: 跨 repo, 不在本 plan. IP 项目可读新字段
  (`gripper_contact`, `position_refined`, `quat_refined_xyzw`) 做对照实验.
  建议只跑 `contact gripper` 和 `selective HOI refine`, 不跑旧 depth-pcd
  unconditional refine.
- **Articulated MANO refine**: 需要改 `detection.py` 暴露 MANO params +
  可微 MANO forward, 是 plan A++ 不在 A+ 范围内. 主要场景: 多 fingertip
  同时接触 obj 的 fine pinch.
- **Lab 实采迁移**: contact gripper + HOI refine 接口同, 但 lab 端通常无 GT
  pose/CAD mesh. 此时 `--contact-pcd-source mesh` 不可用, 只能回到
  SAM2/depth pcd 或外部 CAD registration; 必须重新验证 surface bias.
- **Approach direction (z 轴) refine**: plan 写的 "approach direction
  adjusted by contact normal" 破坏 IP `mapping.compute_ip_detect_R` 的几何
  contract, 留 paper discussion section.
