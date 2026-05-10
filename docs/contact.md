# Contact-aware gripper + 最小 HOI optimization

本文档记录 `dexycb-real2sim` 在 [Plan A+](../../plans/) 下加的两件事:

1. **Contact gripper** — 替换 `smoothing.postproc_gripper` 的
   `pinch_ratio` 阈值启发式, 改用 fingertip → SAM2 object pcd 最近距离 +
   hysteresis state machine.
2. **Rigid SE(3) HOI refine** — 离线后处理已有 H5, 用
   `L_contact + L_pen + L_temp` 三项 loss 在 contact 帧对 HaMeR 输出的
   hand pose 做最小可微 refine, 输出 `position_refined / quat_refined_xyzw`
   等新 H5 字段.

跨 7 个 step 实现 (commits `0136f7b → a5dee60`), 不动 detection / mapping /
IP 训练侧, 旧 H5 字段 bit-identical (md5sum 验证).

paper 卖点: real2sim 段不再"全是 wrapper", 多了
`L_contact (ReLU² hinge) + L_pen (signed-distance ²) + L_temp (frame-level smoothness)`
三个有公式的 loss term, 可挂 ablation table 三档:

| 档 | gripper | hand pose |
|---|---|---|
| baseline | pinch_ratio 阈值 (`smoothing.postproc_gripper`) | raw HaMeR |
| +contact gripper | fingertip-to-obj distance + hysteresis | raw HaMeR |
| +HOI refine | (同 contact) | rigid SE(3) refined w/ L_c+L_p+L_t |

## 模块概览

| 路径 | 内容 |
|---|---|
| `dexycb_pipeline/contact.py` | `min_hand_obj_dist_per_frame` + `distance_to_gripper` (hysteresis state machine, 复用 `smoothing._filter_short_runs`) |
| `dexycb_pipeline/hoi.py` | `se3_exp` (Rodrigues), `apply_se3`, `nearest_point_loss` (L_contact, ReLU²), `signed_distance_loss` (L_pen, trimesh duck-type), `temporal_loss` (L_temp), `refine_window` (LBFGS strong_wolfe) |
| `dexycb_pipeline/scripts/refine_hoi.py` | CLI: 读 H5 + 重跑 HaMeR forward 拿 778 vertex + 21 keypoint + build object pcd (SAM2/GT seg) + 切 window 跑 `refine_window` + 写回 H5 |
| `tools/phase4/viz_gripper_compare.py` | 4 行时序图: pinch_ratio / min_dist / gripper_ratio / gripper_contact |
| `tools/phase4/viz_hoi_refine.py` | 6 行时序图: position raw vs refined / Δposition / ΔR / |δt| / hoi_loss stack / gripper signals |
| `configs/default.yaml` | + `contact:` section (source / thr_close / thr_open / min_seg_len / fingertip_kpts) |
| `dexycb_pipeline/{pipeline,writer}.py` | 接 `cfg.gripper_source` flag + 6 个新 H5 optional 字段 (`gripper_contact`, `min_hand_obj_dist`, `position_refined`, `quat_refined_xyzw`, `hoi_delta_se3`, `hoi_loss`) |

## H5 schema 增量

```
/handpose/gripper_contact[N]      uint8     可选, gripper_source=contact 时填
/handpose/min_hand_obj_dist[N]    float32   可选, fingertip→obj pcd min L2 (m)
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
                默认 λ_c=1.0, λ_p=0.0 (Step 5) / 10.0 (Step 6), λ_t=0.1
```

LBFGS strong_wolfe, 20 step per window, T=8 stride=4 滑窗.

## DexYCB 实测数字

5 个 demo session 跑 (cam `836212060125`, source=hamer, GT seg, GT pose+CAD):

| session | T | valid | contact | pre min_dist | post min_dist | Δ | |δt| 中位数 | 穿透 vertex |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20200709_142211 | 72 | 65 | 55 | 70.76 mm | 11.92 mm | -58.84 mm | 70 mm | 0 → 0 |
| 20200709_145915 | 72 | 63 | 54 | 40.42 mm | 14.64 mm | -25.78 mm | 28 mm | 0 → 0 |

观察:
- thumb_tip 单 keypoint 在多数 grasp session 上离 obj 表面 30-70mm (HaMeR 倾向 conservative reconstruction). HOI refine 把 thumb 拉到 thr_close (8-20mm) 以内, |δt| 跟 pre min_dist 大约 1:1.
- 旋转 |δω| 几乎全 0: 单 vertex L_contact 对旋转无 gradient (rigid 旋转单点 = 平移, 算法等价于纯平移). 想让旋转有信号需要 multi-vertex (e.g. fingertip+wrist 双 keypoint), 但 SE(3) 多点 contact 物理上需要 articulated, 见 (b) 踩坑.
- DexYCB HaMeR 输出本身 init 穿透 = 0 (HaMeR 训练 loss 已 avoid penetration), L_pen 是 insurance policy 而非主要驱动. lab 实采上更值得开.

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

### 判定: HOI refine 在 DexYCB 上整体 net negative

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

### 两个 caveat (不能急着否定 refine)

1. **DexYCB 是 HaMeR 主场**: HaMeR 训练数据跟 DexYCB 同 distribution,
   raw err 才能压到 16mm. 在 lab 实采 (新相机角度 / 光照 / 手型) raw err
   通常 30-50mm, refine 那时**可能** net positive. 这个 plan 一开始就是冲
   lab 实采去的, DexYCB 只是 prototype. **lab 实采上重测是 follow-up 必做**.
2. **算法本身没错**: 144658 / 153506 两个 session refine 让 err 减少 13/34mm
   — 算法能 work, 只是 default trigger 太广. 加 selective trigger
   (e.g. "raw L3 自洽性差 / HaMeR ViT confidence 低 / inter-frame jitter 大"
   才 refine) 可能救回来.

### 对 paper 的影响

- **Contact gripper (Step 1-3)** 不依赖 hand pose 精度, 独立 binary 信号,
  Layer 1 数字不影响, 仍可写主 contribution.
- **HOI refine (Step 4-7)** 不该作为 IP 训练主路径 push, 应当 demote 到
  "exploratory ablation" 章节, 并附 Layer 1 数字 + caveat.
- abstract 不能 claim "joint HOI optimization improves hand pose accuracy"
  — 数据不支持.
- 跨 repo IP A/B 暂时不跑 +HOI refine 这一档, 省训练成本.

### Follow-up 该跑的实验

1. 在 GT object pose + GT object surface 上跑 refine (排除 SAM2 obj pcd 噪音
   作为变量) → 看 refine 算法本身在 noise-free 输入下能否改善
2. 在 lab 实采上跑 refine vs raw (没 GT, 但可看 IP success rate)
3. Selective trigger: 用 HaMeR confidence / inter-frame jitter / raw L3 自洽性
   决定单帧是否 refine, 而不是无条件对所有 contact 帧 refine

## 下一步 / 范围之外

- **下游 IP A/B 训练**: 跨 repo, 不在本 plan. 完成本文 milestone 后 IP 项目
  可读新字段 (`gripper_contact`, `position_refined`, `quat_refined_xyzw`)
  做对照实验.
- **Articulated MANO refine**: 需要改 `detection.py` 暴露 MANO params +
  可微 MANO forward, 是 plan A++ 不在 A+ 范围内. 主要场景: 多 fingertip
  同时接触 obj 的 fine pinch.
- **Lab 实采迁移**: contact gripper + HOI refine 接口同, 但 lab 端无 GT
  pose, L_pen 退化为 0 (无 mesh), L_contact 用 SAM2 obj pcd 也 OK. 验证
  另起.
- **Approach direction (z 轴) refine**: plan 写的 "approach direction
  adjusted by contact normal" 破坏 IP `mapping.compute_ip_detect_R` 的几何
  contract, 留 paper discussion section.
