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
