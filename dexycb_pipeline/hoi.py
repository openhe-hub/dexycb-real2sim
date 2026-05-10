"""Rigid SE(3) hand-pose refinement with contact + temp losses.

Step 4 of HOI plan. 优化变量是 per-frame 6-dof rigid transform δθ ∈ se(3),
作用在 hand vertex 上做整体平移旋转, 不动 MANO articulation. 不需要可微
MANO, 不引 pytorch3d.

短窗口 batched: T=8 帧一组, stride=4 (调用方负责切窗); LBFGS 20 step per
window. 单边 refine: object pose (来自 SAM2 pcd 或 GT) 不动.

Loss:
    L_total = λ_c · L_contact(δθ)        + λ_t · L_temp(δθ)
    Step 6 加: + λ_p · L_pen(δθ, mesh)

L_contact = mean over contact frames of mean over all hand_verts of
            softplus(min_dist(v(δθ), obj_pcd) - thr_close).
            nearest-point index forward 时 detach (标准 NN-loss).

L_temp = mean over t of ‖δθ_t - δθ_{t-1}‖²  (sum over 6 dof)

API:
    se3_exp(omega, t)             axis-angle Rodrigues → R, t
    apply_se3(V, R, t)            (T,N,3) under (T,3,3)+(T,3)
    nearest_point_loss(...)       L_contact
    temporal_loss(delta_se3)      L_temp
    refine_window(...)            LBFGS loop, 返回 RefineResult
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch


def se3_exp(omega: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rodrigues axis-angle → rotation matrix.

    Args:
        omega: (..., 3) rotation vector (axis × angle).
        t:     (..., 3) translation (passthrough).

    Returns:
        R:     (..., 3, 3) rotation matrix.
        t:     (..., 3) same as input.

    R = I + sin(θ)·K̂ + (1 - cos(θ))·K̂²
        K̂ = [k]× ; k = ω/θ (单位轴); θ = ‖ω‖
    """
    *bdims, _ = omega.shape
    theta = torch.linalg.vector_norm(omega, dim=-1, keepdim=True)
    theta_safe = torch.clamp(theta, min=1e-8)
    k = omega / theta_safe

    zero = torch.zeros(*bdims, device=omega.device, dtype=omega.dtype)
    K = torch.stack([
        torch.stack([zero,        -k[..., 2],  k[..., 1]], dim=-1),
        torch.stack([k[..., 2],   zero,       -k[..., 0]], dim=-1),
        torch.stack([-k[..., 1],  k[..., 0],   zero      ], dim=-1),
    ], dim=-2)  # (..., 3, 3)

    sin_t = torch.sin(theta).unsqueeze(-1)
    cos_t = torch.cos(theta).unsqueeze(-1)
    eye = torch.eye(3, device=omega.device, dtype=omega.dtype).expand(*bdims, 3, 3)

    R = eye + sin_t * K + (1.0 - cos_t) * (K @ K)
    return R, t


def apply_se3(V: torch.Tensor, R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """V_refined = R @ V + t (per frame).

    Args:
        V: (T, N, 3)  hand vertex per frame.
        R: (T, 3, 3)  rotation per frame.
        t: (T, 3)     translation per frame.

    Returns:
        (T, N, 3) refined vertex.
    """
    return torch.einsum("tnk,tjk->tnj", V, R) + t.unsqueeze(1)


def nearest_point_loss(
    hand_verts: torch.Tensor,        # (T, N, 3)
    obj_pcd_padded: torch.Tensor,    # (T, P, 3) NaN-padded (合并多 K 物体)
    contact_mask: torch.Tensor,      # (T,) bool
    thr_close: float,
) -> torch.Tensor:
    """L_contact: 仅 contact 帧, mean over hand vertex of ReLU(d - thr)².

    ContactPose 风格 hinge (ReLU²): d ≤ thr → 0, d > thr → 二次惩罚.
    不用 softplus 因为 softplus(0) = ln(2) ≈ 0.69 不是 0-floor, 会把已经
    接触的手继续往物体内部推 (实测 142211 上推手 60mm).

    Mean over all input hand vertex. Caller 通过 fingertip_idx (refine_window
    的 V_for_contact 子集) 选只有指尖接触面的少量 vertex (默认 K=1 per
    keypoint 即 2 vertex 总), 避免指尖背面 vertex 把整手拉过 obj.

    Nearest-point index forward 时 detach (PyTorch min(dim=) 默认就 detach
    index, 只对距离值 backprop). Frames 里 obj_pcd 全 NaN 的跳过.
    """
    if contact_mask.sum() == 0:
        return torch.zeros((), device=hand_verts.device, dtype=hand_verts.dtype)

    losses = []
    for t in range(hand_verts.shape[0]):
        if not bool(contact_mask[t]):
            continue
        h = hand_verts[t]                              # (N, 3)
        o = obj_pcd_padded[t]                          # (P, 3)
        mask = ~torch.isnan(o[:, 0])
        if mask.sum() == 0:
            continue
        o_valid = o[mask]                              # (Pv, 3)
        diff = h.unsqueeze(1) - o_valid.unsqueeze(0)   # (N, Pv, 3)
        d2 = (diff * diff).sum(dim=-1)                 # (N, Pv)
        d_per_vert, _ = d2.min(dim=-1)                 # (N,) per hand vertex min
        d = torch.sqrt(torch.clamp(d_per_vert, min=1e-12))
        excess = torch.clamp(d - thr_close, min=0.0)
        losses.append((excess * excess).mean())
    if not losses:
        return torch.zeros((), device=hand_verts.device, dtype=hand_verts.dtype)
    return torch.stack(losses).mean()


def temporal_loss(delta_se3: torch.Tensor) -> torch.Tensor:
    """L_temp: (T, 6) → mean over t of ‖δθ_t - δθ_{t-1}‖²."""
    if delta_se3.shape[0] < 2:
        return torch.zeros((), device=delta_se3.device, dtype=delta_se3.dtype)
    diff = delta_se3[1:] - delta_se3[:-1]
    return (diff * diff).sum(dim=-1).mean()


def signed_distance_loss(
    hand_verts: torch.Tensor,        # (T, N, 3) — 整 hand 全 vertex
    obj_meshes,                       # list[Optional[mesh-like]] len T
    contact_mask: torch.Tensor,      # (T,) bool
) -> torch.Tensor:
    """L_pen: 仅 contact 帧, 仅 inside-mesh vertex 的 ‖h - closest_surface‖² 之 mean.

    obj_meshes[t] 必须是 trimesh.Trimesh-兼容: 暴露
        mesh.proximity.signed_distance(h_np) → (N,) float (+ outside, - inside)
        mesh.proximity.closest_point(h_np) → (closest[N,3], dist, id)
    None 帧跳过 (无 GT pose / 无 CAD).

    可微策略: SDF / closest_point 在 forward 时 detach (numpy via trimesh),
    用 (h_inside - closest_target_detached)² 让 gradient 沿 push-out 方向走.
    每个 closure 重算 inside_mask + closest, 因 V_ref 在 opt 中动.
    """
    if contact_mask.sum() == 0 or obj_meshes is None:
        return torch.zeros((), device=hand_verts.device, dtype=hand_verts.dtype)

    losses = []
    for t in range(hand_verts.shape[0]):
        if not bool(contact_mask[t]):
            continue
        mesh = obj_meshes[t]
        if mesh is None:
            continue
        h = hand_verts[t]
        h_np = h.detach().cpu().numpy().astype(np.float64)
        try:
            sd = mesh.proximity.signed_distance(h_np)   # + outside, - inside
        except Exception:
            continue
        inside = sd < 0
        if not bool(np.any(inside)):
            continue
        try:
            closest_pts, _dist, _id = mesh.proximity.closest_point(h_np[inside])
        except Exception:
            continue
        target = torch.tensor(
            closest_pts.astype(np.float32),
            device=hand_verts.device, dtype=hand_verts.dtype,
        )
        idx_inside = torch.tensor(np.where(inside)[0], device=hand_verts.device)
        h_inside = h.index_select(0, idx_inside)
        diff = h_inside - target
        losses.append((diff * diff).sum(dim=-1).mean())
    if not losses:
        return torch.zeros((), device=hand_verts.device, dtype=hand_verts.dtype)
    return torch.stack(losses).mean()


@dataclass
class RefineResult:
    refined_V: np.ndarray         # (T, N, 3) float32 — 优化后的 hand vertex
    delta_se3: np.ndarray         # (T, 6) float32 — [omega(3), t(3)]
    loss_contact: np.ndarray      # (T,) float32 — per-frame contact loss (diagnostic)
    loss_temp: float              # 标量 L_temp 平均
    loss_pen: float               # 0 here; Step 6 加
    converged: bool               # LBFGS 是否正常结束 (无 NaN/RuntimeError)
    final_loss: float             # closure 最终 loss


def refine_window(
    V_init: np.ndarray,           # (T, N, 3) hand vertex initial (camera frame, m)
    obj_pcd: np.ndarray,          # (T, K, P, 3) NaN-padded multi-object pcd
    contact_mask: np.ndarray,     # (T,) bool
    thr_close: float = 0.008,
    lambda_contact: float = 1.0,
    lambda_pen: float = 0.0,
    lambda_temp: float = 0.1,
    lbfgs_steps: int = 20,
    lbfgs_max_eval: int = 25,
    device: str = "cpu",
    fingertip_idx=None,
    obj_meshes=None,
) -> RefineResult:
    """LBFGS 窗口 refine. 非 contact 帧 δθ 也参与 L_temp 但不进 L_contact / L_pen.

    Args:
        V_init: (T, N, 3) hand vertex 初始位置 (camera frame, 米).
        obj_pcd: (T, K, P, 3) NaN-padded multi-object 点云 (用于 L_contact).
        contact_mask: (T,) bool, True = 该帧参与 L_contact / L_pen.
        thr_close, lambda_*, lbfgs_*: opt 超参. lambda_pen=0 → 不算 L_pen
                                                 (Step 5 default).
        device: "cpu" | "cuda".
        fingertip_idx: optional list/array of int — 仅这些 vertex idx 参与
                       L_contact (e.g. fingertip 邻域). None → V 全部 vertex.
                       L_pen 始终用全 V (整手防穿透).
                       δθ 始终作用在全 V_init 上.
        obj_meshes: optional list[Optional[trimesh.Trimesh-like]] len T —
                    L_pen 的 mesh 源 (DexYCB GT pose+CAD), None 帧跳过.
                    Step 6 + DexYCB GT 路径下传入; 不传等于 lambda_pen=0.
    """
    T, N, _ = V_init.shape
    if obj_pcd.shape[0] != T:
        raise ValueError(f"frame count mismatch: V={T} obj={obj_pcd.shape[0]}")
    if contact_mask.shape != (T,):
        raise ValueError(f"contact_mask must be ({T},), got {contact_mask.shape}")

    device_t = torch.device(device)
    dtype = torch.float32

    K, P = obj_pcd.shape[1], obj_pcd.shape[2]
    obj_flat = obj_pcd.reshape(T, K * P, 3).astype(np.float32, copy=False)

    V_t = torch.tensor(V_init.astype(np.float32, copy=False), dtype=dtype, device=device_t)
    obj_t = torch.tensor(obj_flat, dtype=dtype, device=device_t)
    contact_t = torch.tensor(contact_mask, dtype=torch.bool, device=device_t)
    ft_idx_t = (
        torch.tensor(np.asarray(fingertip_idx, dtype=np.int64), device=device_t)
        if fingertip_idx is not None else None
    )

    delta = torch.zeros(T, 6, dtype=dtype, device=device_t, requires_grad=True)

    optimizer = torch.optim.LBFGS(
        [delta],
        max_iter=lbfgs_steps,
        max_eval=lbfgs_steps * lbfgs_max_eval,   # 给 line search 足够 budget
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
        line_search_fn="strong_wolfe",
    )

    last_loss = [float("nan")]

    def closure():
        optimizer.zero_grad()
        omega, t = delta[:, :3], delta[:, 3:]
        R, _ = se3_exp(omega, t)
        V_ref = apply_se3(V_t, R, t)
        V_for_contact = V_ref if ft_idx_t is None else V_ref[:, ft_idx_t, :]
        L_c = nearest_point_loss(V_for_contact, obj_t, contact_t, thr_close)
        if lambda_pen > 0 and obj_meshes is not None:
            L_p = signed_distance_loss(V_ref, obj_meshes, contact_t)
        else:
            L_p = torch.zeros((), device=device_t, dtype=dtype)
        L_t = temporal_loss(delta)
        loss = lambda_contact * L_c + lambda_pen * L_p + lambda_temp * L_t
        loss.backward()
        last_loss[0] = float(loss.item())
        return loss

    converged = True
    try:
        optimizer.step(closure)
    except RuntimeError:
        converged = False
        last_loss[0] = float("nan")

    with torch.no_grad():
        omega_f, t_f = delta[:, :3], delta[:, 3:]
        R_f, _ = se3_exp(omega_f, t_f)
        V_refined_t = apply_se3(V_t, R_f, t_f)
        V_refined = V_refined_t.cpu().numpy().astype(np.float32)
        L_temp_val = float(temporal_loss(delta).item())
        if obj_meshes is not None and lambda_pen > 0:
            L_pen_val = float(signed_distance_loss(
                V_refined_t, obj_meshes, contact_t,
            ).item())
        else:
            L_pen_val = 0.0

    # Per-frame contact loss for diagnostic (numpy, after optimization).
    per_frame = np.zeros(T, dtype=np.float32)
    ft_idx_np = (
        np.asarray(fingertip_idx, dtype=np.int64)
        if fingertip_idx is not None else None
    )
    for ti in range(T):
        if not bool(contact_mask[ti]):
            continue
        o = obj_flat[ti]
        mask = ~np.isnan(o[:, 0])
        if not mask.any():
            continue
        o_valid = o[mask]
        V_for_diag = V_refined[ti] if ft_idx_np is None else V_refined[ti, ft_idx_np, :]
        diff = V_for_diag[:, None, :] - o_valid[None, :, :]
        d_min = np.sqrt(np.maximum((diff * diff).sum(-1).min(-1), 1e-24))
        per_frame[ti] = float(np.maximum(d_min - thr_close, 0.0).mean())

    return RefineResult(
        refined_V=V_refined,
        delta_se3=delta.detach().cpu().numpy().astype(np.float32),
        loss_contact=per_frame,
        loss_temp=L_temp_val,
        loss_pen=L_pen_val,
        converged=converged,
        final_loss=last_loss[0],
    )
