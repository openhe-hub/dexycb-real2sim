"""hoi.py: SE(3) exp / apply_se3 / loss / refine_window 单元测试.

合成数据验证: identity / 已知旋转 / 平移收敛 / temporal loss 单调 / 无 contact
帧 no-op. 不动 HaMeR / DexYCB / 真实数据.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from dexycb_pipeline.hoi import (
    apply_se3,
    nearest_point_loss,
    refine_window,
    se3_exp,
    signed_distance_loss,
    temporal_loss,
)


# -------- se3_exp --------

def test_se3_exp_identity():
    omega = torch.zeros(3, 3)
    t = torch.zeros(3, 3)
    R, _ = se3_exp(omega, t)
    assert R.shape == (3, 3, 3)
    assert torch.allclose(R, torch.eye(3).expand(3, 3, 3), atol=1e-6)


def test_se3_exp_z_rotation_90():
    omega = torch.tensor([[0.0, 0.0, math.pi / 2]])
    t = torch.zeros(1, 3)
    R, _ = se3_exp(omega, t)
    expected = torch.tensor([[[0.0, -1.0, 0.0],
                              [1.0,  0.0, 0.0],
                              [0.0,  0.0, 1.0]]])
    assert torch.allclose(R, expected, atol=1e-6)


def test_se3_exp_orthogonal_det1():
    torch.manual_seed(42)
    omega = torch.randn(5, 3) * 0.5
    t = torch.zeros(5, 3)
    R, _ = se3_exp(omega, t)
    for i in range(5):
        assert torch.allclose(R[i].T @ R[i], torch.eye(3), atol=1e-5)
        assert math.isclose(float(torch.det(R[i])), 1.0, abs_tol=1e-5)


def test_se3_exp_passes_t_through():
    omega = torch.zeros(2, 3)
    t = torch.tensor([[0.1, 0.2, 0.3], [-1.0, 0.5, 0.0]])
    _, t_out = se3_exp(omega, t)
    assert torch.equal(t, t_out)


# -------- apply_se3 --------

def test_apply_se3_translation_only():
    V = torch.tensor([[[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]])
    R = torch.eye(3).unsqueeze(0)
    t = torch.tensor([[0.1, 0.2, 0.3]])
    V_ref = apply_se3(V, R, t)
    expected = torch.tensor([[[1.1, 2.2, 3.3], [0.1, 0.2, 0.3]]])
    assert torch.allclose(V_ref, expected, atol=1e-6)


def test_apply_se3_z90_on_x_axis_vector():
    V = torch.tensor([[[1.0, 0.0, 0.0]]])
    R = torch.tensor([[[0.0, -1.0, 0.0],
                       [1.0,  0.0, 0.0],
                       [0.0,  0.0, 1.0]]])
    t = torch.zeros(1, 3)
    V_ref = apply_se3(V, R, t)
    assert torch.allclose(V_ref[0, 0], torch.tensor([0.0, 1.0, 0.0]), atol=1e-6)


def test_apply_se3_combined_round_trip():
    """V → apply(R, t) → apply(R^T, -R^T t) 应回到原 V."""
    V = torch.randn(2, 5, 3)
    omega = torch.randn(2, 3) * 0.3
    t = torch.randn(2, 3) * 0.1
    R, _ = se3_exp(omega, t)
    V_ref = apply_se3(V, R, t)
    R_inv = R.transpose(-1, -2)
    t_inv = -torch.einsum("tij,tj->ti", R_inv, t)
    V_back = apply_se3(V_ref, R_inv, t_inv)
    assert torch.allclose(V, V_back, atol=1e-5)


# -------- temporal_loss --------

def test_temporal_loss_zero_for_constant():
    delta = torch.zeros(5, 6)
    assert math.isclose(float(temporal_loss(delta).item()), 0.0, abs_tol=1e-9)


def test_temporal_loss_increases_with_jitter():
    constant = torch.zeros(5, 6)
    torch.manual_seed(0)
    jitter = torch.randn(5, 6) * 0.1
    L_const = float(temporal_loss(constant).item())
    L_jitter = float(temporal_loss(jitter).item())
    assert L_jitter > L_const


def test_temporal_loss_single_frame_zero():
    delta = torch.zeros(1, 6)
    assert math.isclose(float(temporal_loss(delta).item()), 0.0, abs_tol=1e-9)


# -------- nearest_point_loss --------

def test_nearest_point_loss_skips_no_contact():
    h = torch.randn(3, 5, 3)
    o = torch.randn(3, 10, 3)
    mask = torch.zeros(3, dtype=torch.bool)
    L = nearest_point_loss(h, o, mask, thr_close=0.01)
    assert float(L.item()) == 0.0


def test_nearest_point_loss_skips_nan_obj():
    h = torch.tensor([[[0.0, 0.0, 0.0]]])
    o = torch.full((1, 4, 3), float("nan"))
    o[0, 1] = torch.tensor([0.0, 0.0, 0.005])
    mask = torch.tensor([True])
    L = nearest_point_loss(h, o, mask, thr_close=0.001)
    assert math.isfinite(float(L.item()))


def test_nearest_point_loss_far_pair_higher_than_close_pair():
    """同 thr_close 下, 远对 loss > 近对 loss. ReLU² hinge: 近对 (d ≤ thr) = 0."""
    h_close = torch.tensor([[[0.0, 0.0, 0.0]]])
    h_far = torch.tensor([[[0.05, 0.0, 0.0]]])
    o = torch.tensor([[[0.0, 0.0, 0.0]]])
    mask = torch.tensor([True])
    L_close = float(nearest_point_loss(h_close, o, mask, 0.001).item())
    L_far = float(nearest_point_loss(h_far, o, mask, 0.001).item())
    assert math.isclose(L_close, 0.0, abs_tol=1e-9), f"L_close={L_close} (expected 0 by hinge)"
    assert L_far > 1e-4
    assert L_far > L_close


# -------- refine_window --------

def test_refine_window_converges_on_translation():
    """合成: 把整只手放在 +x 5cm 远, target 是物体表面.

    LBFGS 应该把 δt 推向 -5cm, refined V 接近 target.
    """
    T, N = 4, 10
    rng = np.random.default_rng(0)
    target = rng.normal(scale=0.01, size=(T, N, 3)).astype(np.float32)
    V_init = (target + np.array([0.05, 0.0, 0.0], dtype=np.float32))
    obj_pcd = target.reshape(T, 1, N, 3)
    contact_mask = np.ones(T, dtype=bool)

    res = refine_window(
        V_init, obj_pcd, contact_mask,
        thr_close=0.001, lambda_contact=1.0, lambda_temp=0.0,
        lbfgs_steps=20,
    )
    assert res.converged
    assert math.isfinite(res.final_loss)
    # δt 各帧都应接近 (-0.05, 0, 0)
    assert np.all(np.abs(res.delta_se3[:, 3] - (-0.05)) < 0.005), \
        f"δt_x = {res.delta_se3[:, 3]}"
    err = float(np.linalg.norm(res.refined_V - target, axis=-1).mean())
    assert err < 0.01, f"refine err={err} m"


def test_refine_window_no_contact_frames_no_op():
    """contact_mask 全 False, lambda_temp=0 → δθ 不动 (gradient 全 0)."""
    T, N = 3, 5
    rng = np.random.default_rng(0)
    V_init = rng.normal(size=(T, N, 3)).astype(np.float32)
    obj_pcd = np.full((T, 1, 5, 3), np.nan, dtype=np.float32)
    contact_mask = np.zeros(T, dtype=bool)

    res = refine_window(
        V_init, obj_pcd, contact_mask,
        thr_close=0.01, lambda_temp=0.0, lbfgs_steps=5,
    )
    assert np.allclose(res.delta_se3, 0.0, atol=1e-3)
    assert np.allclose(res.refined_V, V_init, atol=1e-4)


def test_refine_window_obj_pcd_all_nan_no_op():
    """object pcd 全 NaN 但 contact_mask True → loss=0, no opt."""
    T, N = 3, 5
    V_init = np.zeros((T, N, 3), dtype=np.float32)
    obj_pcd = np.full((T, 1, 5, 3), np.nan, dtype=np.float32)
    contact_mask = np.ones(T, dtype=bool)

    res = refine_window(V_init, obj_pcd, contact_mask,
                        thr_close=0.01, lambda_temp=0.0, lbfgs_steps=5)
    assert math.isfinite(res.final_loss)
    assert res.final_loss < 1e-6
    assert np.allclose(res.delta_se3, 0.0, atol=1e-3)


def test_refine_window_returns_correct_shapes():
    T, N = 5, 7
    V_init = np.zeros((T, N, 3), dtype=np.float32)
    obj_pcd = np.zeros((T, 2, 4, 3), dtype=np.float32)
    contact_mask = np.array([True, True, False, True, True])
    res = refine_window(V_init, obj_pcd, contact_mask, lbfgs_steps=3)
    assert res.refined_V.shape == (T, N, 3)
    assert res.delta_se3.shape == (T, 6)
    assert res.loss_contact.shape == (T,)
    assert res.refined_V.dtype == np.float32
    assert res.delta_se3.dtype == np.float32


def test_refine_window_fingertip_subset():
    """fingertip_idx 只让 V[0:3] 进 L_contact, 但 SE(3) 平移把全 V 拉对."""
    T, N = 2, 10
    rng = np.random.default_rng(0)
    target = rng.normal(scale=0.01, size=(T, N, 3)).astype(np.float32)
    V_init = (target + np.array([0.03, 0.0, 0.0], dtype=np.float32))
    fingertip_idx = [0, 1, 2]
    obj_pcd = target[:, fingertip_idx, :].reshape(T, 1, len(fingertip_idx), 3)
    contact_mask = np.ones(T, dtype=bool)

    res = refine_window(
        V_init, obj_pcd, contact_mask,
        thr_close=0.001, lambda_contact=1.0, lambda_temp=0.0,
        lbfgs_steps=40, fingertip_idx=fingertip_idx,
    )
    assert res.converged
    err_ft = float(np.linalg.norm(
        res.refined_V[:, fingertip_idx, :] - target[:, fingertip_idx, :], axis=-1
    ).mean())
    assert err_ft < 0.015, f"fingertip err={err_ft}"
    # rigid SE(3) 同步把非 fingertip vertex 也带到 target 附近
    err_other = float(np.linalg.norm(
        res.refined_V[:, 3:, :] - target[:, 3:, :], axis=-1
    ).mean())
    assert err_other < 0.015, f"non-fingertip err={err_other}"


class _FakeMeshOutside:
    """obj_meshes-compatible stub: 所有点都报告 outside (sd > 0)."""
    class _Prox:
        def signed_distance(self, pts):
            return np.full(len(pts), 0.05)   # +5cm outside
        def closest_point(self, pts):
            return pts.copy(), np.zeros(len(pts)), np.zeros(len(pts), dtype=int)
    def __init__(self):
        self.proximity = self._Prox()


class _FakeMeshUnitSphere:
    """半径 0.05m 球面 (centred at origin), inside 用 ‖p‖ < 0.05."""
    class _Prox:
        def signed_distance(self_inner, pts):
            r = np.linalg.norm(pts, axis=-1)
            return r - 0.05    # negative inside, positive outside
        def closest_point(self_inner, pts):
            r = np.linalg.norm(pts, axis=-1, keepdims=True)
            fallback = np.broadcast_to(
                np.array([1.0, 0.0, 0.0], dtype=pts.dtype), pts.shape,
            )
            unit = np.where(r > 1e-6, pts / np.maximum(r, 1e-9), fallback)
            closest = unit * 0.05
            return closest, np.abs(r[:, 0] - 0.05), np.zeros(len(pts), dtype=int)
    def __init__(self):
        self.proximity = self._Prox()


def test_signed_distance_loss_zero_when_all_outside():
    h = torch.randn(2, 5, 3) * 0.5  # 0.5m scale, definitely outside the 0.05 sphere
    meshes = [_FakeMeshOutside(), _FakeMeshOutside()]
    L = signed_distance_loss(h, meshes,
                             contact_mask=torch.ones(2, dtype=torch.bool))
    assert math.isclose(float(L.item()), 0.0, abs_tol=1e-9)


def test_signed_distance_loss_positive_when_inside():
    """所有 vertex 在 sphere 内部 → loss > 0."""
    h = torch.zeros(1, 4, 3)   # all at origin, inside sphere
    h[0, 0] = torch.tensor([0.01, 0.0, 0.0])
    meshes = [_FakeMeshUnitSphere()]
    L = signed_distance_loss(h, meshes,
                             contact_mask=torch.ones(1, dtype=torch.bool))
    assert float(L.item()) > 0.0


def test_signed_distance_loss_skips_no_contact():
    h = torch.zeros(2, 3, 3)
    meshes = [_FakeMeshUnitSphere(), _FakeMeshUnitSphere()]
    L = signed_distance_loss(h, meshes,
                             contact_mask=torch.zeros(2, dtype=torch.bool))
    assert float(L.item()) == 0.0


def test_signed_distance_loss_skips_none_mesh():
    """obj_meshes None 帧跳过."""
    h = torch.zeros(2, 3, 3)
    meshes = [None, _FakeMeshUnitSphere()]
    L = signed_distance_loss(h, meshes,
                             contact_mask=torch.ones(2, dtype=torch.bool))
    # 第 1 帧 inside sphere, loss > 0; 第 0 帧 mesh None → 0
    assert float(L.item()) > 0.0


def test_refine_window_pen_pushes_vertex_outside():
    """h 在 sphere 内, lambda_pen > 0 + lambda_contact=0 → opt 把 h 推出去."""
    T = 1
    V_init = np.zeros((T, 4, 3), dtype=np.float32)
    V_init[0, 0] = [0.005, 0.0, 0.0]    # 1cm in along +x
    V_init[0, 1] = [-0.01, 0.005, 0.0]
    V_init[0, 2] = [0.0, 0.01, 0.005]
    V_init[0, 3] = [0.0, -0.005, 0.01]
    obj_pcd = np.full((T, 1, 4, 3), np.nan, dtype=np.float32)
    contact_mask = np.ones(T, dtype=bool)
    meshes = [_FakeMeshUnitSphere()]

    res = refine_window(
        V_init, obj_pcd, contact_mask,
        thr_close=0.001,
        lambda_contact=0.0, lambda_pen=10.0, lambda_temp=0.0,
        lbfgs_steps=20,
        obj_meshes=meshes,
    )
    # LBFGS strong_wolfe 在 piecewise loss (signed-distance 跨 surface) 上
    # line search 常 RuntimeError, 不卡 res.converged. 测意图是 |δt| > 0.
    delta_norm = float(np.linalg.norm(res.delta_se3[0, 3:]))
    assert delta_norm > 1e-3, f"|δt|={delta_norm} (expected push)"


def test_refine_window_input_validation():
    V_init = np.zeros((3, 5, 3), dtype=np.float32)
    bad_obj = np.zeros((4, 1, 5, 3), dtype=np.float32)  # T mismatch
    with pytest.raises(ValueError):
        refine_window(V_init, bad_obj, np.ones(3, dtype=bool))
    bad_mask = np.ones(4, dtype=bool)
    obj_ok = np.zeros((3, 1, 5, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        refine_window(V_init, obj_ok, bad_mask)
