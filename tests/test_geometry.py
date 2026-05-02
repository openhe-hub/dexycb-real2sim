"""mapping 不变量 + (Phase 1 加合成相机 lifting 测试)."""
from __future__ import annotations

import math

import numpy as np

from dexycb_pipeline.detection import lift_uv_to_camera
from dexycb_pipeline.mapping import (
    chirality_flip_if_left,
    compute_ip_detect_R,
    compute_pinch_ratio,
    compute_position,
)


def _good_L3() -> np.ndarray:
    """合成 21-keypoint hand: 拇指张到 +x, 手指延 +y."""
    L3 = np.zeros((21, 3))
    L3[0] = [0.00, 0.00, 0.00]      # wrist (anchor)
    L3[1] = [-0.02, 0.02, 0.00]     # thumb mcp
    L3[4] = [-0.05, 0.05, 0.00]     # thumb tip
    L3[5] = [0.02, 0.02, 0.00]      # index mcp
    L3[8] = [0.05, 0.05, 0.00]      # index tip
    L3[9] = [0.00, 0.04, 0.00]
    L3[12] = [0.01, 0.07, 0.00]     # middle tip
    L3[13] = [0.02, 0.04, 0.00]
    L3[16] = [0.04, 0.07, 0.00]     # ring tip
    L3[17] = [0.04, 0.04, 0.00]
    L3[20] = [0.06, 0.07, 0.00]
    return L3


def test_R_columns_orthonormal():
    L3 = _good_L3()
    R, deg = compute_ip_detect_R(L3)
    assert R is not None and not deg
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)


def test_R_det_plus_one():
    R, _ = compute_ip_detect_R(_good_L3())
    assert math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-9)


def test_swap_thumb_index_flips_x():
    L3 = _good_L3()
    R1, _ = compute_ip_detect_R(L3)
    L3_swap = L3.copy()
    L3_swap[4], L3_swap[8] = L3[8].copy(), L3[4].copy()
    R2, _ = compute_ip_detect_R(L3_swap)
    assert np.allclose(R2[:, 0], -R1[:, 0])


def test_chirality_flip_left_preserves_det():
    R, _ = compute_ip_detect_R(_good_L3())
    R_left = chirality_flip_if_left(R, "left")
    assert math.isclose(float(np.linalg.det(R_left)), 1.0, abs_tol=1e-9)
    assert np.allclose(R_left[:, 0], -R[:, 0])
    assert np.allclose(R_left[:, 2], -R[:, 2])
    # right-hand: no-op
    assert np.allclose(chirality_flip_if_left(R, "right"), R)


def test_pinch_ratio_invariant_under_uniform_scale():
    L3 = _good_L3()
    r1 = compute_pinch_ratio(L3)
    r2 = compute_pinch_ratio(L3 * 5.0)
    assert math.isclose(r1, r2, rel_tol=1e-9)


def test_position_is_pinch_midpoint():
    L3 = _good_L3()
    p = compute_position(L3)
    assert np.allclose(p, (L3[4] + L3[8]) / 2.0)


def test_palm_collinear_with_thumb_index_axis_degraded():
    L3 = _good_L3()
    # 把 wrist 放在 thumb-index 中点, z_proj 必为 0 → degraded / None
    L3[0] = (L3[4] + L3[8]) / 2.0
    R, deg = compute_ip_detect_R(L3)
    assert R is None or deg


def test_thumb_equals_index_returns_none():
    L3 = _good_L3()
    L3[8] = L3[4].copy()
    R, deg = compute_ip_detect_R(L3)
    assert R is None and deg


def test_lift_synthetic_pinhole():
    """已知 (X, Y, Z) → 用 K 投到 (u, v) → lift 反投 → 误差 < 1mm."""
    K = (500.0, 500.0, 320.0, 240.0)
    fx, fy, cx, cy = K
    P = np.array([0.10, -0.05, 0.60])  # camera frame meters
    u = fx * P[0] / P[2] + cx
    v = fy * P[1] / P[2] + cy
    depth_mm = np.full((480, 640), int(round(P[2] * 1000)), dtype=np.uint16)
    seg = np.full((480, 640), 255, dtype=np.uint8)
    P_back = lift_uv_to_camera(u, v, depth_mm, seg, K,
                               hand_label=255, nbhd_radius=2)
    assert P_back is not None
    assert np.allclose(P, P_back, atol=1e-3), f"expected {P}, got {P_back}"


def test_lift_falls_back_when_hand_pixels_missing():
    """neighborhood 全是物体 (seg != hand_label) → fallback 到 any-valid-depth."""
    K = (500.0, 500.0, 320.0, 240.0)
    depth_mm = np.full((480, 640), 600, dtype=np.uint16)
    seg = np.full((480, 640), 5, dtype=np.uint8)   # 全是物体类
    P = lift_uv_to_camera(320.0, 240.0, depth_mm, seg, K,
                          hand_label=255, nbhd_radius=2)
    assert P is not None
    assert math.isclose(P[2], 0.6, abs_tol=1e-6)


def test_lift_returns_none_when_all_zero_depth():
    K = (500.0, 500.0, 320.0, 240.0)
    depth_mm = np.zeros((480, 640), dtype=np.uint16)
    seg = np.full((480, 640), 255, dtype=np.uint8)
    P = lift_uv_to_camera(320.0, 240.0, depth_mm, seg, K,
                          hand_label=255, nbhd_radius=2)
    assert P is None


def test_lift_out_of_bounds_returns_none():
    K = (500.0, 500.0, 320.0, 240.0)
    depth_mm = np.full((480, 640), 600, dtype=np.uint16)
    seg = np.full((480, 640), 255, dtype=np.uint8)
    assert lift_uv_to_camera(-5.0, 240.0, depth_mm, seg, K) is None
    assert lift_uv_to_camera(1000.0, 240.0, depth_mm, seg, K) is None
    assert lift_uv_to_camera(320.0, -5.0, depth_mm, seg, K) is None
    assert lift_uv_to_camera(320.0, 1000.0, depth_mm, seg, K) is None
