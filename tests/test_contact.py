"""contact.min_hand_obj_dist_per_frame + distance_to_gripper 测试.

覆盖: 已知几何 / NaN-padded obj pcd / 多物体 / 帧独立 / hysteresis 状态机
/ deadband / NaN 保持 state / invalid 保持 state / 短 run scrub / 入参校验.
"""
from __future__ import annotations

import numpy as np
import pytest

from dexycb_pipeline.contact import (
    distance_to_gripper,
    min_hand_obj_dist_per_frame,
)


# -------- min_hand_obj_dist_per_frame --------

def test_min_dist_known_geometry():
    """两 fingertip 在 (0,0,0) 和 (0.01,0,0); obj 点 (0.005,0,0). min = 0.005m."""
    hand = np.array([[[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]]], dtype=np.float32)  # (1, 2, 3)
    obj = np.array(
        [[[[0.005, 0.0, 0.0], [0.05, 0.0, 0.0]]]], dtype=np.float32
    )  # (1, 1, 2, 3)
    d = min_hand_obj_dist_per_frame(hand, obj)
    assert d.shape == (1,)
    assert d.dtype == np.float32
    assert abs(d[0] - 0.005) < 1e-6


def test_min_dist_skips_nan_in_obj():
    """obj pcd NaN-padded, 跳过 NaN 找真实最近."""
    hand = np.array([[[0.0, 0.0, 0.0]]], dtype=np.float32)
    obj = np.full((1, 1, 4, 3), np.nan, dtype=np.float32)
    obj[0, 0, 0] = [0.02, 0.0, 0.0]
    obj[0, 0, 2] = [0.50, 0.0, 0.0]
    d = min_hand_obj_dist_per_frame(hand, obj)
    assert abs(d[0] - 0.02) < 1e-6


def test_min_dist_skips_nan_in_hand():
    """hand 部分点 NaN, 跳过 NaN 用余下点."""
    hand = np.array(
        [[[np.nan, np.nan, np.nan], [0.0, 0.0, 0.0]]], dtype=np.float32
    )
    obj = np.array([[[[0.007, 0.0, 0.0]]]], dtype=np.float32)
    d = min_hand_obj_dist_per_frame(hand, obj)
    assert abs(d[0] - 0.007) < 1e-6


def test_min_dist_all_nan_returns_nan():
    hand = np.full((1, 2, 3), np.nan, dtype=np.float32)
    obj = np.full((1, 1, 4, 3), np.nan, dtype=np.float32)
    d = min_hand_obj_dist_per_frame(hand, obj)
    assert np.isnan(d[0])


def test_min_dist_multi_object_global_min():
    """K=2 物体, 一个 0.03m 一个 0.005m. 取全局最小 0.005m."""
    hand = np.array([[[0.0, 0.0, 0.0]]], dtype=np.float32)
    obj = np.zeros((1, 2, 1, 3), dtype=np.float32)
    obj[0, 0, 0] = [0.03, 0.0, 0.0]
    obj[0, 1, 0] = [0.005, 0.0, 0.0]
    d = min_hand_obj_dist_per_frame(hand, obj)
    assert abs(d[0] - 0.005) < 1e-6


def test_min_dist_per_frame_independent():
    """T=3 帧独立计算."""
    hand = np.zeros((3, 1, 3), dtype=np.float32)
    obj = np.zeros((3, 1, 1, 3), dtype=np.float32)
    obj[0, 0, 0] = [0.001, 0.0, 0.0]
    obj[1, 0, 0] = [0.010, 0.0, 0.0]
    obj[2, 0, 0] = [0.050, 0.0, 0.0]
    d = min_hand_obj_dist_per_frame(hand, obj)
    assert np.allclose(d, [0.001, 0.010, 0.050], atol=1e-6)


def test_min_dist_input_validation():
    with pytest.raises(ValueError):
        min_hand_obj_dist_per_frame(np.zeros((3, 2)), np.zeros((3, 1, 4, 3)))
    with pytest.raises(ValueError):
        min_hand_obj_dist_per_frame(np.zeros((3, 2, 3)), np.zeros((3, 1, 4)))
    with pytest.raises(ValueError):
        min_hand_obj_dist_per_frame(np.zeros((3, 2, 3)), np.zeros((4, 1, 4, 3)))


# -------- distance_to_gripper --------

def test_gripper_step_close_then_open():
    """单调远→近→远, 触发 0 → 1 → 0."""
    md = np.array(
        [0.020, 0.020, 0.020,
         0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005,
         0.020, 0.020, 0.020, 0.020, 0.020, 0.020, 0.020, 0.020],
        dtype=np.float32,
    )
    valid = np.ones_like(md, dtype=bool)
    g = distance_to_gripper(md, valid, thr_close=0.008, thr_open=0.015, min_seg_len=2)
    assert g.dtype == np.uint8
    assert g[0] == 0
    assert g[3] == 1
    assert g[10] == 1
    assert g[11] == 0


def test_gripper_deadband_holds_initial_open():
    """全程在 [thr_close, thr_open] deadband 内, 保持初始 open."""
    md = np.full(20, 0.011, dtype=np.float32)
    valid = np.ones(20, dtype=bool)
    g = distance_to_gripper(md, valid, thr_close=0.008, thr_open=0.015, min_seg_len=2)
    assert (g == 0).all()


def test_gripper_deadband_after_close_stays_closed():
    """先 close 触发后进 deadband, 保持 closed."""
    md = np.array(
        [0.005, 0.005, 0.005,
         0.011, 0.011, 0.011, 0.011, 0.011],
        dtype=np.float32,
    )
    valid = np.ones_like(md, dtype=bool)
    g = distance_to_gripper(md, valid, thr_close=0.008, thr_open=0.015, min_seg_len=2)
    assert g[0] == 1
    assert g[5] == 1
    assert g[7] == 1


def test_gripper_nan_holds_state():
    """NaN 帧保持 state. 末尾 open 段拉到 ≥ min_seg_len 避免被短 run scrub 抹掉."""
    md = np.array(
        [0.005, 0.005, np.nan, np.nan, 0.005, 0.020, 0.020], dtype=np.float32
    )
    valid = np.ones_like(md, dtype=bool)
    g = distance_to_gripper(md, valid, thr_close=0.008, thr_open=0.015, min_seg_len=2)
    assert g[0] == 1
    assert g[1] == 1
    assert g[2] == 1
    assert g[3] == 1
    assert g[4] == 1
    assert g[5] == 0
    assert g[6] == 0


def test_gripper_invalid_holds_state():
    """invalid 帧保持 state, 即使 dist 越阈."""
    md = np.array([0.005, 0.005, 0.020, 0.020, 0.005], dtype=np.float32)
    valid = np.array([True, True, False, False, True])
    g = distance_to_gripper(md, valid, thr_close=0.008, thr_open=0.015, min_seg_len=2)
    assert g[0] == 1
    assert g[2] == 1
    assert g[3] == 1
    assert g[4] == 1


def test_gripper_short_segment_scrubbed():
    """1 帧 close 毛刺 + min_seg_len=3 → 被 _filter_short_runs 抹掉."""
    md = np.array(
        [0.020, 0.020, 0.005, 0.020, 0.020, 0.020], dtype=np.float32
    )
    valid = np.ones_like(md, dtype=bool)
    g = distance_to_gripper(md, valid, thr_close=0.008, thr_open=0.015, min_seg_len=3)
    assert (g == 0).all()


def test_gripper_validation():
    with pytest.raises(ValueError):
        distance_to_gripper(
            np.zeros(3, dtype=np.float32),
            np.zeros(3, dtype=bool),
            thr_close=0.02,
            thr_open=0.01,
        )
    with pytest.raises(ValueError):
        distance_to_gripper(
            np.zeros(3, dtype=np.float32),
            np.zeros(2, dtype=bool),
        )


def test_gripper_empty():
    g = distance_to_gripper(
        np.zeros(0, dtype=np.float32), np.zeros(0, dtype=bool)
    )
    assert g.shape == (0,)
    assert g.dtype == np.uint8
