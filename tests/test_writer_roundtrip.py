"""writer.write_h5 ↔ read_h5_as_run round-trip.

主要保护点:
  - Step 3 加的 /handpose/{gripper_contact, min_hand_obj_dist} optional 字段
    在 None / 非 None 两种情况下 round-trip 完整 (无值 → 读回也 None;
    有值 → 数值 / dtype / shape 一致, NaN 也守住)
  - 旧字段 /handpose/{gripper, pinch_ratio, position, ...} 不受影响
  - read_h5_as_run 对没有 contact 字段的旧 H5 仍然能读 (向后兼容)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dexycb_pipeline.writer import RunOutputs, read_h5_as_run, write_h5


def _synth_run(T: int = 5, with_contact: bool = False) -> RunOutputs:
    rng = np.random.default_rng(0)
    quat = np.zeros((T, 4), dtype=np.float64)
    quat[:, 3] = 1.0  # identity xyzw
    quat_wxyz = np.column_stack([quat[:, 3], quat[:, :3]])
    run = RunOutputs(
        session_id="test_session",
        camera_serial="test_cam",
        source="hamer",
        mapping="ip-detect",
        fps=30.0,
        K_color=(500.0, 500.0, 320.0, 240.0),
        mano_side="right",
        frame_idx=np.arange(T, dtype=np.int32),
        t_seconds=(np.arange(T) / 30.0).astype(np.float64),
        valid=np.ones(T, dtype=bool),
        position=rng.normal(size=(T, 3)).astype(np.float64),
        quat_xyzw=quat,
        quat_wxyz=quat_wxyz,
        gripper=np.array([0, 0, 1, 1, 0], dtype=np.uint8),
        pinch_ratio=np.array([6.0, 5.0, 3.5, 3.0, 4.5], dtype=np.float32),
        degraded=np.zeros(T, dtype=bool),
        L3_metric=rng.normal(size=(T, 21, 3)).astype(np.float64),
        L3_valid=np.ones((T, 21), dtype=bool),
    )
    if with_contact:
        run.gripper_contact = np.array([0, 0, 1, 1, 1], dtype=np.uint8)
        # 含 NaN 验证 float32 NaN round-trip
        run.min_hand_obj_dist = np.array(
            [0.080, 0.020, 0.005, np.nan, 0.012], dtype=np.float32
        )
    return run


def test_roundtrip_without_contact(tmp_path: Path):
    run = _synth_run(with_contact=False)
    out_path = tmp_path / "no_contact.h5"
    write_h5(out_path, run)
    r2 = read_h5_as_run(out_path)
    assert r2.gripper_contact is None
    assert r2.min_hand_obj_dist is None
    # 老字段 bit-identical
    assert np.array_equal(r2.gripper, run.gripper)
    assert np.array_equal(r2.pinch_ratio, run.pinch_ratio)
    assert np.allclose(r2.position, run.position)
    assert np.array_equal(r2.frame_idx, run.frame_idx)


def test_roundtrip_with_contact(tmp_path: Path):
    run = _synth_run(with_contact=True)
    out_path = tmp_path / "with_contact.h5"
    write_h5(out_path, run)
    r2 = read_h5_as_run(out_path)
    assert r2.gripper_contact is not None
    assert r2.gripper_contact.dtype == np.uint8
    assert r2.gripper_contact.shape == (5,)
    assert np.array_equal(r2.gripper_contact, run.gripper_contact)
    assert r2.min_hand_obj_dist is not None
    assert r2.min_hand_obj_dist.dtype == np.float32
    assert r2.min_hand_obj_dist.shape == (5,)
    # NaN 守住, 其它位置数值一致
    md_in, md_out = run.min_hand_obj_dist, r2.min_hand_obj_dist
    assert np.isnan(md_out[3])
    finite_mask = ~np.isnan(md_in)
    assert np.allclose(md_out[finite_mask], md_in[finite_mask], atol=1e-6)
    # 老字段不被 contact 路径污染
    assert np.array_equal(r2.gripper, run.gripper)
    assert np.array_equal(r2.pinch_ratio, run.pinch_ratio)


def test_roundtrip_with_hoi_refined(tmp_path: Path):
    """Step 5 加的 4 个 refined 字段 round-trip."""
    run = _synth_run(with_contact=True)
    T = len(run.frame_idx)
    rng = np.random.default_rng(1)
    run.position_refined = rng.normal(size=(T, 3)).astype(np.float64)
    qref = np.zeros((T, 4), dtype=np.float64)
    qref[:, 3] = 1.0
    run.quat_refined_xyzw = qref
    run.hoi_delta_se3 = rng.normal(size=(T, 6)).astype(np.float32) * 0.01
    run.hoi_loss = rng.uniform(0, 0.05, size=(T, 3)).astype(np.float32)

    out_path = tmp_path / "with_refined.h5"
    write_h5(out_path, run)
    r2 = read_h5_as_run(out_path)
    for k in ("position_refined", "quat_refined_xyzw", "hoi_delta_se3", "hoi_loss"):
        a, b = getattr(run, k), getattr(r2, k)
        assert b is not None, f"{k} round-trip lost"
        assert b.shape == a.shape
        assert b.dtype == a.dtype
        assert np.allclose(a, b, atol=1e-6), f"{k} value mismatch"
    # 老字段不被污染
    assert np.array_equal(r2.gripper, run.gripper)
    assert np.array_equal(r2.gripper_contact, run.gripper_contact)


def test_old_h5_without_contact_fields_still_reads(tmp_path: Path):
    """模拟 Step 3 之前产物 (无 /handpose/gripper_contact 也无 min_hand_obj_dist).

    通过先写入再用 h5py 删字段, 验证 read_h5_as_run 不挂.
    """
    import h5py
    run = _synth_run(with_contact=True)
    out_path = tmp_path / "stripped.h5"
    write_h5(out_path, run)
    with h5py.File(out_path, "r+") as f:
        del f["handpose/gripper_contact"]
        del f["handpose/min_hand_obj_dist"]
    r2 = read_h5_as_run(out_path)
    assert r2.gripper_contact is None
    assert r2.min_hand_obj_dist is None
    assert np.array_equal(r2.gripper, run.gripper)
