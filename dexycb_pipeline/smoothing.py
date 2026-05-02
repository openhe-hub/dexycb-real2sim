"""Offline-only sequence smoothing.

每个函数都拿到完整序列 + valid mask, 用全局 / 双向算法:
  - position : CubicSpline gap-fill (内部) + savgol_filter
  - rotation : RotationSpline (knot decimation 实现 low-pass)
  - gripper  : 线性 interp + medfilt + run-length scrub

这跟 teleop 的 OneEuro / per-step SLERP / hysteresis 在概念上不一样:
没有 "未来未知" 的约束, 双向滤波严格优于因果滤波.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import medfilt, savgol_filter
from scipy.spatial.transform import Rotation, RotationSpline


# 标识符: 失败时输出的 identity quat (xyzw)
_IDENTITY_QUAT_XYZW = np.array([0.0, 0.0, 0.0, 1.0])


def smooth_positions(pos: np.ndarray, valid: np.ndarray, t: np.ndarray,
                     window: int = 15, polyorder: int = 3) -> np.ndarray:
    """位置序列平滑: 内部 gap-fill + savgol.

    Args:
        pos: (N, 3) raw 位置, invalid 帧可以是 NaN.
        valid: (N,) bool.
        t: (N,) timestamps.
        window, polyorder: savgol 参数.

    Returns:
        (N, 3) float64. valid range 之外保留原值 (NaN if invalid).
    """
    out = pos.copy().astype(np.float64)
    # 强制所有 invalid 帧的 position 为 NaN, 避免 detector 误检测的脏数据
    # (anchors_ok=True 但 frame-level valid=False 时 raw pos 仍是 detector 输出)
    out[~valid] = np.nan
    if not valid.any():
        return out

    valid_idx = np.where(valid)[0]
    first, last = int(valid_idx[0]), int(valid_idx[-1])

    # Interior invalid frames: 用 CubicSpline 在 valid range 内插
    interior_invalid = np.where(~valid)[0]
    interior_invalid = interior_invalid[
        (interior_invalid >= first) & (interior_invalid <= last)
    ]
    if len(interior_invalid) > 0:
        if len(valid_idx) >= 4:
            cs = CubicSpline(t[valid_idx], pos[valid_idx], axis=0, extrapolate=False)
            out[interior_invalid] = cs(t[interior_invalid])
        else:
            for axis in range(3):
                out[interior_invalid, axis] = np.interp(
                    t[interior_invalid], t[valid_idx], pos[valid_idx, axis]
                )

    # savgol 仅在 valid 范围 [first, last] 上跑; 范围外保留 NaN.
    n_inside = last - first + 1
    if n_inside >= polyorder + 2:
        w = min(window, n_inside)
        if w % 2 == 0:
            w -= 1
        if w >= polyorder + 2:
            out[first:last + 1] = savgol_filter(
                out[first:last + 1], window_length=w, polyorder=polyorder, axis=0
            )
    return out


def smooth_rotations(R_seq: np.ndarray, valid: np.ndarray, t: np.ndarray,
                     knot_stride: int = 3) -> np.ndarray:
    """旋转序列平滑: 用 valid 帧抽稀作 knots, RotationSpline 双向插值.

    Args:
        R_seq: (N, 3, 3). invalid 帧可以是 identity 占位.
        valid: (N,) bool.
        t: (N,) timestamps.
        knot_stride: knots 用每 k 个 valid 帧 (>1 时实现 low-pass).

    Returns:
        (N, 4) float64 quaternion in xyzw. valid range 外用 identity 占位.
    """
    out = np.tile(_IDENTITY_QUAT_XYZW, (len(t), 1)).astype(np.float64)
    valid_idx = np.where(valid)[0]
    if len(valid_idx) < 2:
        if len(valid_idx) == 1:
            q = Rotation.from_matrix(R_seq[valid_idx[0]]).as_quat()
            out[valid_idx[0]] = q
        return out

    # 抽稀 knots, 但保留首尾 valid
    if knot_stride > 1:
        sampled = list(valid_idx[::knot_stride])
        if sampled[0] != int(valid_idx[0]):
            sampled.insert(0, int(valid_idx[0]))
        if sampled[-1] != int(valid_idx[-1]):
            sampled.append(int(valid_idx[-1]))
        knots = np.asarray(sorted(set(int(i) for i in sampled)))
    else:
        knots = valid_idx

    if len(knots) < 2:
        knots = valid_idx

    R_knots = Rotation.from_matrix(R_seq[knots])
    spline = RotationSpline(t[knots], R_knots)

    # 仅在 knot 范围内 evaluate; 范围外保持 identity
    in_range = (t >= t[knots[0]]) & (t <= t[knots[-1]])
    if in_range.any():
        out[in_range] = spline(t[in_range]).as_quat()
    return out


def postproc_gripper(ratio: np.ndarray, valid: np.ndarray,
                     thr_close: float, thr_open: float,
                     med_window: int = 5, min_seg_len: int = 10) -> np.ndarray:
    """ratio → 二值 gripper, 加 medfilt + run-length scrub.

    Args:
        ratio: (N,) float, 可含 NaN.
        valid: (N,) bool.
        thr_close, thr_open: 阈值 (closed if ratio < mid, open otherwise; deadband 用于双轨记录).
        med_window: medfilt kernel size (奇数).
        min_seg_len: 短于这个长度的 binary segment 被丢弃, 用前一段值替代.

    Returns:
        (N,) uint8: 1 = closed, 0 = open.
    """
    n = len(ratio)
    if n == 0:
        return np.zeros(0, dtype=np.uint8)

    r = ratio.copy().astype(np.float64)
    valid_idx = np.where(valid)[0]
    if len(valid_idx) == 0:
        return np.zeros(n, dtype=np.uint8)

    # 在 valid range 内线性 interp 填补 invalid;
    # 范围外用最近 valid 帧的值 (constant extrapolation, np.interp 默认)
    invalid_idx = np.where(~valid)[0]
    if len(invalid_idx) > 0:
        r[invalid_idx] = np.interp(invalid_idx, valid_idx, ratio[valid_idx])

    # medfilt 要求奇数 kernel
    if med_window % 2 == 0:
        med_window += 1
    if med_window > 1 and n >= med_window:
        r = medfilt(r, kernel_size=med_window)

    mid = 0.5 * (thr_close + thr_open)
    g = (r < mid).astype(np.uint8)   # 1 = closed (small ratio), 0 = open

    return _filter_short_runs(g, min_seg_len)


def _filter_short_runs(g: np.ndarray, min_len: int) -> np.ndarray:
    """长度 < min_len 的 run 用前一段值替代."""
    out = g.copy()
    n = len(g)
    if n == 0 or min_len <= 1:
        return out

    transitions = np.where(np.diff(g) != 0)[0] + 1
    starts = np.concatenate([[0], transitions, [n]])

    for i in range(len(starts) - 1):
        s = int(starts[i])
        e = int(starts[i + 1])
        if (e - s) < min_len and i > 0:
            out[s:e] = out[s - 1]
    return out
