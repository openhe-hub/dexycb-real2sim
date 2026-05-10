"""Contact-based gripper signal: hand-to-object distance + hysteresis.

替代 smoothing.postproc_gripper 的 pinch_ratio 阈值 gripper. 取 fingertip
(thumb_tip / index_tip 邻域 keypoint 或 mesh 顶点) 到 SAM2 object pcd 的最近
距离, 物理含义直接 (指尖到物体表面), 阈值有量纲 (米), 不踩 pinch_ratio 的
失败模式 (细物体 pinch 紧, 桌面接触, 半捏摇摆).

接 pipeline 时:
  fingertip_t = L3[:, [4, 8], :]                   # (T, 2, 3) 拇指尖+食指尖
  min_dist    = min_hand_obj_dist_per_frame(fingertip_t, obj_pcd_t)
  gripper     = distance_to_gripper(min_dist, valid, ...)

接 hoi.py 时同套接口, 只是 fingertip_t 换成 778 vertex 的 fingertip 邻域.
"""
from __future__ import annotations

import numpy as np

from .smoothing import _filter_short_runs


def _min_dist_single(hand_pts: np.ndarray, obj_pts: np.ndarray) -> float:
    """单帧 hand 点集到 obj 点集的 min L2 distance.

    NaN 点跳过 (object pcd 是 NaN-padded). 任一侧无有效点 → NaN.
    """
    if hand_pts.size == 0 or obj_pts.size == 0:
        return float("nan")
    h = hand_pts.reshape(-1, 3)
    o = obj_pts.reshape(-1, 3)
    h = h[~np.isnan(h).any(axis=1)]
    o = o[~np.isnan(o).any(axis=1)]
    if len(h) == 0 or len(o) == 0:
        return float("nan")
    # (Nh, 1, 3) - (1, No, 3) → (Nh, No, 3); fingertip 子集 Nh 一般 ≤ 30,
    # obj pcd P=1024 max → < 30k pair 内存可接受, 无需 KDTree.
    diff = h[:, None, :] - o[None, :, :]
    dist = np.sqrt((diff * diff).sum(axis=-1))
    return float(dist.min())


def min_hand_obj_dist_per_frame(
    hand_pts_t: np.ndarray,
    obj_pcd_t: np.ndarray,
) -> np.ndarray:
    """Per-frame fingertip → object pcd 最近距离.

    Args:
        hand_pts_t: (T, N, 3) fingertip subset (keypoint 或 mesh vertex), NaN 容忍.
        obj_pcd_t:  (T, K, P, 3) NaN-padded multi-object pcd (object_pcd.build_frame_object_pcd 出).

    Returns:
        (T,) float32. 全 NaN 帧返回 NaN.
    """
    if hand_pts_t.ndim != 3 or hand_pts_t.shape[-1] != 3:
        raise ValueError(f"hand_pts_t must be (T, N, 3), got {hand_pts_t.shape}")
    if obj_pcd_t.ndim != 4 or obj_pcd_t.shape[-1] != 3:
        raise ValueError(f"obj_pcd_t must be (T, K, P, 3), got {obj_pcd_t.shape}")
    T = hand_pts_t.shape[0]
    if obj_pcd_t.shape[0] != T:
        raise ValueError(
            f"frame count mismatch: hand={T} obj={obj_pcd_t.shape[0]}"
        )
    out = np.empty(T, dtype=np.float32)
    for t in range(T):
        out[t] = _min_dist_single(hand_pts_t[t], obj_pcd_t[t])
    return out


def distance_to_gripper(
    min_dist: np.ndarray,
    valid: np.ndarray,
    thr_close: float = 0.008,
    thr_open: float = 0.015,
    min_seg_len: int = 8,
) -> np.ndarray:
    """Hand-obj 最近距离 → binary gripper, hysteresis state machine.

    规则 (per frame):
        dist < thr_close  → state = closed (1)
        dist > thr_open   → state = open   (0)
        deadband 内       → 保持上一帧 state
        NaN / invalid     → 保持上一帧 state

    初始 state = open (0). 末尾过 smoothing._filter_short_runs 抹掉
    长度 < min_seg_len 的毛刺.

    Args:
        min_dist: (T,) float, m. NaN 容忍.
        valid:    (T,) bool, pipeline-level frame validity.
        thr_close: 触发 close 的距离上限 (m). 默认 8mm.
        thr_open:  触发 open  的距离下限 (m). 默认 15mm. 必须 ≥ thr_close.
        min_seg_len: 短于这个长度的 binary segment 被替换为前段值.

    Returns:
        (T,) uint8: 1=closed, 0=open.
    """
    if thr_close > thr_open:
        raise ValueError(
            f"thr_close ({thr_close}) must be <= thr_open ({thr_open})"
        )
    if len(min_dist) != len(valid):
        raise ValueError(
            f"length mismatch: min_dist={len(min_dist)} valid={len(valid)}"
        )
    n = len(min_dist)
    if n == 0:
        return np.zeros(0, dtype=np.uint8)

    g = np.zeros(n, dtype=np.uint8)
    state = 0
    for i in range(n):
        if not valid[i] or np.isnan(min_dist[i]):
            g[i] = state
            continue
        d = float(min_dist[i])
        if d < thr_close:
            state = 1
        elif d > thr_open:
            state = 0
        g[i] = state

    return _filter_short_runs(g, min_seg_len)
