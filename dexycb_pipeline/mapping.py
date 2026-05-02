"""IP appendix I 三点法 + pinch ratio + 手性翻转。

Vendored from agent/tiago/hand_teleop_ui/server.py:209-289 (Instant Policy
paper appendix I). 纯几何 — offline 跟 teleop 用同一份。

Convention:
  X = jaws       (拇指尖 → 食指尖, gripper 开合方向)
  Y = palm normal (右手系自动生成)
  Z = approach   (从手腕指向 pinch 中点, gripper 朝物体方向)

Anchor = wrist (MediaPipe landmark 0).
EE position center = midpoint(thumb_tip[4], index_tip[8]).
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


IP_PARALLEL_MIN = 0.30  # palm-axis 与 thumb-index axis 几乎平行时 R 退化


def compute_ip_detect_R(L3: np.ndarray) -> Tuple[Optional[np.ndarray], bool]:
    """从 21 个 3D keypoints 算 EE rotation matrix。

    Args:
        L3: shape (21, 3), camera frame meters. MediaPipe keypoint order.

    Returns:
        (R, degraded). R is (3,3) rotation matrix or None when geometry is
        degenerate (return code). degraded=True flags ill-conditioned axes
        even when R is computable — caller should mark frame as low-quality.
    """
    p_thumb, p_index, p_palm = L3[4], L3[8], L3[0]
    centre = (p_thumb + p_index) / 2.0

    x_raw = p_index - p_thumb
    nx = float(np.linalg.norm(x_raw))
    if nx < 1e-6:
        return None, True
    gripper_x = x_raw / nx

    z_raw = centre - p_palm
    nz_raw = float(np.linalg.norm(z_raw))
    if nz_raw < 1e-6:
        return None, True
    z_proj = z_raw - (z_raw @ gripper_x) * gripper_x
    nz = float(np.linalg.norm(z_proj))
    if nz < 1e-8:
        return None, True
    gripper_z = z_proj / nz

    gripper_y = np.cross(gripper_z, gripper_x)
    R = np.column_stack([gripper_x, gripper_y, gripper_z])
    degraded = (nz / nz_raw) < IP_PARALLEL_MIN
    return R, bool(degraded)


def compute_pinch_ratio(L3: np.ndarray) -> float:
    """Depth-invariant pinch ratio: ‖L[4]−L[8]‖ / ‖L[12]−L[16]‖.

    分子分母都是相邻指尖距离, perspective foreshortening 对二者影响相同,
    比值不依赖 camera distance. 用于 gripper 二值化的输入信号.
    """
    pinch = float(np.linalg.norm(L3[4] - L3[8]))
    ref = float(np.linalg.norm(L3[12] - L3[16]))
    return pinch / ref if ref > 1e-6 else float("nan")


def compute_position(L3: np.ndarray) -> np.ndarray:
    """EE position = pinch 中点 (camera frame, meters)."""
    return (L3[4] + L3[8]) / 2.0


def chirality_flip_if_left(R: np.ndarray, mano_side: str) -> np.ndarray:
    """左手时镜像 gripper_x 方向, 让 jaws-open 方向跟右手一致.

    左手数据上若不翻转, 同一个 jaws-open 物理方向会沿着 -X_world 而不是 +X_world,
    下游机器人 controller 会反着开/合. 翻 X 同时翻 Z 保持 det(R) = +1.
    """
    if mano_side == "left":
        R = R.copy()
        R[:, 0] = -R[:, 0]
        R[:, 2] = -R[:, 2]
    return R
