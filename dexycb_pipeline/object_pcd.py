"""Object mask to point-cloud utilities.

The Phase 3 scripts use these same primitives for SAM2 mask diagnostics. The
core pipeline keeps them dependency-light so that hand extraction does not need
SAM2, Grounding DINO, or OpenCV at import time.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np


@dataclass
class ObjectOutputs:
    source: str
    object_ids: np.ndarray          # (K,) int32
    seg: np.ndarray                 # (N, H, W) uint8
    pcd_points: np.ndarray          # (N, K, P, 3) float32, NaN padded
    pcd_valid: np.ndarray           # (N, K, P) bool
    pcd_counts: np.ndarray          # (N, K) int32, pre-padding valid count
    depth_filter_mm: float
    max_points: int


def load_sam2_npz(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load a Phase 3 SAM2/GD-SAM2 npz and return ``(seg, object_ids)``."""
    data = np.load(path, allow_pickle=True)
    if "seg" not in data:
        raise ValueError(f"{path} does not contain a 'seg' array")
    seg = data["seg"].astype(np.uint8, copy=False)
    if seg.ndim != 3:
        raise ValueError(f"{path}['seg'] must have shape (N,H,W), got {seg.shape}")

    if "prompted_obj_ids" in data:
        object_ids = data["prompted_obj_ids"].astype(np.int32, copy=False)
    else:
        ids = sorted(set(np.unique(seg).tolist()) - {0, 255})
        object_ids = np.asarray(ids, dtype=np.int32)
    data.close()
    return seg, object_ids


def lift_mask(depth_mm: np.ndarray, mask: np.ndarray, K: tuple) -> np.ndarray:
    """Lift nonzero-depth pixels inside ``mask`` to camera-frame XYZ meters."""
    fx, fy, cx, cy = K
    ys, xs = np.where(mask & (depth_mm > 0))
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    z = depth_mm[ys, xs].astype(np.float32) * 1e-3
    x = (xs.astype(np.float32) - float(cx)) * z / float(fx)
    y = (ys.astype(np.float32) - float(cy)) * z / float(fy)
    return np.stack([x, y, z], axis=1).astype(np.float32, copy=False)


def filter_by_depth(pcd: np.ndarray, max_dev_mm: float) -> np.ndarray:
    """Drop points whose z is farther than ``max_dev_mm`` from median z."""
    if len(pcd) == 0 or max_dev_mm <= 0:
        return pcd
    z = pcd[:, 2]
    keep = np.abs(z - float(np.median(z))) < (float(max_dev_mm) * 1e-3)
    return pcd[keep]


def farthest_point_sample(points: np.ndarray, max_points: int,
                          candidate_limit: int = 4096) -> np.ndarray:
    """Deterministic farthest-point sample, capped for large masks.

    Full FPS over every mask pixel can dominate batch extraction. For large
    masks, first take an evenly spaced deterministic candidate set, then run
    FPS on that set.
    """
    n = len(points)
    if n <= max_points:
        return points
    if candidate_limit > max_points and n > candidate_limit:
        cand_idx = np.linspace(0, n - 1, candidate_limit, dtype=np.int64)
        points = points[cand_idx]
        n = len(points)

    selected = np.empty(max_points, dtype=np.int64)
    centroid = points.mean(axis=0, keepdims=True)
    dist = np.sum((points - centroid) ** 2, axis=1)
    farthest = int(np.argmax(dist))
    min_dist = np.full(n, np.inf, dtype=np.float32)
    for i in range(max_points):
        selected[i] = farthest
        d = np.sum((points - points[farthest]) ** 2, axis=1)
        min_dist = np.minimum(min_dist, d)
        farthest = int(np.argmax(min_dist))
    return points[selected]


def build_frame_object_pcd(depth_mm: np.ndarray, seg_frame: np.ndarray,
                           object_ids: np.ndarray, K: tuple, max_points: int,
                           depth_filter_mm: float,
                           fps_candidate_limit: int = 4096) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lift one segmentation frame to padded per-object point clouds."""
    k = len(object_ids)
    points = np.full((k, max_points, 3), np.nan, dtype=np.float32)
    valid = np.zeros((k, max_points), dtype=bool)
    counts = np.zeros(k, dtype=np.int32)

    for oi, oid in enumerate(object_ids):
        pcd = lift_mask(depth_mm, seg_frame == int(oid), K)
        pcd = filter_by_depth(pcd, depth_filter_mm)
        counts[oi] = int(len(pcd))
        if len(pcd) == 0:
            continue
        sampled = farthest_point_sample(
            pcd,
            max_points=max_points,
            candidate_limit=fps_candidate_limit,
        )
        n = min(len(sampled), max_points)
        points[oi, :n] = sampled[:n]
        valid[oi, :n] = True
    return points, valid, counts
