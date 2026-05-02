"""Pipeline 编排: 1 (session, camera, source) → RunOutputs.

Phase 0: smoothing 跳过 (DexYCB GT 已 MANO-fit smooth, 平滑反而失真).
Phase 1: smoothing.enabled=True → savgol position + RotationSpline rotation
+ medfilt+segment-filter gripper.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from .detection import DetectorOutput, HaMeRDetector, MediaPipeAndLift, from_labels_npz
from .loader import iter_frames
from .mapping import (
    chirality_flip_if_left,
    compute_ip_detect_R,
    compute_pinch_ratio,
    compute_position,
)
from .writer import RunOutputs


# 关键 keypoint 索引: anchor 决定 mapping R, ratio_refs 决定 gripper ratio.
ANCHOR_IDX = [0, 4, 8]      # wrist, thumb_tip, index_tip
RATIO_IDX = [12, 16]        # middle_tip, ring_tip


@dataclass
class PipelineConfig:
    dex_ycb_dir: Path
    fps: float = 30.0

    # Lifting (Phase 1)
    hand_label: int = 255
    nbhd_radius: int = 2

    # Gripper postproc
    gripper_median_window: int = 5
    gripper_min_segment_len: int = 10
    gripper_threshold_open: float = 6.0
    gripper_threshold_closed: float = 4.5

    # Smoothing
    smoothing_enabled: bool = False
    smoothing_position_window: int = 15
    smoothing_position_polyorder: int = 3
    smoothing_rotation_knot_stride: int = 3

    # HaMeR (Phase 2)
    hamer_root: Optional[Path] = None
    hamer_checkpoint_path: Optional[Path] = None
    hamer_device: str = "cuda"
    hamer_bbox_rescale: float = 2.5
    hamer_mp_min_confidence: float = 0.3


def _pick_detector(source: str, cfg: PipelineConfig):
    if source == "gt":
        return from_labels_npz
    if source == "mediapipe":
        return MediaPipeAndLift(hand_label=cfg.hand_label, nbhd_radius=cfg.nbhd_radius)
    if source == "hamer":
        if cfg.hamer_root is None:
            raise ValueError("source=hamer requires cfg.hamer_root (set hamer.root in config)")
        return HaMeRDetector(
            hamer_root=cfg.hamer_root,
            checkpoint_path=cfg.hamer_checkpoint_path,
            device=cfg.hamer_device,
            bbox_rescale=cfg.hamer_bbox_rescale,
            mp_min_confidence=cfg.hamer_mp_min_confidence,
        )
    raise ValueError(f"unknown source: {source!r}")


def run_one(session_dir: Path, camera_serial: str, source: str,
            cfg: PipelineConfig, detector=None) -> RunOutputs:
    """跑一个 (session, camera, source) tuple, 返回 RunOutputs (尚未写盘).

    `detector` 可选: batch 跑时外部构造一次复用, 避免每个 (session, cam)
    都重载 HaMeR 模型 (~5s) / MP (~0.5s).
    """
    if detector is None:
        detector = _pick_detector(source, cfg)
    session_id = session_dir.name

    frame_idx_l, t_sec_l = [], []
    position_l, ratio_l, degraded_l = [], [], []
    R_l, L3_l, L3_valid_l = [], [], []
    mano_side, K_color = None, None

    for frame in iter_frames(session_dir, camera_serial, cfg.dex_ycb_dir, cfg.fps):
        if mano_side is None:
            mano_side = frame.mano_side
            K_color = frame.K_color

        det = detector(frame)
        anchors_ok = bool(det.valid[ANCHOR_IDX].all())
        refs_ok = bool(det.valid[RATIO_IDX].all())

        # Mapping.
        if det.degraded or not anchors_ok:
            R, mapping_deg = None, True
        else:
            R, mapping_deg = compute_ip_detect_R(det.L3)
            if R is not None:
                R = chirality_flip_if_left(R, frame.mano_side)
            if R is None:
                mapping_deg = True

        position = compute_position(det.L3) if anchors_ok else np.full(3, np.nan)
        ratio = compute_pinch_ratio(det.L3) if refs_ok else float("nan")

        frame_idx_l.append(frame.frame_idx)
        t_sec_l.append(frame.t_seconds)
        position_l.append(position)
        ratio_l.append(ratio)
        degraded_l.append(bool(mapping_deg))
        # 占位 R for invalid frames; Rotation.from_matrix 不接受 None.
        R_l.append(R if R is not None else np.eye(3))
        L3_l.append(det.L3)
        L3_valid_l.append(det.valid)

    frame_idx = np.asarray(frame_idx_l, dtype=np.int32)
    t_sec = np.asarray(t_sec_l, dtype=np.float64)
    position_raw = np.asarray(position_l, dtype=np.float64)
    ratio_raw = np.asarray(ratio_l, dtype=np.float64)
    degraded = np.asarray(degraded_l, dtype=bool)
    R_raw = np.stack(R_l, axis=0)
    L3_stack = np.stack(L3_l, axis=0).astype(np.float64)
    L3_valid_stack = np.stack(L3_valid_l, axis=0).astype(bool)

    # Single validity mask: 整 pipeline 共用.
    anchor_valid_per_frame = L3_valid_stack[:, ANCHOR_IDX].all(axis=1)
    refs_valid_per_frame = L3_valid_stack[:, RATIO_IDX].all(axis=1)
    valid = (~degraded) & anchor_valid_per_frame & refs_valid_per_frame

    if cfg.smoothing_enabled:
        from .smoothing import postproc_gripper, smooth_positions, smooth_rotations
        position = smooth_positions(
            position_raw, valid, t_sec,
            window=cfg.smoothing_position_window,
            polyorder=cfg.smoothing_position_polyorder,
        )
        quat_xyzw = smooth_rotations(
            R_raw, valid, t_sec,
            knot_stride=cfg.smoothing_rotation_knot_stride,
        )
        gripper = postproc_gripper(
            ratio_raw, valid,
            thr_close=cfg.gripper_threshold_closed,
            thr_open=cfg.gripper_threshold_open,
            med_window=cfg.gripper_median_window,
            min_seg_len=cfg.gripper_min_segment_len,
        )
    else:
        # Phase 0: raw R → quat. Simple threshold for gripper.
        position = position_raw
        quat_xyzw = Rotation.from_matrix(R_raw).as_quat()  # (N, 4) xyzw
        mid = 0.5 * (cfg.gripper_threshold_closed + cfg.gripper_threshold_open)
        gripper = (np.nan_to_num(ratio_raw, nan=mid) < mid).astype(np.uint8)

    # wxyz convenience copy.
    quat_wxyz = np.column_stack([quat_xyzw[:, 3], quat_xyzw[:, :3]])

    return RunOutputs(
        session_id=session_id,
        camera_serial=camera_serial,
        source=source,
        mapping="ip-detect",
        fps=cfg.fps,
        K_color=K_color,
        mano_side=mano_side,
        frame_idx=frame_idx,
        t_seconds=t_sec,
        valid=valid,
        position=position,
        quat_xyzw=quat_xyzw,
        quat_wxyz=quat_wxyz,
        gripper=gripper,
        pinch_ratio=ratio_raw.astype(np.float32),
        degraded=degraded,
        L3_metric=L3_stack,
        L3_valid=L3_valid_stack,
    )


def eval_run(mp: RunOutputs, gt: RunOutputs) -> Tuple[np.ndarray, np.ndarray]:
    """Per-frame position (米) + rotation (度) 误差 vs GT.

    无效帧位置填 NaN, 旋转填 NaN. 下游用 nanmean / nanmedian 聚合.
    """
    if len(mp.frame_idx) != len(gt.frame_idx):
        raise ValueError(f"frame count mismatch: mp={len(mp.frame_idx)} gt={len(gt.frame_idx)}")

    pos_err = np.linalg.norm(mp.position - gt.position, axis=1)
    R_mp = Rotation.from_quat(mp.quat_xyzw)
    R_gt = Rotation.from_quat(gt.quat_xyzw)
    R_rel = R_mp * R_gt.inv()
    rot_err_deg = np.degrees(R_rel.magnitude())

    valid_pair = mp.valid & gt.valid
    pos_err = np.where(valid_pair, pos_err, np.nan)
    rot_err_deg = np.where(valid_pair, rot_err_deg, np.nan)
    return pos_err, rot_err_deg
