"""Run the existing Phase 2 HaMeR hand pipeline on a real lab recording.

This is a thin adapter around the existing DexYCB pipeline components:

  HaMeRDetector -> mapping.py -> optional smoothing.py -> writer.py

The lab recording format has RGB PNG frames and intrinsics in metadata.json,
not DexYCB meta.yml/labels_*.npz.  This adapter constructs the minimal frame
objects needed by HaMeRDetector and writes the same hand H5 schema used by the
DexYCB Phase 2 pipeline.  It also writes a small NPZ mirror for local video
visualization without requiring h5py.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from dexycb_pipeline.detection import HaMeRDetector
from dexycb_pipeline.mapping import (
    chirality_flip_if_left,
    compute_ip_detect_R,
    compute_pinch_ratio,
    compute_position,
)
from dexycb_pipeline.pipeline import ANCHOR_IDX, RATIO_IDX
from dexycb_pipeline.scripts.extract_pose import _load_config
from dexycb_pipeline.writer import RunOutputs, write_h5


@dataclass
class RealFrame:
    frame_idx: int
    t_seconds: float
    rgb_path: Path
    K_color: Tuple[float, float, float, float]
    mano_side: str


def load_camera_info(recording_dir: Path, camera: str) -> dict:
    meta = json.loads((recording_dir / "metadata.json").read_text())
    for cam in meta.get("cameras", []):
        if str(cam.get("serial")) == str(camera):
            return cam
    raise ValueError(f"camera {camera} not found in {recording_dir / 'metadata.json'}")


def load_frame_timestamps(recording_dir: Path, camera: str, n_frames: int, fps: float) -> np.ndarray:
    frames_csv = recording_dir / f"cam_{camera}" / "frames.csv"
    if not frames_csv.is_file():
        return np.arange(n_frames, dtype=np.float64) / float(fps)

    ts_by_idx: dict[int, float] = {}
    with frames_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            ts_by_idx[int(row["frame_idx"])] = float(row["ts"])
    if not ts_by_idx:
        return np.arange(n_frames, dtype=np.float64) / float(fps)

    t0 = ts_by_idx[min(ts_by_idx)]
    return np.asarray(
        [ts_by_idx.get(i, t0 + i / float(fps)) - t0 for i in range(n_frames)],
        dtype=np.float64,
    )


def camera_K(cam_info: dict) -> tuple[float, float, float, float]:
    intr = cam_info["intrinsics"]
    return (
        float(intr["fx"]),
        float(intr["fy"]),
        float(intr["cx"]),
        float(intr["cy"]),
    )


def color_paths_for(recording_dir: Path, camera: str) -> list[Path]:
    paths = sorted((recording_dir / f"cam_{camera}").glob("color_*.png"))
    if not paths:
        raise ValueError(f"no color_*.png files under {recording_dir / f'cam_{camera}'}")
    ids = [int(p.stem.split("_")[-1]) for p in paths]
    expected = list(range(ids[0], ids[-1] + 1))
    if ids != expected or ids[0] != 0:
        raise ValueError(f"color frame ids are not contiguous from 0: {ids[:5]} ... {ids[-5:]}")
    return paths


def build_outputs(
    recording_dir: Path,
    camera: str,
    source: str,
    fps: float,
    K: tuple[float, float, float, float],
    mano_side: str,
    frame_idx: np.ndarray,
    t_sec: np.ndarray,
    R_raw: np.ndarray,
    position_raw: np.ndarray,
    ratio_raw: np.ndarray,
    degraded: np.ndarray,
    L3_stack: np.ndarray,
    L3_valid_stack: np.ndarray,
    cfg,
) -> RunOutputs:
    anchor_valid = L3_valid_stack[:, ANCHOR_IDX].all(axis=1)
    refs_valid = L3_valid_stack[:, RATIO_IDX].all(axis=1)
    valid = (~degraded) & anchor_valid & refs_valid

    if cfg.smoothing_enabled:
        from dexycb_pipeline.smoothing import postproc_gripper, smooth_positions, smooth_rotations

        position = smooth_positions(
            position_raw,
            valid,
            t_sec,
            window=cfg.smoothing_position_window,
            polyorder=cfg.smoothing_position_polyorder,
        )
        quat_xyzw = smooth_rotations(
            R_raw,
            valid,
            t_sec,
            knot_stride=cfg.smoothing_rotation_knot_stride,
        )
        gripper = postproc_gripper(
            ratio_raw,
            valid,
            thr_close=cfg.gripper_threshold_closed,
            thr_open=cfg.gripper_threshold_open,
            med_window=cfg.gripper_median_window,
            min_seg_len=cfg.gripper_min_segment_len,
        )
    else:
        position = position_raw
        quat_xyzw = Rotation.from_matrix(R_raw).as_quat()
        mid = 0.5 * (cfg.gripper_threshold_closed + cfg.gripper_threshold_open)
        gripper = (np.nan_to_num(ratio_raw, nan=mid) < mid).astype(np.uint8)

    quat_wxyz = np.column_stack([quat_xyzw[:, 3], quat_xyzw[:, :3]])
    return RunOutputs(
        session_id=recording_dir.name,
        camera_serial=camera,
        source=source,
        mapping="ip-detect",
        fps=fps,
        K_color=K,
        mano_side=mano_side,
        frame_idx=frame_idx,
        t_seconds=t_sec,
        valid=valid,
        position=position,
        quat_xyzw=quat_xyzw,
        quat_wxyz=quat_wxyz,
        gripper=gripper.astype(np.uint8),
        pinch_ratio=ratio_raw.astype(np.float32),
        degraded=degraded.astype(bool),
        L3_metric=L3_stack.astype(np.float64),
        L3_valid=L3_valid_stack.astype(bool),
    )


def write_npz(path: Path, run: RunOutputs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        frame_idx=run.frame_idx,
        t_seconds=run.t_seconds,
        valid=run.valid,
        position=run.position,
        quat_xyzw=run.quat_xyzw,
        quat_wxyz=run.quat_wxyz,
        gripper=run.gripper,
        pinch_ratio=run.pinch_ratio,
        degraded=run.degraded,
        L3_metric=run.L3_metric,
        L3_valid=run.L3_valid,
        K_color=np.asarray(run.K_color, dtype=np.float64),
        mano_side=np.asarray(run.mano_side),
        source=np.asarray(run.source),
        session_id=np.asarray(run.session_id),
        camera_serial=np.asarray(run.camera_serial),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording-dir", required=True)
    ap.add_argument("--camera", default="925622071356")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--override", default="configs/calibrated.yaml")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mano-side", choices=["right", "left"], default="right")
    ap.add_argument("--device", default=None, help="Override hamer.device from config")
    args = ap.parse_args()

    recording_dir = Path(args.recording_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    config = Path(args.config).expanduser().resolve()
    override = Path(args.override).expanduser().resolve() if args.override else None

    cam_info = load_camera_info(recording_dir, args.camera)
    fps = float(cam_info.get("fps", 6.0))
    K = camera_K(cam_info)
    color_paths = color_paths_for(recording_dir, args.camera)
    frame_idx = np.arange(len(color_paths), dtype=np.int32)
    t_sec = load_frame_timestamps(recording_dir, args.camera, len(color_paths), fps)

    cfg = _load_config(config, dex_ycb_dir=Path("."), override_path=override)
    if args.device is not None:
        cfg.hamer_device = args.device

    print(f"recording={recording_dir.name} camera={args.camera} frames={len(color_paths)} fps={fps}")
    print(f"K={K} mano_side={args.mano_side} hamer_root={cfg.hamer_root}")
    print(f"smoothing={cfg.smoothing_enabled} device={cfg.hamer_device}")

    detector = HaMeRDetector(
        hamer_root=cfg.hamer_root,
        checkpoint_path=cfg.hamer_checkpoint_path,
        device=cfg.hamer_device,
        bbox_rescale=cfg.hamer_bbox_rescale,
        mp_min_confidence=cfg.hamer_mp_min_confidence,
    )

    position_l, ratio_l, degraded_l = [], [], []
    R_l, L3_l, L3_valid_l = [], [], []

    for i, rgb_path in enumerate(color_paths):
        frame = RealFrame(
            frame_idx=int(i),
            t_seconds=float(t_sec[i]),
            rgb_path=rgb_path,
            K_color=K,
            mano_side=args.mano_side,
        )
        det = detector(frame)
        anchors_ok = bool(det.valid[ANCHOR_IDX].all())
        refs_ok = bool(det.valid[RATIO_IDX].all())

        if det.degraded or not anchors_ok:
            R, mapping_deg = None, True
        else:
            R, mapping_deg = compute_ip_detect_R(det.L3)
            if R is not None:
                R = chirality_flip_if_left(R, args.mano_side)
            if R is None:
                mapping_deg = True

        position_l.append(compute_position(det.L3) if anchors_ok else np.full(3, np.nan))
        ratio_l.append(compute_pinch_ratio(det.L3) if refs_ok else float("nan"))
        degraded_l.append(bool(mapping_deg))
        R_l.append(R if R is not None else np.eye(3))
        L3_l.append(det.L3)
        L3_valid_l.append(det.valid)

        if i % 10 == 0 or i == len(color_paths) - 1:
            print(f"  frame {i + 1}/{len(color_paths)} valid_kpts={int(det.valid.sum())}/21 degraded={bool(mapping_deg)}")

    run = build_outputs(
        recording_dir=recording_dir,
        camera=args.camera,
        source="hamer",
        fps=fps,
        K=K,
        mano_side=args.mano_side,
        frame_idx=frame_idx,
        t_sec=t_sec,
        R_raw=np.stack(R_l, axis=0),
        position_raw=np.asarray(position_l, dtype=np.float64),
        ratio_raw=np.asarray(ratio_l, dtype=np.float64),
        degraded=np.asarray(degraded_l, dtype=bool),
        L3_stack=np.stack(L3_l, axis=0),
        L3_valid_stack=np.stack(L3_valid_l, axis=0),
        cfg=cfg,
    )

    h5_path = out_dir / f"{recording_dir.name}_cam_{args.camera}_hamer.h5"
    npz_path = out_dir / f"{recording_dir.name}_cam_{args.camera}_hamer.npz"
    write_h5(h5_path, run)
    write_npz(npz_path, run)
    print(f"valid={int(run.valid.sum())}/{len(run.valid)} degraded={int(run.degraded.sum())}")
    print(f"wrote {h5_path}")
    print(f"wrote {npz_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
