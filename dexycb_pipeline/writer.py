"""HDF5 writer.

Schema (one file per (session, camera, source) → outputs/{session_id}_{serial}_{source}.h5):

  /meta                      attrs: session_id, camera_serial, mapping="ip-detect",
                                    source ("gt"|"mediapipe"), num_frames, fps,
                                    fx, fy, cx, cy, mano_side
  /timesteps/frame_idx[N]    int32
  /timesteps/t_seconds[N]    float64
  /timesteps/valid[N]        bool       # 整 pipeline 共用的 validity mask
  /handpose/position[N,3]    float64    # 平滑后 (Phase 0 是 raw)
  /handpose/quat_xyzw[N,4]   float64    # 主表示 (scipy 原生)
  /handpose/quat_wxyz[N,4]   float64    # 副表示 (方便下游消费)
  /handpose/gripper[N]       uint8
  /handpose/pinch_ratio[N]   float32    # 原始 pre-threshold
  /handpose/degraded[N]      bool
  /handpose/gripper_contact[N] uint8    # optional, gripper_source="contact" 时填
  /handpose/min_hand_obj_dist[N] float32 # optional, fingertip→obj pcd min L2 (m)
  /handpose/position_refined[N,3]   float64  # optional, HOI rigid-SE3 refined
  /handpose/quat_refined_xyzw[N,4]  float64  # optional, HOI refined quat (xyzw)
  /handpose/hoi_delta_se3[N,6]      float32  # optional, [omega(3), t(3)] per frame
  /handpose/hoi_loss[N,3]           float32  # optional, [L_contact, L_pen, L_temp]
  /landmarks_3d/L3_metric[N,21,3] float64
  /landmarks_3d/valid[N,21]  bool
  /objects/seg[N,H,W]        uint8      # optional, SAM2/GD-SAM2 per-frame labels
  /objects/object_ids[K]     int32
  /objects/pcd_points[N,K,P,3] float32  # NaN-padded camera-frame object pcd
  /objects/pcd_valid[N,K,P]  bool
  /objects/pcd_counts[N,K]   int32      # count before padding / max-points cap
  /eval/pos_err_m[N]         float64    # 仅 source=mediapipe 且配对 GT 存在时填
  /eval/rot_err_deg[N]       float64
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import h5py
import numpy as np

from .object_pcd import ObjectOutputs


@dataclass
class RunOutputs:
    session_id: str
    camera_serial: str
    source: str                   # "gt" | "mediapipe"
    mapping: str                  # "ip-detect"
    fps: float
    K_color: Tuple[float, float, float, float]    # (fx, fy, cx, cy)
    mano_side: str

    frame_idx: np.ndarray         # (N,) int32
    t_seconds: np.ndarray         # (N,) float64
    valid: np.ndarray             # (N,) bool

    position: np.ndarray          # (N, 3) float64
    quat_xyzw: np.ndarray         # (N, 4) float64
    quat_wxyz: np.ndarray         # (N, 4) float64
    gripper: np.ndarray           # (N,) uint8
    pinch_ratio: np.ndarray       # (N,) float32
    degraded: np.ndarray          # (N,) bool

    L3_metric: np.ndarray         # (N, 21, 3) float64
    L3_valid: np.ndarray          # (N, 21) bool

    objects: Optional[ObjectOutputs] = None
    pos_err_m: Optional[np.ndarray] = None    # (N,) float64
    rot_err_deg: Optional[np.ndarray] = None  # (N,) float64

    # Contact-based gripper (Step 3 of HOI plan). 仅 gripper_source="contact" 填.
    gripper_contact: Optional[np.ndarray] = None     # (N,) uint8
    min_hand_obj_dist: Optional[np.ndarray] = None   # (N,) float32, m, NaN-tolerant

    # HOI rigid-SE3 refine (Step 5 of HOI plan). 仅 refine_hoi.py 后处理写入.
    # position_refined / quat_refined 是 refined L3 重过 mapping 出的 EE pose;
    # delta_se3 / loss 是 debug 字段, 用于 viz / 校准.
    position_refined: Optional[np.ndarray] = None    # (N, 3) float64
    quat_refined_xyzw: Optional[np.ndarray] = None   # (N, 4) float64
    hoi_delta_se3: Optional[np.ndarray] = None       # (N, 6) float32 [omega(3), t(3)]
    hoi_loss: Optional[np.ndarray] = None            # (N, 3) float32 [L_c, L_p, L_t]


def write_h5(out_path: Path, run: RunOutputs) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as f:
        m = f.create_group("meta")
        m.attrs["session_id"] = run.session_id
        m.attrs["camera_serial"] = run.camera_serial
        m.attrs["mapping"] = run.mapping
        m.attrs["source"] = run.source
        m.attrs["num_frames"] = int(len(run.frame_idx))
        m.attrs["fps"] = float(run.fps)
        fx, fy, cx, cy = run.K_color
        m.attrs["fx"] = float(fx)
        m.attrs["fy"] = float(fy)
        m.attrs["cx"] = float(cx)
        m.attrs["cy"] = float(cy)
        m.attrs["mano_side"] = run.mano_side

        ts = f.create_group("timesteps")
        ts.create_dataset("frame_idx", data=run.frame_idx.astype(np.int32))
        ts.create_dataset("t_seconds", data=run.t_seconds.astype(np.float64))
        ts.create_dataset("valid", data=run.valid.astype(bool))

        hp = f.create_group("handpose")
        hp.create_dataset("position", data=run.position.astype(np.float64))
        hp.create_dataset("quat_xyzw", data=run.quat_xyzw.astype(np.float64))
        hp.create_dataset("quat_wxyz", data=run.quat_wxyz.astype(np.float64))
        hp.create_dataset("gripper", data=run.gripper.astype(np.uint8))
        hp.create_dataset("pinch_ratio", data=run.pinch_ratio.astype(np.float32))
        hp.create_dataset("degraded", data=run.degraded.astype(bool))
        if run.gripper_contact is not None:
            hp.create_dataset("gripper_contact",
                              data=run.gripper_contact.astype(np.uint8))
        if run.min_hand_obj_dist is not None:
            hp.create_dataset("min_hand_obj_dist",
                              data=run.min_hand_obj_dist.astype(np.float32))
        if run.position_refined is not None:
            hp.create_dataset("position_refined",
                              data=run.position_refined.astype(np.float64))
        if run.quat_refined_xyzw is not None:
            hp.create_dataset("quat_refined_xyzw",
                              data=run.quat_refined_xyzw.astype(np.float64))
        if run.hoi_delta_se3 is not None:
            hp.create_dataset("hoi_delta_se3",
                              data=run.hoi_delta_se3.astype(np.float32))
        if run.hoi_loss is not None:
            hp.create_dataset("hoi_loss",
                              data=run.hoi_loss.astype(np.float32))

        lm = f.create_group("landmarks_3d")
        lm.create_dataset("L3_metric", data=run.L3_metric.astype(np.float64))
        lm.create_dataset("valid", data=run.L3_valid.astype(bool))

        if run.objects is not None:
            obj = f.create_group("objects")
            obj.attrs["source"] = run.objects.source
            obj.attrs["depth_filter_mm"] = float(run.objects.depth_filter_mm)
            obj.attrs["max_points"] = int(run.objects.max_points)
            obj.create_dataset("object_ids", data=run.objects.object_ids.astype(np.int32))
            obj.create_dataset(
                "seg",
                data=run.objects.seg.astype(np.uint8),
                compression="gzip",
                compression_opts=4,
            )
            obj.create_dataset(
                "pcd_points",
                data=run.objects.pcd_points.astype(np.float32),
                compression="gzip",
                compression_opts=4,
            )
            obj.create_dataset(
                "pcd_valid",
                data=run.objects.pcd_valid.astype(bool),
                compression="gzip",
                compression_opts=4,
            )
            obj.create_dataset(
                "pcd_counts",
                data=run.objects.pcd_counts.astype(np.int32),
                compression="gzip",
                compression_opts=4,
            )

        ev = f.create_group("eval")
        if run.pos_err_m is not None:
            ev.create_dataset("pos_err_m", data=run.pos_err_m.astype(np.float64))
        if run.rot_err_deg is not None:
            ev.create_dataset("rot_err_deg", data=run.rot_err_deg.astype(np.float64))


def read_h5_as_run(path: Path) -> RunOutputs:
    """读回一个 H5 当 RunOutputs (用于 paired GT eval)."""
    with h5py.File(path, "r") as f:
        m = f["meta"]
        objects = None
        if "objects" in f:
            obj = f["objects"]
            objects = ObjectOutputs(
                source=str(obj.attrs["source"]),
                object_ids=obj["object_ids"][...],
                seg=obj["seg"][...],
                pcd_points=obj["pcd_points"][...],
                pcd_valid=obj["pcd_valid"][...],
                pcd_counts=obj["pcd_counts"][...],
                depth_filter_mm=float(obj.attrs["depth_filter_mm"]),
                max_points=int(obj.attrs["max_points"]),
            )

        run = RunOutputs(
            session_id=str(m.attrs["session_id"]),
            camera_serial=str(m.attrs["camera_serial"]),
            source=str(m.attrs["source"]),
            mapping=str(m.attrs["mapping"]),
            fps=float(m.attrs["fps"]),
            K_color=(float(m.attrs["fx"]), float(m.attrs["fy"]),
                     float(m.attrs["cx"]), float(m.attrs["cy"])),
            mano_side=str(m.attrs["mano_side"]),
            frame_idx=f["timesteps/frame_idx"][...],
            t_seconds=f["timesteps/t_seconds"][...],
            valid=f["timesteps/valid"][...],
            position=f["handpose/position"][...],
            quat_xyzw=f["handpose/quat_xyzw"][...],
            quat_wxyz=f["handpose/quat_wxyz"][...],
            gripper=f["handpose/gripper"][...],
            pinch_ratio=f["handpose/pinch_ratio"][...],
            degraded=f["handpose/degraded"][...],
            L3_metric=f["landmarks_3d/L3_metric"][...],
            L3_valid=f["landmarks_3d/valid"][...],
            objects=objects,
            pos_err_m=f["eval/pos_err_m"][...] if "eval/pos_err_m" in f else None,
            rot_err_deg=f["eval/rot_err_deg"][...] if "eval/rot_err_deg" in f else None,
            gripper_contact=f["handpose/gripper_contact"][...]
                if "handpose/gripper_contact" in f else None,
            min_hand_obj_dist=f["handpose/min_hand_obj_dist"][...]
                if "handpose/min_hand_obj_dist" in f else None,
            position_refined=f["handpose/position_refined"][...]
                if "handpose/position_refined" in f else None,
            quat_refined_xyzw=f["handpose/quat_refined_xyzw"][...]
                if "handpose/quat_refined_xyzw" in f else None,
            hoi_delta_se3=f["handpose/hoi_delta_se3"][...]
                if "handpose/hoi_delta_se3" in f else None,
            hoi_loss=f["handpose/hoi_loss"][...]
                if "handpose/hoi_loss" in f else None,
        )
    return run
