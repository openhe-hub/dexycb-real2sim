"""Export SAM2-segmented RGB-D object point clouds in camera/base/EE frames."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from dexycb_pipeline.object_pcd import build_frame_object_pcd, load_sam2_npz


DEFAULT_T_BASE_CAMERA = np.array(
    [
        [-0.0443204970, 0.1476216871, -0.9880503687, 1.1877870404],
        [0.9978588566, -0.0410750485, -0.0508973733, 0.1634945834],
        [-0.0480977729, -0.9881906081, -0.1454851413, 0.4333322336],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

DEFAULT_P_GRASP_IN_EE = np.array([0.007, -0.319, 0.069], dtype=np.float64)


def load_metadata(recording_dir: Path, camera: str) -> dict:
    meta = json.loads((recording_dir / "metadata.json").read_text())
    for cam in meta.get("cameras", []):
        if str(cam.get("serial")) == str(camera):
            return cam
    raise ValueError(f"camera {camera} not found in {recording_dir / 'metadata.json'}")


def camera_intrinsics(cam_meta: dict) -> tuple[float, float, float, float]:
    intr = cam_meta["intrinsics"]
    return float(intr["fx"]), float(intr["fy"]), float(intr["cx"]), float(intr["cy"])


def load_color_depth_paths(recording_dir: Path, camera: str) -> tuple[list[Path], list[Path]]:
    cam_dir = recording_dir / f"cam_{camera}"
    color_paths = sorted(cam_dir.glob("color_*.png"))
    depth_paths = sorted(cam_dir.glob("depth_*.png"))
    if not color_paths or not depth_paths:
        raise FileNotFoundError(f"missing color/depth png files under {cam_dir}")
    if len(color_paths) != len(depth_paths):
        raise ValueError(f"color/depth count mismatch: {len(color_paths)} vs {len(depth_paths)}")
    color_ids = [p.stem.split("_")[-1] for p in color_paths]
    depth_ids = [p.stem.split("_")[-1] for p in depth_paths]
    if color_ids != depth_ids:
        raise ValueError("color/depth frame ids do not match")
    return color_paths, depth_paths


def load_frame_timestamps(recording_dir: Path, camera: str, n_frames: int) -> np.ndarray:
    path = recording_dir / f"cam_{camera}" / "frames.csv"
    ts = np.full(n_frames, np.nan, dtype=np.float64)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            idx = int(row["frame_idx"])
            if 0 <= idx < n_frames:
                ts[idx] = float(row["ts"])
    if not np.isfinite(ts).all():
        bad = np.where(~np.isfinite(ts))[0].tolist()
        raise ValueError(f"missing camera timestamps for frames: {bad[:10]}")
    return ts


def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = float(np.dot(q, q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = q / np.sqrt(n)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def slerp_xyzw(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    q0 /= np.linalg.norm(q0)
    q1 /= np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        q = q0 + alpha * (q1 - q0)
        return q / np.linalg.norm(q)
    theta0 = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_theta0 = np.sin(theta0)
    theta = theta0 * alpha
    return (np.sin(theta0 - theta) / sin_theta0) * q0 + (np.sin(theta) / sin_theta0) * q1


def make_transform(position: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_xyzw_to_matrix(quat_xyzw)
    T[:3, 3] = np.asarray(position, dtype=np.float64)
    return T


def load_robot_poses(recording_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = []
    with (recording_dir / "poses.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                (
                    float(row["ts"]),
                    [float(row[k]) for k in ("ee_x", "ee_y", "ee_z")],
                    [float(row[k]) for k in ("ee_qx", "ee_qy", "ee_qz", "ee_qw")],
                )
            )
    if not rows:
        raise ValueError(f"no robot poses in {recording_dir / 'poses.csv'}")
    ts = np.asarray([r[0] for r in rows], dtype=np.float64)
    pos = np.asarray([r[1] for r in rows], dtype=np.float64)
    quat = np.asarray([r[2] for r in rows], dtype=np.float64)
    order = np.argsort(ts)
    return ts[order], pos[order], quat[order]


def interpolate_base_ee(
    frame_ts: np.ndarray,
    pose_ts: np.ndarray,
    pose_pos: np.ndarray,
    pose_quat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    transforms = np.zeros((len(frame_ts), 4, 4), dtype=np.float64)
    dt_abs = np.zeros(len(frame_ts), dtype=np.float64)
    for i, ts in enumerate(frame_ts):
        j = int(np.searchsorted(pose_ts, ts))
        if j <= 0:
            pos, quat = pose_pos[0], pose_quat[0]
            dt_abs[i] = abs(ts - pose_ts[0])
        elif j >= len(pose_ts):
            pos, quat = pose_pos[-1], pose_quat[-1]
            dt_abs[i] = abs(ts - pose_ts[-1])
        else:
            t0, t1 = pose_ts[j - 1], pose_ts[j]
            alpha = float((ts - t0) / (t1 - t0)) if t1 > t0 else 0.0
            pos = (1.0 - alpha) * pose_pos[j - 1] + alpha * pose_pos[j]
            quat = slerp_xyzw(pose_quat[j - 1], pose_quat[j], alpha)
            dt_abs[i] = min(abs(ts - t0), abs(ts - t1))
        transforms[i] = make_transform(pos, quat)
    return transforms, dt_abs


def transform_points(points: np.ndarray, valid: np.ndarray, T: np.ndarray) -> np.ndarray:
    out = np.full_like(points, np.nan, dtype=np.float32)
    for oi in range(points.shape[0]):
        mask = valid[oi]
        if not np.any(mask):
            continue
        xyz = points[oi, mask].astype(np.float64)
        out[oi, mask] = (xyz @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
    return out


def parse_vec3(value: str) -> np.ndarray:
    parts = [float(x.strip()) for x in value.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("expected three comma-separated floats, e.g. 0.007,-0.319,0.069")
    return np.asarray(parts, dtype=np.float64)


def load_labels(npz_path: Path, object_ids: np.ndarray) -> np.ndarray:
    data = np.load(npz_path, allow_pickle=True)
    if "object_labels" not in data:
        return np.asarray([str(i) for i in object_ids], dtype=object)
    labels = data["object_labels"]
    data.close()
    return np.asarray([str(x) for x in labels], dtype=object)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording-dir", required=True)
    ap.add_argument("--camera", default="925622071356")
    ap.add_argument("--gd-sam2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-points", type=int, default=4096)
    ap.add_argument("--depth-filter-mm", type=float, default=120.0)
    ap.add_argument("--fps-candidate-limit", type=int, default=8192)
    ap.add_argument(
        "--p-grasp-in-ee",
        type=parse_vec3,
        default=DEFAULT_P_GRASP_IN_EE,
        help="Temporary grasp/TCP origin expressed in recorded EE frame, meters. "
        "Use x,y,z with commas. Only a translation offset is applied.",
    )
    args = ap.parse_args()

    recording_dir = Path(args.recording_dir).expanduser().resolve()
    gd_sam2_path = Path(args.gd_sam2).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seg, object_ids = load_sam2_npz(gd_sam2_path)
    labels = load_labels(gd_sam2_path, object_ids)
    _, depth_paths = load_color_depth_paths(recording_dir, args.camera)
    if len(depth_paths) != seg.shape[0]:
        raise ValueError(f"seg/depth frame count mismatch: {seg.shape[0]} vs {len(depth_paths)}")

    K = camera_intrinsics(load_metadata(recording_dir, args.camera))
    frame_ts = load_frame_timestamps(recording_dir, args.camera, len(depth_paths))
    pose_ts, pose_pos, pose_quat = load_robot_poses(recording_dir)
    T_base_ee, pose_time_delta = interpolate_base_ee(frame_ts, pose_ts, pose_pos, pose_quat)
    T_ee_base = np.linalg.inv(T_base_ee)
    T_base_camera = DEFAULT_T_BASE_CAMERA
    T_ee_camera = T_ee_base @ T_base_camera
    T_ee_grasp = np.eye(4, dtype=np.float64)
    T_ee_grasp[:3, 3] = args.p_grasp_in_ee
    T_grasp_ee = np.linalg.inv(T_ee_grasp)
    T_grasp_camera = T_grasp_ee[None, :, :] @ T_ee_camera

    n, k = len(depth_paths), len(object_ids)
    points_camera = np.full((n, k, args.max_points, 3), np.nan, dtype=np.float32)
    points_base = np.full_like(points_camera, np.nan)
    points_ee = np.full_like(points_camera, np.nan)
    points_grasp = np.full_like(points_camera, np.nan)
    valid = np.zeros((n, k, args.max_points), dtype=bool)
    counts = np.zeros((n, k), dtype=np.int32)

    for i, depth_path in enumerate(depth_paths):
        depth_mm = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth_mm is None:
            raise ValueError(f"failed to read depth image: {depth_path}")
        pc, pv, cnt = build_frame_object_pcd(
            depth_mm,
            seg[i],
            object_ids,
            K,
            max_points=args.max_points,
            depth_filter_mm=args.depth_filter_mm,
            fps_candidate_limit=args.fps_candidate_limit,
        )
        points_camera[i] = pc
        valid[i] = pv
        counts[i] = cnt
        points_base[i] = transform_points(pc, pv, T_base_camera)
        points_ee[i] = transform_points(pc, pv, T_ee_camera[i])
        points_grasp[i] = transform_points(pc, pv, T_grasp_camera[i])
        if i == 0 or (i + 1) % 50 == 0 or i == n - 1:
            print(f"frame {i + 1}/{n} counts={cnt.tolist()}")

    np.savez_compressed(
        out_path,
        points_camera=points_camera,
        points_base=points_base,
        points_ee=points_ee,
        points_grasp=points_grasp,
        pcd_valid=valid,
        pcd_counts=counts,
        object_ids=object_ids,
        object_labels=labels,
        frame_idx=np.arange(n, dtype=np.int32),
        frame_ts=frame_ts,
        pose_time_delta=pose_time_delta,
        T_base_camera=T_base_camera,
        T_base_ee=T_base_ee,
        T_ee_camera=T_ee_camera,
        T_ee_grasp=T_ee_grasp,
        T_grasp_camera=T_grasp_camera,
        p_grasp_in_ee=np.asarray(args.p_grasp_in_ee, dtype=np.float64),
        K_color=np.asarray(K, dtype=np.float64),
        source_gd_sam2=str(gd_sam2_path),
        recording_dir=str(recording_dir),
        camera=str(args.camera),
        max_points=int(args.max_points),
        depth_filter_mm=float(args.depth_filter_mm),
        calibration_note=np.asarray(
            "provisional 3.3cm-tag T_base_camera; use for visualization/pipeline testing only"
        ),
    )

    summary = {
        "recording_dir": str(recording_dir),
        "camera": str(args.camera),
        "frames": int(n),
        "object_ids": object_ids.astype(int).tolist(),
        "object_labels": labels.astype(str).tolist(),
        "out_npz": str(out_path),
        "max_points": int(args.max_points),
        "depth_filter_mm": float(args.depth_filter_mm),
        "p_grasp_in_ee": np.asarray(args.p_grasp_in_ee, dtype=float).tolist(),
        "counts_min": counts.min(axis=0).astype(int).tolist(),
        "counts_max": counts.max(axis=0).astype(int).tolist(),
        "counts_median": np.median(counts, axis=0).astype(float).tolist(),
        "pose_time_delta_max_s": float(np.max(pose_time_delta)),
        "T_base_camera": T_base_camera.tolist(),
        "calibration_note": "provisional 3.3cm-tag T_base_camera; use for visualization/pipeline testing only; translation residual about 1.02cm",
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    print(f"wrote {out_path.with_suffix('.summary.json')}")


if __name__ == "__main__":
    main()
