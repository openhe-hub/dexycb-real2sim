"""Make one bbox/mask/point-cloud video for real RGB-D recordings."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


COLORS_BGR = [
    (45, 45, 230),
    (45, 180, 60),
    (225, 120, 45),
    (45, 180, 190),
    (190, 75, 190),
    (80, 80, 80),
]

HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def load_metadata(recording_dir: Path, camera: str) -> dict:
    meta = json.loads((recording_dir / "metadata.json").read_text())
    for cam in meta.get("cameras", []):
        if str(cam.get("serial")) == str(camera):
            return cam
    raise ValueError(f"camera {camera} not found in metadata.json")


def camera_matrix(cam_meta: dict) -> np.ndarray:
    intr = cam_meta["intrinsics"]
    return np.array(
        [
            [float(intr["fx"]), 0.0, float(intr["cx"])],
            [0.0, float(intr["fy"]), float(intr["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def load_color_depth_paths(recording_dir: Path, camera: str) -> tuple[list[Path], list[Path]]:
    cam_dir = recording_dir / f"cam_{camera}"
    color_paths = sorted(cam_dir.glob("color_*.png"))
    depth_paths = sorted(cam_dir.glob("depth_*.png"))
    if not color_paths:
        raise ValueError(f"no color_*.png files under {cam_dir}")
    if len(color_paths) != len(depth_paths):
        raise ValueError(f"color/depth count mismatch: {len(color_paths)} vs {len(depth_paths)}")
    color_ids = [p.stem.split("_")[-1] for p in color_paths]
    depth_ids = [p.stem.split("_")[-1] for p in depth_paths]
    if color_ids != depth_ids:
        raise ValueError("color/depth frame ids do not match")
    return color_paths, depth_paths


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def put_box_label(
    img: np.ndarray,
    box: tuple[int, int, int, int],
    text: str,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    x1, y1, x2, y2 = box
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.44
    tw, th = cv2.getTextSize(text, font, scale, 1)[0]
    y0 = max(0, y1 - th - 8)
    x0 = min(max(0, x1), max(0, img.shape[1] - tw - 8))
    cv2.rectangle(img, (x0, y0), (x0 + tw + 7, y0 + th + 7), color, -1)
    cv2.putText(
        img,
        text,
        (x0 + 3, y0 + th + 3),
        font,
        scale,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def short_label(label: str) -> str:
    low = label.lower()
    if "glue" in low:
        return "glue"
    if "cube" in low or "block" in low:
        return "block"
    return label[:18]


def load_hand_pose(path: str | None, n_frames: int) -> dict | None:
    if not path:
        return None
    data = np.load(path, allow_pickle=True)
    required = ["L3_metric", "L3_valid", "valid", "position", "quat_xyzw", "gripper", "pinch_ratio"]
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f"{path} missing hand pose keys: {missing}")
    hand = {k: data[k] for k in data.files}
    if hand["L3_metric"].shape[0] != n_frames:
        raise ValueError(
            f"hand frame count mismatch: hand={hand['L3_metric'].shape[0]} recording={n_frames}"
        )
    return hand


def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ],
        dtype=np.float64,
    )


def project_point(P: np.ndarray, K: np.ndarray) -> tuple[int, int] | None:
    z = float(P[2])
    if z <= 1e-6 or not np.isfinite(z):
        return None
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    u = fx * float(P[0]) / z + cx
    v = fy * float(P[1]) / z + cy
    if not (np.isfinite(u) and np.isfinite(v)):
        return None
    return int(round(u)), int(round(v))


def draw_hand_pose(img: np.ndarray, hand: dict | None, frame_idx: int, K: np.ndarray) -> None:
    if hand is None:
        return
    if frame_idx >= hand["L3_metric"].shape[0]:
        return
    L3 = hand["L3_metric"][frame_idx]
    kp_valid = hand["L3_valid"][frame_idx].astype(bool)
    frame_valid = bool(hand["valid"][frame_idx])

    pts = [project_point(L3[j], K) if kp_valid[j] else None for j in range(21)]
    for a, b in HAND_EDGES:
        pa, pb = pts[a], pts[b]
        if pa is None or pb is None:
            continue
        if not (0 <= pa[0] < img.shape[1] and 0 <= pa[1] < img.shape[0]):
            continue
        if not (0 <= pb[0] < img.shape[1] and 0 <= pb[1] < img.shape[0]):
            continue
        cv2.line(img, pa, pb, (0, 190, 255), 2, cv2.LINE_AA)
    for p in pts:
        if p is None:
            continue
        if 0 <= p[0] < img.shape[1] and 0 <= p[1] < img.shape[0]:
            cv2.circle(img, p, 3, (0, 255, 255), -1)
            cv2.circle(img, p, 4, (0, 0, 0), 1)

    if frame_valid:
        pos = hand["position"][frame_idx]
        origin = project_point(pos, K)
        if origin is not None:
            R = quat_xyzw_to_matrix(hand["quat_xyzw"][frame_idx])
            cv2.circle(img, origin, 6, (255, 255, 255), -1)
            cv2.circle(img, origin, 4, (20, 20, 20), -1)
            for axis_idx, col in enumerate([(0, 0, 255), (0, 255, 0), (255, 0, 0)]):
                end = project_point(pos + R[:, axis_idx] * 0.05, K)
                if end is not None:
                    cv2.arrowedLine(img, origin, end, col, 2, tipLength=0.25)

    ratio = float(hand["pinch_ratio"][frame_idx])
    grip = int(hand["gripper"][frame_idx])
    status = "valid" if frame_valid else "invalid"
    grip_txt = "closed" if grip else "open"
    text = f"HaMeR hand {status} grip={grip_txt} ratio={ratio:.2f}" if np.isfinite(ratio) else f"HaMeR hand {status}"
    cv2.rectangle(img, (0, img.shape[0] - 26), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
    cv2.putText(img, text, (8, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)


def draw_dashed_box(
    img: np.ndarray,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    dash: int = 8,
) -> None:
    x1, y1, x2, y2 = box
    edges = [
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ]
    for p0, p1 in edges:
        x0, y0 = p0
        x3, y3 = p1
        length = int(np.hypot(x3 - x0, y3 - y0))
        if length == 0:
            continue
        for start in range(0, length, dash * 2):
            end = min(length, start + dash)
            a, b = start / length, end / length
            q0 = (int(round(x0 + (x3 - x0) * a)), int(round(y0 + (y3 - y0) * a)))
            q1 = (int(round(x0 + (x3 - x0) * b)), int(round(y0 + (y3 - y0) * b)))
            cv2.line(img, q0, q1, color, 1, cv2.LINE_AA)


def draw_bbox_frame(
    bgr: np.ndarray,
    seg_frame: np.ndarray,
    object_ids: np.ndarray,
    labels: list[str],
    gd_boxes: np.ndarray,
    gd_scores: np.ndarray,
    frame_idx: int,
) -> np.ndarray:
    out = bgr.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(out, f"frame {frame_idx:06d}", (10, 22), font, 0.55, (255, 255, 255), 2)
    cv2.putText(out, f"frame {frame_idx:06d}", (10, 22), font, 0.55, (20, 20, 20), 1)
    for i, oid in enumerate(object_ids.tolist()):
        color = COLORS_BGR[i % len(COLORS_BGR)]
        label = labels[i] if i < len(labels) else f"obj_{oid}"
        tag = f"obj{int(oid)} {short_label(label)}"
        if i < len(gd_boxes):
            gd_box = tuple(int(round(v)) for v in gd_boxes[i])
            draw_dashed_box(out, gd_box, tuple(int(c * 0.65) for c in color))
            if frame_idx == 0:
                cv2.putText(
                    out,
                    f"GD init {tag} {float(gd_scores[i]):.2f}",
                    (max(6, gd_box[0]), min(out.shape[0] - 8, gd_box[3] + 16)),
                    font,
                    0.42,
                    color,
                    1,
                    cv2.LINE_AA,
                )
        box = mask_bbox(seg_frame == int(oid))
        if box is not None:
            put_box_label(out, box, tag, color, 2)
    return out


def draw_mask_panel(
    seg_frame: np.ndarray,
    object_ids: np.ndarray,
    labels: list[str],
    size: tuple[int, int],
) -> np.ndarray:
    h, w = seg_frame.shape
    panel = np.zeros((h, w, 3), dtype=np.uint8)
    for i, oid in enumerate(object_ids.tolist()):
        color = COLORS_BGR[i % len(COLORS_BGR)]
        mask = seg_frame == int(oid)
        panel[mask] = color
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(panel, contours, -1, (255, 255, 255), 1)

    cv2.rectangle(panel, (0, 0), (330, 28 + 22 * len(object_ids)), (245, 245, 245), -1)
    cv2.putText(
        panel,
        "SAM2 mask labels",
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )
    for i, oid in enumerate(object_ids.tolist()):
        y = 33 + 22 * i
        color = COLORS_BGR[i % len(COLORS_BGR)]
        label = labels[i] if i < len(labels) else f"obj_{oid}"
        cv2.rectangle(panel, (10, y - 12), (24, y + 2), color, -1)
        cv2.putText(
            panel,
            f"{int(oid)}: {label}",
            (31, y + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
    if (w, h) != size:
        panel = cv2.resize(panel, size, interpolation=cv2.INTER_NEAREST)
    return panel


def lift_mask(
    depth_m: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    depth_filter_mm: float,
) -> np.ndarray:
    valid = mask & (depth_m > 0)
    ys, xs = np.where(valid)
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    z = depth_m[ys, xs].astype(np.float32)
    if depth_filter_mm > 0:
        z_med = float(np.median(z))
        keep = np.abs(z - z_med) < depth_filter_mm * 1e-3
        ys, xs, z = ys[keep], xs[keep], z[keep]
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    x = (xs.astype(np.float32) - cx) * z / fx
    y = (ys.astype(np.float32) - cy) * z / fy
    return np.stack([x, y, z], axis=1)


def make_view_R(yaw_deg: float = 30.0, pitch_deg: float = 20.0) -> np.ndarray:
    cy, sy = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    cp, sp = np.cos(np.radians(pitch_deg)), np.sin(np.radians(pitch_deg))
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    return Rx @ Ry


def sample_points(points: np.ndarray, max_points: int, rng: np.random.Generator) -> np.ndarray:
    if len(points) <= max_points:
        return points
    return points[rng.choice(len(points), max_points, replace=False)]


def estimate_pcd_view(
    depth_paths: list[Path],
    seg: np.ndarray,
    object_ids: np.ndarray,
    K: np.ndarray,
    depth_scale: float,
    depth_filter_mm: float,
    width: int,
    height: int,
) -> tuple[np.ndarray, float]:
    sample_idxs = sorted(set(np.linspace(0, len(depth_paths) - 1, min(7, len(depth_paths)), dtype=int)))
    pts = []
    obj_centers = []
    for idx in sample_idxs:
        depth_raw = cv2.imread(str(depth_paths[idx]), cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            continue
        depth_m = depth_raw.astype(np.float32) * depth_scale
        for oid in object_ids.tolist():
            pcd = lift_mask(depth_m, seg[idx] == int(oid), K, depth_filter_mm)
            if len(pcd):
                pts.append(pcd)
                obj_centers.append(np.median(pcd, axis=0))
    if not pts:
        return np.array([0.0, 0.0, 0.8], dtype=np.float32), 1500.0
    all_pts = np.concatenate(pts, axis=0)
    # Balance the view by object, not by pixel count.  Otherwise the tall glue
    # stick dominates the median and can push the smaller block out of view.
    center = np.mean(np.stack(obj_centers, axis=0), axis=0).astype(np.float32)
    proj = (all_pts - center) @ make_view_R().T
    lo = np.percentile(proj[:, :2], 0.5, axis=0)
    hi = np.percentile(proj[:, :2], 99.5, axis=0)
    span = np.maximum(hi - lo, 0.04)
    scale = float(min(width * 0.62 / span[0], height * 0.62 / span[1]))
    return center, scale


def draw_pcd_panel(
    depth_m: np.ndarray,
    seg_frame: np.ndarray,
    object_ids: np.ndarray,
    labels: list[str],
    K: np.ndarray,
    center: np.ndarray,
    scale: float,
    depth_filter_mm: float,
    max_points_per_object: int,
    rng: np.random.Generator,
    size: tuple[int, int],
) -> np.ndarray:
    w, h = size
    panel = np.full((h, w, 3), 248, dtype=np.uint8)
    R = make_view_R()
    cv2.putText(
        panel,
        "object point cloud from depth + SAM2 mask",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (25, 25, 25),
        1,
        cv2.LINE_AA,
    )
    counts = []
    for i, oid in enumerate(object_ids.tolist()):
        pcd = lift_mask(depth_m, seg_frame == int(oid), K, depth_filter_mm)
        counts.append(len(pcd))
        if len(pcd) == 0:
            continue
        pcd = sample_points(pcd, max_points_per_object, rng)
        p = (pcd - center) @ R.T
        u = (p[:, 0] * scale + w / 2).astype(np.int32)
        v = (p[:, 1] * scale + h / 2).astype(np.int32)
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        color = COLORS_BGR[i % len(COLORS_BGR)]
        radius = 2 if len(pcd) < 2200 else 1
        for x, y in zip(u[ok], v[ok]):
            cv2.circle(panel, (int(x), int(y)), radius, color, -1)

    y0 = 44
    for i, oid in enumerate(object_ids.tolist()):
        color = COLORS_BGR[i % len(COLORS_BGR)]
        label = labels[i] if i < len(labels) else f"obj_{oid}"
        cv2.rectangle(panel, (12, y0 - 12), (26, y0 + 2), color, -1)
        cv2.putText(
            panel,
            f"{int(oid)}: {label} n={counts[i]}",
            (34, y0 + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (25, 25, 25),
            1,
            cv2.LINE_AA,
        )
        y0 += 20
    return panel


class H264Writer:
    def __init__(self, path: Path, fps: float, frame_size: tuple[int, int], crf: int):
        self.path = path
        self.tmp_path = path.with_name(path.stem + "_mp4v_tmp.mp4")
        self.frame_size = frame_size
        self.crf = int(crf)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(self.tmp_path), fourcc, fps, frame_size)
        if not self.writer.isOpened():
            raise RuntimeError(f"failed to open VideoWriter for {self.tmp_path}")

    def write(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        if (w, h) != self.frame_size:
            raise ValueError(f"frame size {(w, h)} != writer size {self.frame_size}")
        self.writer.write(frame)

    def close(self) -> None:
        self.writer.release()
        if shutil.which("ffmpeg"):
            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(self.tmp_path),
                "-c:v",
                "libx264",
                "-crf",
                str(self.crf),
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.path),
            ]
            subprocess.run(cmd, check=True)
            self.tmp_path.unlink(missing_ok=True)
        else:
            self.tmp_path.replace(self.path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording-dir", required=True)
    ap.add_argument("--camera", default="925622071356")
    ap.add_argument("--gd-sam2", required=True)
    ap.add_argument("--hand-pose", default=None,
                    help="Optional NPZ from tools/phase2/run_real_recording_hamer.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--depth-filter-mm", type=float, default=50.0)
    ap.add_argument("--max-points-per-object", type=int, default=2500)
    ap.add_argument("--crf", type=int, default=20)
    args = ap.parse_args()

    recording_dir = Path(args.recording_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    color_paths, depth_paths = load_color_depth_paths(recording_dir, args.camera)
    cam_meta = load_metadata(recording_dir, args.camera)
    K = camera_matrix(cam_meta)
    fps = float(args.fps if args.fps is not None else cam_meta.get("fps", 6))
    depth_scale = float(cam_meta.get("depth_scale_m", 0.001))

    data = np.load(args.gd_sam2, allow_pickle=True)
    seg = data["seg"].astype(np.uint8, copy=False)
    object_ids = data["prompted_obj_ids"].astype(np.int32, copy=False)
    labels = [str(x) for x in data["object_labels"].tolist()]
    gd_boxes = data["gd_boxes"].astype(np.float32, copy=False)
    gd_scores = data["gd_scores"].astype(np.float32, copy=False)
    if len(color_paths) != seg.shape[0]:
        raise ValueError(f"frame count mismatch: recording={len(color_paths)} seg={seg.shape[0]}")
    hand_pose = load_hand_pose(args.hand_pose, len(color_paths))

    first = cv2.imread(str(color_paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise ValueError(f"failed to read {color_paths[0]}")
    h, w = first.shape[:2]
    pcd_size = (640, 480)
    center, pcd_scale = estimate_pcd_view(
        depth_paths, seg, object_ids, K, depth_scale, args.depth_filter_mm, pcd_size[0], pcd_size[1]
    )

    video_path = out_dir / "bbox_mask_pcd_h264.mp4"
    writer = H264Writer(
        video_path, fps, (w * 2 + pcd_size[0], max(h, pcd_size[1])), args.crf
    )
    rng = np.random.default_rng(0)

    print(f"recording={recording_dir.name} frames={len(color_paths)} fps={fps}")
    print(f"objects={list(zip(object_ids.tolist(), labels))}")
    print(f"hand_pose={args.hand_pose if hand_pose is not None else 'none'}")
    print(f"pcd center={center.tolist()} scale={pcd_scale:.1f}px/m")
    print(f"writing video {video_path}")

    try:
        for i, (color_path, depth_path) in enumerate(zip(color_paths, depth_paths)):
            bgr = cv2.imread(str(color_path), cv2.IMREAD_COLOR)
            depth_raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
            if bgr is None or depth_raw is None:
                raise ValueError(f"failed to read frame {i}: {color_path}, {depth_path}")
            depth_m = depth_raw.astype(np.float32) * depth_scale
            seg_frame = seg[i]

            bbox_frame = draw_bbox_frame(bgr, seg_frame, object_ids, labels, gd_boxes, gd_scores, i)
            draw_hand_pose(bbox_frame, hand_pose, i, K)
            mask_panel = draw_mask_panel(seg_frame, object_ids, labels, size=(w, h))
            pcd_panel = draw_pcd_panel(
                depth_m,
                seg_frame,
                object_ids,
                labels,
                K,
                center,
                pcd_scale,
                args.depth_filter_mm,
                args.max_points_per_object,
                rng,
                pcd_size,
            )
            combined = np.full((max(h, pcd_size[1]), w * 2 + pcd_size[0], 3), 255, dtype=np.uint8)
            combined[:h, :w] = bbox_frame
            combined[:h, w:w * 2] = mask_panel
            combined[:pcd_size[1], w * 2:w * 2 + pcd_size[0]] = pcd_panel

            writer.write(combined)
            if i % 50 == 0 or i == len(color_paths) - 1:
                print(f"  frame {i + 1}/{len(color_paths)}")
    finally:
        writer.close()

    summary = {
        "recording_dir": str(recording_dir),
        "camera": str(args.camera),
        "gd_sam2": str(Path(args.gd_sam2).resolve()),
        "frames": len(color_paths),
        "fps": fps,
        "depth_scale_m": depth_scale,
        "depth_filter_mm": args.depth_filter_mm,
        "object_ids": object_ids.tolist(),
        "labels": labels,
        "hand_pose": str(Path(args.hand_pose).resolve()) if args.hand_pose else None,
        "pcd_center": center.tolist(),
        "pcd_scale_px_per_m": pcd_scale,
        "video": str(video_path),
    }
    (out_dir / "video_summary.json").write_text(json.dumps(summary, indent=2))
    print("done")


if __name__ == "__main__":
    main()
