"""Render exported object point clouds in EE/grasp frame as an inspection video."""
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
]


def project(points: np.ndarray, center: np.ndarray, scale: float, w: int, h: int) -> np.ndarray:
    rel = points - center[None, :]
    u = w * 0.5 + rel[:, 0] * scale
    v = h * 0.56 - rel[:, 1] * scale
    return np.column_stack([u, v]).astype(np.int32)


def draw_axis(
    img: np.ndarray,
    center: np.ndarray,
    scale: float,
    w: int,
    h: int,
    length: float = 0.12,
) -> None:
    origin = project(np.asarray([[0.0, 0.0, 0.0]], dtype=np.float32), center, scale, w, h)[0]
    axes = [
        (np.asarray([[length, 0.0, 0.0]], dtype=np.float32), (0, 0, 255), "x"),
        (np.asarray([[0.0, length, 0.0]], dtype=np.float32), (0, 180, 0), "y"),
        (np.asarray([[0.0, 0.0, length]], dtype=np.float32), (255, 0, 0), "z"),
    ]
    for pts, color, label in axes:
        end = project(pts, center, scale, w, h)[0]
        cv2.arrowedLine(img, tuple(origin), tuple(end), color, 2, cv2.LINE_AA, tipLength=0.18)
        cv2.putText(img, label, tuple(end + np.array([4, -4])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def label_for(labels: np.ndarray, idx: int) -> str:
    label = str(labels[idx])
    low = label.lower()
    if "glue" in low:
        return "glue"
    if "cube" in low or "block" in low:
        return "block"
    return label[:18]


def render_frame(
    points: np.ndarray,
    valid: np.ndarray,
    labels: np.ndarray,
    counts: np.ndarray,
    frame_idx: int,
    center: np.ndarray,
    scale: float,
    width: int,
    height: int,
    frame_name: str,
) -> np.ndarray:
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    draw_axis(img, center, scale, width, height)

    # Draw far points first so nearer points remain visible in this orthographic view.
    for oi in range(points.shape[0]):
        mask = valid[oi]
        if not np.any(mask):
            continue
        pts = points[oi, mask]
        finite = np.isfinite(pts).all(axis=1)
        pts = pts[finite]
        if len(pts) == 0:
            continue
        order = np.argsort(pts[:, 2])
        uv = project(pts[order], center, scale, width, height)
        color = COLORS_BGR[oi % len(COLORS_BGR)]
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
        for u, v in uv[inside]:
            cv2.circle(img, (int(u), int(v)), 1, color, -1)

    cv2.putText(img, f"{frame_name} object point clouds  frame {frame_idx:06d}", (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(img, f"origin: {frame_name}   axes: x red, y green, z blue", (12, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 60, 60), 1, cv2.LINE_AA)
    y = 74
    for oi, label in enumerate(labels):
        color = COLORS_BGR[oi % len(COLORS_BGR)]
        cv2.rectangle(img, (12, y - 12), (24, y), color, -1)
        cv2.putText(img, f"{oi + 1}: {label_for(labels, oi)} raw_n={int(counts[oi])}",
                    (32, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)
        y += 22
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcd-ee", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--points-key", default="points_ee", choices=["points_ee", "points_grasp", "points_base", "points_camera"])
    ap.add_argument("--frame-name", default=None)
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--width", type=int, default=900)
    ap.add_argument("--height", type=int, default=700)
    ap.add_argument("--sample-every", type=int, default=1)
    args = ap.parse_args()

    pcd_path = Path(args.pcd_ee).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(pcd_path, allow_pickle=True)
    points = data[args.points_key]
    valid = data["pcd_valid"]
    counts = data["pcd_counts"]
    labels = data["object_labels"]
    frame_idx = data["frame_idx"]

    frame_name = args.frame_name or args.points_key.replace("points_", "").upper()

    pts = points[valid]
    if len(pts) == 0:
        raise ValueError("no valid EE-frame points to render")
    finite = np.isfinite(pts).all(axis=1)
    pts = pts[finite]
    anchors = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.12, 0.0, 0.0],
            [0.0, 0.12, 0.0],
            [0.0, 0.0, 0.12],
        ],
        dtype=np.float32,
    )
    view_pts = np.vstack([pts, anchors])
    lo = np.percentile(view_pts, 1, axis=0)
    hi = np.percentile(view_pts, 99, axis=0)
    lo = np.minimum(lo, anchors.min(axis=0))
    hi = np.maximum(hi, anchors.max(axis=0))
    center = (lo + hi) / 2.0
    span = np.maximum(hi - lo, 1e-3)
    scale = 0.82 * min(args.width / span[0], args.height / span[1])

    suffix = args.points_key.replace("points_", "")
    tmp_mp4 = out_dir / f"object_pcd_{suffix}.mp4"
    h264_mp4 = out_dir / f"object_pcd_{suffix}_h264.mp4"
    writer = cv2.VideoWriter(
        str(tmp_mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(args.fps) / max(1, int(args.sample_every)),
        (int(args.width), int(args.height)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"failed to open video writer: {tmp_mp4}")

    for out_i, i in enumerate(range(0, points.shape[0], max(1, int(args.sample_every)))):
        img = render_frame(
            points[i],
            valid[i],
            labels,
            counts[i],
            int(frame_idx[i]),
            center,
            scale,
            int(args.width),
            int(args.height),
            frame_name,
        )
        writer.write(img)
        if out_i == 0:
            cv2.imwrite(str(out_dir / f"object_pcd_{suffix}_preview.jpg"), img)
    writer.release()

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(tmp_mp4),
                "-vcodec",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(h264_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        h264_mp4 = tmp_mp4

    summary = {
        "pcd_ee": str(pcd_path),
        "points_key": args.points_key,
        "video": str(h264_mp4),
        "preview": str(out_dir / f"object_pcd_{suffix}_preview.jpg"),
        "frames": int(len(range(0, points.shape[0], max(1, int(args.sample_every))))),
        "fps": float(args.fps) / max(1, int(args.sample_every)),
        "center": center.astype(float).tolist(),
        "scale_px_per_m": float(scale),
        "labels": [str(x) for x in labels],
    }
    (out_dir / f"object_pcd_{suffix}_video_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {h264_mp4}")
    print(f"wrote {out_dir / f'object_pcd_{suffix}_preview.jpg'}")


if __name__ == "__main__":
    main()
