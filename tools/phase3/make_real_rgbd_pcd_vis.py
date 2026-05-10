"""Single-frame RGB-D object point-cloud visualization.

This mirrors the Phase 3 diagnostic videos at a still-image scale: left side is
RGB with detections, right side is an isometric camera-frame point-cloud view.
It is useful for lab captures where we only have one RGB-D frame rather than a
DexYCB video sequence.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


COLORS = [
    (230, 40, 40),
    (40, 170, 70),
    (40, 110, 230),
    (220, 135, 30),
    (170, 60, 190),
    (35, 165, 165),
]


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load_sam2_frame(path: Path, frame_index: int) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    if "seg" not in data:
        raise ValueError(f"{path} does not contain a 'seg' array")
    seg = data["seg"]
    if seg.ndim == 2:
        frame = seg
    elif seg.ndim == 3:
        if frame_index < 0 or frame_index >= seg.shape[0]:
            raise IndexError(
                f"frame-index {frame_index} out of range for seg with {seg.shape[0]} frames"
            )
        frame = seg[frame_index]
    else:
        raise ValueError(f"{path}['seg'] must have shape (H,W) or (T,H,W), got {seg.shape}")

    if "prompted_obj_ids" in data:
        object_ids = data["prompted_obj_ids"].astype(np.int32, copy=False)
    else:
        ids = sorted(set(np.unique(frame).astype(int).tolist()) - {0, 255})
        object_ids = np.asarray(ids, dtype=np.int32)
    data.close()
    return frame.astype(np.int32, copy=False), object_ids


def make_view_R(yaw_deg: float = 30.0, pitch_deg: float = 20.0) -> np.ndarray:
    cy, sy = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    cp, sp = np.cos(np.radians(pitch_deg)), np.sin(np.radians(pitch_deg))
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    return Rx @ Ry


def lift_box(depth_m: np.ndarray, box: tuple[int, int, int, int], K: np.ndarray,
             depth_filter_mm: float) -> np.ndarray:
    x1, y1, x2, y2 = box
    crop = depth_m[y1:y2, x1:x2]
    valid = crop > 0
    if not valid.any():
        return np.zeros((0, 3), dtype=np.float32)
    z_med = float(np.median(crop[valid]))
    if depth_filter_mm > 0:
        valid &= np.abs(crop - z_med) < depth_filter_mm * 1e-3
    ys, xs = np.where(valid)
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    xs = xs.astype(np.float32) + float(x1)
    ys = ys.astype(np.float32) + float(y1)
    z = crop[valid].astype(np.float32)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    x = (xs - cx) * z / fx
    y = (ys - cy) * z / fy
    return np.stack([x, y, z], axis=1)


def lift_mask(depth_m: np.ndarray, mask: np.ndarray, K: np.ndarray,
              depth_filter_mm: float) -> np.ndarray:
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


def sample_points(pcd: np.ndarray, max_pts: int, seed: int) -> np.ndarray:
    if len(pcd) <= max_pts:
        return pcd
    rng = np.random.RandomState(seed)
    return pcd[rng.choice(len(pcd), max_pts, replace=False)]


def draw_mask_overlay(img: Image.Image, seg: np.ndarray | None,
                      object_ids: np.ndarray | None) -> Image.Image:
    if seg is None or object_ids is None:
        return img
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    pix = overlay.load()
    for i, oid in enumerate(object_ids.tolist()):
        col = COLORS[i % len(COLORS)]
        ys, xs = np.where(seg == int(oid))
        for x, y in zip(xs, ys):
            pix[int(x), int(y)] = (col[0], col[1], col[2], 82)
        mask = Image.fromarray((seg == int(oid)).astype(np.uint8) * 255, mode="L")
        edge = mask.filter(ImageFilter.FIND_EDGES)
        edge_pix = edge.load()
        for y in range(edge.height):
            for x in range(edge.width):
                if edge_pix[x, y]:
                    pix[x, y] = (col[0], col[1], col[2], 235)
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def draw_mask_panel(seg: np.ndarray, object_ids: np.ndarray, labels: list[str],
                    size: tuple[int, int]) -> Image.Image:
    h, w = seg.shape
    img = Image.new("RGB", (w, h), (245, 245, 245))
    pix = img.load()
    for i, oid in enumerate(object_ids.tolist()):
        col = COLORS[i % len(COLORS)]
        ys, xs = np.where(seg == int(oid))
        for x, y in zip(xs, ys):
            pix[int(x), int(y)] = col
        mask = Image.fromarray((seg == int(oid)).astype(np.uint8) * 255, mode="L")
        edge = mask.filter(ImageFilter.FIND_EDGES)
        edge_pix = edge.load()
        for y in range(edge.height):
            for x in range(edge.width):
                if edge_pix[x, y]:
                    pix[x, y] = (0, 0, 0)

    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 210, 18 + 18 * len(object_ids)], fill=(255, 255, 255))
    draw.text((8, 4), "SAM2 mask", fill=(0, 0, 0))
    y0 = 24
    for i, oid in enumerate(object_ids.tolist()):
        col = COLORS[i % len(COLORS)]
        label = labels[i] if i < len(labels) else f"obj_id={oid}"
        draw.rectangle([8, y0 + 3, 18, y0 + 13], fill=col)
        draw.text((24, y0), f"{i}: {label}", fill=(20, 20, 20))
        y0 += 18
    if img.size != size:
        img = img.resize(size, Image.Resampling.NEAREST)
    return img


def draw_left(rgb: np.ndarray, rows: list[dict], seg: np.ndarray | None = None,
              object_ids: np.ndarray | None = None, overlay_mask: bool = False) -> Image.Image:
    img = Image.fromarray(rgb).convert("RGB")
    if overlay_mask:
        img = draw_mask_overlay(img, seg, object_ids)
    draw = ImageDraw.Draw(img)
    for i, row in enumerate(rows):
        col = COLORS[i % len(COLORS)]
        x1, y1, x2, y2 = [int(float(row[k])) for k in ("x1", "y1", "x2", "y2")]
        label = str(row["label"])
        score = float(row["score"])
        z = float(row["median_z_m"])
        draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
        text = f"{i}:{label} {score:.2f} z={z:.2f}m"
        tw = max(80, min(img.width - x1, 7 * len(text) + 8))
        ty = max(0, y1 - 18)
        draw.rectangle([x1, ty, x1 + tw, ty + 17], fill=col)
        draw.text((x1 + 3, ty + 2), text, fill=(255, 255, 255))
    return img


def draw_pcd_panel(pcds: list[np.ndarray], labels: list[str], size: tuple[int, int],
                   scale: float) -> Image.Image:
    w, h = size
    panel = Image.new("RGB", size, (248, 248, 248))
    draw = ImageDraw.Draw(panel)
    nonempty = [p for p in pcds if len(p)]
    if not nonempty:
        draw.text((20, 20), "no valid depth points", fill=(0, 0, 0))
        return panel
    all_pts = np.concatenate(nonempty, axis=0)
    center = np.median(all_pts, axis=0)
    R = make_view_R()

    # Reference axes in camera coordinates.
    axis_origin = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    axis_pts = np.array([[0.08, 0.0, 0.0], [0.0, 0.08, 0.0], [0.0, 0.0, 0.08]], dtype=np.float32)
    origin_2d = ((axis_origin - center) @ R.T)[0]
    o = (int(origin_2d[0] * scale + w / 2), int(origin_2d[1] * scale + h / 2))
    for pt, col, name in zip(axis_pts, [(220, 40, 40), (40, 160, 60), (50, 90, 220)], ["x", "y", "z"]):
        p2 = ((pt[None] - center) @ R.T)[0]
        q = (int(p2[0] * scale + w / 2), int(p2[1] * scale + h / 2))
        draw.line([o, q], fill=col, width=2)
        draw.text((q[0] + 3, q[1] + 3), name, fill=col)

    for i, pcd in enumerate(pcds):
        if len(pcd) == 0:
            continue
        col = COLORS[i % len(COLORS)]
        p = (pcd - center) @ R.T
        u = (p[:, 0] * scale + w / 2).astype(np.int32)
        v = (p[:, 1] * scale + h / 2).astype(np.int32)
        inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        for x, y in zip(u[inb], v[inb]):
            draw.ellipse([x - 1, y - 1, x + 1, y + 1], fill=col)

    y0 = 12
    for i, (pcd, label) in enumerate(zip(pcds, labels)):
        col = COLORS[i % len(COLORS)]
        draw.rectangle([12, y0 + 3, 22, y0 + 13], fill=col)
        draw.text((28, y0), f"{i}: {label}  n={len(pcd)}", fill=(20, 20, 20))
        y0 += 18
    return panel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="Path to rgbd_data.npz")
    ap.add_argument("--detections", required=True, help="CSV from run_real_rgbd_gd.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sam2-mask", default=None,
                    help="Optional SAM2/GD-SAM2 npz containing seg. If set, "
                         "lift point clouds from masks.")
    ap.add_argument("--mask-panel", action="store_true",
                    help="Draw SAM2 mask as a separate panel instead of overlaying it on RGB.")
    ap.add_argument("--overlay-mask", action="store_true",
                    help="Overlay SAM2 mask on the RGB panel. Off by default.")
    ap.add_argument("--frame-index", type=int, default=0)
    ap.add_argument("--depth-filter-mm", type=float, default=50.0)
    ap.add_argument("--max-points-per-object", type=int, default=1500)
    ap.add_argument("--pcd-scale", type=float, default=1800.0)
    args = ap.parse_args()

    data = np.load(args.npz, allow_pickle=False)
    rgb = data["color"]
    depth_m = data["depth_m"]
    K = data["camera_matrix_color"]
    rows = load_rows(Path(args.detections))
    seg, object_ids = None, None
    if args.sam2_mask:
        seg, object_ids = load_sam2_frame(Path(args.sam2_mask), args.frame_index)
        if seg.shape != depth_m.shape:
            raise ValueError(f"seg shape {seg.shape} does not match depth shape {depth_m.shape}")

    pcds, labels = [], []
    if seg is not None and object_ids is not None:
        for i, oid in enumerate(object_ids.tolist()):
            pcd = lift_mask(depth_m, seg == int(oid), K, args.depth_filter_mm)
            pcd = sample_points(pcd, args.max_points_per_object, seed=i)
            pcds.append(pcd)
            label = str(rows[i]["label"]) if i < len(rows) else f"obj_id={oid}"
            labels.append(label)
    else:
        for i, row in enumerate(rows):
            box = tuple(int(float(row[k])) for k in ("x1", "y1", "x2", "y2"))
            pcd = lift_box(depth_m, box, K, args.depth_filter_mm)
            pcd = sample_points(pcd, args.max_points_per_object, seed=i)
            pcds.append(pcd)
            labels.append(str(row["label"]))

    left = draw_left(rgb, rows, seg=seg, object_ids=object_ids,
                     overlay_mask=bool(args.overlay_mask))
    right = draw_pcd_panel(pcds, labels, size=(640, 480), scale=args.pcd_scale)
    panels = [left]
    if args.mask_panel and seg is not None and object_ids is not None:
        panels.append(draw_mask_panel(seg, object_ids, labels, size=(640, 480)))
    panels.append(right)
    canvas = Image.new(
        "RGB",
        (sum(p.width for p in panels), max(p.height for p in panels)),
        (255, 255, 255),
    )
    x0 = 0
    for panel in panels:
        canvas.paste(panel, (x0, 0))
        x0 += panel.width

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=95)
    print(f"wrote {out}")
    source = "sam2-mask" if seg is not None else "bbox"
    print(f"pcd source: {source}")
    for i, (label, pcd) in enumerate(zip(labels, pcds)):
        print(f"[{i}] {label} points={len(pcd)}")


if __name__ == "__main__":
    main()
