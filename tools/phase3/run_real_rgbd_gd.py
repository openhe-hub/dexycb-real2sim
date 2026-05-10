"""Run Grounding DINO on one captured RGB-D npz file.

This is the real-capture counterpart of ``run_gd_sam2_seg.py``. The DexYCB
script still expects ``meta.yml`` and GT labels for evaluation-time matching;
lab captures only have RGB, aligned depth, and intrinsics. This tool runs the
same text-prompted detector and attaches a simple depth summary to each box.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


def bbox_intersection_and_areas(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter, area_a, area_b


def bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter, area_a, area_b = bbox_intersection_and_areas(a, b)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float,
        containment_thr: float, min_area: float, max_area: float) -> list[int]:
    keep: list[int] = []
    for idx in np.argsort(-scores):
        box = boxes[int(idx)]
        area = float((box[2] - box[0]) * (box[3] - box[1]))
        if area < min_area or area > max_area:
            continue
        suppress = False
        for j in keep:
            inter, area_a, area_b = bbox_intersection_and_areas(box, boxes[j])
            smaller = min(area_a, area_b)
            contained = (inter / smaller) if smaller > 0 else 0.0
            if bbox_iou(box, boxes[j]) >= iou_thr or contained >= containment_thr:
                suppress = True
                break
        if not suppress:
            keep.append(int(idx))
    return keep


def box_depth_row(idx: int, label: str, score: float, box: np.ndarray,
                  depth_m: np.ndarray, K: np.ndarray, max_depth_m: float) -> dict:
    h, w = depth_m.shape
    x1, y1, x2, y2 = [int(round(float(v))) for v in box]
    x1, x2 = max(0, min(w - 1, x1)), max(0, min(w, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(0, min(h, y2))

    crop = depth_m[y1:y2, x1:x2]
    valid = crop[(crop > 0) & (crop < max_depth_m)]
    z = float(np.median(valid)) if valid.size else float("nan")
    u, v = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    if np.isfinite(z):
        x_m = (u - cx) * z / fx
        y_m = (v - cy) * z / fy
    else:
        x_m = y_m = float("nan")

    return {
        "idx": idx,
        "label": label,
        "score": score,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "valid_depth_px": int(valid.size),
        "median_z_m": z,
        "center_x_m": x_m,
        "center_y_m": y_m,
        "center_z_m": z,
    }


def draw_boxes(image: Image.Image, rows: list[dict], out_path: Path) -> None:
    colors = [(255, 0, 0), (0, 160, 0), (0, 80, 255), (220, 120, 0), (180, 0, 180)]
    vis = image.copy()
    draw = ImageDraw.Draw(vis)
    for row in rows:
        color = colors[int(row["idx"]) % len(colors)]
        x1, y1, x2, y2 = row["x1"], row["y1"], row["x2"], row["y2"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        text = f'{row["idx"]}:{row["label"]} {row["score"]:.2f} z={row["median_z_m"]:.2f}m'
        tw = max(90, min(image.width - x1, 7 * len(text) + 8))
        ty = max(0, y1 - 18)
        draw.rectangle([x1, ty, x1 + tw, ty + 17], fill=color)
        draw.text((x1 + 3, ty + 2), text, fill=(255, 255, 255))
    vis.save(out_path, quality=95)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="Path to one rgbd_data.npz")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--model", default="IDEA-Research/grounding-dino-tiny")
    ap.add_argument("--box-threshold", type=float, default=0.18)
    ap.add_argument("--text-threshold", type=float, default=0.18)
    ap.add_argument("--nms-iou", type=float, default=0.55)
    ap.add_argument("--containment-threshold", type=float, default=0.80,
                    help="Suppress lower-score boxes that cover this fraction "
                         "of the smaller overlapping box.")
    ap.add_argument("--min-area", type=float, default=400.0)
    ap.add_argument("--max-area", type=float, default=120000.0)
    ap.add_argument("--max-depth-m", type=float, default=4.0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.npz, allow_pickle=False)
    color = data["color"]
    depth_m = data["depth_m"]
    K = data["camera_matrix_color"]
    image = Image.fromarray(color, mode="RGB")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.model).to(device).eval()

    inputs = processor(images=image, text=args.prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    results = processor.post_process_grounded_object_detection(
        outputs,
        threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        target_sizes=[image.size[::-1]],
    )[0]

    boxes = results["boxes"].detach().cpu().numpy().astype(np.float32)
    scores = results["scores"].detach().cpu().numpy().astype(np.float32)
    labels_src = results.get("text_labels") or results.get("labels") or [""] * len(boxes)
    labels = [str(x) for x in labels_src]
    keep = nms(
        boxes,
        scores,
        args.nms_iou,
        args.containment_threshold,
        args.min_area,
        args.max_area,
    )

    rows = [
        box_depth_row(out_i, labels[src_i], float(scores[src_i]), boxes[src_i],
                      depth_m, K, args.max_depth_m)
        for out_i, src_i in enumerate(keep)
    ]

    csv_path = out_dir / "grounding_dino_boxes.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [
            "idx", "label", "score", "x1", "y1", "x2", "y2", "valid_depth_px",
            "median_z_m", "center_x_m", "center_y_m", "center_z_m",
        ])
        writer.writeheader()
        writer.writerows(rows)

    np.savez_compressed(
        out_dir / "grounding_dino_boxes.npz",
        boxes_xyxy=boxes[keep],
        scores=scores[keep],
        labels=np.array([labels[i] for i in keep], dtype=object),
        prompt=args.prompt,
        rows=np.array([[row[k] for k in row] for row in rows], dtype=object),
    )
    draw_boxes(image, rows, out_dir / "grounding_dino_boxes.jpg")

    print(f"device: {device}")
    print(f"raw detections: {len(boxes)}  kept: {len(rows)}")
    for row in rows:
        print(
            f'[{row["idx"]}] {row["label"]!r} score={row["score"]:.3f} '
            f'box=({row["x1"]},{row["y1"]},{row["x2"]},{row["y2"]}) '
            f'z={row["median_z_m"]:.3f}m '
            f'xyz=({row["center_x_m"]:.3f},{row["center_y_m"]:.3f},{row["center_z_m"]:.3f})'
        )
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
