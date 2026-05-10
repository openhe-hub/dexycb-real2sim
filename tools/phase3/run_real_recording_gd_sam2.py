"""Run Grounding DINO + SAM2 video propagation on one real RGB-D recording.

The recording format is produced by the Franka capture tool:

recording_.../
  metadata.json
  cam_<serial>/
    color_000000.png
    depth_000000.png
    frames.csv

Grounding DINO runs on one RGB frame, and its boxes are used as SAM2 video
prompts. SAM2 then propagates masks through the full color sequence.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw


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


def nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_thr: float,
    containment_thr: float,
    min_area: float,
    max_area: float,
) -> list[int]:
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


def load_camera_info(recording_dir: Path, camera_serial: str) -> dict:
    metadata_path = recording_dir / "metadata.json"
    if not metadata_path.exists():
        return {}
    metadata = json.loads(metadata_path.read_text())
    for cam in metadata.get("cameras", []):
        if str(cam.get("serial")) == str(camera_serial):
            return cam
    return {}


def prepare_jpg_frames(color_paths: list[Path], work_dir: Path) -> None:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    for i, src in enumerate(color_paths):
        dst = work_dir / f"{i:05d}.jpg"
        Image.open(src).convert("RGB").save(dst, quality=95)


def draw_boxes(image: Image.Image, rows: list[dict], out_path: Path) -> None:
    colors = [(255, 0, 0), (0, 160, 0), (0, 80, 255), (220, 120, 0), (180, 0, 180)]
    vis = image.copy()
    draw = ImageDraw.Draw(vis)
    for row in rows:
        color = colors[int(row["idx"]) % len(colors)]
        x1, y1, x2, y2 = row["x1"], row["y1"], row["x2"], row["y2"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        text = f'{row["idx"]}:{row["label"]} {row["score"]:.2f}'
        tw = max(90, min(image.width - x1, 7 * len(text) + 8))
        ty = max(0, y1 - 18)
        draw.rectangle([x1, ty, x1 + tw, ty + 17], fill=color)
        draw.text((x1 + 3, ty + 2), text, fill=(255, 255, 255))
    vis.save(out_path, quality=95)


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    palette = np.asarray(
        [
            [0, 0, 0],
            [230, 40, 40],
            [40, 170, 70],
            [40, 110, 230],
            [220, 135, 30],
            [170, 60, 190],
            [35, 165, 165],
            [150, 120, 40],
        ],
        dtype=np.uint8,
    )
    return palette[mask % len(palette)]


def write_mask_contact_sheet(
    color_paths: list[Path],
    seg: np.ndarray,
    out_path: Path,
    max_frames: int,
) -> None:
    n = len(color_paths)
    if n == 0:
        return
    picks = np.linspace(0, n - 1, min(max_frames, n), dtype=np.int64)
    tiles = []
    for idx in picks:
        rgb = np.asarray(Image.open(color_paths[int(idx)]).convert("RGB"))
        mask_rgb = mask_to_rgb(seg[int(idx)])
        pair = np.concatenate([rgb, mask_rgb], axis=1)
        label_h = 24
        tile = Image.new("RGB", (pair.shape[1], pair.shape[0] + label_h), (255, 255, 255))
        tile.paste(Image.fromarray(pair), (0, label_h))
        draw = ImageDraw.Draw(tile)
        draw.text((4, 4), f"frame {int(idx):06d}: RGB | SAM2 mask", fill=(0, 0, 0))
        tiles.append(tile)

    cols = min(3, len(tiles))
    rows = int(np.ceil(len(tiles) / cols))
    w, h = tiles[0].size
    sheet = Image.new("RGB", (cols * w, rows * h), (255, 255, 255))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % cols) * w, (i // cols) * h))
    sheet.save(out_path, quality=92)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording-dir", required=True)
    ap.add_argument("--camera", default="925622071356")
    ap.add_argument("--sam2-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--detect-frame", type=int, default=0)
    ap.add_argument("--gd-model", default="IDEA-Research/grounding-dino-tiny")
    ap.add_argument("--gd-box-threshold", type=float, default=0.18)
    ap.add_argument("--gd-text-threshold", type=float, default=0.18)
    ap.add_argument("--nms-iou", type=float, default=0.55)
    ap.add_argument("--containment-threshold", type=float, default=0.80)
    ap.add_argument("--min-area", type=float, default=400.0)
    ap.add_argument("--max-area", type=float, default=120000.0)
    ap.add_argument("--ckpt", default="sam2.1_hiera_large.pt")
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--keep-frames", action="store_true")
    ap.add_argument("--contact-sheet-frames", type=int, default=6)
    args = ap.parse_args()

    recording_dir = Path(args.recording_dir).expanduser().resolve()
    camera_dir = recording_dir / f"cam_{args.camera}"
    if not camera_dir.exists():
        raise FileNotFoundError(f"camera directory not found: {camera_dir}")
    color_paths = sorted(camera_dir.glob("color_*.png"))
    if not color_paths:
        raise FileNotFoundError(f"no color_*.png files found under {camera_dir}")
    if args.detect_frame < 0 or args.detect_frame >= len(color_paths):
        raise IndexError(f"--detect-frame {args.detect_frame} out of range for {len(color_paths)} frames")

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_sam2_jpg_frames"

    print(f"recording: {recording_dir}")
    print(f"camera: {args.camera}  frames={len(color_paths)}")
    prepare_jpg_frames(color_paths, work_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    image0 = Image.open(color_paths[args.detect_frame]).convert("RGB")
    print(f"loading GD model: {args.gd_model}")
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.gd_model)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(args.gd_model).to(device).eval()
    print(f"GD loaded in {time.time() - t0:.1f}s")

    print(f'GD prompt: "{args.prompt}"')
    inputs = processor(images=image0, text=args.prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = gd_model(**inputs)
    results = processor.post_process_grounded_object_detection(
        outputs,
        threshold=args.gd_box_threshold,
        text_threshold=args.gd_text_threshold,
        target_sizes=[image0.size[::-1]],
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
    if not keep:
        raise SystemExit("Grounding DINO produced no kept detections")

    rows = []
    for out_i, src_i in enumerate(keep, start=1):
        x1, y1, x2, y2 = [int(round(float(v))) for v in boxes[src_i]]
        rows.append(
            {
                "idx": out_i,
                "source_idx": int(src_i),
                "label": labels[src_i],
                "score": float(scores[src_i]),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            }
        )

    csv_path = out_dir / "grounding_dino_boxes.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    draw_boxes(image0, rows, out_dir / "grounding_dino_boxes.jpg")
    np.savez_compressed(
        out_dir / "grounding_dino_boxes.npz",
        boxes_xyxy=np.asarray([boxes[i] for i in keep], dtype=np.float32),
        scores=np.asarray([scores[i] for i in keep], dtype=np.float32),
        labels=np.asarray([labels[i] for i in keep], dtype=object),
        prompt=args.prompt,
        detect_frame=int(args.detect_frame),
    )
    for row in rows:
        print(
            f"[{row['idx']}] {row['label']!r} score={row['score']:.3f} "
            f"box=({row['x1']},{row['y1']},{row['x2']},{row['y2']})"
        )

    sam2_root = Path(args.sam2_root).expanduser().resolve()
    sys.path.insert(0, str(sam2_root))
    from sam2.build_sam import build_sam2_video_predictor

    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("building SAM2 video predictor")
    t0 = time.time()
    predictor = build_sam2_video_predictor(
        args.cfg,
        str(sam2_root / "checkpoints" / args.ckpt),
        device=str(device),
    )
    state = predictor.init_state(video_path=str(work_dir))
    print(f"SAM2 ready in {time.time() - t0:.1f}s")

    for row in rows:
        box = np.asarray([row[k] for k in ("x1", "y1", "x2", "y2")], dtype=np.float32)
        predictor.add_new_points_or_box(
            inference_state=state,
            frame_idx=int(args.detect_frame),
            obj_id=int(row["idx"]),
            box=box,
        )
    print(f"added {len(rows)} box prompts at frame {args.detect_frame}")

    h, w = np.asarray(image0).shape[:2]
    seg = np.zeros((len(color_paths), h, w), dtype=np.uint8)
    sam2_scores = np.full(len(rows), np.nan, dtype=np.float32)
    t0 = time.time()
    for frame_idx, obj_ids_out, mask_logits in predictor.propagate_in_video(state):
        logits = mask_logits[:, 0]
        masks = (logits > 0.0).cpu().numpy()
        for oi, oid in enumerate(obj_ids_out):
            seg[int(frame_idx)][masks[oi]] = int(oid)
            if int(frame_idx) == int(args.detect_frame):
                sam2_scores[int(oid) - 1] = float(logits[oi].max().detach().cpu())
        if frame_idx % 10 == 0 or frame_idx == len(color_paths) - 1:
            print(f"  propagate frame {frame_idx}/{len(color_paths)-1} ({time.time() - t0:.1f}s)")

    camera_info = load_camera_info(recording_dir, args.camera)
    out_npz = out_dir / f"{recording_dir.name}_cam_{args.camera}_gd_sam2.npz"
    np.savez_compressed(
        out_npz,
        seg=seg,
        prompted_obj_ids=np.arange(1, len(rows) + 1, dtype=np.int32),
        object_labels=np.asarray([row["label"] for row in rows], dtype=object),
        gd_boxes=np.asarray([[row[k] for k in ("x1", "y1", "x2", "y2")] for row in rows], dtype=np.float32),
        gd_scores=np.asarray([row["score"] for row in rows], dtype=np.float32),
        sam2_scores=sam2_scores,
        source="grounding_dino_first_frame_sam2_video_predictor",
        recording_dir=str(recording_dir),
        camera=str(args.camera),
        detect_frame=int(args.detect_frame),
        color_frames=np.asarray([str(p) for p in color_paths], dtype=object),
        camera_info=np.asarray(camera_info, dtype=object),
    )
    write_mask_contact_sheet(color_paths, seg, out_dir / "sam2_mask_contact_sheet.jpg", args.contact_sheet_frames)

    summary = {
        "recording_dir": str(recording_dir),
        "camera": str(args.camera),
        "frames": len(color_paths),
        "detect_frame": int(args.detect_frame),
        "prompt": args.prompt,
        "detections": rows,
        "out_npz": str(out_npz),
        "seg_shape": list(seg.shape),
        "object_pixel_counts_total": {
            str(i): int((seg == i).sum()) for i in range(1, len(rows) + 1)
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not args.keep_frames:
        shutil.rmtree(work_dir, ignore_errors=True)

    if device.type == "cuda":
        print(f"peak GPU mem: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
