"""Run SAM2 on one real RGB image using Grounding DINO boxes as prompts."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="RGB image path")
    ap.add_argument("--detections", required=True, help="CSV from run_real_rgbd_gd.py")
    ap.add_argument("--sam2-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="sam2.1_hiera_large.pt")
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--multimask", action="store_true")
    args = ap.parse_args()

    sam2_root = Path(args.sam2_root).expanduser().resolve()
    sys.path.insert(0, str(sam2_root))
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    image = np.asarray(Image.open(args.image).convert("RGB"))
    rows = load_rows(Path(args.detections))
    if not rows:
        raise SystemExit("no detections found")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_sam2(
        args.cfg,
        str(sam2_root / "checkpoints" / args.ckpt),
        device=str(device),
    )
    predictor = SAM2ImagePredictor(model)
    predictor.set_image(image)

    seg = np.zeros(image.shape[:2], dtype=np.uint8)
    boxes, labels, scores, mask_scores = [], [], [], []
    for out_i, row in enumerate(rows, start=1):
        box = np.asarray(
            [[float(row[k]) for k in ("x1", "y1", "x2", "y2")]],
            dtype=np.float32,
        )
        masks, pred_scores, _ = predictor.predict(
            box=box,
            multimask_output=bool(args.multimask),
        )
        if masks.ndim == 4:
            masks = masks[:, 0]
        best = int(np.argmax(pred_scores))
        mask = masks[best].astype(bool)
        seg[mask] = out_i

        boxes.append(box[0])
        labels.append(str(row["label"]))
        scores.append(float(row["score"]))
        mask_scores.append(float(pred_scores[best]))
        print(
            f"[{out_i}] {row['label']} box_score={float(row['score']):.3f} "
            f"sam2_score={float(pred_scores[best]):.3f} pixels={int(mask.sum())}"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        seg=seg[None],
        prompted_obj_ids=np.arange(1, len(rows) + 1, dtype=np.int32),
        object_labels=np.asarray(labels, dtype=object),
        gd_boxes=np.asarray(boxes, dtype=np.float32),
        gd_scores=np.asarray(scores, dtype=np.float32),
        sam2_scores=np.asarray(mask_scores, dtype=np.float32),
        source="sam2_image_predictor_box_prompt",
        image=str(Path(args.image).resolve()),
        detections=str(Path(args.detections).resolve()),
    )
    print(f"device: {device}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
