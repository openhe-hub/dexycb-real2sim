"""Grounding DINO + SAM 2 video propagation: zero-GT auto seg.

跟 `run_sam2_seg.py` 唯一区别是 prompt 来源:
  run_sam2_seg.py:    第一帧 GT seg 中位坐标 → SAM 2 click
  run_gd_sam2_seg.py: 第一帧 RGB + text prompt → Grounding DINO bbox → SAM 2 box

为了在 DexYCB 上量化, GD 检测的 N 个 bbox 跟 GT meta.ycb_ids 用 IoU 配对
(Hungarian / 贪心), 配上的 (ycb_id, bbox) 喂 SAM 2. lab 上没这步, 直接用
GD 的 (text_label, bbox) 即可.

Run on jubail GPU node:
  python scratch/run_gd_sam2_seg.py \\
      --session-dir /scratch/zl6890/Workspace/zhewen/dex-ycb-data/20200709-subject-01/20200709_141754 \\
      --camera 836212060125 \\
      --sam2-root /scratch/zl6890/Workspace/zhewen/sam2 \\
      --out-dir outputs/phase3/gd_sam2/ \\
      --gd-prompt "objects on the table . manipulable items . tools and containers ."
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml


def gt_bbox(mask):
    """Tight 2D bbox (x1, y1, x2, y2) of bool mask. Returns None if empty."""
    if mask.sum() == 0:
        return None
    ys, xs = np.where(mask)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def bbox_iou(a, b):
    """IoU of two (x1, y1, x2, y2) bboxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    u = aa + bb - inter
    return inter / u if u > 0 else 0.0


def match_gd_to_ycb(gd_boxes, gt_seg, ycb_ids, min_iou=0.2):
    """Greedy match each ycb_id (visible at frame 0) to best GD bbox by 2D IoU.

    Returns: {ycb_id: (gd_idx, iou)} for matched, plus unmatched lists.
    """
    gt_boxes = {}
    for oid in ycb_ids:
        b = gt_bbox(gt_seg == oid)
        if b is not None:
            gt_boxes[oid] = b

    matches = {}
    used_gd = set()
    # Greedy: iterate ycb_ids by mask size (larger first, more reliable match)
    order = sorted(gt_boxes.keys(),
                   key=lambda o: -(gt_boxes[o][2] - gt_boxes[o][0]) * (gt_boxes[o][3] - gt_boxes[o][1]))
    for oid in order:
        gtb = gt_boxes[oid]
        best_idx, best_iou = -1, 0.0
        for j, gdb in enumerate(gd_boxes):
            if j in used_gd:
                continue
            iou = bbox_iou(gtb, gdb)
            if iou > best_iou:
                best_idx, best_iou = j, iou
        if best_idx >= 0 and best_iou >= min_iou:
            matches[oid] = (best_idx, best_iou)
            used_gd.add(best_idx)

    unmatched_gt = [o for o in gt_boxes.keys() if o not in matches]
    unmatched_gd = [j for j in range(len(gd_boxes)) if j not in used_gd]
    return matches, unmatched_gt, unmatched_gd, gt_boxes


def setup_frames_dir(session_dir, serial, n_frames, work_dir):
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    src_dir = session_dir / serial
    for fi in range(n_frames):
        os.symlink(src_dir / f"color_{fi:06d}.jpg", work_dir / f"{fi:05d}.jpg")
    return work_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-dir", required=True)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--sam2-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gd-model", default="IDEA-Research/grounding-dino-tiny")
    ap.add_argument("--gd-prompt",
                    default="objects on the table . manipulable items . tools and containers .")
    ap.add_argument("--gd-box-threshold", type=float, default=0.20)
    ap.add_argument("--gd-text-threshold", type=float, default=0.20)
    ap.add_argument("--ckpt", default="sam2.1_hiera_large.pt")
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    args = ap.parse_args()

    sam2_root = Path(args.sam2_root).expanduser().resolve()
    sys.path.insert(0, str(sam2_root))
    from sam2.build_sam import build_sam2_video_predictor

    session_dir = Path(args.session_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = yaml.safe_load((session_dir / "meta.yml").read_text())
    n_frames = int(meta["num_frames"])
    ycb_ids = [int(x) for x in meta["ycb_ids"]]

    seg0 = np.load(session_dir / args.camera / "labels_000000.npz")["seg"]
    H, W = seg0.shape

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}  ycb_ids={ycb_ids}")

    # ============ Grounding DINO on frame 0 ============
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

    print(f"loading GD '{args.gd_model}' ...")
    t0 = time.time()
    gd_proc = AutoProcessor.from_pretrained(args.gd_model)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(args.gd_model).to(device).eval()
    print(f"GD loaded in {time.time() - t0:.1f}s")

    img0_bgr = cv2.imread(str(session_dir / args.camera / "color_000000.jpg"))
    img0_rgb = cv2.cvtColor(img0_bgr, cv2.COLOR_BGR2RGB)
    pil0 = Image.fromarray(img0_rgb)

    print(f'GD prompt: "{args.gd_prompt}"')
    inputs = gd_proc(images=pil0, text=args.gd_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = gd_model(**inputs)
    results = gd_proc.post_process_grounded_object_detection(
        outputs,
        threshold=args.gd_box_threshold,
        text_threshold=args.gd_text_threshold,
        target_sizes=[pil0.size[::-1]],
    )[0]
    gd_boxes_xyxy = results["boxes"].cpu().numpy()  # (N, 4)
    gd_scores = results["scores"].cpu().numpy()
    gd_labels = results.get("labels") or results.get("text_labels") or [""] * len(gd_boxes_xyxy)
    print(f"GD detected {len(gd_boxes_xyxy)} boxes:")
    for i, (b, s, lab) in enumerate(zip(gd_boxes_xyxy, gd_scores, gd_labels)):
        print(f"  [{i}] '{lab}' score={s:.3f}  box=[{b[0]:.0f}, {b[1]:.0f}, {b[2]:.0f}, {b[3]:.0f}]")

    # ============ Match GD bbox to ycb_id ============
    matches, unmatched_gt, unmatched_gd, gt_boxes = match_gd_to_ycb(
        gd_boxes_xyxy.tolist(), seg0, ycb_ids
    )
    print(f"\nMatched {len(matches)} / {len(ycb_ids)} ycb_ids:")
    for oid, (gd_idx, iou) in matches.items():
        print(f"  ycb_{oid} ↔ GD#{gd_idx} '{gd_labels[gd_idx]}' "
              f"score={gd_scores[gd_idx]:.2f}  match_iou={iou:.2f}")
    if unmatched_gt:
        print(f"  unmatched GT ycb_ids (frame 0 visible but no GD match): {unmatched_gt}")
    if unmatched_gd:
        print(f"  unmatched GD detections (false positive / hand / table): {unmatched_gd}")

    if not matches:
        raise SystemExit("no GD bbox matched any ycb_id at frame 0 — abort")

    # ============ SAM 2 video propagate with box prompts ============
    work_dir = out_dir / f"_frames_{session_dir.name}_{args.camera}"
    setup_frames_dir(session_dir, args.camera, n_frames, work_dir)

    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"\nbuilding SAM 2 ...")
    t0 = time.time()
    predictor = build_sam2_video_predictor(args.cfg,
                                           str(sam2_root / "checkpoints" / args.ckpt),
                                           device=str(device))
    state = predictor.init_state(video_path=str(work_dir))
    print(f"SAM 2 ready in {time.time() - t0:.1f}s")

    for oid, (gd_idx, _) in matches.items():
        b = gd_boxes_xyxy[gd_idx]
        predictor.add_new_points_or_box(
            inference_state=state,
            frame_idx=0,
            obj_id=oid,
            box=np.array(b, dtype=np.float32),
        )
    print(f"added {len(matches)} GD boxes as SAM 2 prompts")

    out_seg = np.zeros((n_frames, H, W), dtype=np.uint8)
    t0 = time.time()
    for frame_idx, obj_ids_out, mask_logits in predictor.propagate_in_video(state):
        masks = (mask_logits[:, 0] > 0.0).cpu().numpy()
        for oi, oid in enumerate(obj_ids_out):
            out_seg[frame_idx][masks[oi]] = int(oid)
        if frame_idx % 10 == 0 or frame_idx == n_frames - 1:
            print(f"  propagate frame {frame_idx}/{n_frames-1}  ({time.time() - t0:.1f}s)")
    print(f"propagate total: {time.time() - t0:.1f}s")

    if device.type == "cuda":
        print(f"peak GPU mem: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    out_npz = out_dir / f"{session_dir.name}_{args.camera}_gd_sam2.npz"
    np.savez_compressed(
        out_npz,
        seg=out_seg,
        prompted_obj_ids=np.array(list(matches.keys()), dtype=np.int32),
        gd_boxes=np.array([gd_boxes_xyxy[matches[o][0]] for o in matches], dtype=np.float32),
        gd_scores=np.array([gd_scores[matches[o][0]] for o in matches], dtype=np.float32),
        gd_labels=np.array([str(gd_labels[matches[o][0]]) for o in matches], dtype=object),
        match_iou=np.array([matches[o][1] for o in matches], dtype=np.float32),
        meta_ycb_ids=np.array(ycb_ids, dtype=np.int32),
        all_gd_boxes=gd_boxes_xyxy.astype(np.float32),
        all_gd_scores=gd_scores.astype(np.float32),
        all_gd_labels=np.array([str(x) for x in gd_labels], dtype=object),
        gd_prompt=str(args.gd_prompt),
    )
    print(f"wrote {out_npz}  ({out_npz.stat().st_size / 1e6:.1f} MB)")

    shutil.rmtree(work_dir)


if __name__ == "__main__":
    main()
