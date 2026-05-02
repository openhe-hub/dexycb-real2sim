"""SAM 2 mask vs DexYCB GT seg 量化评估.

per-(frame, obj):
  - mask IoU
  - point cloud chamfer (mm) — lift mask via depth+K, scipy KDTree
  - GT mask coverage (sanity)

aggregate:
  - mean / p10 IoU
  - mean / p90 chamfer
  - per-obj 表格

阈值参考 (lab data IP training feasibility):
  - 大多数 obj mean IoU > 0.85: 可用
  - mean chamfer < 5mm: 点云可用
  - 任何 obj IoU < 0.5: 那个 obj 跟丢, 需要 re-prompt 或 hybrid 方案

Run:
  python scratch/eval_sam2_vs_gt.py \
      --session-dir /scratch/zl6890/Workspace/zhewen/dex-ycb-data/20200709-subject-01/20200709_141754 \
      --camera 836212060125 \
      --sam2-mask outputs/phase3/sam2/20200709_141754_836212060125_sam2.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial import cKDTree


def load_intrinsics(session_dir: Path, serial: str):
    cal_root = session_dir.parent.parent / "calibration"
    cands = list(cal_root.rglob(f"{serial}_*.yml"))
    if not cands:
        raise SystemExit(f"intrinsics not found for {serial}")
    intr = yaml.full_load(cands[0].read_text())
    color = intr["color"]
    return float(color["fx"]), float(color["fy"]), float(color["ppx"]), float(color["ppy"])


def lift_mask(depth_mm, mask, K):
    fx, fy, cx, cy = K
    ys, xs = np.where(mask & (depth_mm > 0))
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    z = depth_mm[ys, xs].astype(np.float32) * 1e-3
    x = (xs.astype(np.float32) - cx) * z / fx
    y = (ys.astype(np.float32) - cy) * z / fy
    return np.stack([x, y, z], axis=1)


def chamfer(pcd_a, pcd_b, max_pts=2000):
    if len(pcd_a) == 0 or len(pcd_b) == 0:
        return np.nan
    if len(pcd_a) > max_pts:
        idx = np.random.RandomState(0).choice(len(pcd_a), max_pts, replace=False)
        pcd_a = pcd_a[idx]
    if len(pcd_b) > max_pts:
        idx = np.random.RandomState(0).choice(len(pcd_b), max_pts, replace=False)
        pcd_b = pcd_b[idx]
    ta = cKDTree(pcd_a)
    tb = cKDTree(pcd_b)
    da, _ = tb.query(pcd_a)
    db, _ = ta.query(pcd_b)
    return 0.5 * (float(da.mean()) + float(db.mean()))


def filter_by_depth(pcd, max_dev_mm):
    """Drop points whose z is more than max_dev_mm from the median z.

    Cuts depth-outlier pixels caught by SAM mask edge (background, hand wrist).
    Symmetric to apply on both GT and SAM pcds.
    """
    if len(pcd) == 0 or max_dev_mm <= 0:
        return pcd
    z = pcd[:, 2]
    z_med = float(np.median(z))
    keep = np.abs(z - z_med) < (max_dev_mm * 1e-3)
    return pcd[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-dir", required=True)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--sam2-mask", required=True)
    ap.add_argument("--depth-filter-mm", type=float, default=0.0,
                    help="drop pcd points |z - median_z| > this (mm). "
                         "0 = no filter. typical: 50-100mm to cut hand/background outliers.")
    args = ap.parse_args()

    session_dir = Path(args.session_dir).expanduser().resolve()
    serial = args.camera
    K = load_intrinsics(session_dir, serial)

    meta = yaml.safe_load((session_dir / "meta.yml").read_text())
    n_frames = int(meta["num_frames"])
    ycb_ids = [int(x) for x in meta["ycb_ids"]]
    target_id = int(ycb_ids[int(meta["ycb_grasp_ind"])])

    sam_data = np.load(args.sam2_mask)
    sam_seg = sam_data["seg"]
    prompted = list(sam_data["prompted_obj_ids"].tolist())
    print(f"session={session_dir.name} cam={serial}")
    print(f"  ycb_ids={ycb_ids}  target={target_id}  prompted={prompted}")
    print(f"  SAM seg shape: {sam_seg.shape}")

    img_dir = session_dir / serial
    results = {oid: {"iou": [], "chamfer": [], "gt_pixels": [], "sam_pixels": []}
               for oid in ycb_ids}

    for fi in range(n_frames):
        gt_path = img_dir / f"labels_{fi:06d}.npz"
        d_path = img_dir / f"aligned_depth_to_color_{fi:06d}.png"
        if not gt_path.exists() or not d_path.exists():
            continue
        gt_seg = np.load(gt_path)["seg"]
        depth_mm = cv2.imread(str(d_path), cv2.IMREAD_UNCHANGED)
        if depth_mm is None:
            continue
        for oid in ycb_ids:
            gt_m = (gt_seg == oid)
            sam_m = (sam_seg[fi] == oid)
            inter = int((gt_m & sam_m).sum())
            union = int((gt_m | sam_m).sum())
            iou = inter / union if union > 0 else np.nan
            pcd_gt = filter_by_depth(lift_mask(depth_mm, gt_m, K), args.depth_filter_mm)
            pcd_sam = filter_by_depth(lift_mask(depth_mm, sam_m, K), args.depth_filter_mm)
            cd = chamfer(pcd_gt, pcd_sam)
            results[oid]["iou"].append(iou)
            results[oid]["chamfer"].append(cd)
            results[oid]["gt_pixels"].append(int(gt_m.sum()))
            results[oid]["sam_pixels"].append(int(sam_m.sum()))

    print()
    print(f"{'obj_id':>7} {'tag':>9} {'mean_iou':>10} {'p10_iou':>9} {'mean_cd_mm':>11} {'p90_cd_mm':>11} {'gt_med_px':>10} {'sam_med_px':>11} {'frames':>7}")
    for oid in ycb_ids:
        ious = np.array(results[oid]["iou"], dtype=np.float64)
        cds = np.array(results[oid]["chamfer"], dtype=np.float64)
        ious_ok = ious[np.isfinite(ious)]
        cds_ok = cds[np.isfinite(cds)]
        if len(ious_ok) == 0:
            print(f"{oid:>7} {'(absent)':>9}")
            continue
        tag = "TARGET" if oid == target_id else ""
        gt_med = int(np.median(results[oid]["gt_pixels"])) if results[oid]["gt_pixels"] else 0
        sam_med = int(np.median(results[oid]["sam_pixels"])) if results[oid]["sam_pixels"] else 0
        cd_mean = cds_ok.mean() * 1000 if len(cds_ok) else np.nan
        cd_p90 = np.percentile(cds_ok, 90) * 1000 if len(cds_ok) else np.nan
        print(f"{oid:>7} {tag:>9} {ious_ok.mean():>10.4f} {np.percentile(ious_ok, 10):>9.4f} "
              f"{cd_mean:>11.2f} {cd_p90:>11.2f} {gt_med:>10d} {sam_med:>11d} {len(ious_ok):>7d}")

    all_iou = np.concatenate([np.array(r["iou"]) for r in results.values()])
    all_cd = np.concatenate([np.array(r["chamfer"]) for r in results.values()])
    all_iou_target = np.array(results[target_id]["iou"])
    all_cd_target = np.array(results[target_id]["chamfer"])
    all_iou = all_iou[np.isfinite(all_iou)]
    all_cd = all_cd[np.isfinite(all_cd)]
    all_iou_target = all_iou_target[np.isfinite(all_iou_target)]
    all_cd_target = all_cd_target[np.isfinite(all_cd_target)]
    print()
    print("========== aggregate ==========")
    print(f"all obj   :  mean IoU {all_iou.mean():.4f}   p10 {np.percentile(all_iou, 10):.4f}   "
          f"mean CD {all_cd.mean()*1000:.2f}mm   p90 CD {np.percentile(all_cd, 90)*1000:.2f}mm")
    if len(all_iou_target):
        print(f"target    :  mean IoU {all_iou_target.mean():.4f}   p10 {np.percentile(all_iou_target, 10):.4f}   "
              f"mean CD {all_cd_target.mean()*1000:.2f}mm   p90 CD {np.percentile(all_cd_target, 90)*1000:.2f}mm")


if __name__ == "__main__":
    main()
