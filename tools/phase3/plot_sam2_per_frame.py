"""SAM 2 vs GT per-frame IoU + chamfer 时序曲线.

看 24mm mean chamfer 是稳态的还是被几帧 outlier 拉高的.

Run:
  python scratch/plot_sam2_per_frame.py \\
      --session-dir /scratch/zl6890/Workspace/zhewen/dex-ycb-data/20200709-subject-01/20200709_141754 \\
      --camera 836212060125 \\
      --sam2-mask outputs/phase3/sam2/20200709_141754_836212060125_sam2.npz \\
      --out outputs/phase3/sam2_per_frame_141754_836.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.spatial import cKDTree


def load_intrinsics(session_dir, serial):
    cal_root = session_dir.parent.parent / "calibration"
    cands = list(cal_root.rglob(f"{serial}_*.yml"))
    intr = yaml.full_load(cands[0].read_text())
    color = intr["color"]
    return float(color["fx"]), float(color["fy"]), float(color["ppx"]), float(color["ppy"])


def lift_mask(d_mm, mask, K):
    fx, fy, cx, cy = K
    ys, xs = np.where(mask & (d_mm > 0))
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    z = d_mm[ys, xs].astype(np.float32) * 1e-3
    x = (xs.astype(np.float32) - cx) * z / fx
    y = (ys.astype(np.float32) - cy) * z / fy
    return np.stack([x, y, z], axis=1)


def chamfer(a, b, max_pts=2000):
    if len(a) == 0 or len(b) == 0:
        return np.nan
    if len(a) > max_pts:
        a = a[np.random.RandomState(0).choice(len(a), max_pts, replace=False)]
    if len(b) > max_pts:
        b = b[np.random.RandomState(0).choice(len(b), max_pts, replace=False)]
    return 0.5 * (cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-dir", required=True)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--sam2-mask", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sd = Path(args.session_dir).expanduser().resolve()
    K = load_intrinsics(sd, args.camera)
    meta = yaml.safe_load((sd / "meta.yml").read_text())
    n = int(meta["num_frames"])
    ycb_ids = [int(x) for x in meta["ycb_ids"]]
    target = int(ycb_ids[int(meta["ycb_grasp_ind"])])

    sam_seg = np.load(args.sam2_mask)["seg"]
    img_dir = sd / args.camera

    res = {oid: {"iou": [], "cd": []} for oid in ycb_ids}
    for fi in range(n):
        gt = np.load(img_dir / f"labels_{fi:06d}.npz")["seg"]
        d = cv2.imread(str(img_dir / f"aligned_depth_to_color_{fi:06d}.png"), cv2.IMREAD_UNCHANGED)
        for oid in ycb_ids:
            gm = (gt == oid)
            sm = (sam_seg[fi] == oid)
            inter = (gm & sm).sum()
            union = (gm | sm).sum()
            iou = inter / union if union > 0 else np.nan
            cd = chamfer(lift_mask(d, gm, K), lift_mask(d, sm, K))
            res[oid]["iou"].append(iou)
            res[oid]["cd"].append(cd * 1000 if cd == cd else np.nan)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    colors = {oid: c for oid, c in zip(ycb_ids, ["#d62728", "#2ca02c", "#1f77b4", "#9467bd"])}

    ax = axes[0]
    for oid in ycb_ids:
        is_t = oid == target
        ax.plot(res[oid]["iou"], color=colors[oid], lw=2.2 if is_t else 1.2,
                marker="o" if is_t else None, ms=3 if is_t else None,
                label=f"ycb_{oid}{' TARGET' if is_t else ''}")
    ax.axhline(0.85, ls="--", color="gray", lw=1, label="IoU=0.85")
    ax.set_ylabel("mask IoU")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", framealpha=0.9, fontsize=9, ncol=2)
    ax.grid(alpha=0.3)
    ax.set_title("SAM 2 vs GT per-frame IoU")

    ax = axes[1]
    for oid in ycb_ids:
        is_t = oid == target
        ax.plot(res[oid]["cd"], color=colors[oid], lw=2.2 if is_t else 1.2,
                marker="o" if is_t else None, ms=3 if is_t else None,
                label=f"ycb_{oid}{' TARGET' if is_t else ''}")
    ax.axhline(5, ls="--", color="gray", lw=1, label="5mm")
    ax.set_xlabel("frame index")
    ax.set_ylabel("chamfer (mm)")
    ax.set_yscale("log")
    ax.set_ylim(0.5, 200)
    ax.legend(loc="upper left", framealpha=0.9, fontsize=9, ncol=2)
    ax.grid(alpha=0.3, which="both")
    ax.set_title("SAM 2 vs GT per-frame chamfer (log scale)")

    fig.tight_layout()
    out = Path(args.out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"wrote {out}")

    # Also identify worst-3 frames per obj
    print("\nWorst-3 frames per obj (by chamfer):")
    for oid in ycb_ids:
        cds = np.array(res[oid]["cd"])
        ious = np.array(res[oid]["iou"])
        idx = np.argsort(-np.where(np.isfinite(cds), cds, -1))[:3]
        tag = " TARGET" if oid == target else ""
        worst = [(int(i), float(cds[i]), float(ious[i])) for i in idx]
        worst_str = "  ".join(f"f{fi}: {cd:.1f}mm IoU={iou:.2f}" for fi, cd, iou in worst)
        print(f"  ycb_{oid}{tag}:  {worst_str}")


if __name__ == "__main__":
    main()
