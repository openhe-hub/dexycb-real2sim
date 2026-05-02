"""subject-01 全 batch: MediaPipe vs HaMeR 分布对比直方图.

读 outputs/h5/mediapipe/*.h5 + outputs/h5/hamer/*.h5 的 /eval block,
画两套分布并排 (rot 用 log 轴看 MP 100°+ 长尾, pos 线性).

Run:
  cd ~/zhewen/robo/dexycb_pipeline
  .venv/bin/python scratch/plot_mp_vs_hamer.py --out outputs/phase2/mp_vs_hamer_dist.png
"""
from __future__ import annotations

import argparse
import glob
import os
import re

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = os.path.expanduser("~/zhewen/robo/dexycb_pipeline/outputs")
ACCEPT_ROT = 15.0
ACCEPT_POS_CM = 5.0


def load(source):
    pat = re.compile(rf"^(\d{{8}}_\d{{6}})_(\d+)_{source}\.h5$")
    files = sorted(glob.glob(os.path.join(OUT_DIR, "h5", source, f"*_{source}.h5")))
    rows = []
    for f in files:
        m = pat.match(os.path.basename(f))
        if not m:
            continue
        with h5py.File(f, "r") as h:
            if "eval" not in h or "pos_err_m" not in h["eval"]:
                continue
            pos = h["eval/pos_err_m"][...]
            rot = h["eval/rot_err_deg"][...]
        if not np.any(np.isfinite(pos)):
            continue
        rows.append((float(np.nanmedian(pos)) * 100, float(np.nanmedian(rot))))
    return np.array(rows) if rows else np.zeros((0, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "phase2", "mp_vs_hamer_dist.png"))
    args = ap.parse_args()

    mp = load("mediapipe")
    hm = load("hamer")
    print(f"loaded MP n={len(mp)}, HaMeR n={len(hm)}")
    if len(mp) == 0:
        print("WARN: no MP H5 with eval; partial plot")
    if len(hm) == 0:
        raise SystemExit("no HaMeR H5 with eval found")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # rotation — log scale, density normalized so distributions are comparable despite different n
    ax = axes[0]
    bins = np.geomspace(1, 200, 30)
    if len(mp):
        ax.hist(mp[:, 1], bins=bins, alpha=0.55, density=True,
                label=f"MediaPipe (n={len(mp)})", color="#d62728", edgecolor="black", linewidth=0.5)
    ax.hist(hm[:, 1], bins=bins, alpha=0.65, density=True,
            label=f"HaMeR (n={len(hm)})", color="#2ca02c", edgecolor="black", linewidth=0.5)
    ax.axvline(ACCEPT_ROT, ls="--", color="black", lw=1.5, label=f"acceptance < {ACCEPT_ROT} deg")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 15, 30, 50, 100, 180])
    ax.set_xticklabels(["1", "2", "5", "10", "15", "30", "50", "100", "180"])
    ax.set_xlabel("rot_med per (session, camera)  [deg]  (log scale)")
    ax.set_ylabel("density")
    ax.set_title("rot_med distribution (density normalized)")
    ax.legend(loc="upper right", framealpha=0.95)
    ax.grid(alpha=0.3, which="both")

    # position
    ax = axes[1]
    bins = np.linspace(0, 30, 31)
    if len(mp):
        ax.hist(mp[:, 0], bins=bins, alpha=0.55, density=True,
                label=f"MediaPipe (n={len(mp)})", color="#d62728", edgecolor="black", linewidth=0.5)
    ax.hist(hm[:, 0], bins=bins, alpha=0.65, density=True,
            label=f"HaMeR (n={len(hm)})", color="#2ca02c", edgecolor="black", linewidth=0.5)
    ax.axvline(ACCEPT_POS_CM, ls="--", color="black", lw=1.5, label=f"acceptance < {ACCEPT_POS_CM} cm")
    ax.set_xlabel("pos_med per (session, camera)  [cm]")
    ax.set_ylabel("density")
    ax.set_xlim(0, 30)
    ax.set_title("pos_med distribution (density normalized)")
    ax.legend(loc="upper right", framealpha=0.95)
    ax.grid(alpha=0.3)

    # text summary box
    if len(mp):
        mp_med_rot = np.median(mp[:, 1])
        mp_med_pos = np.median(mp[:, 0])
        hm_med_rot = np.median(hm[:, 1])
        hm_med_pos = np.median(hm[:, 0])
        info = (f"per-pair median:\n"
                f"  MP    rot {mp_med_rot:5.1f}deg  pos {mp_med_pos:.2f}cm\n"
                f"  HaMeR rot {hm_med_rot:5.2f}deg  pos {hm_med_pos:.2f}cm\n"
                f"  rot improved {mp_med_rot/hm_med_rot:.1f}x\n"
                f"  pos improved {mp_med_pos/hm_med_pos:.1f}x")
        axes[0].text(0.03, 0.97, info, transform=axes[0].transAxes,
                     ha="left", va="top", fontsize=9,
                     bbox=dict(boxstyle="round", fc="#ffffe0", ec="black", alpha=0.9),
                     family="monospace")

    fig.suptitle("subject-01 (100 sessions x 8 cameras): MediaPipe+depth-lift  vs  HaMeR",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    out = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
