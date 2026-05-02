"""Phase 2 batch eval 分布图.

两张图:
  1. rot_med 跨 776 pairs 直方图, mark 接受界 15° + Phase 1 MP 实测 113°.
  2. pos_med 直方图, mark 接受界 5cm + Phase 1 MP 4.90cm.
按 mano_side (right/left) 上色, 看 left tail.

Run on remote:
  cd ~/zhewen/robo/dexycb_pipeline
  .venv/bin/python scratch/plot_phase2_dist.py --out outputs/phase2_dist.png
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
import yaml

PAT = re.compile(r"^(\d{8}_\d{6})_(\d+)_hamer\.h5$")
DEX = os.path.expanduser("~/zhewen/robo/dex-ycb-data/20200709-subject-01")
OUT_DIR = os.path.expanduser("~/zhewen/robo/dexycb_pipeline/outputs")
H5_HAMER_DIR = os.path.join(OUT_DIR, "h5", "hamer")

# Phase 1 actual (1 session 1 cam) for reference
MP_REF_ROT_MED = 112.8
MP_REF_POS_CM = 4.90

ACCEPT_ROT = 15.0
ACCEPT_POS_CM = 5.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "phase2", "phase2_dist.png"))
    args = ap.parse_args()

    side_cache = {}

    def side_of(s):
        if s not in side_cache:
            side_cache[s] = yaml.safe_load(open(f"{DEX}/{s}/meta.yml"))["mano_sides"][0]
        return side_cache[s]

    rows = []
    for f in sorted(glob.glob(os.path.join(H5_HAMER_DIR, "*_hamer.h5"))):
        m = PAT.match(os.path.basename(f))
        if not m:
            continue
        sess, cam = m.group(1), m.group(2)
        with h5py.File(f, "r") as h:
            if "eval" not in h or "pos_err_m" not in h["eval"]:
                continue
            pos = h["eval/pos_err_m"][...]
            rot = h["eval/rot_err_deg"][...]
        if not np.any(np.isfinite(pos)):
            continue
        rows.append((side_of(sess),
                     float(np.nanmedian(pos)) * 100,
                     float(np.nanmedian(rot))))
    print(f"loaded {len(rows)} pairs")

    sides = np.array([r[0] for r in rows])
    pm = np.array([r[1] for r in rows])
    rm = np.array([r[2] for r in rows])
    is_right = sides == "right"
    is_left = sides == "left"

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # rot
    ax = axes[0]
    bins = np.arange(0, 60, 2)
    ax.hist(rm[is_right], bins=bins, alpha=0.65, label=f"right (n={is_right.sum()})", color="#2c7fb8")
    ax.hist(rm[is_left],  bins=bins, alpha=0.65, label=f"left  (n={is_left.sum()})", color="#e6550d")
    ax.axvline(ACCEPT_ROT, ls="--", color="black", label=f"acceptance < {ACCEPT_ROT}°")
    ax.text(0.97, 0.95, f"Phase 1 MP single-session = {MP_REF_ROT_MED:.0f}°  →",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=10, color="darkred",
            bbox=dict(boxstyle="round", fc="#ffeded", ec="darkred"))
    ax.set_xlabel("rot_med per (session, camera)  [°]")
    ax.set_ylabel("# pairs")
    ax.set_title(f"Phase 2 HaMeR: rot_med distribution (n={len(rows)} pairs)")
    ax.set_xlim(0, 60)
    ax.legend(loc="upper right", framealpha=0.9, bbox_to_anchor=(1.0, 0.85))
    ax.grid(alpha=0.3)

    # pos
    ax = axes[1]
    bins = np.arange(0, 20, 0.5)
    ax.hist(pm[is_right], bins=bins, alpha=0.65, label=f"right (n={is_right.sum()})", color="#2c7fb8")
    ax.hist(pm[is_left],  bins=bins, alpha=0.65, label=f"left  (n={is_left.sum()})", color="#e6550d")
    ax.axvline(ACCEPT_POS_CM, ls="--", color="black", label=f"acceptance < {ACCEPT_POS_CM}cm")
    ax.axvline(MP_REF_POS_CM, ls=":", color="darkred",
               label=f"Phase 1 MP single = {MP_REF_POS_CM}cm")
    ax.set_xlabel("pos_med per (session, camera)  [cm]")
    ax.set_ylabel("# pairs")
    ax.set_title(f"Phase 2 HaMeR: pos_med distribution (n={len(rows)} pairs)")
    ax.set_xlim(0, 20)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(alpha=0.3)

    fig.suptitle("Phase 2 HaMeR vs Phase 1 MediaPipe — subject-01 全 100 sessions × 8 cameras",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(args.out, dpi=120, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
