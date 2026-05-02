"""跨 (session, camera) 聚合 Phase 2 HaMeR eval 结果.

读 outputs/*_hamer.h5 的 /eval block, 计算:
  - 全局 pos/rot 误差分布 (per-frame 和 per-pair)
  - per-camera 分布 (8 个相机有否 systematic 差异)
  - 接受界外的 outlier pair 列表 (rot_med > 15° 或 pos_med > 5cm)

Run on remote: .venv/bin/python scratch/aggregate_phase2.py
"""
import os
import re
import sys
from glob import glob

import h5py
import numpy as np

OUT_DIR = os.path.expanduser("~/zhewen/robo/dexycb_pipeline/outputs")
H5_HAMER_DIR = os.path.join(OUT_DIR, "h5", "hamer")
ACCEPT_ROT_DEG = 15.0
ACCEPT_POS_CM = 5.0

PAT = re.compile(r"^(\d{8}_\d{6})_(\d+)_hamer\.h5$")


def main():
    files = sorted(glob(os.path.join(H5_HAMER_DIR, "*_hamer.h5")))
    if not files:
        print("no hamer H5 found in", H5_HAMER_DIR)
        return 1

    rows = []
    all_pos_errs = []
    all_rot_errs = []
    for path in files:
        name = os.path.basename(path)
        m = PAT.match(name)
        if not m:
            continue
        session_id, camera = m.group(1), m.group(2)
        with h5py.File(path, "r") as f:
            if "eval" not in f or "pos_err_m" not in f["eval"]:
                continue
            pos = f["eval/pos_err_m"][...]
            rot = f["eval/rot_err_deg"][...]
            valid = f["timesteps/valid"][...]
            num = int(f["/meta"].attrs["num_frames"])
        n_valid = int(valid.sum())
        pos_v = pos[np.isfinite(pos)]
        rot_v = rot[np.isfinite(rot)]
        if len(pos_v) < 5:
            continue
        rows.append({
            "session": session_id,
            "camera": camera,
            "n_frames": num,
            "n_valid": n_valid,
            "pos_med_cm": float(np.nanmedian(pos)) * 100,
            "pos_mean_cm": float(np.nanmean(pos)) * 100,
            "pos_p90_cm": float(np.nanpercentile(pos, 90)) * 100,
            "rot_med_deg": float(np.nanmedian(rot)),
            "rot_mean_deg": float(np.nanmean(rot)),
            "rot_p90_deg": float(np.nanpercentile(rot, 90)),
        })
        all_pos_errs.append(pos_v)
        all_rot_errs.append(rot_v)

    n_pairs = len(rows)
    print(f"=== Phase 2 batch eval: {n_pairs} (session, camera) pairs ===")
    print()

    # Per-frame aggregate (across ALL valid frames in subject-01)
    all_pos = np.concatenate(all_pos_errs) * 100  # cm
    all_rot = np.concatenate(all_rot_errs)
    print(f"per-frame aggregate ({len(all_pos)} valid frames):")
    print(f"  pos_err  median {np.median(all_pos):6.2f}cm  mean {np.mean(all_pos):6.2f}cm  "
          f"p90 {np.percentile(all_pos, 90):6.2f}cm  p99 {np.percentile(all_pos, 99):6.2f}cm  "
          f"max {np.max(all_pos):6.2f}cm")
    print(f"  rot_err  median {np.median(all_rot):6.2f}°   mean {np.mean(all_rot):6.2f}°   "
          f"p90 {np.percentile(all_rot, 90):6.2f}°   p99 {np.percentile(all_rot, 99):6.2f}°   "
          f"max {np.max(all_rot):6.2f}°")
    print()

    # Per-pair aggregate (each pair = 1 sample with its own median)
    pos_meds = np.array([r["pos_med_cm"] for r in rows])
    rot_meds = np.array([r["rot_med_deg"] for r in rows])
    print(f"per-pair median distribution ({n_pairs} pairs):")
    print(f"  pos_med  p10 {np.percentile(pos_meds, 10):6.2f}cm  p50 {np.percentile(pos_meds, 50):6.2f}cm  "
          f"p90 {np.percentile(pos_meds, 90):6.2f}cm  max {np.max(pos_meds):6.2f}cm")
    print(f"  rot_med  p10 {np.percentile(rot_meds, 10):6.2f}°   p50 {np.percentile(rot_meds, 50):6.2f}°   "
          f"p90 {np.percentile(rot_meds, 90):6.2f}°   max {np.max(rot_meds):6.2f}°")
    print()

    # Acceptance band fraction
    rot_pass = (rot_meds < ACCEPT_ROT_DEG).sum()
    pos_pass = (pos_meds < ACCEPT_POS_CM).sum()
    both_pass = ((rot_meds < ACCEPT_ROT_DEG) & (pos_meds < ACCEPT_POS_CM)).sum()
    print(f"acceptance band (rot_med < {ACCEPT_ROT_DEG}° AND pos_med < {ACCEPT_POS_CM}cm):")
    print(f"  rot_med  < {ACCEPT_ROT_DEG}°:  {rot_pass}/{n_pairs}  ({rot_pass/n_pairs*100:.1f}%)")
    print(f"  pos_med  < {ACCEPT_POS_CM}cm: {pos_pass}/{n_pairs}  ({pos_pass/n_pairs*100:.1f}%)")
    print(f"  BOTH:                                {both_pass}/{n_pairs}  ({both_pass/n_pairs*100:.1f}%)")
    print()

    # Per-camera distribution
    cameras = sorted({r["camera"] for r in rows})
    print(f"per-camera rot_med distribution:")
    print(f"  {'camera':<14} {'n':>4} {'p10':>6} {'p50':>6} {'p90':>6} {'max':>6}")
    for cam in cameras:
        rs = [r["rot_med_deg"] for r in rows if r["camera"] == cam]
        if not rs:
            continue
        a = np.array(rs)
        print(f"  {cam:<14} {len(a):>4} {np.percentile(a, 10):>6.2f} "
              f"{np.percentile(a, 50):>6.2f} {np.percentile(a, 90):>6.2f} {np.max(a):>6.2f}")
    print()

    # Worst pairs
    n_show = 10
    worst = sorted(rows, key=lambda r: r["rot_med_deg"], reverse=True)[:n_show]
    print(f"worst {n_show} pairs by rot_med:")
    print(f"  {'session':<18} {'camera':<14} {'valid':>6} {'rot_med':>8} {'rot_p90':>8} {'pos_med':>8}")
    for r in worst:
        print(f"  {r['session']:<18} {r['camera']:<14} "
              f"{r['n_valid']:>3}/{r['n_frames']:<3} "
              f"{r['rot_med_deg']:>7.2f}° {r['rot_p90_deg']:>7.2f}° "
              f"{r['pos_med_cm']:>7.2f}cm")

    return 0


if __name__ == "__main__":
    sys.exit(main())
