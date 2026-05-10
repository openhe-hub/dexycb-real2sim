"""Layer 1 验证: refined kpts vs DexYCB GT joint_3d, per-keypoint L2 err.

输入: refine_hoi.py 跑过的 H5 (含 hoi_delta_se3) + DexYCB session.
输出: JSON + console table — 每个 keypoint 的 raw err / refined err / Δ.

判定 (mean over 21 kpts):
  - mean Δerr < 0  → refine net positive (refined 比 raw 离 GT 更近)
  - mean Δerr > 0  → refine net negative (refine 把 hand 拉远 GT)
  通常 thumb_tip Δ < 0 (refine 拉近 obj 同时拉近 GT contact),
  wrist Δ > 0 (整手平移远离 raw wrist).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dexycb_pipeline.hoi import apply_se3, se3_exp
from dexycb_pipeline.loader import iter_frames
from dexycb_pipeline.writer import read_h5_as_run


def _per_kpt_err(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """pred (T,21,3), gt (T,21,3) → err (T,21) m. NaN-safe."""
    diff = pred - gt
    err = np.linalg.norm(diff, axis=-1)
    bad = np.isnan(diff).any(axis=-1)
    err[bad] = np.nan
    return err


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", type=Path, required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--dex-ycb-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None,
                    help="JSON 输出路径; 默认仅 print")
    args = ap.parse_args()

    dex_ycb_dir = args.dex_ycb_dir.expanduser().resolve()
    session_dir = (dex_ycb_dir / args.session).resolve()
    h5_path = args.h5.expanduser().resolve()

    run = read_h5_as_run(h5_path)
    T = len(run.frame_idx)
    raw_kpts = run.L3_metric.astype(np.float32)   # (T, 21, 3)

    has_refine = run.hoi_delta_se3 is not None
    if has_refine:
        delta = run.hoi_delta_se3.astype(np.float32)   # (T, 6)
        omega = torch.tensor(delta[:, :3])
        t = torch.tensor(delta[:, 3:])
        R, _ = se3_exp(omega, t)
        refined_kpts = apply_se3(torch.tensor(raw_kpts), R, t).numpy()
    else:
        refined_kpts = raw_kpts.copy()

    # GT from DexYCB iter_frames
    gt_kpts = np.full((T, 21, 3), np.nan, dtype=np.float32)
    for fi, frame in enumerate(iter_frames(session_dir, args.camera, dex_ycb_dir)):
        if fi >= T:
            break
        L3 = frame.joint_3d_gt.astype(np.float32)
        # DexYCB missing 帧标 (-1, -1, -1)
        L3[np.all(L3 == -1.0, axis=-1)] = np.nan
        gt_kpts[fi] = L3

    err_raw = _per_kpt_err(raw_kpts, gt_kpts)            # (T, 21)
    err_ref = _per_kpt_err(refined_kpts, gt_kpts)

    # Mask out detector failure frames where raw L3 = 0 占位 (would give 700mm err
    # vs GT ~70cm camera depth). run.L3_valid[T,21] tracks per-keypoint detector
    # validity; bad → exclude from err means.
    bad = ~run.L3_valid
    err_raw[bad] = np.nan
    err_ref[bad] = np.nan

    # 聚合 per-keypoint mean over frames (NaN-skip)
    raw_per_kpt = np.nanmean(err_raw, axis=0)            # (21,)
    ref_per_kpt = np.nanmean(err_ref, axis=0)
    delta_per_kpt = ref_per_kpt - raw_per_kpt

    # 关键 keypoint
    NAMED = {0: "wrist", 4: "thumb_tip", 8: "index_tip",
             12: "middle_tip", 16: "ring_tip", 20: "pinky_tip"}

    # 全 21 kpt mean
    mean_raw = float(np.nanmean(raw_per_kpt))
    mean_ref = float(np.nanmean(ref_per_kpt))
    mean_delta = mean_ref - mean_raw

    # Per-frame mean over 21 kpts (for plot/distribution)
    raw_per_frame = np.nanmean(err_raw, axis=1)          # (T,)
    ref_per_frame = np.nanmean(err_ref, axis=1)

    n_valid_frames = int(np.sum(~np.isnan(raw_per_frame)))

    # contact frames per H5 min_hand_obj_dist (if present): refine 主要在这些
    contact_mask = None
    if run.min_hand_obj_dist is not None:
        # min_hand_obj_dist 在 step 5 是 post-refine 的 distance, 用 hoi_delta_se3
        # 反算 pre-refine: 不该用. 改用 |delta| > 1mm 当 refine-active 帧
        pass
    if has_refine:
        delta_t_mm = np.linalg.norm(run.hoi_delta_se3[:, 3:], axis=-1) * 1000.0
        contact_mask = delta_t_mm > 1.0   # refine active

    # contact-only stats
    contact_raw = contact_ref = contact_delta = None
    if contact_mask is not None and contact_mask.any():
        cm = contact_mask
        contact_raw = float(np.nanmean(err_raw[cm]))
        contact_ref = float(np.nanmean(err_ref[cm]))
        contact_delta = contact_ref - contact_raw

    summary = {
        "session": args.session,
        "camera": args.camera,
        "h5": str(h5_path),
        "T": T,
        "n_valid_frames": n_valid_frames,
        "has_refine": bool(has_refine),
        "n_refine_active_frames": int(contact_mask.sum()) if contact_mask is not None else 0,
        "per_keypoint_mm": {
            "raw":     [float(x * 1000) if np.isfinite(x) else None for x in raw_per_kpt],
            "refined": [float(x * 1000) if np.isfinite(x) else None for x in ref_per_kpt],
            "delta":   [float(x * 1000) if np.isfinite(x) else None for x in delta_per_kpt],
        },
        "mean_21kpt_mm": {
            "raw":     mean_raw * 1000,
            "refined": mean_ref * 1000,
            "delta":   mean_delta * 1000,
        },
        "named_keypoint_mm": {
            name: {
                "raw":     float(raw_per_kpt[idx] * 1000)
                           if np.isfinite(raw_per_kpt[idx]) else None,
                "refined": float(ref_per_kpt[idx] * 1000)
                           if np.isfinite(ref_per_kpt[idx]) else None,
                "delta":   float(delta_per_kpt[idx] * 1000)
                           if np.isfinite(delta_per_kpt[idx]) else None,
            }
            for idx, name in NAMED.items()
        },
        "refine_active_frames_mm": (
            None if contact_raw is None else {
                "raw_mean": contact_raw * 1000,
                "refined_mean": contact_ref * 1000,
                "delta": contact_delta * 1000,
            }
        ),
    }

    # ----- Console table -----
    print(f"=== {args.session} cam={args.camera} ===")
    print(f"T={T} valid_frames={n_valid_frames} has_refine={has_refine}")
    if contact_mask is not None:
        print(f"refine-active frames (|δt|>1mm): {int(contact_mask.sum())}/{T}")
    print(f"\nper-keypoint mean err (mm):")
    print(f"  {'name':<12} {'raw':>8} {'refined':>10} {'delta':>10}")
    for idx, name in NAMED.items():
        r = raw_per_kpt[idx] * 1000
        rf = ref_per_kpt[idx] * 1000
        d = delta_per_kpt[idx] * 1000
        marker = " ↓" if d < -0.5 else (" ↑" if d > 0.5 else "")
        print(f"  {name:<12} {r:8.2f} {rf:10.2f} {d:+10.2f}{marker}")
    print(f"  {'21-mean':<12} {mean_raw*1000:8.2f} {mean_ref*1000:10.2f} "
          f"{mean_delta*1000:+10.2f}")
    if contact_raw is not None:
        print(f"\nrefine-active frame mean err (mm):")
        print(f"  raw     {contact_raw*1000:8.2f}")
        print(f"  refined {contact_ref*1000:8.2f}")
        print(f"  delta   {contact_delta*1000:+8.2f}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
