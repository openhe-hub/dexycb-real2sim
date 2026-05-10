"""Step 2 of plan: 4-row 时序图对比 pinch_ratio gripper vs contact gripper.

输入:
  --h5            dexycb_pipeline.scripts.extract_pose 出的主 H5
                  (含 pinch_ratio, gripper, valid, L3_metric, frame_idx).
  --session       SUBJECT/SESSION (在 --dex-ycb-dir 下).
  --camera        camera serial.
  --dex-ycb-dir   DexYCB 数据根.
  --out           输出 PNG.
  --sam2-mask     可选 Phase-3 SAM2/GD-SAM2 npz; 不给时用 DexYCB GT seg.

输出 4-row 共享 X 轴 (frame_idx) 的 PNG:
  row 1  pinch_ratio                     (灰)
  row 2  min_hand_obj_dist (mm)          (蓝) + thr_close/thr_open 横线
  row 3  gripper_ratio (H5 现有)         (黑 step)
  row 4  gripper_contact (新)            (红 step)

第 5 row "GT-distance gripper estimate" 留 Step 6 加 (要 trimesh + GT pose +
YCB CAD), 此脚本只画 4 row.

Hand 输入用 fingertip = L3_metric[:, [4, 8], :] (拇指尖 + 食指尖 keypoint).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dexycb_pipeline.contact import (
    distance_to_gripper,
    min_hand_obj_dist_per_frame,
)
from dexycb_pipeline.loader import iter_frames, session_info
from dexycb_pipeline.object_pcd import (
    build_frame_object_pcd,
    load_sam2_npz,
)


def _build_obj_pcd(session_dir, camera, dex_ycb_dir, max_points,
                   depth_filter_mm, fps_candidate_limit,
                   sam2_seg, sam2_ids, gt_ycb_ids):
    """Iter frames, lift seg → (T, K, P, 3) NaN-padded.

    sam2_seg / sam2_ids 给了走 SAM2 路径; 否则走 GT seg + gt_ycb_ids.
    """
    use_sam2 = sam2_seg is not None
    object_ids = sam2_ids if use_sam2 else np.asarray(gt_ycb_ids, dtype=np.int32)
    pts_l = []
    for frame in iter_frames(session_dir, camera, dex_ycb_dir):
        if use_sam2:
            if frame.frame_idx >= len(sam2_seg):
                raise ValueError(
                    f"sam2 seg has {len(sam2_seg)} frames, "
                    f"frame_idx={frame.frame_idx} out of range"
                )
            seg_frame = sam2_seg[frame.frame_idx]
        else:
            seg_frame = frame.seg
        pts, _valid, _counts = build_frame_object_pcd(
            frame.depth_mm,
            seg_frame,
            object_ids,
            frame.K_color,
            max_points=max_points,
            depth_filter_mm=depth_filter_mm,
            fps_candidate_limit=fps_candidate_limit,
        )
        pts_l.append(pts)
    return np.stack(pts_l, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", type=Path, required=True)
    ap.add_argument("--session", required=True,
                    help="SUBJECT/SESSION (under --dex-ycb-dir)")
    ap.add_argument("--camera", required=True)
    ap.add_argument("--dex-ycb-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sam2-mask", type=Path, default=None,
                    help="可选 Phase-3 SAM2/GD-SAM2 npz; 不给时用 DexYCB GT seg")
    ap.add_argument("--thr-close", type=float, default=0.008)
    ap.add_argument("--thr-open", type=float, default=0.015)
    ap.add_argument("--min-seg-len", type=int, default=8)
    ap.add_argument("--depth-filter-mm", type=float, default=50.0)
    ap.add_argument("--max-points", type=int, default=1024)
    ap.add_argument("--fps-candidate-limit", type=int, default=4096)
    ap.add_argument("--all-objects", action="store_true",
                    help="contact 算 ycb_ids 全部物体 (默认只用 ycb_grasp_ind 目标)")
    args = ap.parse_args()

    dex_ycb_dir = args.dex_ycb_dir.expanduser().resolve()
    session_dir = (dex_ycb_dir / args.session).resolve()

    with h5py.File(args.h5, "r") as f:
        pinch_ratio = f["handpose/pinch_ratio"][...]
        gripper_ratio = f["handpose/gripper"][...]
        valid = f["timesteps/valid"][...]
        L3 = f["landmarks_3d/L3_metric"][...]
        frame_idx = f["timesteps/frame_idx"][...]

    fingertip = L3[:, [4, 8], :].astype(np.float32)  # (T, 2, 3) 拇指尖+食指尖

    sam2_seg = sam2_ids = None
    gt_ycb_ids = None
    if args.sam2_mask is not None:
        sam2_seg, sam2_ids = load_sam2_npz(args.sam2_mask)
        seg_source = f"sam2:{args.sam2_mask.name}"
    else:
        meta = session_info(session_dir)
        if args.all_objects:
            gt_ycb_ids = list(meta["ycb_ids"])
        else:
            gt_ycb_ids = [meta["ycb_ids"][meta["ycb_grasp_ind"]]]
        seg_source = f"gt-seg ycb_ids={gt_ycb_ids}"

    pts = _build_obj_pcd(
        session_dir, args.camera, dex_ycb_dir,
        args.max_points, args.depth_filter_mm, args.fps_candidate_limit,
        sam2_seg, sam2_ids, gt_ycb_ids,
    )

    if pts.shape[0] != fingertip.shape[0]:
        raise ValueError(
            f"frame count mismatch: H5 T={fingertip.shape[0]} pcd T={pts.shape[0]}"
        )

    min_dist = min_hand_obj_dist_per_frame(fingertip, pts)
    gripper_contact = distance_to_gripper(
        min_dist, valid,
        thr_close=args.thr_close, thr_open=args.thr_open,
        min_seg_len=args.min_seg_len,
    )

    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)

    axes[0].plot(frame_idx, pinch_ratio, color="0.35", lw=1.2)
    axes[0].set_ylabel("pinch_ratio")
    axes[0].grid(alpha=0.3)

    md_mm = min_dist * 1000.0
    axes[1].plot(frame_idx, md_mm, color="tab:blue", lw=1.2)
    axes[1].axhline(args.thr_close * 1000.0, color="tab:green", ls="--",
                    lw=0.8, label=f"thr_close={args.thr_close*1000:.1f}mm")
    axes[1].axhline(args.thr_open * 1000.0, color="tab:red", ls="--",
                    lw=0.8, label=f"thr_open={args.thr_open*1000:.1f}mm")
    axes[1].set_ylabel("min_hand_obj_dist (mm)")
    finite = md_mm[np.isfinite(md_mm)]
    if finite.size > 0:
        axes[1].set_ylim(0, max(50.0, float(np.percentile(finite, 95)) * 1.1))
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(alpha=0.3)

    axes[2].step(frame_idx, gripper_ratio.astype(np.float32),
                 where="post", color="0.1", lw=1.2)
    axes[2].set_ylabel("gripper_ratio")
    axes[2].set_ylim(-0.1, 1.1)
    axes[2].set_yticks([0, 1])
    axes[2].grid(alpha=0.3)

    axes[3].step(frame_idx, gripper_contact.astype(np.float32),
                 where="post", color="tab:red", lw=1.2)
    axes[3].set_ylabel("gripper_contact")
    axes[3].set_ylim(-0.1, 1.1)
    axes[3].set_yticks([0, 1])
    axes[3].grid(alpha=0.3)
    axes[3].set_xlabel("frame_idx")

    fig.suptitle(
        f"{session_dir.name} cam={args.camera} | obj={seg_source} | "
        f"thr=[{args.thr_close*1000:.0f}, {args.thr_open*1000:.0f}]mm "
        f"min_seg_len={args.min_seg_len}",
        fontsize=10,
    )
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    plt.close(fig)

    print(f"wrote {args.out}")
    print(f"  T={len(frame_idx)}, valid={int(valid.sum())}/{len(valid)}")
    if finite.size > 0:
        print(f"  min_dist (mm): median={float(np.median(finite)):.2f}, "
              f"p25={float(np.percentile(finite, 25)):.2f}, "
              f"p75={float(np.percentile(finite, 75)):.2f}, "
              f"min={float(finite.min()):.2f}")
    nan_frames = int(np.isnan(min_dist).sum())
    if nan_frames > 0:
        print(f"  min_dist NaN frames: {nan_frames}/{len(min_dist)}")
    print(f"  gripper_ratio   closed-frames: {int(gripper_ratio.sum())}/{len(frame_idx)}")
    print(f"  gripper_contact closed-frames: {int(gripper_contact.sum())}/{len(frame_idx)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
