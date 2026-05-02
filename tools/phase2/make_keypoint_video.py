"""HaMeR 21 keypoints 投影可视化 (with GT 对比).

每帧叠两套 21 点 + MANO 连骨架到 RGB:
  GT (joint_3d_gt)        : 绿点 + 绿线 (MANO 连接)
  HaMeR (L3_metric)       : 黄点 + 橙线
HUD: 帧号 + per-finger tip err (thumb/index/middle/ring/pinky).

Run on remote:
  cd ~/zhewen/robo/dexycb_pipeline
  .venv/bin/python scratch/make_keypoint_video.py \\
      --h5-gt    outputs/h5/gt/20200709_141754_836212060125_gt.h5 \\
      --h5-hamer outputs/h5/hamer/20200709_141754_836212060125_hamer.h5 \\
      --session-dir ~/zhewen/robo/dex-ycb-data/20200709-subject-01/20200709_141754 \\
      --out outputs/phase2/phase2_keypoints.mp4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np

# MANO 21-keypoint connectivity (wrist + 4 per finger)
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # index
    (0, 9), (9, 10), (10, 11), (11, 12),    # middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (5, 9), (9, 13), (13, 17),              # palm cross-bars
]

TIP_IDX = [4, 8, 12, 16, 20]
TIP_NAMES = ["thumb", "index", "middle", "ring", "pinky"]


def project(P, K):
    fx, fy, cx, cy = K
    z = P[..., 2]
    bad = z <= 1e-6
    u = fx * P[..., 0] / np.where(bad, 1, z) + cx
    v = fy * P[..., 1] / np.where(bad, 1, z) + cy
    return np.stack([u, v], axis=-1), ~bad


def draw_skeleton(img, kp_2d, valid, point_color, line_color, point_r=3, line_w=2):
    H, W = img.shape[:2]
    for a, b in HAND_EDGES:
        if not (valid[a] and valid[b]):
            continue
        pa = (int(round(kp_2d[a, 0])), int(round(kp_2d[a, 1])))
        pb = (int(round(kp_2d[b, 0])), int(round(kp_2d[b, 1])))
        if 0 <= pa[0] < W and 0 <= pa[1] < H and 0 <= pb[0] < W and 0 <= pb[1] < H:
            cv2.line(img, pa, pb, line_color, line_w, cv2.LINE_AA)
    for j in range(21):
        if not valid[j]:
            continue
        p = (int(round(kp_2d[j, 0])), int(round(kp_2d[j, 1])))
        if 0 <= p[0] < W and 0 <= p[1] < H:
            cv2.circle(img, p, point_r, point_color, -1)
            cv2.circle(img, p, point_r + 1, (0, 0, 0), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5-gt", required=True)
    ap.add_argument("--h5-hamer", required=True)
    ap.add_argument("--session-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()

    fg = h5py.File(args.h5_gt, "r")
    fh = h5py.File(args.h5_hamer, "r")
    K = (float(fg["meta"].attrs["fx"]), float(fg["meta"].attrs["fy"]),
         float(fg["meta"].attrs["cx"]), float(fg["meta"].attrs["cy"]))
    serial = str(fg["meta"].attrs["camera_serial"])

    fr_idx = fg["timesteps/frame_idx"][...]
    L3_gt = fg["landmarks_3d/L3_metric"][...]
    L3_v_gt = fg["landmarks_3d/valid"][...]
    L3_hm = fh["landmarks_3d/L3_metric"][...]
    L3_v_hm = fh["landmarks_3d/valid"][...]

    session_dir = Path(args.session_dir).expanduser().resolve()
    img_dir = session_dir / serial
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 颜色 (BGR)
    GT_PT, GT_LINE = (0, 255, 0), (0, 200, 0)         # green
    HM_PT, HM_LINE = (0, 200, 255), (0, 165, 255)     # orange/yellow

    sample = cv2.imread(str(img_dir / f"color_{int(fr_idx[0]):06d}.jpg"))
    H, W = sample.shape[:2]
    HUD_H = 80
    out_W, out_H = W, H + HUD_H
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_path), fourcc, args.fps, (out_W, out_H))
    print(f"writing {out_path}  ({len(fr_idx)} frames, {out_W}x{out_H})")

    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, fi in enumerate(fr_idx):
        bgr = cv2.imread(str(img_dir / f"color_{int(fi):06d}.jpg"))
        if bgr is None:
            continue
        canvas = np.zeros((out_H, out_W, 3), dtype=np.uint8)
        canvas[:H] = bgr

        # GT 投影
        kp2d_gt, ok_gt = project(L3_gt[i], K)
        draw_skeleton(canvas[:H], kp2d_gt, L3_v_gt[i] & ok_gt,
                      GT_PT, GT_LINE, point_r=3, line_w=2)
        # HaMeR 投影 (右移 1px 让两套不完全重叠便于看)
        kp2d_hm, ok_hm = project(L3_hm[i], K)
        draw_skeleton(canvas[:H], kp2d_hm, L3_v_hm[i] & ok_hm,
                      HM_PT, HM_LINE, point_r=3, line_w=2)

        # legend
        cv2.putText(canvas[:H], "GT (green)   HaMeR (orange)",
                    (10, 22), font, 0.5, (255, 255, 255), 1)

        # HUD: 帧号 + 5 个指尖 3D err (mm)
        hud = canvas[H:]
        cv2.putText(hud, f"frame {int(fi):3d}", (10, 22), font, 0.5, (255, 255, 255), 1)
        line = "tip 3D err (mm): "
        for tip_i, name in zip(TIP_IDX, TIP_NAMES):
            if L3_v_gt[i, tip_i] and L3_v_hm[i, tip_i]:
                d = float(np.linalg.norm(L3_gt[i, tip_i] - L3_hm[i, tip_i])) * 1000
                line += f"{name}={d:5.0f}  "
            else:
                line += f"{name}=---   "
        cv2.putText(hud, line, (10, 50), font, 0.45, (220, 220, 220), 1)

        vw.write(canvas)
    vw.release()
    fg.close(); fh.close()
    print(f"done: {out_path}")


if __name__ == "__main__":
    main()
