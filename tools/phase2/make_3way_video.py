"""3-way 对比视频: GT + MP + HaMeR EE pose 同帧叠加.

GT     : 实心圆 (12px) + 实线轴 (X=red, Y=green, Z=blue)
MP     : 三角形 (10px) + 半透明轴 (X=orange, Y=cyan, Z=magenta)
HaMeR  : 方块 (8px)   + 实线轴 (X=yellow, Y=pink, Z=light-blue)

HUD: 帧号 + 三路 pos / pos_err / rot_err 对比.

Usage (on nyu-127):
  cd ~/zhewen/robo/dexycb_pipeline
  .venv/bin/python scratch/make_3way_video.py \\
      --h5-gt    outputs/20200709_141754_836212060125_gt.h5 \\
      --h5-mp    outputs/20200709_141754_836212060125_mediapipe.h5 \\
      --h5-hamer outputs/20200709_141754_836212060125_hamer.h5 \\
      --session-dir ~/zhewen/robo/dex-ycb-data/20200709-subject-01/20200709_141754 \\
      --out outputs/phase2_3way.mp4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation


def project(p_3d, K):
    fx, fy, cx, cy = K
    x, y, z = p_3d
    if z <= 1e-6:
        return None
    return (int(round(fx * x / z + cx)), int(round(fy * y / z + cy)))


def draw_pose(img, position, R, K, axis_len, marker_kind, axis_colors,
              marker_color=(255, 255, 255), marker_size=8):
    pt0 = project(position, K)
    if pt0 is None:
        return
    if marker_kind == "circle":
        cv2.circle(img, pt0, marker_size, marker_color, -1)
        cv2.circle(img, pt0, marker_size + 2, (0, 0, 0), 1)
    elif marker_kind == "triangle":
        s = marker_size
        pts = np.array([(pt0[0], pt0[1] - s),
                        (pt0[0] - s, pt0[1] + s),
                        (pt0[0] + s, pt0[1] + s)], dtype=np.int32)
        cv2.fillPoly(img, [pts], marker_color)
        cv2.polylines(img, [pts], True, (0, 0, 0), 1)
    elif marker_kind == "square":
        s = marker_size
        cv2.rectangle(img, (pt0[0] - s, pt0[1] - s), (pt0[0] + s, pt0[1] + s),
                      marker_color, -1)
        cv2.rectangle(img, (pt0[0] - s - 1, pt0[1] - s - 1),
                      (pt0[0] + s + 1, pt0[1] + s + 1), (0, 0, 0), 1)
    for axis_idx in range(3):
        end_3d = position + R[:, axis_idx] * axis_len
        pt1 = project(end_3d, K)
        if pt1 is None:
            continue
        cv2.arrowedLine(img, pt0, pt1, axis_colors[axis_idx], 2, tipLength=0.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5-gt", required=True)
    ap.add_argument("--h5-mp", required=True)
    ap.add_argument("--h5-hamer", required=True)
    ap.add_argument("--session-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--axis-len", type=float, default=0.04, help="axis arrow length in meters")
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()

    fg = h5py.File(args.h5_gt, "r")
    fm = h5py.File(args.h5_mp, "r")
    fh = h5py.File(args.h5_hamer, "r")

    K = (float(fg["meta"].attrs["fx"]), float(fg["meta"].attrs["fy"]),
         float(fg["meta"].attrs["cx"]), float(fg["meta"].attrs["cy"]))
    serial = str(fg["meta"].attrs["camera_serial"])

    fr_idx = fg["timesteps/frame_idx"][...]
    t_sec = fg["timesteps/t_seconds"][...]
    v_gt = fg["timesteps/valid"][...]
    v_mp = fm["timesteps/valid"][...]
    v_hm = fh["timesteps/valid"][...]
    pos_gt = fg["handpose/position"][...]
    pos_mp = fm["handpose/position"][...]
    pos_hm = fh["handpose/position"][...]
    quat_gt = fg["handpose/quat_xyzw"][...]
    quat_mp = fm["handpose/quat_xyzw"][...]
    quat_hm = fh["handpose/quat_xyzw"][...]
    R_gt = Rotation.from_quat(quat_gt).as_matrix()
    R_mp = Rotation.from_quat(quat_mp).as_matrix()
    R_hm = Rotation.from_quat(quat_hm).as_matrix()

    pos_err_mp = fm["eval/pos_err_m"][...] if "eval/pos_err_m" in fm else None
    rot_err_mp = fm["eval/rot_err_deg"][...] if "eval/rot_err_deg" in fm else None
    pos_err_hm = fh["eval/pos_err_m"][...] if "eval/pos_err_m" in fh else None
    rot_err_hm = fh["eval/rot_err_deg"][...] if "eval/rot_err_deg" in fh else None

    session_dir = Path(args.session_dir).expanduser().resolve()
    img_dir = session_dir / serial
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 颜色 (BGR)
    GT_AXES   = [(0, 0, 255),    (0, 255, 0),    (255, 0, 0)]      # red, green, blue
    MP_AXES   = [(0, 165, 255),  (255, 255, 0),  (255, 0, 255)]    # orange, cyan, magenta
    HM_AXES   = [(0, 255, 255),  (203, 192, 255),(255, 200, 100)]  # yellow, pink, lightblue

    # 探一帧拿尺寸
    sample = cv2.imread(str(img_dir / f"color_{int(fr_idx[0]):06d}.jpg"))
    H, W = sample.shape[:2]
    HUD_H = 110
    out_W = W
    out_H = H + HUD_H
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_path), fourcc, args.fps, (out_W, out_H))

    print(f"writing {out_path}  ({len(fr_idx)} frames, {out_W}x{out_H}, fps={args.fps})")

    for i, fi in enumerate(fr_idx):
        bgr = cv2.imread(str(img_dir / f"color_{int(fi):06d}.jpg"))
        if bgr is None:
            continue
        canvas = np.zeros((out_H, out_W, 3), dtype=np.uint8)
        canvas[:H] = bgr

        if v_gt[i]:
            draw_pose(canvas[:H], pos_gt[i], R_gt[i], K, args.axis_len,
                      "circle", GT_AXES, marker_color=(255, 255, 255), marker_size=10)
        if v_mp[i]:
            draw_pose(canvas[:H], pos_mp[i], R_mp[i], K, args.axis_len,
                      "triangle", MP_AXES, marker_color=(0, 200, 255), marker_size=9)
        if v_hm[i]:
            draw_pose(canvas[:H], pos_hm[i], R_hm[i], K, args.axis_len,
                      "square", HM_AXES, marker_color=(0, 255, 255), marker_size=7)

        # HUD
        hud = canvas[H:]
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale, th = 0.5, 1
        cv2.putText(hud, f"frame {int(fi):3d}  t={t_sec[i]:.2f}s", (10, 22),
                    font, scale, (255, 255, 255), th)

        def fmt(name, valid, p, perr, rerr, color):
            if not valid:
                return f"{name}: invalid"
            s = f"{name}: pos=({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f})m"
            if perr is not None and rerr is not None and np.isfinite(perr) and np.isfinite(rerr):
                s += f"   dPos={perr*100:5.2f}cm  dRot={rerr:6.1f}°"
            return s

        cv2.putText(hud, fmt("GT   ", v_gt[i], pos_gt[i], 0.0, 0.0, GT_AXES[0]),
                    (10, 44), font, scale, (220, 220, 220), th)
        cv2.putText(hud,
                    fmt("MP   ", v_mp[i], pos_mp[i],
                        pos_err_mp[i] if pos_err_mp is not None else None,
                        rot_err_mp[i] if rot_err_mp is not None else None,
                        MP_AXES[0]),
                    (10, 66), font, scale, (200, 200, 255), th)
        cv2.putText(hud,
                    fmt("HaMeR", v_hm[i], pos_hm[i],
                        pos_err_hm[i] if pos_err_hm is not None else None,
                        rot_err_hm[i] if rot_err_hm is not None else None,
                        HM_AXES[0]),
                    (10, 88), font, scale, (100, 255, 255), th)

        # legend
        cv2.putText(canvas[:H], "GT (white o)  MP (orange tri)  HaMeR (yellow []",
                    (10, 22), font, 0.45, (255, 255, 255), 1)

        vw.write(canvas)
    vw.release()
    fg.close(); fm.close(); fh.close()
    print(f"done: {out_path}")


if __name__ == "__main__":
    main()
