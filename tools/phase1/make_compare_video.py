"""GT vs MP 对比视频: 同一 RGB 上两套 pipeline 输出 EE pose 用不同颜色叠加.

GT EE: 实心白圆 + 三轴 (X=红, Y=绿, Z=蓝, 完整不透明)
MP EE: 虚线圆 + 三轴 (X=橙, Y=青, Z=紫, 半透明效果)

HUD: 帧号 + ratio (GT/MP) + gripper (GT/MP) + pos_err + rot_err
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation


HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def project(p_3d, K):
    fx, fy, cx, cy = K
    x, y, z = p_3d
    if z <= 1e-6:
        return None
    return (int(round(fx * x / z + cx)), int(round(fy * y / z + cy)))


def draw_axes(img, position, R, K, axis_len_m, colors):
    pt0 = project(position, K)
    if pt0 is None:
        return
    cv2.circle(img, pt0, 5, (255, 255, 255), -1)
    cv2.circle(img, pt0, 3, (0, 0, 0), -1)
    for axis_idx in range(3):
        end_3d = position + R[:, axis_idx] * axis_len_m
        pt1 = project(end_3d, K)
        if pt1 is None:
            continue
        cv2.arrowedLine(img, pt0, pt1, colors[axis_idx], 2, tipLength=0.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5-gt", required=True)
    ap.add_argument("--h5-mp", required=True)
    ap.add_argument("--session-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()

    fg = h5py.File(args.h5_gt, "r")
    fm = h5py.File(args.h5_mp, "r")
    serial = str(fg["meta"].attrs["camera_serial"])
    K = (float(fg["meta"].attrs["fx"]), float(fg["meta"].attrs["fy"]),
         float(fg["meta"].attrs["cx"]), float(fg["meta"].attrs["cy"]))

    fr_idx = fg["timesteps/frame_idx"][...]
    t_sec = fg["timesteps/t_seconds"][...]
    v_gt = fg["timesteps/valid"][...]
    v_mp = fm["timesteps/valid"][...]
    pos_gt = fg["handpose/position"][...]
    pos_mp = fm["handpose/position"][...]
    quat_gt = fg["handpose/quat_xyzw"][...]
    quat_mp = fm["handpose/quat_xyzw"][...]
    grip_gt = fg["handpose/gripper"][...]
    grip_mp = fm["handpose/gripper"][...]
    ratio_gt = fg["handpose/pinch_ratio"][...]
    ratio_mp = fm["handpose/pinch_ratio"][...]
    pos_err = fm["eval/pos_err_m"][...] if "eval/pos_err_m" in fm else None
    rot_err = fm["eval/rot_err_deg"][...] if "eval/rot_err_deg" in fm else None
    L3v_mp = fm["landmarks_3d/valid"][...]

    R_gt_seq = Rotation.from_quat(quat_gt).as_matrix()
    R_mp_seq = Rotation.from_quat(quat_mp).as_matrix()

    cam_dir = Path(args.session_dir) / serial
    first = cv2.imread(str(cam_dir / f"color_{int(fr_idx[0]):06d}.jpg"))
    H, W = first.shape[:2]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, args.fps, (W, H))

    # GT axis colors: BGR Red / Green / Blue (full)
    gt_colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
    # MP axis colors: BGR Orange-ish / Cyan / Magenta (different so distinguishable)
    mp_colors = [(0, 165, 255), (255, 200, 0), (255, 0, 255)]

    for k in range(len(fr_idx)):
        fi = int(fr_idx[k])
        img = cv2.imread(str(cam_dir / f"color_{fi:06d}.jpg"))
        if img is None:
            continue

        # GT joints (yellow) — read from labels.npz directly
        labels = np.load(cam_dir / f"labels_{fi:06d}.npz")
        j2d_gt = labels["joint_2d"][0]
        if v_gt[k]:
            for u, v in j2d_gt:
                cv2.circle(img, (int(u), int(v)), 2, (0, 255, 255), -1)
            for a, b in HAND_EDGES:
                pa = (int(j2d_gt[a][0]), int(j2d_gt[a][1]))
                pb = (int(j2d_gt[b][0]), int(j2d_gt[b][1]))
                cv2.line(img, pa, pb, (0, 200, 200), 1)

        # GT EE
        if v_gt[k]:
            draw_axes(img, pos_gt[k], R_gt_seq[k], K, 0.05, gt_colors)
        # MP EE
        if v_mp[k]:
            draw_axes(img, pos_mp[k], R_mp_seq[k], K, 0.05, mp_colors)

        # HUD
        cv2.rectangle(img, (0, 0), (W, 56), (0, 0, 0), -1)
        cv2.rectangle(img, (0, H - 36), (W, H), (0, 0, 0), -1)
        cv2.putText(img, f"frm {fi:3d}  t {t_sec[k]:5.2f}s",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        gt_grip = "C" if grip_gt[k] == 1 else "O"
        mp_grip = "C" if grip_mp[k] == 1 else "O"
        gt_v = "V" if v_gt[k] else "X"
        mp_v = "V" if v_mp[k] else "X"
        cv2.putText(img, f"GT {gt_v} grip={gt_grip}  MP {mp_v} grip={mp_grip}",
                    (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        # Per-frame errors
        if pos_err is not None and v_gt[k] and v_mp[k]:
            pe = float(pos_err[k]) * 100
            re_ = float(rot_err[k])
            err_color = (0, 0, 255) if re_ > 30 else (0, 255, 255) if re_ > 15 else (0, 255, 0)
            cv2.putText(img, f"err pos {pe:5.1f}cm  rot {re_:6.1f}deg",
                        (W - 320, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, err_color, 1)

        cv2.putText(img, "GT axes: X-red Y-green Z-blue",
                    (8, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
        cv2.putText(img, "MP axes: X-orange Y-cyan Z-magenta",
                    (8, H - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

        writer.write(img)

    writer.release()
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
