"""把一个 (session, camera) 的 color JPEG + pipeline H5 输出合成带标注的 MP4.

标注:
  - 21 个 hand keypoints (joint_2d) 黄点 + MediaPipe hand topology 连线
  - EE pose: 用 K 投影 position 到 2D, 画 XYZ 三轴 (X=红 Y=绿 Z=蓝, 每轴 5cm)
  - HUD: 帧号 / ratio / gripper / valid / degraded
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation


# MediaPipe hand topology (palm + 5 fingers)
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # index
    (0, 9), (9, 10), (10, 11), (11, 12),    # middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (5, 9), (9, 13), (13, 17),              # palm
]


def project(p_3d: np.ndarray, K: tuple) -> tuple:
    """Camera frame meters → image pixel."""
    fx, fy, cx, cy = K
    x, y, z = p_3d
    if z <= 1e-6:
        return None
    return (int(round(fx * x / z + cx)), int(round(fy * y / z + cy)))


def draw_keypoints(img: np.ndarray, joint_2d: np.ndarray) -> None:
    for u, v in joint_2d:
        cv2.circle(img, (int(round(u)), int(round(v))), 3, (0, 255, 255), -1)
    for a, b in HAND_EDGES:
        pa = (int(round(joint_2d[a][0])), int(round(joint_2d[a][1])))
        pb = (int(round(joint_2d[b][0])), int(round(joint_2d[b][1])))
        cv2.line(img, pa, pb, (0, 200, 200), 1)


def draw_ee_pose(img: np.ndarray, position: np.ndarray, R: np.ndarray,
                 K: tuple, axis_len_m: float = 0.05) -> None:
    pt0 = project(position, K)
    if pt0 is None:
        return
    cv2.circle(img, pt0, 6, (255, 255, 255), -1)
    cv2.circle(img, pt0, 4, (0, 0, 0), -1)
    # X 轴 = jaws (open/close), Y = palm normal, Z = approach
    # BGR: X=red(0,0,255), Y=green(0,255,0), Z=blue(255,0,0)
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
    for axis_idx in range(3):
        end_3d = position + R[:, axis_idx] * axis_len_m
        pt1 = project(end_3d, K)
        if pt1 is None:
            continue
        cv2.arrowedLine(img, pt0, pt1, colors[axis_idx], 2, tipLength=0.25)


def draw_hud(img: np.ndarray, frame_idx: int, t_sec: float,
             ratio: float, gripper: int, valid: bool, degraded: bool) -> None:
    H, W = img.shape[:2]
    # Top-left frame info
    cv2.rectangle(img, (0, 0), (W, 40), (0, 0, 0), -1)
    txt = f"frm {frame_idx:3d}  t {t_sec:5.2f}s"
    if not valid:
        txt += "  [INVALID]"
    elif degraded:
        txt += "  [DEGRADED]"
    cv2.putText(img, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    # Top-right ratio + gripper
    rs = f"NaN" if np.isnan(ratio) else f"{ratio:.2f}"
    grip_txt = "CLOSED" if gripper == 1 else "OPEN"
    grip_color = (0, 0, 255) if gripper == 1 else (0, 255, 0)
    cv2.putText(img, f"ratio {rs}", (W - 240, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(img, grip_txt, (W - 90, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, grip_color, 2)
    # Bottom legend
    cv2.rectangle(img, (0, H - 28), (W, H), (0, 0, 0), -1)
    legend = "EE axes: X=jaws(R)  Y=palm(G)  Z=approach(B)"
    cv2.putText(img, legend, (8, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True, help="pipeline H5 output")
    ap.add_argument("--session-dir", required=True,
                    help="DexYCB session dir (含 cam serial 子目录)")
    ap.add_argument("--out", required=True, help="output mp4 path")
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()

    h5_path = Path(args.h5)
    session_dir = Path(args.session_dir)

    f = h5py.File(h5_path, "r")
    serial = str(f["meta"].attrs["camera_serial"])
    K = (float(f["meta"].attrs["fx"]), float(f["meta"].attrs["fy"]),
         float(f["meta"].attrs["cx"]), float(f["meta"].attrs["cy"]))
    frame_idx = f["timesteps/frame_idx"][...]
    t_sec = f["timesteps/t_seconds"][...]
    valid = f["timesteps/valid"][...]
    deg = f["handpose/degraded"][...]
    pos = f["handpose/position"][...]
    quat_xyzw = f["handpose/quat_xyzw"][...]
    ratio = f["handpose/pinch_ratio"][...]
    gripper = f["handpose/gripper"][...]
    f.close()

    # Pre-compute R from quat for valid frames; identity for invalid.
    R_all = Rotation.from_quat(quat_xyzw).as_matrix()  # (N, 3, 3)

    cam_dir = session_dir / serial
    if not cam_dir.is_dir():
        raise SystemExit(f"camera dir 不存在: {cam_dir}")

    # Probe first frame for size + open writer.
    first_img = cv2.imread(str(cam_dir / f"color_{frame_idx[0]:06d}.jpg"))
    if first_img is None:
        raise SystemExit(f"读不到第一帧: {cam_dir}/color_{frame_idx[0]:06d}.jpg")
    H, W = first_img.shape[:2]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, args.fps, (W, H))
    if not writer.isOpened():
        raise SystemExit(f"VideoWriter 打开失败: {out_path}")

    for i in range(len(frame_idx)):
        fi = int(frame_idx[i])
        img = cv2.imread(str(cam_dir / f"color_{fi:06d}.jpg"))
        if img is None:
            continue

        # joint_2d 来自 labels_NNNNNN.npz 里 (我们没存进 H5, 重新读)
        labels = np.load(cam_dir / f"labels_{fi:06d}.npz")
        joint_2d = labels["joint_2d"][0]

        if bool(valid[i]):
            draw_keypoints(img, joint_2d)
            draw_ee_pose(img, pos[i], R_all[i], K, axis_len_m=0.05)

        draw_hud(img, fi, float(t_sec[i]), float(ratio[i]),
                 int(gripper[i]), bool(valid[i]), bool(deg[i]))
        writer.write(img)

    writer.release()
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
