"""4-object 点云 seg 可视化 (Phase 3 prep).

每帧 双面板:
  LEFT  (640x480): RGB + 每 object semitransparent 色 overlay,
                    target object 加 yellow 轮廓 + 标 "TARGET".
  RIGHT (480x480): 3D scatter — 同色, target 点更大. 视角是绕 Y 30° + X 20°
                    的 isometric, 直观看 depth/space.

输入: DexYCB session_dir + camera serial. 用 GT seg (label = ycb_id),
depth (uint16 mm) 直接 lift.

Run on remote:
  cd ~/zhewen/robo/dexycb_pipeline
  .venv/bin/python scratch/make_pcd_seg_video.py \\
      --session-dir ~/zhewen/robo/dex-ycb-data/20200709-subject-01/20200709_141754 \\
      --camera 836212060125 \\
      --out outputs/phase3/pcd_seg.mp4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml


# 颜色 (BGR)
OBJ_COLORS = [
    (60, 60, 220),    # 红 — target (按 grasp_ind 排到第 0)
    (60, 200, 60),    # 绿
    (220, 120, 60),   # 蓝
    (180, 60, 220),   # 紫
]
HAND_COLOR = (90, 90, 90)
TARGET_OUTLINE = (0, 255, 255)   # yellow

PCD_W, PCD_H = 480, 480
PCD_SCALE = 700.0   # px / m, 50cm 看清


def load_intrinsics(session_dir: Path, serial: str):
    cal_root = session_dir.parent.parent / "calibration"
    cands = list(cal_root.rglob(f"{serial}_*.yml"))
    if not cands:
        raise SystemExit(f"intrinsics not found for {serial}")
    intr = yaml.full_load(cands[0].read_text())
    color = intr["color"]
    return float(color["fx"]), float(color["fy"]), float(color["ppx"]), float(color["ppy"])


def lift_mask(depth_mm: np.ndarray, mask: np.ndarray, K) -> np.ndarray:
    """mask 内非零 depth 的像素 → (N, 3) camera frame meters."""
    fx, fy, cx, cy = K
    ys, xs = np.where(mask & (depth_mm > 0))
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    z = depth_mm[ys, xs].astype(np.float32) * 1e-3
    x = (xs.astype(np.float32) - cx) * z / fx
    y = (ys.astype(np.float32) - cy) * z / fy
    return np.stack([x, y, z], axis=1)


def make_view_R(yaw_deg=30.0, pitch_deg=20.0):
    """绕 Y 转 yaw, 绕 X 转 pitch, 给 isometric 感."""
    cy, sy = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    cp, sp = np.cos(np.radians(pitch_deg)), np.sin(np.radians(pitch_deg))
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return Rx @ Ry


def project_pcd(pcd, R_view, scene_center, canvas_size, scale):
    """orthographic project: pcd in cam frame → (u, v) on canvas."""
    p = (pcd - scene_center) @ R_view.T   # (N, 3)
    u = p[:, 0] * scale + canvas_size[0] / 2
    v = p[:, 1] * scale + canvas_size[1] / 2   # flip y for image conv
    z_view = p[:, 2]
    return u.astype(np.int32), v.astype(np.int32), z_view


def draw_overlay(rgb, mask, color, alpha=0.45):
    out = rgb.copy()
    overlay = np.zeros_like(rgb)
    overlay[mask] = color
    out = cv2.addWeighted(out, 1.0, overlay, alpha, 0)
    out[mask] = (rgb[mask].astype(np.float32) * (1 - alpha)
                 + np.array(color, dtype=np.float32) * alpha).astype(np.uint8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-dir", required=True)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--max-points-per-obj", type=int, default=2500,
                    help="random-subsample limit per obj per frame for speed")
    args = ap.parse_args()

    session_dir = Path(args.session_dir).expanduser().resolve()
    meta = yaml.safe_load((session_dir / "meta.yml").read_text())
    ycb_ids = list(meta["ycb_ids"])
    grasp_ind = int(meta["ycb_grasp_ind"])
    target_id = ycb_ids[grasp_ind]
    num_frames = int(meta["num_frames"])
    serial = args.camera

    K = load_intrinsics(session_dir, serial)
    print(f"target={target_id}, all={ycb_ids}, K=({K[0]:.1f},{K[1]:.1f},{K[2]:.1f},{K[3]:.1f})")

    # 给 4 个 obj 排个色: target 永远第 0 (红).
    sorted_ids = [target_id] + [i for i in ycb_ids if i != target_id]
    color_of = {oid: OBJ_COLORS[i % len(OBJ_COLORS)] for i, oid in enumerate(sorted_ids)}

    # 第一遍: 收集 scene_center (用 frame 30 的所有 obj 点云均值).
    mid_fi = num_frames // 2
    d_mid = cv2.imread(str(session_dir / serial / f"aligned_depth_to_color_{mid_fi:06d}.png"),
                       cv2.IMREAD_UNCHANGED)
    seg_mid = np.load(session_dir / serial / f"labels_{mid_fi:06d}.npz")["seg"]
    pts_mid = []
    for oid in ycb_ids:
        pts_mid.append(lift_mask(d_mid, seg_mid == oid, K))
    pts_mid_all = np.concatenate(pts_mid, axis=0) if pts_mid else np.zeros((0, 3))
    scene_center = pts_mid_all.mean(axis=0) if len(pts_mid_all) else np.array([0, 0, 0.8])
    print(f"scene center: {scene_center}")

    R_view = make_view_R(yaw_deg=30, pitch_deg=20)

    img_dir = session_dir / serial
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_W = 640 + PCD_W
    out_H = max(480, PCD_H)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_path), fourcc, args.fps, (out_W, out_H))
    print(f"writing {out_path}  ({num_frames} frames, {out_W}x{out_H})")

    rng = np.random.default_rng(0)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for fi in range(num_frames):
        bgr = cv2.imread(str(img_dir / f"color_{fi:06d}.jpg"))
        depth_mm = cv2.imread(str(img_dir / f"aligned_depth_to_color_{fi:06d}.png"),
                              cv2.IMREAD_UNCHANGED)
        seg = np.load(img_dir / f"labels_{fi:06d}.npz")["seg"]
        if bgr is None or depth_mm is None:
            continue

        # LEFT: RGB + per-obj overlay
        left = bgr.copy()
        for oid in ycb_ids:
            mask_o = (seg == oid)
            if mask_o.sum() == 0:
                continue
            left = draw_overlay(left, mask_o, color_of[oid], alpha=0.45)
        # 手 — 浅灰 overlay 提示已被排除
        left = draw_overlay(left, seg == 255, HAND_COLOR, alpha=0.35)

        # target outline (yellow)
        mask_t = (seg == target_id).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_t, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(left, contours, -1, TARGET_OUTLINE, 2)

        # legend
        cv2.putText(left, f"frame {fi:3d}  target=ycb_{target_id}", (10, 22),
                    font, 0.5, (255, 255, 255), 1)
        for k, oid in enumerate(sorted_ids):
            cv2.rectangle(left, (10, 30 + 18 * (k + 1) - 12),
                          (28, 30 + 18 * (k + 1)), color_of[oid], -1)
            tag = f"ycb_{oid}" + ("  TARGET" if oid == target_id else "")
            cv2.putText(left, tag, (34, 30 + 18 * (k + 1) - 2),
                        font, 0.45, (240, 240, 240), 1)

        # RIGHT: 3D scatter
        right = np.zeros((PCD_H, PCD_W, 3), dtype=np.uint8)
        # axes hint
        cv2.line(right, (PCD_W // 2 - 80, PCD_H - 30), (PCD_W // 2 + 80, PCD_H - 30),
                 (60, 60, 60), 1)
        cv2.putText(right, "3D pcd (camera frame, isometric view)",
                    (10, 18), font, 0.42, (200, 200, 200), 1)
        for oid in sorted_ids:
            pcd = lift_mask(depth_mm, seg == oid, K)
            if len(pcd) == 0:
                continue
            if len(pcd) > args.max_points_per_obj:
                pcd = pcd[rng.choice(len(pcd), args.max_points_per_obj, replace=False)]
            u, v, z_view = project_pcd(pcd, R_view, scene_center,
                                       (PCD_W, PCD_H), PCD_SCALE)
            ok = (u >= 0) & (u < PCD_W) & (v >= 0) & (v < PCD_H)
            r = 2 if oid == target_id else 1
            color = color_of[oid]
            for ui, vi in zip(u[ok], v[ok]):
                cv2.circle(right, (int(ui), int(vi)), r, color, -1)

        # composite
        canvas = np.zeros((out_H, out_W, 3), dtype=np.uint8)
        canvas[:480, :640] = left
        canvas[:PCD_H, 640:640 + PCD_W] = right
        vw.write(canvas)

    vw.release()
    print(f"done: {out_path}")


if __name__ == "__main__":
    main()
