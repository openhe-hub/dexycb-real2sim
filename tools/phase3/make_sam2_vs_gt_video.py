"""SAM 2 mask vs DexYCB GT seg 对比视频 — 失败模式诊断 + 3D 点云预览.

LEFT (640 x 570):
  RGB + GT 边界 (cyan) + SAM2 边界 (yellow) + diff overlay (red/green) + IoU HUD

RIGHT (480 x 570):
  3D scatter: SAM 2 mask 经 |z - median(z)| < 50mm 过滤后的点云,
  isometric 视角 (Yaw 30 + Pitch 20), per-obj 同色, target 加大点.
  小 reference: GT pcd 用更小灰点叠在底层做参考.

目标:
  - LEFT 看 mask 对不对
  - RIGHT 看下游真要拿的点云对不对 (这才是 IP 训练的输入)

Run on jubail (CPU-only, fast):
  python scratch/make_sam2_vs_gt_video.py \\
      --session-dir /scratch/zl6890/Workspace/zhewen/dex-ycb-data/20200709-subject-01/20200709_141754 \\
      --camera 836212060125 \\
      --sam2-mask outputs/phase3/sam2/20200709_141754_836212060125_sam2.npz \\
      --out outputs/phase3/sam2_vs_gt_141754_836.mp4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml


PCD_W, PCD_H = 480, 570
PCD_SCALE = 700.0   # px / m
DEPTH_FILTER_MM = 50.0
MAX_PTS_PER_OBJ = 1500


def load_intrinsics(session_dir: Path, serial: str):
    cal_root = session_dir.parent.parent / "calibration"
    cands = list(cal_root.rglob(f"{serial}_*.yml"))
    if not cands:
        raise SystemExit(f"intrinsics not found for {serial}")
    intr = yaml.full_load(cands[0].read_text())
    color = intr["color"]
    return float(color["fx"]), float(color["fy"]), float(color["ppx"]), float(color["ppy"])


def lift_mask(depth_mm, mask, K):
    fx, fy, cx, cy = K
    ys, xs = np.where(mask & (depth_mm > 0))
    if len(xs) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    z = depth_mm[ys, xs].astype(np.float32) * 1e-3
    x = (xs.astype(np.float32) - cx) * z / fx
    y = (ys.astype(np.float32) - cy) * z / fy
    return np.stack([x, y, z], axis=1)


def filter_by_depth(pcd, max_dev_mm=DEPTH_FILTER_MM):
    if len(pcd) == 0 or max_dev_mm <= 0:
        return pcd
    z = pcd[:, 2]
    keep = np.abs(z - float(np.median(z))) < (max_dev_mm * 1e-3)
    return pcd[keep]


def make_view_R(yaw_deg=30.0, pitch_deg=20.0):
    cy, sy = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    cp, sp = np.cos(np.radians(pitch_deg)), np.sin(np.radians(pitch_deg))
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return Rx @ Ry


def project_pcd(pcd, R_view, scene_center, canvas_size, scale):
    p = (pcd - scene_center) @ R_view.T
    u = p[:, 0] * scale + canvas_size[0] / 2
    v = p[:, 1] * scale + canvas_size[1] / 2
    return u.astype(np.int32), v.astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-dir", required=True)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--sam2-mask", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=20.0)
    args = ap.parse_args()

    session_dir = Path(args.session_dir).expanduser().resolve()
    serial = args.camera

    meta = yaml.safe_load((session_dir / "meta.yml").read_text())
    n_frames = int(meta["num_frames"])
    ycb_ids = [int(x) for x in meta["ycb_ids"]]
    target_id = int(ycb_ids[int(meta["ycb_grasp_ind"])])

    sam_data = np.load(args.sam2_mask, allow_pickle=True)
    sam_seg = sam_data["seg"]
    prompted = sam_data["prompted_obj_ids"].tolist()
    # Two prompt modes: legacy SAM 2 click (click_xy) or GD bbox (gd_boxes [+ gd_labels, gd_scores])
    click_xy = sam_data["click_xy"] if "click_xy" in sam_data.files else None
    gd_boxes = sam_data["gd_boxes"] if "gd_boxes" in sam_data.files else None
    gd_labels = (sam_data["gd_labels"] if "gd_labels" in sam_data.files else None)
    gd_scores = (sam_data["gd_scores"] if "gd_scores" in sam_data.files else None)

    K = load_intrinsics(session_dir, serial)

    img_dir = session_dir / serial
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    H, W = sam_seg.shape[1:]
    HUD_H = 90
    LEFT_W = W
    LEFT_H = H + HUD_H
    out_W = LEFT_W + PCD_W
    out_H = max(LEFT_H, PCD_H)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_path), fourcc, args.fps, (out_W, out_H))

    GT_COLOR = (255, 200, 0)
    SAM_COLOR = (0, 220, 255)
    OVER_COLOR = (60, 60, 220)
    UNDER_COLOR = (60, 220, 60)

    # 8-color palette covers up to 5-obj sessions
    OBJ_COLORS = [
        (180, 60, 220), (60, 200, 200), (200, 100, 60), (60, 220, 100),
        (220, 60, 60), (220, 200, 60), (60, 100, 220), (220, 60, 200),
    ]
    color_of = {oid: OBJ_COLORS[i % len(OBJ_COLORS)] for i, oid in enumerate(ycb_ids)}

    font = cv2.FONT_HERSHEY_SIMPLEX

    # Compute scene_center from middle frame's SAM pcd (depth-filtered).
    mid_fi = n_frames // 2
    d_mid = cv2.imread(str(img_dir / f"aligned_depth_to_color_{mid_fi:06d}.png"),
                       cv2.IMREAD_UNCHANGED)
    pts_mid = []
    if d_mid is not None:
        for oid in ycb_ids:
            pts_mid.append(filter_by_depth(lift_mask(d_mid, sam_seg[mid_fi] == oid, K)))
    pts_mid_all = np.concatenate(pts_mid, axis=0) if pts_mid else np.zeros((0, 3))
    scene_center = (pts_mid_all.mean(axis=0)
                    if len(pts_mid_all) else np.array([0, 0, 0.7], dtype=np.float32))
    R_view = make_view_R(yaw_deg=30, pitch_deg=20)

    rng = np.random.default_rng(0)
    print(f"writing {out_path} ({n_frames} frames {out_W}x{out_H})  "
          f"scene_center={scene_center.tolist()}")

    for fi in range(n_frames):
        bgr = cv2.imread(str(img_dir / f"color_{fi:06d}.jpg"))
        if bgr is None:
            continue
        gt_seg = np.load(img_dir / f"labels_{fi:06d}.npz")["seg"]
        sam_frame = sam_seg[fi]
        depth_mm = cv2.imread(str(img_dir / f"aligned_depth_to_color_{fi:06d}.png"),
                              cv2.IMREAD_UNCHANGED)

        canvas = np.zeros((out_H, out_W, 3), dtype=np.uint8)
        # ----------------------------------------------------------------- LEFT
        canvas[:H, :LEFT_W] = bgr
        ious = {}
        pt_counts = {}
        for oid in ycb_ids:
            gt_m = (gt_seg == oid)
            sam_m = (sam_frame == oid)
            inter = (gt_m & sam_m).sum()
            union = (gt_m | sam_m).sum()
            iou = inter / union if union > 0 else float("nan")
            ious[oid] = iou

            over = sam_m & ~gt_m
            under = gt_m & ~sam_m
            if over.any():
                canvas[:H, :LEFT_W][over] = (
                    canvas[:H, :LEFT_W][over].astype(np.float32) * 0.55
                    + np.array(OVER_COLOR, np.float32) * 0.45
                ).astype(np.uint8)
            if under.any():
                canvas[:H, :LEFT_W][under] = (
                    canvas[:H, :LEFT_W][under].astype(np.float32) * 0.55
                    + np.array(UNDER_COLOR, np.float32) * 0.45
                ).astype(np.uint8)

            cnt_gt, _ = cv2.findContours((gt_m.astype(np.uint8) * 255),
                                         cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(canvas[:H, :LEFT_W], cnt_gt, -1, GT_COLOR, 1)
            cnt_sam, _ = cv2.findContours((sam_m.astype(np.uint8) * 255),
                                          cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(canvas[:H, :LEFT_W], cnt_sam, -1, SAM_COLOR, 1)

            if gt_m.sum() > 100:
                ys, xs = np.where(gt_m)
                cx, cy = int(np.median(xs)), int(np.median(ys))
                cv2.circle(canvas[:H, :LEFT_W], (cx, cy), 3, color_of[oid], -1)
                tag = f"{oid}{'*' if oid == target_id else ''}"
                cv2.putText(canvas[:H, :LEFT_W], tag, (cx + 6, cy - 4),
                            font, 0.4, color_of[oid], 1)

        # Click prompt (legacy SAM 2 pipeline) — frame 0 only
        if fi == 0 and click_xy is not None:
            for oid, (cx, cy) in zip(prompted, click_xy):
                cv2.drawMarker(canvas[:H, :LEFT_W], (int(cx), int(cy)),
                               (255, 255, 255), markerType=cv2.MARKER_CROSS,
                               markerSize=14, thickness=2)

        # GD pipeline visualization:
        #   frame 0: dim yellow rectangle = GD init bbox (where prompt was given)
        #   every frame: bright white rectangle = SAM 2 current bbox derived from mask
        #     (this is what actually tracks the object)
        if gd_boxes is not None:
            for oid, init_b in zip(prompted, gd_boxes):
                # init bbox — only on frame 0, so user sees where prompt started
                if fi == 0:
                    ix1, iy1, ix2, iy2 = (int(init_b[0]), int(init_b[1]),
                                          int(init_b[2]), int(init_b[3]))
                    cv2.rectangle(canvas[:H, :LEFT_W], (ix1, iy1), (ix2, iy2),
                                  (60, 200, 200), 1)

                # tracking bbox derived from current SAM 2 mask
                sam_m = (sam_frame == oid)
                if sam_m.sum() > 30:
                    ys_, xs_ = np.where(sam_m)
                    tx1, ty1 = int(xs_.min()), int(ys_.min())
                    tx2, ty2 = int(xs_.max()) + 1, int(ys_.max()) + 1
                    cv2.rectangle(canvas[:H, :LEFT_W], (tx1, ty1), (tx2, ty2),
                                  (255, 255, 255), 1)
                    label_str = f"ycb_{oid}"
                    if gd_labels is not None:
                        idx = list(prompted).index(oid)
                        score = float(gd_scores[idx]) if gd_scores is not None else None
                        score_str = f" {score:.2f}" if score is not None else ""
                        label_str = f"'{gd_labels[idx]}'{score_str} -> ycb_{oid}"
                    (tw, th), _ = cv2.getTextSize(label_str, font, 0.4, 1)
                    cv2.rectangle(canvas[:H, :LEFT_W], (tx1, max(0, ty1 - th - 4)),
                                  (tx1 + tw + 4, ty1), (40, 40, 40), -1)
                    cv2.putText(canvas[:H, :LEFT_W], label_str, (tx1 + 2, ty1 - 3),
                                font, 0.4, (240, 240, 240), 1)

        legend = "GT (cyan)  SAM2 (yellow)  +red=SAM extra  +green=SAM missed"
        if gd_boxes is not None:
            legend += "  | white=SAM2 tracking bbox"
            if fi == 0:
                legend += "  | dim yellow=GD init bbox"
        cv2.putText(canvas[:H, :LEFT_W], legend,
                    (10, 20), font, 0.4, (255, 255, 255), 1)

        # LEFT HUD
        hud = canvas[H:LEFT_H, :LEFT_W]
        cv2.putText(hud, f"frame {fi:3d} / {n_frames-1}  target=ycb_{target_id}",
                    (10, 20), font, 0.55, (255, 255, 255), 1)
        x = 10
        for oid in ycb_ids:
            iou = ious[oid]
            is_target = oid == target_id
            col = color_of[oid]
            tag = f"ycb_{oid}{'*' if is_target else ''}"
            cv2.putText(hud, tag, (x, 42), font, 0.48, col, 2 if is_target else 1)
            iou_txt = f"{iou:.2f}" if iou == iou else "N/A"
            cv2.putText(hud, iou_txt, (x, 62), font, 0.5,
                        (250, 250, 250), 2 if is_target else 1)
            bw = int(iou * 100) if iou == iou else 0
            cv2.rectangle(hud, (x, 70), (x + 100, 80), (60, 60, 60), 1)
            cb = (60, 200, 60) if iou >= 0.85 else ((60, 180, 220) if iou >= 0.7 else (60, 60, 220))
            cv2.rectangle(hud, (x, 70), (x + bw, 80), cb, -1)
            x += 130

        # ---------------------------------------------------------------- RIGHT
        right = canvas[:PCD_H, LEFT_W:LEFT_W + PCD_W]
        right[:] = (16, 16, 16)
        cv2.putText(right,
                    "3D pcd  (SAM 2 + 50mm depth filter, isometric)",
                    (10, 20), font, 0.45, (200, 200, 200), 1)
        # ground line hint
        cv2.line(right, (PCD_W // 2 - 100, PCD_H - 70),
                 (PCD_W // 2 + 100, PCD_H - 70), (60, 60, 60), 1)

        if depth_mm is not None:
            for oid in ycb_ids:
                # GT pcd as faint reference
                pcd_gt = filter_by_depth(lift_mask(depth_mm, gt_seg == oid, K))
                if len(pcd_gt) > 0:
                    if len(pcd_gt) > MAX_PTS_PER_OBJ:
                        pcd_gt = pcd_gt[rng.choice(len(pcd_gt), MAX_PTS_PER_OBJ, replace=False)]
                    u, v = project_pcd(pcd_gt, R_view, scene_center, (PCD_W, PCD_H), PCD_SCALE)
                    ok = (u >= 0) & (u < PCD_W) & (v >= 0) & (v < PCD_H - 90)
                    for ui, vi in zip(u[ok], v[ok]):
                        right[int(vi), int(ui)] = (90, 90, 90)

                # SAM pcd: bigger, full color
                pcd_sam = filter_by_depth(lift_mask(depth_mm, sam_frame == oid, K))
                pt_counts[oid] = len(pcd_sam)
                if len(pcd_sam) == 0:
                    continue
                if len(pcd_sam) > MAX_PTS_PER_OBJ:
                    pcd_sam = pcd_sam[rng.choice(len(pcd_sam), MAX_PTS_PER_OBJ, replace=False)]
                u, v = project_pcd(pcd_sam, R_view, scene_center, (PCD_W, PCD_H), PCD_SCALE)
                ok = (u >= 0) & (u < PCD_W) & (v >= 0) & (v < PCD_H - 90)
                r = 2 if oid == target_id else 1
                col = color_of[oid]
                for ui, vi in zip(u[ok], v[ok]):
                    cv2.circle(right, (int(ui), int(vi)), r, col, -1)

        # Right HUD: per-obj point count post-filter
        cv2.putText(right, "GT (gray dots)  SAM (color, target larger)",
                    (10, 40), font, 0.4, (170, 170, 170), 1)
        x = 10
        y0 = PCD_H - 60
        for oid in ycb_ids:
            n = pt_counts.get(oid, 0)
            is_target = oid == target_id
            tag = f"ycb_{oid}{'*' if is_target else ''}: {n}pts"
            cv2.putText(right, tag, (x, y0), font, 0.4, color_of[oid],
                        2 if is_target else 1)
            x += 130
            if x > PCD_W - 110:
                x = 10
                y0 += 18

        vw.write(canvas)

    vw.release()
    print(f"done: {out_path}")


if __name__ == "__main__":
    main()
