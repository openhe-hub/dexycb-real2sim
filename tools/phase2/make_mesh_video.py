"""HaMeR 778-vertex MANO mesh 渲染叠加在 RGB 上.

每帧: MP 取 bbox → HaMeR forward → 拿 pred_vertices + cam_t_full → pyrender
渲染 → alpha 合成到 BGR. 输出 mp4.

Uses HaMeR 自带 Renderer.render_rgba_multiple (override focal_length 为
DexYCB fx, 跟 HaMeRDetector unproject 一致).

Run on remote (单 session):
  cd ~/zhewen/robo/dexycb_pipeline
  .venv/bin/python scratch/make_mesh_video.py \\
      --session-dir ~/zhewen/robo/dex-ycb-data/20200709-subject-01/20200709_141754 \\
      --camera 836212060125 \\
      --hamer-root ~/zhewen/external/hamer \\
      --out outputs/phase2/phase2_mesh.mp4
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-dir", required=True)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--hamer-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--bbox-rescale", type=float, default=2.5)
    args = ap.parse_args()

    hamer_root = Path(args.hamer_root).expanduser().resolve()
    # Patch CACHE_DIR_HAMER to absolute
    sys.path.insert(0, str(hamer_root))
    import hamer.configs as _hcfg
    _hcfg.CACHE_DIR_HAMER = str(hamer_root / "_DATA")

    from hamer.models import load_hamer
    from hamer.datasets.vitdet_dataset import ViTDetDataset
    from hamer.utils.renderer import Renderer, cam_crop_to_full

    # Load model + renderer
    print("loading HaMeR ...")
    model, model_cfg = load_hamer(str(hamer_root / "_DATA/hamer_ckpts/checkpoints/hamer.ckpt"))
    model = model.to("cuda").eval()
    renderer = Renderer(model_cfg, faces=model.mano.faces)

    # MP for bbox
    import mediapipe as mp
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1,
                                      min_detection_confidence=0.3)

    # Load session metadata
    session_dir = Path(args.session_dir).expanduser().resolve()
    meta = yaml.safe_load((session_dir / "meta.yml").read_text())
    mano_side = meta["mano_sides"][0]
    right = 1.0 if mano_side == "right" else 0.0
    is_right_int = int(right)
    num_frames = int(meta["num_frames"])

    # camera intrinsics (color)
    serial = args.camera
    intr_path = session_dir.parent.parent / "calibration" / f"intrinsics" / f"{serial}_640x480.yml"
    if not intr_path.exists():
        # fallback search
        cand = list((session_dir.parent.parent / "calibration").rglob(f"{serial}_*.yml"))
        if not cand:
            raise SystemExit(f"intrinsics not found for {serial}")
        intr_path = cand[0]
    intr_full = yaml.full_load(intr_path.read_text())
    color = intr_full["color"]
    fx, fy = float(color["fx"]), float(color["fy"])
    cx, cy = float(color["ppx"]), float(color["ppy"])
    focal = (fx + fy) / 2.0

    img_dir = session_dir / serial
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # First frame to get size
    sample = cv2.imread(str(img_dir / "color_000000.jpg"))
    H, W = sample.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_path), fourcc, args.fps, (W, H))
    print(f"writing {out_path}  (~{num_frames} frames, {W}x{H})  side={mano_side}")

    for fi in range(num_frames):
        bgr = cv2.imread(str(img_dir / f"color_{fi:06d}.jpg"))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # MP bbox
        res = hands.process(rgb)
        if not res.multi_hand_landmarks:
            vw.write(bgr)
            continue
        lm = res.multi_hand_landmarks[0].landmark
        xs = np.array([float(p.x) * W for p in lm], dtype=np.float32)
        ys = np.array([float(p.y) * H for p in lm], dtype=np.float32)
        bbox = np.array([[xs.min(), ys.min(), xs.max(), ys.max()]], dtype=np.float32)

        dataset = ViTDetDataset(model_cfg, bgr, bbox,
                                 np.array([right], dtype=np.float32),
                                 rescale_factor=args.bbox_rescale)
        item = dataset[0]
        batch = {
            "img":         torch.from_numpy(item["img"]).unsqueeze(0).to("cuda"),
            "box_center":  torch.from_numpy(item["box_center"]).unsqueeze(0).float().to("cuda"),
            "box_size":    torch.tensor([float(item["box_size"])]).to("cuda"),
            "img_size":    torch.from_numpy(item["img_size"]).unsqueeze(0).float().to("cuda"),
            "right":       torch.tensor([float(item["right"])]).to("cuda"),
            "personid":    torch.tensor([int(item["personid"])]).to("cuda"),
        }
        with torch.no_grad():
            out = model(batch)

        # Multiplier flip for left
        multiplier = 2.0 * right - 1.0
        pred_cam_mod = out["pred_cam"].clone()
        pred_cam_mod[:, 1] = pred_cam_mod[:, 1] * multiplier

        cam_t_full = cam_crop_to_full(pred_cam_mod, batch["box_center"],
                                       batch["box_size"], batch["img_size"],
                                       focal_length=focal)
        verts = out["pred_vertices"][0].detach().cpu().numpy()
        if multiplier < 0:
            verts = verts.copy()
            verts[:, 0] = -verts[:, 0]
        cam_t_np = cam_t_full[0].detach().cpu().numpy()

        # Render mesh on full image
        rgba = renderer.render_rgba_multiple(
            vertices=[verts], cam_t=[cam_t_np],
            render_res=[W, H], focal_length=focal,
            mesh_base_color=(1.0, 0.85, 0.55),
            is_right=[is_right_int],
        )
        alpha = rgba[..., 3:4]
        mesh_rgb = (rgba[..., :3] * 255).astype(np.uint8)
        mesh_bgr = cv2.cvtColor(mesh_rgb, cv2.COLOR_RGB2BGR)
        composite = (bgr.astype(np.float32) * (1 - alpha)
                     + mesh_bgr.astype(np.float32) * alpha).astype(np.uint8)

        # HUD
        cv2.putText(composite, f"frame {fi:3d}  side={mano_side}",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        vw.write(composite)
        if fi % 20 == 0:
            print(f"  frame {fi}/{num_frames}", flush=True)

    vw.release()
    hands.close()
    print(f"done: {out_path}")


if __name__ == "__main__":
    main()
