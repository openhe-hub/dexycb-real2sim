"""SAM 2 video propagation on DexYCB session — auto-prompt from GT seg centroids.

模拟 lab 录制流程：operator 在第一帧给每个 obj 点一个 click，SAM 2 video
predictor 跨帧 propagate 出 mask. 这里用 GT seg 的 centroid 作为 click，
不依赖 GT 完整 mask，只是用它生成 prompt.

输出:
  {out_dir}/{session}_{camera}_sam2.npz
    - seg: (T, H, W) uint8, 跟 DexYCB labels_*.npz['seg'] 同格式 (label = ycb_id)
    - click_xy: (n_obj, 2) 实际给的 click 坐标
    - prompted_obj_ids: 实际 prompt 的 ycb_ids

注意:
  - 不分 hand (label 255), 只 prompt obj.
  - SAM 2 video API 要求 frames dir 里文件名是 0-indexed numerical (00000.jpg)
    DexYCB 是 color_NNNNNN.jpg, 所以建一个临时 symlink 目录.

Run:
  cd /scratch/zl6890/Workspace/zhewen/dexycb_pipeline
  python scratch/run_sam2_seg.py \
      --session-dir /scratch/zl6890/Workspace/zhewen/dex-ycb-data/20200709-subject-01/20200709_141754 \
      --camera 836212060125 \
      --sam2-root /scratch/zl6890/Workspace/zhewen/sam2 \
      --out-dir outputs/phase3/sam2/
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml


def first_frame_clicks(seg: np.ndarray, min_pixels: int = 50) -> dict[int, tuple[float, float]]:
    """Return {obj_id: (x_med, y_med)} for each non-zero non-hand label."""
    obj_ids = sorted(set(np.unique(seg).tolist()) - {0, 255})
    clicks = {}
    for oid in obj_ids:
        mask = (seg == oid)
        if mask.sum() < min_pixels:
            continue
        ys, xs = np.where(mask)
        clicks[int(oid)] = (float(np.median(xs)), float(np.median(ys)))
    return clicks


def setup_frames_dir(session_dir: Path, serial: str, n_frames: int, work_dir: Path) -> Path:
    """Symlink color_NNNNNN.jpg → NNNNN.jpg in a fresh dir for SAM 2."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    src_dir = session_dir / serial
    for fi in range(n_frames):
        src = src_dir / f"color_{fi:06d}.jpg"
        dst = work_dir / f"{fi:05d}.jpg"
        os.symlink(src, dst)
    return work_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-dir", required=True)
    ap.add_argument("--camera", required=True)
    ap.add_argument("--sam2-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ckpt", default="sam2.1_hiera_large.pt")
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--keep-frames", action="store_true",
                    help="don't delete temp symlink dir after run (for debug)")
    args = ap.parse_args()

    sam2_root = Path(args.sam2_root).expanduser().resolve()
    sys.path.insert(0, str(sam2_root))
    from sam2.build_sam import build_sam2_video_predictor

    session_dir = Path(args.session_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = yaml.safe_load((session_dir / "meta.yml").read_text())
    n_frames = int(meta["num_frames"])
    ycb_ids = [int(x) for x in meta["ycb_ids"]]

    seg0 = np.load(session_dir / args.camera / "labels_000000.npz")["seg"]
    clicks = first_frame_clicks(seg0)
    print(f"target ycb_ids = {ycb_ids}")
    print(f"first-frame clicks = {clicks}")
    missing = set(ycb_ids) - set(clicks.keys())
    if missing:
        print(f"WARN: ycb_ids {missing} not visible in first frame, will be skipped")
    if not clicks:
        raise SystemExit("no objects visible in first frame — abort")

    work_dir = out_dir / f"_frames_{session_dir.name}_{args.camera}"
    setup_frames_dir(session_dir, args.camera, n_frames, work_dir)
    print(f"staged {n_frames} frames at {work_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        print(f"device: cuda  ({torch.cuda.get_device_name(0)})")
    else:
        print("device: cpu (slow!)")

    t0 = time.time()
    ckpt_path = sam2_root / "checkpoints" / args.ckpt
    predictor = build_sam2_video_predictor(args.cfg, str(ckpt_path), device=str(device))
    print(f"model loaded in {time.time() - t0:.1f}s")

    t0 = time.time()
    state = predictor.init_state(video_path=str(work_dir))
    print(f"state init (frames preloaded) in {time.time() - t0:.1f}s")

    for oid, (cx, cy) in clicks.items():
        predictor.add_new_points_or_box(
            inference_state=state,
            frame_idx=0,
            obj_id=oid,
            points=np.array([[cx, cy]], dtype=np.float32),
            labels=np.array([1], dtype=np.int32),
        )
    print(f"added {len(clicks)} positive clicks")

    H, W = seg0.shape
    out_seg = np.zeros((n_frames, H, W), dtype=np.uint8)

    t0 = time.time()
    for frame_idx, obj_ids_out, mask_logits in predictor.propagate_in_video(state):
        masks = (mask_logits[:, 0] > 0.0).cpu().numpy()  # (n_obj, H, W)
        for oi, oid in enumerate(obj_ids_out):
            out_seg[frame_idx][masks[oi]] = int(oid)
        if frame_idx % 10 == 0 or frame_idx == n_frames - 1:
            print(f"  propagate frame {frame_idx}/{n_frames-1}  "
                  f"({time.time() - t0:.1f}s elapsed)")
    propagate_t = time.time() - t0
    print(f"propagate total: {propagate_t:.1f}s ({n_frames / propagate_t:.1f} fps)")

    if device.type == "cuda":
        peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"peak GPU mem: {peak_mem_gb:.2f} GB")

    out_npz = out_dir / f"{session_dir.name}_{args.camera}_sam2.npz"
    np.savez_compressed(
        out_npz,
        seg=out_seg,
        prompted_obj_ids=np.array(list(clicks.keys()), dtype=np.int32),
        click_xy=np.array(list(clicks.values()), dtype=np.float32),
        meta_ycb_ids=np.array(ycb_ids, dtype=np.int32),
    )
    print(f"wrote {out_npz}  ({out_npz.stat().st_size / 1e6:.1f} MB)  shape={out_seg.shape}")

    if not args.keep_frames:
        shutil.rmtree(work_dir)


if __name__ == "__main__":
    main()
