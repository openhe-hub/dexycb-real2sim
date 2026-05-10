"""CLI: 提取一个 (session, camera, source) → 一个 HDF5.

Usage:
  cd ~/zhewen/robo/dexycb_pipeline
  .venv/bin/python -m dexycb_pipeline.scripts.extract_pose \\
      --session 20200709-subject-01/20200709_141754 \\
      --camera 836212060125 \\
      --source gt \\
      --dex-ycb-dir ~/zhewen/robo/dex-ycb-data \\
      --config configs/default.yaml \\
      --out outputs/

source=mediapipe 时, 若同一 (session, camera) 的 GT H5 已存在于 --out,
writer 自动填 /eval 块.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from dexycb_pipeline.pipeline import PipelineConfig, eval_run, run_one
from dexycb_pipeline.writer import read_h5_as_run, write_h5


def _deep_merge(base: dict, override: dict) -> dict:
    """二级 dict 深合并: override 覆盖 base 的同名 leaf, 递归到一级 section."""
    out = dict(base)
    for k, v in override.items():
        if k.startswith("_"):
            continue   # _meta 之类元数据键忽略
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    return out


def _load_config(config_path: Path, dex_ycb_dir: Path,
                 override_path: Optional[Path] = None) -> PipelineConfig:
    cfg_dict = yaml.safe_load(config_path.read_text())
    if override_path is not None and override_path.is_file():
        override = yaml.safe_load(override_path.read_text()) or {}
        cfg_dict = _deep_merge(cfg_dict, override)

    hamer = cfg_dict.get("hamer") or {}
    hamer_root = hamer.get("root")
    hamer_ckpt = hamer.get("checkpoint_path")
    objects = cfg_dict.get("objects") or {}
    sam2_mask_path = objects.get("sam2_mask_path")
    contact = cfg_dict.get("contact") or {}

    return PipelineConfig(
        dex_ycb_dir=dex_ycb_dir,
        fps=float(cfg_dict.get("fps", 30.0)),
        hand_label=int(cfg_dict["lifting"]["hand_label"]),
        nbhd_radius=int(cfg_dict["lifting"]["neighborhood_radius"]),
        gripper_median_window=int(cfg_dict["gripper"]["median_window"]),
        gripper_min_segment_len=int(cfg_dict["gripper"]["min_segment_len"]),
        gripper_threshold_open=float(cfg_dict["gripper"]["threshold_open"]),
        gripper_threshold_closed=float(cfg_dict["gripper"]["threshold_closed"]),
        smoothing_enabled=bool(cfg_dict["smoothing"]["enabled"]),
        smoothing_position_window=int(cfg_dict["smoothing"]["position"]["window"]),
        smoothing_position_polyorder=int(cfg_dict["smoothing"]["position"]["polyorder"]),
        smoothing_rotation_knot_stride=int(cfg_dict["smoothing"]["rotation"]["knot_stride"]),
        hamer_root=Path(hamer_root).expanduser() if hamer_root else None,
        hamer_checkpoint_path=Path(hamer_ckpt).expanduser() if hamer_ckpt else None,
        hamer_device=str(hamer.get("device", "cuda")),
        hamer_bbox_rescale=float(hamer.get("bbox_rescale", 2.5)),
        hamer_mp_min_confidence=float(hamer.get("mp_min_confidence", 0.3)),
        object_sam2_mask_path=Path(sam2_mask_path).expanduser() if sam2_mask_path else None,
        object_source=str(objects.get("source", "sam2")),
        object_depth_filter_mm=float(objects.get("depth_filter_mm", 50.0)),
        object_max_points=int(objects.get("max_points", 1024)),
        object_fps_candidate_limit=int(objects.get("fps_candidate_limit", 4096)),
        gripper_source=str(contact.get("source", "ratio")),
        contact_thr_close=float(contact.get("thr_close", 0.008)),
        contact_thr_open=float(contact.get("thr_open", 0.015)),
        contact_min_seg_len=int(contact.get("min_seg_len", 8)),
        contact_fingertip_kpts=tuple(int(i) for i in contact.get("fingertip_kpts", (4, 8))),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True,
                    help="Session 相对路径 (相对 --dex-ycb-dir), "
                         "例: 20200709-subject-01/20200709_141754")
    ap.add_argument("--camera", required=True, help="相机 serial (8 个/session)")
    ap.add_argument("--source", required=True, choices=["gt", "mediapipe", "hamer"])
    ap.add_argument("--dex-ycb-dir", default="~/zhewen/robo/dex-ycb-data")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--override", default=None,
                    help="可选: 覆盖配置 (e.g. configs/calibrated.yaml). "
                         "顶层 section 深度合并到 --config")
    ap.add_argument("--out", default="outputs/")
    ap.add_argument("--sam2-mask", default=None,
                    help="可选: Phase 3 输出的 *_sam2.npz / *_gd_sam2.npz; "
                         "写入 /objects/seg 并生成 /objects/pcd_*")
    ap.add_argument("--object-source", default=None,
                    help="写入 /objects attrs 的 source, 默认取 config objects.source")
    ap.add_argument("--object-depth-filter-mm", type=float, default=None,
                    help="覆盖 objects.depth_filter_mm")
    ap.add_argument("--object-max-points", type=int, default=None,
                    help="覆盖 objects.max_points")
    ap.add_argument("--gripper-source", default=None,
                    choices=("ratio", "contact"),
                    help="覆盖 contact.source. contact 模式必须配 --sam2-mask "
                         "或 config 里的 objects.sam2_mask_path")
    ap.add_argument("--contact-thr-close", type=float, default=None,
                    help="覆盖 contact.thr_close (m)")
    ap.add_argument("--contact-thr-open", type=float, default=None,
                    help="覆盖 contact.thr_open (m)")
    ap.add_argument("--contact-min-seg-len", type=int, default=None,
                    help="覆盖 contact.min_seg_len")
    args = ap.parse_args()

    dex_ycb_dir = Path(args.dex_ycb_dir).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    config_path = Path(args.config).expanduser().resolve()
    session_dir = dex_ycb_dir / args.session

    if not session_dir.is_dir():
        raise SystemExit(f"session dir 不存在: {session_dir}")
    if not config_path.is_file():
        raise SystemExit(f"config 文件不存在: {config_path}")

    override_path = Path(args.override).expanduser().resolve() if args.override else None
    cfg = _load_config(config_path, dex_ycb_dir, override_path=override_path)
    if args.sam2_mask:
        cfg.object_sam2_mask_path = Path(args.sam2_mask).expanduser().resolve()
    if args.object_source:
        cfg.object_source = args.object_source
    if args.object_depth_filter_mm is not None:
        cfg.object_depth_filter_mm = float(args.object_depth_filter_mm)
    if args.object_max_points is not None:
        cfg.object_max_points = int(args.object_max_points)
    if args.gripper_source is not None:
        cfg.gripper_source = args.gripper_source
    if args.contact_thr_close is not None:
        cfg.contact_thr_close = float(args.contact_thr_close)
    if args.contact_thr_open is not None:
        cfg.contact_thr_open = float(args.contact_thr_open)
    if args.contact_min_seg_len is not None:
        cfg.contact_min_seg_len = int(args.contact_min_seg_len)
    out_path = out_dir / "h5" / args.source / f"{session_dir.name}_{args.camera}_{args.source}.h5"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[run] {session_dir.name} / cam {args.camera} / source {args.source}")
    if cfg.object_sam2_mask_path is not None:
        print(f"  objects from {cfg.object_sam2_mask_path} "
              f"(max_points={cfg.object_max_points}, "
              f"depth_filter={cfg.object_depth_filter_mm:g}mm)")
    if cfg.gripper_source == "contact":
        print(f"  gripper_source=contact (thr=[{cfg.contact_thr_close*1000:.1f},"
              f"{cfg.contact_thr_open*1000:.1f}]mm, min_seg_len={cfg.contact_min_seg_len}, "
              f"fingertip_kpts={cfg.contact_fingertip_kpts})")
    run = run_one(session_dir, args.camera, args.source, cfg)
    print(f"  N frames={len(run.frame_idx)}, valid={int(run.valid.sum())}/{len(run.valid)}, "
          f"degraded={int(run.degraded.sum())}")
    if run.objects is not None:
        counts = run.objects.pcd_counts
        nonempty = int((counts > 0).sum())
        total = int(counts.size)
        print(f"  objects={run.objects.object_ids.tolist()} "
              f"pcd_nonempty={nonempty}/{total}")
    if run.gripper_contact is not None:
        nan_n = int(np.isnan(run.min_hand_obj_dist).sum())
        finite = run.min_hand_obj_dist[~np.isnan(run.min_hand_obj_dist)]
        med_mm = float(np.median(finite)) * 1000.0 if finite.size else float("nan")
        print(f"  gripper_contact closed={int(run.gripper_contact.sum())}/{len(run.gripper_contact)} "
              f"min_dist median={med_mm:.2f}mm NaN-frames={nan_n}")

    # source=mediapipe / hamer 时配对 GT eval.
    if args.source in ("mediapipe", "hamer"):
        gt_path = out_dir / "h5" / "gt" / f"{session_dir.name}_{args.camera}_gt.h5"
        if gt_path.exists():
            print(f"  paired GT found: {gt_path}; computing eval")
            gt_run = read_h5_as_run(gt_path)
            pos_err, rot_err = eval_run(run, gt_run)
            run.pos_err_m = pos_err
            run.rot_err_deg = rot_err
            print(f"  pos_err mean={np.nanmean(pos_err)*100:.2f}cm "
                  f"median={np.nanmedian(pos_err)*100:.2f}cm")
            print(f"  rot_err mean={np.nanmean(rot_err):.2f}deg "
                  f"median={np.nanmedian(rot_err):.2f}deg")
        else:
            print(f"  no paired GT at {gt_path}; /eval block left empty")

    write_h5(out_path, run)
    print(f"[done] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
