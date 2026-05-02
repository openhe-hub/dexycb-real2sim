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
    out_path = out_dir / "h5" / args.source / f"{session_dir.name}_{args.camera}_{args.source}.h5"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[run] {session_dir.name} / cam {args.camera} / source {args.source}")
    run = run_one(session_dir, args.camera, args.source, cfg)
    print(f"  N frames={len(run.frame_idx)}, valid={int(run.valid.sum())}/{len(run.valid)}, "
          f"degraded={int(run.degraded.sum())}")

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
