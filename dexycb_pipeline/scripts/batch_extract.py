"""批量调 run_one: 多 sessions × cameras × source.

Usage:
  cd ~/zhewen/robo/dexycb_pipeline
  .venv/bin/python -m dexycb_pipeline.scripts.batch_extract \\
      --subject 20200709-subject-01 \\
      --cameras all \\
      --source gt \\
      --skip-existing \\
      --out outputs/

GT/mediapipe 路径 detector 加载 cheap, hamer 必须复用 (HaMeR 模型 ~5s 加载,
800 pairs 不复用就 ~70min 纯加载). 这里所有 source 都 detector-once-reuse.
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import yaml

from dexycb_pipeline.pipeline import _pick_detector, eval_run, run_one
from dexycb_pipeline.scripts.extract_pose import _load_config
from dexycb_pipeline.writer import read_h5_as_run, write_h5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True,
                    help="Subject 目录名, e.g. 20200709-subject-01")
    ap.add_argument("--cameras", required=True, nargs="+",
                    help="一个或多个 camera serial; 用 'all' 跑所有 8 个")
    ap.add_argument("--source", required=True, choices=["gt", "mediapipe", "hamer"])
    ap.add_argument("--dex-ycb-dir", default="~/zhewen/robo/dex-ycb-data")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--override", default=None,
                    help="可选: 覆盖配置 (e.g. configs/calibrated.yaml).")
    ap.add_argument("--out", default="outputs/")
    ap.add_argument("--max-sessions", type=int, default=None,
                    help="只跑前 N 个 session (按字典序)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="目标 H5 已存在则跳过")
    args = ap.parse_args()

    dex_ycb_dir = Path(args.dex_ycb_dir).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    config_path = Path(args.config).expanduser().resolve()

    subject_dir = dex_ycb_dir / args.subject
    if not subject_dir.is_dir():
        raise SystemExit(f"subject 不存在: {subject_dir}")

    sessions = sorted(p for p in subject_dir.iterdir() if p.is_dir())
    if args.max_sessions:
        sessions = sessions[:args.max_sessions]

    if args.cameras == ["all"]:
        meta = yaml.safe_load((sessions[0] / "meta.yml").read_text())
        cameras = list(meta["serials"])
    else:
        cameras = list(args.cameras)

    override_path = Path(args.override).expanduser().resolve() if args.override else None
    cfg = _load_config(config_path, dex_ycb_dir, override_path=override_path)

    total = len(sessions) * len(cameras)
    print(f"[batch] {len(sessions)} sessions x {len(cameras)} cameras x source={args.source} "
          f"= {total} runs", flush=True)

    # detector 一次性构造跨所有 (session, cam) 复用 (HaMeR 加载贵).
    print(f"[batch] loading detector source={args.source} ...", flush=True)
    detector = _pick_detector(args.source, cfg)
    print(f"[batch] detector ready", flush=True)

    out_subdir = out_dir / "h5" / args.source
    out_subdir.mkdir(parents=True, exist_ok=True)
    gt_subdir = out_dir / "h5" / "gt"

    n_done, n_skip, n_err = 0, 0, 0
    t0 = time.time()
    for si, session_dir in enumerate(sessions):
        for ci, cam in enumerate(cameras):
            idx = si * len(cameras) + ci + 1
            out_path = out_subdir / f"{session_dir.name}_{cam}_{args.source}.h5"
            if args.skip_existing and out_path.exists():
                n_skip += 1
                continue
            try:
                run = run_one(session_dir, cam, args.source, cfg, detector=detector)
            except Exception as e:
                n_err += 1
                print(f"  [{idx}/{total}] {session_dir.name}/{cam} ERROR: {e!r}",
                      file=sys.stderr, flush=True)
                traceback.print_exc(file=sys.stderr)
                continue
            valid_n = int(run.valid.sum())
            elapsed = time.time() - t0
            eta = elapsed / max(n_done + 1, 1) * (total - idx)
            line = (f"  [{idx}/{total}] {session_dir.name}/{cam} "
                    f"valid={valid_n}/{len(run.valid)}")

            if args.source in ("mediapipe", "hamer"):
                gt_path = gt_subdir / f"{session_dir.name}_{cam}_gt.h5"
                if gt_path.exists():
                    gt_run = read_h5_as_run(gt_path)
                    pe, re_ = eval_run(run, gt_run)
                    run.pos_err_m = pe
                    run.rot_err_deg = re_
                    import numpy as np
                    line += (f"  pos_med={np.nanmedian(pe)*100:.2f}cm "
                             f"rot_med={np.nanmedian(re_):.1f}°")

            line += f"   [eta {eta/60:.0f}m]"
            print(line, flush=True)

            write_h5(out_path, run)
            n_done += 1

    elapsed = time.time() - t0
    print(f"[done] wrote {n_done}, skipped {n_skip}, errors {n_err}, "
          f"elapsed {elapsed/60:.1f}min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
