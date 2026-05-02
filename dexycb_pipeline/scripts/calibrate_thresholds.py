"""聚合多个 GT H5 的 pinch_ratio, 找双峰之间的 valley → calibrated.yaml.

Usage:
  cd ~/zhewen/robo/dexycb_pipeline
  .venv/bin/python -m dexycb_pipeline.scripts.calibrate_thresholds \\
      --inputs 'outputs/*_gt.h5' \\
      --output configs/calibrated.yaml \\
      --plot outputs/threshold_histogram.png
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import h5py
import numpy as np
import yaml


def _gather_ratios(paths: List[Path]) -> Tuple[np.ndarray, int]:
    arrays = []
    n_files = 0
    for p in paths:
        with h5py.File(p, "r") as f:
            r = f["handpose/pinch_ratio"][...]
            v = f["timesteps/valid"][...]
        arrays.append(r[v])
        n_files += 1
    return (np.concatenate(arrays) if arrays else np.array([])), n_files


def _find_valley(ratios: np.ndarray, nbins: int = 50) -> Tuple[float, float]:
    """直方图找两峰之间最低点; 返回 (threshold_close, threshold_open).

    策略:
      1. 全局最大 = 主峰 1
      2. 排除其 ±20% bin 范围, 剩余范围最大 = 主峰 2
      3. 两峰之间最低点 = valley
      4. threshold_close = valley - 0.5,  threshold_open = valley + 0.5
         (deadband 1.0 防 ratio 噪声边缘抖动)
    """
    finite = ratios[np.isfinite(ratios)]
    if len(finite) < 10:
        raise ValueError(f"too few valid ratios: {len(finite)}")

    counts, edges = np.histogram(finite, bins=nbins)
    centers = 0.5 * (edges[:-1] + edges[1:])

    i_peak1 = int(np.argmax(counts))
    suppress = nbins // 5
    mask = np.ones_like(counts, dtype=bool)
    mask[max(0, i_peak1 - suppress):i_peak1 + suppress + 1] = False
    if not mask.any():
        raise ValueError("无法找第二个峰 (suppression 把整段抹掉)")
    i_peak2 = int(np.argmax(counts * mask))

    if i_peak1 > i_peak2:
        i_peak1, i_peak2 = i_peak2, i_peak1

    if i_peak2 - i_peak1 < 2:
        raise ValueError(f"两峰太近 (i={i_peak1}/{i_peak2}); 数据可能不双峰")

    between = counts[i_peak1:i_peak2 + 1]
    valley_offset = int(np.argmin(between))
    valley = float(centers[i_peak1 + valley_offset])
    return valley - 0.5, valley + 0.5


def _expand_glob(patterns: List[str]) -> List[Path]:
    """支持 shell 没展开的 glob (单引号包裹时)."""
    out = []
    for pattern in patterns:
        if any(c in pattern for c in "*?["):
            matched = sorted(Path().glob(pattern))
            out.extend(matched)
        else:
            p = Path(pattern)
            if p.exists():
                out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True,
                    help="GT H5 路径; 支持 glob (用单引号让本脚本展开)")
    ap.add_argument("--output", default="configs/calibrated.yaml")
    ap.add_argument("--plot", default=None,
                    help="可选: 保存直方图 PNG")
    ap.add_argument("--nbins", type=int, default=50)
    args = ap.parse_args()

    paths = _expand_glob(args.inputs)
    if not paths:
        raise SystemExit("no input H5 files matched")
    paths = [p for p in paths if p.suffix == ".h5"]

    ratios, n_files = _gather_ratios(paths)
    print(f"[calibrate] {len(ratios)} valid ratios from {n_files} H5 files")
    print(f"  range=[{ratios.min():.3f}, {ratios.max():.3f}], "
          f"median={np.median(ratios):.3f}, std={ratios.std():.3f}")

    thr_close, thr_open = _find_valley(ratios, args.nbins)
    mid = 0.5 * (thr_close + thr_open)
    print(f"  threshold_closed={thr_close:.3f}, threshold_open={thr_open:.3f}, mid={mid:.3f}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_dict = {
        "gripper": {
            "threshold_open": float(thr_open),
            "threshold_closed": float(thr_close),
        },
        "smoothing": {
            "enabled": True,
        },
        "_meta": {
            "n_files": int(n_files),
            "n_frames": int(len(ratios)),
            "ratio_min": float(ratios.min()),
            "ratio_max": float(ratios.max()),
            "ratio_median": float(np.median(ratios)),
            "ratio_std": float(ratios.std()),
        },
    }
    out_path.write_text(yaml.safe_dump(out_dict, default_flow_style=False, sort_keys=False))
    print(f"[done] wrote {out_path}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.hist(ratios, bins=args.nbins, color="steelblue",
                edgecolor="black", alpha=0.7)
        ax.axvline(thr_close, color="red", linestyle="--",
                   label=f"closed={thr_close:.2f}")
        ax.axvline(thr_open, color="green", linestyle="--",
                   label=f"open={thr_open:.2f}")
        ax.axvline(mid, color="black", linestyle=":", alpha=0.6,
                   label=f"mid={mid:.2f}")
        ax.set_xlabel("pinch_ratio")
        ax.set_ylabel("count")
        ax.set_title(f"pinch_ratio histogram ({n_files} files, {len(ratios)} valid frames)")
        ax.legend()
        plt.tight_layout()
        plt.savefig(args.plot, dpi=110)
        plt.close()
        print(f"  wrote {args.plot}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
