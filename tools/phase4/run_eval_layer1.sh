#!/usr/bin/env bash
# Layer 1 batch: 8 grasp session, refine + GT eval.
# 必须在 nyu-127-ts ~/zhewen/robo/dexycb_pipeline/ 下跑.

set -euo pipefail

SESSIONS=(
    "20200709-subject-01/20200709_142211"
    "20200709-subject-01/20200709_142853"
    "20200709-subject-01/20200709_144658"
    "20200709-subject-01/20200709_144929"
    "20200709-subject-01/20200709_145446"
    "20200709-subject-01/20200709_145915"
    "20200709-subject-01/20200709_153506"
    "20200709-subject-01/20200709_152332"
)
CAMERA=836212060125
DEX_YCB=~/zhewen/robo/dex-ycb-data
HAMER=~/zhewen/external/hamer
OUTDIR=outputs/phase4/eval_layer1
mkdir -p "$OUTDIR"
mkdir -p /tmp/h5_backup

for SESS in "${SESSIONS[@]}"; do
    BASE=$(basename "$SESS")
    H5_PATH="outputs/h5/hamer/${BASE}_${CAMERA}_hamer.h5"
    if [[ ! -f $H5_PATH ]]; then
        echo "[skip] $H5_PATH 不存在"
        continue
    fi
    BACKUP="/tmp/h5_backup/${BASE}_${CAMERA}_hamer.h5"
    if [[ ! -f $BACKUP ]]; then
        cp "$H5_PATH" "$BACKUP"
        echo "[backup] $BACKUP"
    fi
    cp "$BACKUP" "$H5_PATH"

    echo "==== refine $BASE ===="
    PYTHONPATH=. .venv/bin/python -m dexycb_pipeline.scripts.refine_hoi \
        --h5 "$H5_PATH" --session "$SESS" --camera "$CAMERA" \
        --dex-ycb-dir "$DEX_YCB" --hamer-root "$HAMER" \
        --hand-source h5-kpts --contact-pcd-source mesh --max-points 256 \
        --thr-close 0.020 --thr-refine-min 0.020 --thr-open 0.080 \
        --lambda-pen 0.0 --zero-noncontact-delta --device cpu \
        2>&1 | grep -E 'min_dist median|inside-mesh|contact frames|\|δt\|' | tail -4 \
        || true

    echo "==== eval $BASE ===="
    PYTHONPATH=. .venv/bin/python tools/phase4/eval_hoi_vs_gt.py \
        --h5 "$H5_PATH" --session "$SESS" --camera "$CAMERA" \
        --dex-ycb-dir "$DEX_YCB" \
        --out "$OUTDIR/eval_${BASE}.json"
    echo
done

echo "==== summary ===="
PYTHONPATH=. .venv/bin/python -c "
import json, glob
import numpy as np
files = sorted(glob.glob('$OUTDIR/eval_*.json'))
print(f'session              | T  | active | wrist Δ | thumb Δ | index Δ | 21-mean Δ | refine-active 21-mean Δ')
print('-' * 120)
agg = {'wrist': [], 'thumb_tip': [], 'index_tip': [], '21mean': [], 'active21': []}
for f in files:
    d = json.load(open(f))
    sess = d['session'].split('/')[-1]
    T = d['T']
    act = d['n_refine_active_frames']
    nk = d['named_keypoint_mm']
    wrist = nk['wrist']['delta']
    thumb = nk['thumb_tip']['delta']
    index = nk['index_tip']['delta']
    mean21 = d['mean_21kpt_mm']['delta']
    active = d['refine_active_frames_mm']
    active_d = active['delta'] if active else None
    agg['wrist'].append(wrist)
    agg['thumb_tip'].append(thumb)
    agg['index_tip'].append(index)
    agg['21mean'].append(mean21)
    if active_d is not None:
        agg['active21'].append(active_d)
    print(f'{sess:20s} | {T:3d} | {act:5d}  | {wrist:+7.2f} | {thumb:+7.2f} | {index:+7.2f} | {mean21:+9.2f} | '
          f'{active_d:+8.2f}' if active_d is not None else f'{sess:20s} | {T:3d} | {act:5d}  | {wrist:+7.2f} | {thumb:+7.2f} | {index:+7.2f} | {mean21:+9.2f} | n/a')
print('-' * 120)
print(f'{\"AVG\":20s} |     |        | '
      f'{np.mean(agg[\"wrist\"]):+7.2f} | {np.mean(agg[\"thumb_tip\"]):+7.2f} | '
      f'{np.mean(agg[\"index_tip\"]):+7.2f} | {np.mean(agg[\"21mean\"]):+9.2f} | '
      f'{np.mean(agg[\"active21\"]):+8.2f}' if agg['active21'] else 'n/a')
"
