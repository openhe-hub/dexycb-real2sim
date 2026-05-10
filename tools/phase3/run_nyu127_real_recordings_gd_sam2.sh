#!/bin/bash
set -euo pipefail

REPO="${REPO:-$HOME/zhewen/robo/dexycb_pipeline}"
SAM2_ROOT="${SAM2_ROOT:-$HOME/zhewen/sam2}"
INPUT_ROOT="${INPUT_ROOT:-$REPO/outputs/phase3/real_recordings_inputs}"
OUT_ROOT="${OUT_ROOT:-$REPO/outputs/phase3/real_recordings_gd_sam2}"
CAMERA="${CAMERA:-925622071356}"
PROMPT="${PROMPT:-yellow glue stick . wooden cube . wooden block .}"
REC_LIST="${REC_LIST:-recording_2026-05-04_12-12-47_full recording_2026-05-04_12-35-30_full}"

cd "$REPO"
source .venv/bin/activate
export PYTHONPATH="$REPO:$SAM2_ROOT${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$OUT_ROOT"

echo "[$(date)] start on $(hostname)"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
fi
echo "camera=$CAMERA"
echo "prompt=$PROMPT"
echo "sam2_root=$SAM2_ROOT"

for REC in $REC_LIST; do
  echo
  echo "==================== $REC ===================="
  python tools/phase3/run_real_recording_gd_sam2.py \
    --recording-dir "$INPUT_ROOT/$REC" \
    --camera "$CAMERA" \
    --sam2-root "$SAM2_ROOT" \
    --out-dir "$OUT_ROOT/${REC}_cam_${CAMERA}" \
    --prompt "$PROMPT" \
    --detect-frame 0 \
    --gd-box-threshold 0.18 \
    --gd-text-threshold 0.18 \
    --min-area 400 \
    --max-area 120000
done

echo "[$(date)] done"
