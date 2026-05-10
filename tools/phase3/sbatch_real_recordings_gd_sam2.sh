#!/bin/bash
#SBATCH --partition=nvidia
#SBATCH --qos=nvidias
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --job-name=real_rec_gd_sam2
#SBATCH --output=/scratch/zl6890/Workspace/zhewen/slurm_logs/%x_%j.out
#SBATCH --mail-user=zh3510@nyu.edu
#SBATCH --mail-type=END,FAIL

set -euo pipefail

ROOT=/scratch/zl6890/Workspace/zhewen
REPO=$ROOT/dexycb_pipeline
SAM2_ROOT=$ROOT/sam2
INPUT_ROOT=$REPO/outputs/phase3/real_recordings_inputs
OUT_ROOT=$REPO/outputs/phase3/real_recordings_gd_sam2
CAMERA="${CAMERA:-925622071356}"
PROMPT="${PROMPT:-yellow glue stick . wooden cube . wooden block .}"

source /scratch/zl6890/miniconda/etc/profile.d/conda.sh
conda activate dexycb

cd "$REPO"
mkdir -p "$OUT_ROOT"

echo "[$(date)] start on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
echo "camera=$CAMERA"
echo "prompt=$PROMPT"

for REC in \
  recording_2026-05-04_12-12-47_full \
  recording_2026-05-04_12-35-30_full
do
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
