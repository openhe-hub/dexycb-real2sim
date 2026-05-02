#!/bin/bash
#SBATCH --partition=nvidia
#SBATCH --qos=nvidias
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --job-name=gd_sam2
#SBATCH --output=/scratch/zl6890/Workspace/zhewen/slurm_logs/%x_%j.out
#SBATCH --mail-user=zh3510@nyu.edu
#SBATCH --mail-type=END,FAIL

set -e
ROOT=/scratch/zl6890/Workspace/zhewen
SESSION="${SESSION:-20200709_141754}"
CAMERA="${CAMERA:-836212060125}"
PROMPT="${PROMPT:-objects on the table . manipulable items . tools and containers .}"

source /scratch/zl6890/miniconda/etc/profile.d/conda.sh
conda activate dexycb

cd $ROOT/dexycb_pipeline

echo "[$(date)] start session=$SESSION camera=$CAMERA on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

mkdir -p outputs/phase3/gd_sam2 outputs/phase3/eval_gd_sam2

echo
echo "================== run GD + SAM 2 =================="
python scratch/run_gd_sam2_seg.py \
    --session-dir $ROOT/dex-ycb-data/20200709-subject-01/$SESSION \
    --camera $CAMERA \
    --sam2-root $ROOT/sam2 \
    --out-dir outputs/phase3/gd_sam2/ \
    --gd-prompt "$PROMPT"

echo
echo "================== eval vs GT =================="
python scratch/eval_sam2_vs_gt.py \
    --session-dir $ROOT/dex-ycb-data/20200709-subject-01/$SESSION \
    --camera $CAMERA \
    --sam2-mask outputs/phase3/gd_sam2/${SESSION}_${CAMERA}_gd_sam2.npz \
    --depth-filter-mm 50 \
    | tee outputs/phase3/eval_gd_sam2/${SESSION}_${CAMERA}_eval.log

echo "[$(date)] done"
