#!/bin/bash
#SBATCH --partition=nvidia
#SBATCH --qos=nvidias
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=sam2_smoke
#SBATCH --output=/scratch/zl6890/Workspace/zhewen/slurm_logs/%x_%j.out
#SBATCH --mail-user=zh3510@nyu.edu
#SBATCH --mail-type=END,FAIL

set -e
ROOT=/scratch/zl6890/Workspace/zhewen
SESSION="${SESSION:-20200709_141754}"
CAMERA="${CAMERA:-836212060125}"

source /scratch/zl6890/miniconda/etc/profile.d/conda.sh
conda activate dexycb

cd $ROOT/dexycb_pipeline

echo "[$(date)] start session=$SESSION camera=$CAMERA on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

mkdir -p outputs/phase3/sam2 outputs/phase3/eval_sam2

echo
echo "================== run sam2 =================="
python scratch/run_sam2_seg.py \
    --session-dir $ROOT/dex-ycb-data/20200709-subject-01/$SESSION \
    --camera $CAMERA \
    --sam2-root $ROOT/sam2 \
    --out-dir outputs/phase3/sam2/

echo
echo "================ eval vs GT =================="
python scratch/eval_sam2_vs_gt.py \
    --session-dir $ROOT/dex-ycb-data/20200709-subject-01/$SESSION \
    --camera $CAMERA \
    --sam2-mask outputs/phase3/sam2/${SESSION}_${CAMERA}_sam2.npz \
    | tee outputs/phase3/eval_sam2/${SESSION}_${CAMERA}_eval.log

echo "[$(date)] done"
