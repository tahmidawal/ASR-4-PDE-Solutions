#!/bin/bash
#SBATCH --job-name=gen_data_fixed_lr
#SBATCH --output=logs/gen_data_fixed_lr_%j.out
#SBATCH --error=logs/gen_data_fixed_lr_%j.err
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00

set -euo pipefail

cd /cluster/home/tawal01/ASR/2025-10-10-ASR

module purge || true

# Ensure logs directory exists
mkdir -p logs

PYBIN=$(which python)
echo "Using python at: ${PYBIN}"
python --version

OUT_ROOT=/cluster/home/tawal01/ASR/2025-10-10-ASR/data/fem_sr_analytic_paired

echo "Generating train/val with fixed LR=48 (scales 2 4 6 8)"
python data_generation/generate_fem_sr_data.py \
  --out-root ${OUT_ROOT} \
  --num-train 2500 \
  --num-val 500 \
  --scales 2 4 6 8 \
  --lr-size-fixed 48 \
  --normalize-m11

echo "Generating test split (500 samples) with analytic+FEM HR at each resolution"
python data_generation/generate_fem_sr_data.py \
  --out-root ${OUT_ROOT} \
  --num-train 0 \
  --num-val 0 \
  --scales 2 4 6 8 \
  --lr-size-fixed 48 \
  --num-test 500 \
  --normalize-m11

echo "Done."


