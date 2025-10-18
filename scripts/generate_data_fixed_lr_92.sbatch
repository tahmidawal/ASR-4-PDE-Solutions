#!/bin/bash
#SBATCH --job-name=gen_data_fixed_lr92
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=logs/gen_data_fixed_lr92_%j.out
#SBATCH --error=logs/gen_data_fixed_lr92_%j.err

# Create logs directory if it doesn't exist
mkdir -p logs

echo "Generating FEM SR dataset with FIXED LR size (92) and multi-scale HR"

# Activate virtual environment
source /cluster/home/tawal01/ASR/venv/bin/activate
export MPLBACKEND=Agg

# Repo root
cd /cluster/home/tawal01/ASR/2025-10-10-ASR
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

DATA_ROOT=/cluster/home/tawal01/ASR/2025-10-10-ASR/data/fem_sr_analytic_paired_lr92
mkdir -p $DATA_ROOT

# Train/Val with LR=92
python -m data_generation.generate_fem_sr_data \
    --out-root $DATA_ROOT \
    --num-train 2500 \
    --num-val 500 \
    --scales 2 4 6 8 \
    --lr-size-fixed 92 \
    --seed 2234 \
    --normalize-m11

# Test split 500 with analytic+FEM HR at each resolution (including scale 1)
python -m data_generation.generate_fem_sr_data \
    --out-root $DATA_ROOT \
    --num-train 0 \
    --num-val 0 \
    --scales 2 4 6 8 \
    --lr-size-fixed 92 \
    --num-test 500 \
    --seed 2236 \
    --normalize-m11

echo "Done gen with LR=92 -> Data at $DATA_ROOT"


