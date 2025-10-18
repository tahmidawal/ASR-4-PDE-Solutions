#!/bin/bash
#SBATCH --job-name=gen_data_fixed_lr
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/gen_data_fixed_lr_%j.out
#SBATCH --error=logs/gen_data_fixed_lr_%j.err

# Create logs directory if it doesn't exist
mkdir -p logs

echo "Generating FEM SR dataset with FIXED LR size (48) and multi-scale HR"
echo "==================================================================="
echo ""
echo "Specs:"
echo "- Train: 2500, Val: 500"
echo "- Fixed LR: 48x48 (FEM)"
echo "- Scales: 2x, 4x, 6x, 8x → HR: 96, 192, 288, 384"
echo "- HR method (train/val): analytic"
echo "- Test (500 samples): analytic + FEM HR at all resolutions"
echo "- Normalization: [-1, 1] using analytic HR reference"
echo ""

# Activate virtual environment
echo "Activating virtual environment..."
source /cluster/home/tawal01/ASR/venv/bin/activate

# Verify environment
echo "Verifying environment..."
python -c "import numpy, scipy.sparse; print('Environment check passed!')"

# Set matplotlib backend to avoid display issues
export MPLBACKEND=Agg

# Repo root
cd /cluster/home/tawal01/ASR/2025-10-10-ASR
# Ensure Python can import local packages
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

# Output root
DATA_ROOT=/cluster/home/tawal01/ASR/2025-10-10-ASR/data/fem_sr_analytic_paired
mkdir -p $DATA_ROOT

echo "Generating train/val with fixed LR=48 (scales: 2 4 6 8)"
python -m data_generation.generate_fem_sr_data \
    --out-root $DATA_ROOT \
    --num-train 2500 \
    --num-val 500 \
    --scales 2 4 6 8 \
    --lr-size-fixed 48 \
    --seed 1234 \
    --normalize-m11

echo "Generating test split: 500 samples with analytic+FEM HR at each resolution"
python -m data_generation.generate_fem_sr_data \
    --out-root $DATA_ROOT \
    --num-train 0 \
    --num-val 0 \
    --scales 2 4 6 8 \
    --lr-size-fixed 48 \
    --num-test 500 \
    --seed 1236 \
    --normalize-m11

echo ""
echo "=================================================="
echo "Data generation for fixed LR completed successfully"
echo "Train LR count: $(ls $DATA_ROOT/train/lr/*.npy 2>/dev/null | wc -l)"
echo "Val LR count:   $(ls $DATA_ROOT/val/lr/*.npy 2>/dev/null | wc -l)"
echo "Test LR48 count: $(ls $DATA_ROOT/test/lr48/*.npy 2>/dev/null | wc -l)"
echo "=================================================="


