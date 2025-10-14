#!/bin/bash
#SBATCH --job-name=gen_fem_data
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/gen_fem_data_%j.out
#SBATCH --error=logs/gen_fem_data_%j.err

# Create logs directory if it doesn't exist
mkdir -p logs

echo "Starting FEM SR dataset generation..."
echo "=================================="
echo ""
echo "Dataset specifications:"
echo "- Training samples: 2500"
echo "- Validation samples: 500"
echo "- HR resolution: 384x384"
echo "- Scales: 2x, 3x, 4x, 6x, 8x"
echo "- LR method: FEM solution (with discretization error)"
echo "- HR method: Analytical solution (ground truth)"
echo "- Normalization: [-1, 1]"
echo ""
echo "Output directory: data/fem_sr_analytic_paired/"
echo ""

# Activate virtual environment
echo "Activating virtual environment..."
source /cluster/home/tawal01/ASR/venv/bin/activate

# Verify environment
echo "Verifying environment..."
python -c "import numpy, scipy.sparse; print('Environment check passed!')"

# Set matplotlib backend to avoid display issues
export MPLBACKEND=Agg

# Create output directory
DATA_ROOT=/cluster/home/tawal01/ASR/2025-10-10-ASR/data/fem_sr_analytic_paired
mkdir -p $DATA_ROOT

# Generate the dataset
echo "Generating FEM SR dataset..."
echo "This will take approximately 10-20 minutes..."
echo ""

python data_generation/generate_fem_sr_data.py \
    --out-root $DATA_ROOT \
    --num-train 2500 \
    --num-val 500 \
    --hr-size 384 \
    --scales 2 3 4 6 8 \
    --seed 1234 \
    --normalize-m11

echo ""
echo "=================================="
echo "Data generation completed!"
echo ""
echo "Generated files:"
ls -lh $DATA_ROOT/train/ | head -5
echo "..."
echo ""
echo "Training samples: $(ls $DATA_ROOT/train/lr/*.npy 2>/dev/null | wc -l)"
echo "Validation samples: $(ls $DATA_ROOT/val/lr/*.npy 2>/dev/null | wc -l)"
echo ""
echo "Dataset ready for training!"

