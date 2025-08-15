#!/bin/bash
#SBATCH --job-name=test_generalization_bilinear
#SBATCH --account=bcqs-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/test_generalization_bilinear_%j.out
#SBATCH --error=logs/test_generalization_bilinear_%j.err

# Create logs directory if it doesn't exist
mkdir -p logs

echo "Starting generalization test (bilinear residual)..."
echo "Testing current model on diverse mathematical functions"

# Load CUDA and conda modules
module load cuda/11.7.0 2>/dev/null || \
module load cuda/11.6.1 2>/dev/null || \
module load cuda 2>/dev/null || \
echo "Warning: No CUDA module loaded..."

# Load conda module if available
module load anaconda3_cpu 2>/dev/null || \
module load miniconda3 2>/dev/null || \
module load conda 2>/dev/null || \
echo "No conda module found, using system conda..."

# Initialize conda for bash
eval "$(conda shell.bash hook)" 2>/dev/null || true

# Activate the LIIF environment
echo "Activating conda environment: liif_env"
conda activate liif_env

# Verify environment
echo "Verifying environment..."
python -c "import torch; print(f'PyTorch CUDA available: {torch.cuda.is_available()}')"

# Set CUDA device
export CUDA_VISIBLE_DEVICES=0

# Run generalization test (output will be in results/{timestamp}/)
python test_generalization_npy_bilinear.py \
    --model /u/tawal/ASR4PDE_0814/save/edsr_inr_fem_paired_bilinear_2500/epoch-best.pth \
    --scale_factors 2 4 6 8 \
    --output_dir results/slurm_${SLURM_JOB_ID}

echo "Generalization test completed!"