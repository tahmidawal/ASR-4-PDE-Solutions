#!/bin/bash
#SBATCH --job-name=liif_attention_pde
#SBATCH --account=bcqs-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus-per-node=1

#SBATCH --time=24:00:00
#SBATCH --output=logs/liif_attention_pde_%j.out
#SBATCH --error=logs/liif_attention_pde_%j.err

# Create logs directory if it doesn't exist
mkdir -p logs

echo "Starting LIIF-Attention training on PDE solutions:"
echo "- Input: 64x64 FEM solutions of ∇²u = f (positive Laplacian)"
echo "- Source: High-resolution source term f(x,y) for cross-attention"
echo "- Target: Analytical solutions at various resolutions"
echo "- k values: {1, 2, 3, 4, 5, 6} (all 36 combinations)"
echo "- Scale range: 1x to 8x"
echo "- Normalization: Both FEM and analytical normalized to [-1, 1]"
echo "- Architecture: EDSR encoder + Cross-attention with source term + LIIF decoder"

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

# Verify environment is working
echo "Verifying environment..."
python -c "import torch, yaml, tensorboardX, imageio, scipy; print('Environment check passed!')"
echo "PyTorch CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"

# Set CUDA device
export CUDA_VISIBLE_DEVICES=0

# Run training
echo "Starting training..."
python train_liif_attention.py \
    --config configs/train-div2k/train_edsr-baseline-liif-attention_pde.yaml \
    --name liif_attention_pde_higher_source_res \
    --gpu 0

echo "Training completed!" 