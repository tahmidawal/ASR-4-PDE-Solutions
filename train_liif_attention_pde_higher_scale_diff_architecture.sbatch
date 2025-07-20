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
#SBATCH --output=logs/liif_attention_pde_diverse_%j.out
#SBATCH --error=logs/liif_attention_pde_diverse_%j.err

# Create logs directory if it doesn't exist
mkdir -p logs

echo "Starting LIIF-Attention training on DIVERSE PDE solutions:"
echo "- Input: 64x64 FEM solutions of ∇²u = f (positive Laplacian)"
echo "- Source functions: sin, cos, mixed (sin/cos), superposition"
echo "- k values: {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}"
echo "- Scale range: 1x to 12x for better generalization"
echo "- Boundary conditions: Dirichlet (zero boundary)"
echo "- Training samples: 20,000 diverse functions"
echo "- Model: EDSR-baseline (1M parameters, default config) + 1 attention layer"
echo "- Added noise: 1% for robustness"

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
python train_liif_attention_higher_scale_diff_architecture.py \
    --config configs/train-div2k/train_edsr-baseline-liif-attention_pde_diverse_1M.yaml \
    --name liif_attention_pde_diverse_1M \
    --gpu 0

echo "Training completed!" 