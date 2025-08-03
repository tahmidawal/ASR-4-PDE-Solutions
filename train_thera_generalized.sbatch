#!/bin/bash
#SBATCH --job-name=thera_generalized
#SBATCH --account=bcqs-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1
#SBATCH --time=48:00:00
#SBATCH --output=logs/thera_generalized_%j.out
#SBATCH --error=logs/thera_generalized_%j.err

# Create logs directory if it doesn't exist
mkdir -p logs

echo "Starting Thera GENERALIZED training with diverse mathematical functions:"
echo "- 15% Single sine functions (k=1-8)"
echo "- 15% Non-diagonal sine pairs"
echo "- 20% Sine superpositions (2-4 components)"
echo "- 20% Gaussian Random Fields"
echo "- 15% Polynomial surfaces"
echo "- 10% Heat/Wave equation solutions"
echo "- 5% Smoothed discontinuous functions"
echo ""
echo "Training parameters:"
echo "- Scale range: 1x to 8x"
echo "- Input size: 48x48"
echo "- Batch size: 32"
echo "- Total training samples: 50,000"
echo "- Epochs: 1000"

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

# Verify environment is working
echo "Verifying environment..."
python -c "import torch, yaml, tensorboardX, imageio; print('Environment check passed!')"
echo "PyTorch CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"

# Set CUDA device
export CUDA_VISIBLE_DEVICES=0

# Run training
echo "Starting training..."
python train_liif.py \
    --config configs/train-div2k/train_edsr-baseline-thera_generalized.yaml \
    --name thera_generalized_8x \
    --gpu 0

echo "Training completed!"