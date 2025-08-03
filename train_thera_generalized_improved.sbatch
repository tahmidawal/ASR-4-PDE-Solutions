#!/bin/bash
#SBATCH --job-name=thera_gen_improved
#SBATCH --account=bcqs-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1
#SBATCH --time=48:00:00
#SBATCH --output=logs/thera_gen_improved_%j.out
#SBATCH --error=logs/thera_gen_improved_%j.err

# Create logs directory if it doesn't exist
mkdir -p logs

echo "Starting IMPROVED Thera generalized training with:"
echo "- Early stopping (patience: 50 epochs)"
echo "- Only saving best and last checkpoints"
echo "- Plotting metrics after each epoch"
echo ""
echo "Dataset composition:"
echo "- 20% Single sine functions (k=1-8)"
echo "- 20% Non-diagonal sine pairs"
echo "- 20% Sine superpositions (2-4 components)"
echo "- 20% Step functions created from sine superpositions"
echo "- 20% GRFs created from sine superpositions"
echo ""
echo "Training parameters:"
echo "- Scale range: 1x to 8x"
echo "- Input size: 48x48"
echo "- Batch size: 16"
echo "- Total training samples: 2,500 unique patterns"
echo "- Total validation samples: 500 unique patterns"
echo "- Max epochs: 1000 (with early stopping)"
echo "- No repetition - each pattern seen once per epoch"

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
python -c "import torch, yaml, tensorboardX, imageio, matplotlib; print('Environment check passed!')"
echo "PyTorch CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"

# Set CUDA device
export CUDA_VISIBLE_DEVICES=0

# Set matplotlib backend to avoid display issues
export MPLBACKEND=Agg

# Run improved training script
echo "Starting training with improved features..."
python train_liif_improved_v2.py \
    --config configs/train-div2k/train_edsr-baseline-thera_generalized.yaml \
    --name thera_generalized_improved_v2 \
    --gpu 0

echo "Training completed!"