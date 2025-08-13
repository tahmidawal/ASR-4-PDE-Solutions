#!/bin/bash
#SBATCH --job-name=visualize_training_samples
#SBATCH --account=bcqs-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --gpus-per-node=1
#SBATCH --time=12:00:00
#SBATCH --output=logs/visualize_training_samples_%j.out
#SBATCH --error=logs/visualize_training_samples_%j.err

# Create logs directory if it doesn't exist
mkdir -p logs

echo "Starting visualization of training samples..."
echo ""
echo "Training configuration:"
echo "- Model: LIIF with Thera neural heat fields"
echo "- Adaptive learning rate based on validation loss"
echo "- ReduceLROnPlateau scheduler (factor=0.5, patience=20)"
echo "- Early stopping (patience: 100 epochs)"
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
echo "- Training samples: 2500 unique patterns"
echo "- Validation samples: 500 unique patterns"
echo "- Batch size: 16"
echo "- Initial learning rate: 1e-4"
echo "- Min learning rate: 1e-7"
echo ""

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
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"

# Set CUDA device
export CUDA_VISIBLE_DEVICES=0

# Run visualization script
echo ""
echo "Starting visualization..."
python visualize_training_samples.py \
    --num-samples 100 \
    --out-root /u/tawal/ASR4PDE_0812/data/visualizations \
    --paired-root /u/tawal/ASR4PDE_0812/data/fem_sr_analytic_paired/train | cat

echo "Visualization completed!"