#!/bin/bash
#SBATCH --job-name=thera_pde_inf
#SBATCH --account=bcqs-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gpus-per-node=1

#SBATCH --time=2:00:00
#SBATCH --output=logs/thera_pde_inf_%j.out
#SBATCH --error=logs/thera_pde_inf_%j.err

# Create logs and results directories if they don't exist
mkdir -p logs
mkdir -p results/thera_pde

echo "Starting Thera PDE inference..."
echo "Testing on FEM solutions -> Analytical solutions"
echo "Input: 64×64 FEM solutions of ∇²u = f"
echo "Scales: 2x, 4x, 6x, 8x"
echo "k values: {1, 2, 3, 4, 5, 6} (all 36 combinations)"

# Load conda module if available
module load anaconda3_cpu 2>/dev/null || \
module load miniconda3 2>/dev/null || \
module load conda 2>/dev/null || \
echo "No conda module found, using system conda..."

# Initialize conda
eval "$(conda shell.bash hook)" 2>/dev/null || true

# Activate the LIIF environment
conda activate liif_env

# Verify environment is working
echo "Verifying environment..."
python -c "import torch, yaml, scipy, matplotlib; print('Environment check passed!')"

# Set CUDA device
export CUDA_VISIBLE_DEVICES=0

# Check if model path is provided as argument
if [ $# -eq 0 ]; then
    # Default to the best model from training
    MODEL_PATH="save/thera_pde_training_8x/epoch-best.pth"
    echo "No model path provided, using default: $MODEL_PATH"
else
    MODEL_PATH=$1
    echo "Using model: $MODEL_PATH"
fi

# Check if model exists
if [ ! -f "$MODEL_PATH" ]; then
    echo "Error: Model file not found at $MODEL_PATH"
    echo "Please provide a valid model path or wait for training to complete"
    exit 1
fi

echo "Running PDE super-resolution inference..."
echo "Testing all scale factors: 2x, 4x, 6x, 8x"
echo "Testing all k combinations: k1,k2 ∈ {1,2,3,4,5,6}"

# Run inference with all default parameters
python inference_thera_pde.py \
    --model "$MODEL_PATH" \
    --output_dir results/thera_pde \
    --scale_factors 2 4 6 8 \
    --k_values 1 2 3 4 5 6

echo ""
echo "Inference completed!"
echo "Results saved to: results/thera_pde/"
echo ""
echo "Generated files:"
echo "- pde_sr_results.txt: Summary of all metrics"
echo "- pde_sr_*x_k*_*.png: Visualization plots for sample cases" 