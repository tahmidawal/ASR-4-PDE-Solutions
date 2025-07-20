#!/bin/bash
#SBATCH --job-name=inference_liif_diverse_deeper
#SBATCH --account=bcqs-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gpus-per-node=1

#SBATCH --time=02:00:00
#SBATCH --output=logs/inference_liif_diverse_deeper_%j.out
#SBATCH --error=logs/inference_liif_diverse_deeper_%j.err

# Create logs directory if it doesn't exist
mkdir -p logs

echo "Starting LIIF-Attention inference on PDE solutions - DIVERSE DEEPER MODEL"
echo "Model: 16 ResBlocks, 256 features, 2 attention layers"
echo "Training: 20K diverse samples (sin, cos, mixed, superposition)"
echo "Testing: All k combinations and comparison with bicubic upsampling"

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

# Set CUDA device
export CUDA_VISIBLE_DEVICES=0

# Set model path - from diverse deeper training
MODEL_PATH="./save/liif_attention_pde_diverse/epoch-best.pth"

# Run inference with all k combinations
echo "Running inference with all k combinations..."
python inference_liif_attention_pde_diverse_deeper.py \
    --model $MODEL_PATH \
    --k_combinations 1 2 3 4 5 6 \
    --scales 1 2 3 4 5 6 7 8 \
    --output_dir ./results/liif_attention_pde_diverse_deeper

echo "Inference completed!"
echo "Results saved to ./results/liif_attention_pde_diverse_deeper/"
echo "Check mse_vs_scale_comparison.png for performance comparison"
echo "Check loss_ratio_comparison.png for loss ratios between scales" 