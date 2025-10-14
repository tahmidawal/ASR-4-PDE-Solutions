#!/bin/bash
#SBATCH --job-name=infer_conv_fourier
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --mem=16G
#SBATCH --output=logs/inference_conv_global_mlp_fourier_%j.out
#SBATCH --error=logs/inference_conv_global_mlp_fourier_%j.err

# Load required modules
module load cuda/12.2

# Activate virtual environment
source /cluster/home/tawal01/ASR/venv/bin/activate

# Set environment variables
export CUDA_VISIBLE_DEVICES=0
export MPLBACKEND=Agg

# Navigate to project directory
cd /cluster/home/tawal01/ASR/2025-10-10-ASR

# Run inference
python inference.py \
  --checkpoint save/conv_global_mlp_fourier/epoch-best.pth \
  --data-root data/fem_sr_analytic_paired/val \
  --sample-ids 0 1 2 3 4 5 6 7 8 9 \
  --output-dir results/inference/conv_global_mlp_fourier \
  --device cuda

echo "Inference completed. Results saved to results/inference/conv_global_mlp_fourier/"
