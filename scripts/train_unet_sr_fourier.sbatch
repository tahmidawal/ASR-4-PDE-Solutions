#!/bin/bash
#SBATCH --job-name=unet_sr_fourier
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=logs/unet_sr_fourier_%j.out
#SBATCH --error=logs/unet_sr_fourier_%j.err

# Create logs directory
mkdir -p logs

# Load CUDA module
module load cuda/12.2 || true

# Activate virtual environment
source /cluster/home/tawal01/ASR/venv/bin/activate

# Set environment variables
export CUDA_VISIBLE_DEVICES=0
export MPLBACKEND=Agg

# Change to project directory
cd /cluster/home/tawal01/ASR/2025-10-10-ASR

# Clean up previous run (optional - comment out if you want to resume)
# rm -rf ./save/unet_sr_fourier

# Run training
python train.py \
  --config configs/unet_sr_fourier.yaml \
  --name unet_sr_fourier \
  --gpu 0

# Print completion message
echo "Training completed at $(date)"
echo "Results saved in ./save/unet_sr_fourier/"