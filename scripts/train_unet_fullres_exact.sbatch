#!/bin/bash
#SBATCH --job-name=unet_fullres_exact
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=logs/unet_fullres_exact_%j.out
#SBATCH --error=logs/unet_fullres_exact_%j.err

# This trains the exact 2D port of the successful 1D U-Net
# that achieved 10^-9 MSE accuracy

# Create logs directory
mkdir -p logs

# Load CUDA module
module load cuda/12.2 || true

# Activate virtual environment
source /cluster/home/tawal01/ASR/venv/bin/activate

# Set environment variables
export CUDA_VISIBLE_DEVICES=0
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

# Change to project directory
cd /cluster/home/tawal01/ASR/2025-10-10-ASR

# Print start time
echo "Starting training at $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"

# Run training
python train.py \
  --config configs/unet_fullres_exact.yaml \
  --name unet_fullres_exact \
  --gpu 0

# Print completion
echo "Training completed at $(date)"
echo "Results saved in ./save/unet_fullres_exact/"

# Print final metrics if available
if [ -f "./save/unet_fullres_exact/metrics.json" ]; then
    echo "Final metrics:"
    tail -20 ./save/unet_fullres_exact/metrics.json
fi