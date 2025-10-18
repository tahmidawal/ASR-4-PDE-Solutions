#!/bin/bash
#SBATCH --job-name=poisson_unet_asr
#SBATCH --output=logs/poisson_unet_%j.out
#SBATCH --error=logs/poisson_unet_%j.err
#SBATCH --time=8:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

# Load modules
module load python/3.10

# Activate virtual environment
source /cluster/home/tawal01/ASR/venv/bin/activate

# Change to working directory
cd /cluster/home/tawal01/ASR/2025-10-10-ASR

echo "=========================================="
echo "POISSON U-NET FOR ASR SUPER-RESOLUTION"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Start time: $(date)"
echo "=========================================="
echo ""
echo "This model achieved 3e-9 MSE on 2D Poisson equations"
echo "Now applying it to PDE super-resolution..."
echo ""
echo "Architecture details:"
echo "  - Base channels: 32"
echo "  - Levels: 4"
echo "  - Same as successful Poisson solver"
echo ""
echo "=========================================="

# Train the model
python train.py \
    --config configs/poisson_unet.yaml \
    --name poisson_unet \
    --gpu 0

echo "=========================================="
echo "Training completed at $(date)"
echo "Results saved to: save/poisson_unet/"
echo "=========================================="