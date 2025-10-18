#!/bin/bash
#SBATCH --job-name=conv_mlp_fourier_lr92
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/conv_mlp_fourier_lr92_%j.out
#SBATCH --error=logs/conv_mlp_fourier_lr92_%j.err

mkdir -p logs

module load cuda/12.2 || true
source /cluster/home/tawal01/ASR/venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
export MPLBACKEND=Agg

cd /cluster/home/tawal01/ASR/2025-10-10-ASR

# Remove existing save dir to avoid mixing
rm -rf ./save/conv_global_mlp_fourier_lr92

python train.py \
  --config configs/conv_global_mlp_fourier_lr92.yaml \
  --name conv_global_mlp_fourier_lr92 \
  --gpu 0


