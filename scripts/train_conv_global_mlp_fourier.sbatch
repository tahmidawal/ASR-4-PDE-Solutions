#!/bin/bash
#SBATCH --job-name=conv_mlp_fourier
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/conv_mlp_fourier_%j.out
#SBATCH --error=logs/conv_mlp_fourier_%j.err

mkdir -p logs

echo "=========================================="
echo "Simple PDE SR with Fourier Features"
echo "=========================================="
echo ""
echo "Model: Conv + Global Pooling + MLP + Fourier Features"
echo "Architecture:"
echo "  - Encoder: 3 Conv layers + GlobalAvgPool"
echo "  - Coordinate encoding: Fourier features (10 frequencies)"
echo "  - Decoder: 4-layer MLP"
echo "  - Input: (fourier_x, fourier_y, global_features, scale)"
echo ""
echo "Fourier Features:"
echo "  - Frequencies: [π, 2π, 4π, ..., 512π]"
echo "  - For each coord: sin(x*freq), cos(x*freq)"
echo "  - Total: 2×2×10 = 40 Fourier dims"
echo ""
echo "Hypothesis:"
echo "  Since PDEs are compositions of sinusoidal modes,"
echo "  Fourier features should directly capture the"
echo "  spectral content of the solution."
echo "=========================================="
echo ""

module load cuda/12.2
source /cluster/home/tawal01/ASR/venv/bin/activate

echo "Environment verified ✓"
export CUDA_VISIBLE_DEVICES=0
export MPLBACKEND=Agg

rm -rf ./save/conv_global_mlp_fourier

echo ""
echo "Starting training..."
python train.py \
    --config configs/conv_global_mlp_fourier.yaml \
    --name conv_global_mlp_fourier \
    --gpu 0

echo ""
echo "Training completed!"
