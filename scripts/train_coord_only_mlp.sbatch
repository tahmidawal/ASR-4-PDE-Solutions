#!/bin/bash
#SBATCH --job-name=coord_only_mlp
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/coord_only_mlp_%j.out
#SBATCH --error=logs/coord_only_mlp_%j.err

mkdir -p logs

echo "=========================================="
echo "EXTREME BASELINE: Coordinate-Only MLP"
echo "=========================================="
echo ""
echo "Model: MLP only (NO encoder)"
echo "Architecture:"
echo "  - NO image encoder"
echo "  - 4-layer MLP"
echo "  - Input: (x, y, scale) ONLY"
echo "  - Output: field value"
echo ""
echo "Hypothesis:"
echo "  Can the network learn the PDE function space"
echo "  PURELY from coordinates, without looking at LR?"
echo ""
echo "If this works:"
echo "  → Problem is with encoder (EDSR too complex)"
echo "  → PDEs are coordinate-dominated"
echo ""
echo "If this fails:"
echo "  → LR image contains essential information"
echo "  → Need better encoder design"
echo "=========================================="
echo ""

module load cuda/12.2
source /cluster/home/tawal01/ASR/venv/bin/activate

export CUDA_VISIBLE_DEVICES=0
export MPLBACKEND=Agg

rm -rf ./save/coord_only_mlp

echo "Starting training..."
python train.py \
    --config configs/coord_only_mlp.yaml \
    --name coord_only_mlp \
    --gpu 0

echo ""
echo "Training completed!"
