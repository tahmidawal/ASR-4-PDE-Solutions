#!/bin/bash
#SBATCH --job-name=conv_global_mlp
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/conv_global_mlp_%j.out
#SBATCH --error=logs/conv_global_mlp_%j.err

# Create logs directory
mkdir -p logs

echo "=========================================="
echo "Simple PDE Super-Resolution Experiment"
echo "=========================================="
echo ""
echo "Model: Conv + Global Pooling + MLP"
echo "Architecture:"
echo "  - Encoder: 3 Conv layers + GlobalAvgPool"
echo "  - Decoder: 4-layer MLP"
echo "  - Input: (x, y, global_features, scale)"
echo "  - Output: field value"
echo ""
echo "Dataset: FEM-Analytic Paired (Poisson PDE)"
echo "  - Train: 2500 samples"
echo "  - Val: 500 samples"
echo "  - Function classes: 5 (balanced)"
echo "  - Scales: [2, 3, 4, 6, 8]"
echo ""
echo "Training Parameters:"
echo "  - Batch size: 16"
echo "  - Query points: 2304 per sample"
echo "  - Input crop: 48×48"
echo "  - Optimizer: Adam (lr=1e-4)"
echo "  - LR schedule: ReduceLROnPlateau"
echo "  - Early stopping: 50 epochs patience"
echo "  - Max epochs: 200"
echo ""
echo "Why this architecture:"
echo "  - PDEs are globally smooth (no local textures)"
echo "  - Global pooling captures overall field structure"
echo "  - Much simpler than EDSR (100K vs 1.5M params)"
echo "  - Coordinates do heavy lifting for spatial info"
echo "=========================================="
echo ""

# Load CUDA module
echo "Loading CUDA module..."
module load cuda/12.2

# Activate virtual environment
echo "Activating virtual environment..."
source /cluster/home/tawal01/ASR/venv/bin/activate

# Verify environment
echo "Verifying environment..."
python -c "import torch, yaml, tensorboardX, matplotlib; print('✓ Environment check passed')"
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
if python -c "import torch; print(torch.cuda.is_available())" | grep -q "True"; then
    echo "CUDA device: $(python -c 'import torch; print(torch.cuda.get_device_name(0))')"
fi

# Set environment
export CUDA_VISIBLE_DEVICES=0
export MPLBACKEND=Agg

# Remove existing save directory
echo ""
echo "Removing existing save directory if it exists..."
rm -rf ./save/conv_global_mlp

# Run training
echo ""
echo "Starting training..."
echo "=========================================="
python train.py \
    --config configs/conv_global_mlp.yaml \
    --name conv_global_mlp \
    --gpu 0

echo ""
echo "=========================================="
echo "Training completed!"
echo "Results saved in: ./save/conv_global_mlp/"
echo "=========================================="
