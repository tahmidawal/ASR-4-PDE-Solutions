#!/bin/bash
#SBATCH --job-name=unet_fullres_noResidual
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --output=logs/train_unet_fullres_noResidual_%j.out
#SBATCH --error=logs/train_unet_fullres_noResidual_%j.err

# Load required modules
module purge
module load python/3.10.4
module load cuda/11.7

# Activate virtual environment if exists
if [ -d "venv" ]; then
    source venv/bin/activate
elif [ -d "../venv" ]; then
    source ../venv/bin/activate
fi

# Set PYTHONPATH to include current directory
export PYTHONPATH="${PWD}:${PYTHONPATH}"

# Run training with the corrected config (no residual learning)
python train.py --config configs/unet_fullres_noResidual.yaml \
               --name unet_fullres_noResidual \
               --gpu 0