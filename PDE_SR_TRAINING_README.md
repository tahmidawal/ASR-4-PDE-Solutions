# PDE Super-Resolution Training Setup

This document describes the setup for training LIIF models to perform super-resolution on PDE solutions.

## Overview

The training pipeline uses:
- **Low-Resolution Input**: 64x64 FEM solutions of the Poisson equation (-∇²u = f)
- **High-Resolution Target**: Analytical solutions at various resolutions (128x128, 256x256, 384x384, 512x512)
- **Source Term**: f(x,y) = sin(2πk₁x)sin(2πk₂y) where k ∈ {2, 3, 4, 5, 6}
- **Training Scales**: 2x, 4x, 6x, 8x upsampling

## Dataset Components

### 1. PDE Solution Dataset (`datasets/pde_solution_dataset.py`)
- Solves Poisson equation using FEM with 5-point stencil at 64x64 resolution
- Generates analytical solutions at high resolution
- Normalizes solutions to [-1, 1] range
- Supports both -∇²u = f and ∇²u = f formulations

### 2. Dataset Configuration
- Uses diagonal k values only (k₁ = k₂) for training
- 1000 training functions, 100 validation functions
- In-memory caching for performance

## Training Configurations

Generated configurations for each scale are in `pde_sr_configs/`:
- `train_pde_2x.yaml` - 2x upsampling (64→128)
- `train_pde_4x.yaml` - 4x upsampling (64→256)
- `train_pde_6x.yaml` - 6x upsampling (64→384)
- `train_pde_8x.yaml` - 8x upsampling (64→512)

## Running Training

### Submit All Jobs
```bash
./pde_sr_configs/submit_all_pde_sr.sh
```

### Submit Individual Jobs
```bash
sbatch pde_sr_configs/train_pde_2x.sbatch
sbatch pde_sr_configs/train_pde_4x.sbatch
sbatch pde_sr_configs/train_pde_6x.sbatch
sbatch pde_sr_configs/train_pde_8x.sbatch
```

### Monitor Jobs
```bash
squeue -u $USER
```

## Model Architecture

- **Encoder**: EDSR-baseline (no upsampling)
- **Implicit Network**: Thera-simple with:
  - Hidden dimension: 256
  - Number of frequencies: 64
  - Kappa: 1.0
  - Single channel output

## Training Parameters

- **Optimizer**: Adam with lr=1e-4
- **Epochs**: 1000
- **Learning Rate Schedule**: MultiStepLR with milestones at [200, 400, 600, 800], gamma=0.5
- **Batch Size**: 16
- **Sample Query Points**: Varies by scale (2304 to 9216)

## Expected Results

The trained models should learn to:
1. Take a low-resolution PDE solution (with numerical errors)
2. Output a high-resolution solution closer to the analytical solution
3. Effectively perform both upsampling and denoising

## Testing Dataset

To verify the dataset is working correctly:
```bash
python test_pde_dataset.py
```

This will generate `test_pde_dataset.png` showing sample PDE and analytical solutions.

## Key Differences from Original Math Function Training

1. **Input**: PDE solutions instead of downsampled analytical functions
2. **Inherent Noise**: PDE solutions contain numerical errors from FEM discretization
3. **Boundary Handling**: PDE solutions include zero boundary conditions
4. **Physical Consistency**: Solutions satisfy the Poisson equation

## Future Extensions

1. Test with different equation types (∇²u = f vs -∇²u = f)
2. Include non-diagonal k combinations
3. Add more complex source terms
4. Extend to other PDEs (heat equation, wave equation, etc.)