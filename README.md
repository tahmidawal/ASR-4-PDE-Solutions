# Simple PDE Super-Resolution Experiments

**Date**: October 10, 2025
**Goal**: Diagnose why complex EDSR+INR fails on simple PDE functions

## Problem Statement

The current EDSR-based model (~1.5M params) **fails to super-resolve simple PDE solutions** like `sin(kπx)sin(kπy)`. This is concerning because:

1. PDEs are **analytically solvable** (we have ground truth)
2. Functions are **smooth and periodic** (much simpler than natural images)
3. Frequencies are **controlled** (k ∈ [6, 20])

**Hypothesis**: EDSR is designed for natural images (textures, edges) and is **overkill/harmful** for smooth mathematical fields.

---

## Simplified Architecture Strategy

### Core Philosophy

**PDEs are globally smooth, coordinate-based functions** → We need:
- Global context extraction (not local features)
- Coordinate-centric design
- Minimal complexity

### Three Experiments

#### 1. **Conv + Global Pooling + MLP** (`conv_global_mlp`)
```
LR (48×48) → 3 Conv layers → GlobalAvgPool → (128,)
                                               ↓
(x, y, scale) + global_features → 4-layer MLP → value
```

**Rationale**: Extract global field structure, use coordinates for spatial queries.
**Params**: ~100K (vs 1.5M for EDSR)

#### 2. **Conv + Global + MLP + Fourier Features** (`conv_global_mlp_fourier`)
```
Same as above, but coordinates encoded as Fourier features:
  x → [sin(πx), cos(πx), sin(2πx), cos(2πx), ..., sin(512πx), cos(512πx)]
```

**Rationale**: PDEs = superposition of sinusoidal modes. Fourier features should directly capture spectral content.
**Params**: ~120K

#### 3. **Coordinate-Only MLP** (`coord_only_mlp`)
```
NO encoder! Just:
(x, y, scale) → 4-layer MLP → value
```

**Rationale**: **Extreme baseline**. Tests if network can learn function space purely from coordinates.
**Interpretation**:
- If this **works** → Encoder is the problem
- If this **fails** → LR image contains essential information

---

## Repository Structure

```
2025-10-10-ASR/
├── configs/
│   ├── conv_global_mlp.yaml           # Model 1 config
│   ├── conv_global_mlp_fourier.yaml   # Model 2 config
│   └── coord_only_mlp.yaml            # Model 3 config
├── datasets/
│   ├── __init__.py
│   ├── fem_paired_npy.py              # Load .npy LR/HR pairs
│   └── wrappers.py                    # Convert to coord-value format
├── models/
│   ├── __init__.py
│   └── simple_sr.py                   # All 3 model implementations
├── logs/                              # SLURM output logs
├── results/                           # Evaluation results
├── save/                              # Trained checkpoints
│   ├── conv_global_mlp/
│   ├── conv_global_mlp_fourier/
│   └── coord_only_mlp/
├── train.py                           # Training script
├── utils.py                           # Helper functions
├── train_conv_global_mlp.sbatch       # SLURM script 1
├── train_conv_global_mlp_fourier.sbatch  # SLURM script 2
└── train_coord_only_mlp.sbatch        # SLURM script 3
```

---

## Usage

### 1. Submit Training Jobs

```bash
cd /cluster/home/tawal01/ASR/2025-10-10-ASR

# Run all three experiments
sbatch train_conv_global_mlp.sbatch
sbatch train_conv_global_mlp_fourier.sbatch
sbatch train_coord_only_mlp.sbatch

# Or run sequentially
sbatch train_conv_global_mlp.sbatch
# Wait for completion, then:
sbatch train_conv_global_mlp_fourier.sbatch
```

### 2. Monitor Training

```bash
# Watch logs in real-time
tail -f logs/conv_global_mlp_*.out

# Check training plots
ls save/conv_global_mlp/training_metrics.png
```

### 3. Expected Output

Each training run produces:
```
save/<model_name>/
├── epoch-best.pth              # Best validation checkpoint
├── epoch-last.pth              # Latest checkpoint
├── config.yaml                 # Saved config
├── log.txt                     # Text log
├── training_metrics.png        # Loss/LR plots
├── metrics_history.npy         # Full metrics
└── tensorboard/                # TensorBoard logs
```

---

## Expected Results

### Success Criteria

**Training should converge in ~50 epochs** with:
- **Validation metrics**: MAE/MSE (for simple sine functions)
- **Training loss**: < 0.01 (L1 loss)
- **Improvement over bicubic**: Significant

### Diagnostic Outcomes

| Model | Converges? | Interpretation |
|-------|-----------|----------------|
| Conv+Global+MLP | ✓ | Simple architecture is sufficient! |
| | ✗ | Need more complexity or different approach |
| Conv+Global+Fourier | ✓ | Fourier features help capture spectral content |
| | ✗ | Spatial encoding matters more than spectral |
| Coord-Only | ✓ | **LR image is not needed!** (shocking result) |
| | ✗ | LR contains essential information (expected) |

---

## Training Parameters

- **Dataset**: FEM-Analytic Paired (Poisson PDE solutions)
  - Train: 2500 samples
  - Val: 500 samples
  - Classes: 5 (single_sine, sine_pairs, sine_superposition, sine_grf, fourier_grf)
  - Scales: [2, 3, 4, 6, 8]

- **Training**:
  - Batch size: 16
  - Query points: 2304 per sample
  - Input crop: 48×48
  - Optimizer: Adam (lr=1e-4)
  - LR scheduler: ReduceLROnPlateau (factor=0.5, patience=20)
  - Early stopping: 50 epochs patience
  - Max epochs: 200

---

## Next Steps

### If Simple Models Work:
1. **Confirm hypothesis**: EDSR was the problem
2. **Optimize architecture**: Tune hidden dims, depth
3. **Add variations**: Try different pooling, activations
4. **Scale up**: Test on more complex PDEs

### If Simple Models Fail:
1. **Check data**: Visualize LR/HR pairs, verify correctness
2. **Check loss**: Is L1 appropriate? Try L2, SSIM
3. **Check normalization**: Values in [-1,1]?
4. **Debug training**: Learning rate, gradients, NaNs
5. **Try different architectures**: Residual connections, attention

---

## Key Differences from Previous Approach

| Aspect | Old (EDSR+INR) | New (Simple) |
|--------|---------------|--------------|
| **Encoder** | 16 ResBlocks, 1.2M params | 3 Conv layers, ~60K params |
| **Feature extraction** | Local features (48×48 grid) | Global features (single vector) |
| **Feature aggregation** | Local ensemble (4 neighbors) | Direct global broadcast |
| **Coordinate encoding** | None (just raw x,y) | Optional Fourier features |
| **Design philosophy** | Natural images | Mathematical functions |
| **Total params** | ~1.5M | ~100-150K |
| **Complexity** | High | Minimal |

---

## References

- FEM data generation: `ASR-stable/generate_fem_sr_data.py`
- Original EDSR+INR: `ASR-stable/train_liif_improved_fem.py`
- Poisson solver: `ASR-stable/eval_fem_analytical5.py`
