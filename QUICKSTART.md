# Quick Start Guide

## TL;DR

```bash
cd /cluster/home/tawal01/ASR/2025-10-10-ASR

# Verify setup
python test_setup.py

# Submit all three experiments
sbatch train_conv_global_mlp.sbatch
sbatch train_conv_global_mlp_fourier.sbatch
sbatch train_coord_only_mlp.sbatch

# Monitor
tail -f logs/*.out
```

---

## What's This About?

**Problem**: Current EDSR-based model (~1.5M params) fails to super-resolve simple PDE functions like `sin(kπx)sin(kπy)`.

**Hypothesis**: EDSR is designed for natural images (textures, edges) and is **overkill/harmful** for smooth mathematical fields.

**Solution**: Test 3 ultra-simple architectures with ~100K params each.

---

## The Three Models

### 1. Conv + Global Pooling + MLP (~100K params)
```
LR image → Conv layers → Global pool → MLP(x,y,features,scale) → value
```
**Test**: Is global context + coordinates enough?

### 2. Conv + Global + MLP + Fourier (~120K params)
```
Same as #1, but coordinates encoded as sin/cos at multiple frequencies
```
**Test**: Do Fourier features help learn spectral content?

### 3. Coordinate-Only MLP (~80K params)
```
NO encoder! Just MLP(x,y,scale) → value
```
**Test**: Can we learn without looking at LR image at all?

---

## Files Overview

```
2025-10-10-ASR/
├── configs/              # YAML configs for each model
├── datasets/             # Data loading (from ASR-stable)
├── models/simple_sr.py   # All 3 model definitions
├── train.py              # Training script
├── *.sbatch              # SLURM submission scripts
├── test_setup.py         # Verification script
└── README.md             # Detailed documentation
```

---

## Step-by-Step

### 1. Verify Setup

```bash
cd /cluster/home/tawal01/ASR/2025-10-10-ASR
python test_setup.py
```

Expected output:
```
✓ All modules imported successfully
✓ Dataset classes registered
✓ Model classes registered
✓ conv-global-mlp: 123,456 parameters
✓ Data found: 2500 LR samples, 2500 HR samples
✓ ALL CHECKS PASSED!
```

### 2. Submit Jobs

**Option A: All at once**
```bash
sbatch train_conv_global_mlp.sbatch
sbatch train_conv_global_mlp_fourier.sbatch
sbatch train_coord_only_mlp.sbatch
```

**Option B: One at a time**
```bash
sbatch train_conv_global_mlp.sbatch
# Wait, monitor, then:
sbatch train_conv_global_mlp_fourier.sbatch
```

### 3. Monitor Progress

**Check job status**:
```bash
squeue -u $USER
```

**Watch logs**:
```bash
tail -f logs/conv_global_mlp_*.out
```

**Check training plots**:
```bash
ls -lh save/conv_global_mlp/training_metrics.png
```

---

## Expected Timeline

| Event | Time |
|-------|------|
| Setup verification | 1 min |
| Job queuing | 1-30 min |
| First epoch | 2-5 min |
| Convergence (if works) | ~50 epochs × 3 min = 2.5 hours |
| Early stopping (if fails) | ~50 epochs patience |
| Total per model | 3-4 hours max |

---

## Success Criteria

### ✓ Model is Working
- Validation focuses on MAE/MSE
- Training loss < 0.01
- Loss decreasing steadily
- Plots show clear convergence

### ✗ Model is Failing
- Loss stuck high; adjust training settings
- Loss plateaus early
- No improvement after 50+ epochs
- Training unstable (NaNs, oscillations)

---

## Interpreting Results

| Outcome | Interpretation | Next Steps |
|---------|---------------|------------|
| **Conv+Global works** | Simple architecture sufficient | Optimize hyperparams |
| **Conv+Fourier better** | Spectral encoding helps | Try more frequencies |
| **Coord-only works** | LR image not needed! | Rethink entire approach |
| **All fail** | Data or loss function issue | Debug data/training |

---

## Common Issues

### Job won't start
```bash
# Check queue
squeue -u $USER

# Check partition availability
sinfo -p gpu
```

### Import errors
```bash
# Check Python environment
which python
python -c "import torch; print(torch.__version__)"

# Reinstall if needed
pip install torch torchvision yaml tensorboardX matplotlib
```

### CUDA errors
```bash
# Check CUDA module
module list

# Reload if needed
module purge
module load cuda/12.2
```

### Out of memory
- Reduce batch_size in configs (16 → 8)
- Reduce sample_q (2304 → 1152)
- Request more memory in .sbatch

---

## Quick Diagnostics

```bash
# Check if training started
head save/conv_global_mlp/log.txt

# Check current epoch
tail save/conv_global_mlp/log.txt

# Check for errors
grep -i error logs/*.err

# Check GPU usage
nvidia-smi
```

---

## After Training

### Best model is saved at:
```
save/<model_name>/epoch-best.pth
```

### To evaluate:
```python
import torch
import models

checkpoint = torch.load('save/conv_global_mlp/epoch-best.pth')
model = models.make(checkpoint['model'], load_sd=True)
```

### Results include:
- `epoch-best.pth` - Best checkpoint
- `training_metrics.png` - Loss/LR plots
- `log.txt` - Full training log
- `metrics_history.npy` - All metrics
- `tensorboard/` - TensorBoard logs

---

## Need Help?

1. Check `README.md` for detailed docs
2. Run `python test_setup.py` to verify setup
3. Check SLURM logs in `logs/` directory
4. Inspect training plots in `save/*/training_metrics.png`

---

## Quick Reference

**Submit jobs**:
```bash
sbatch train_<model_name>.sbatch
```

**Check status**:
```bash
squeue -u $USER
tail -f logs/*.out
```

**Cancel job**:
```bash
scancel <job_id>
```

**View results**:
```bash
ls save/
cat save/conv_global_mlp/log.txt
```
