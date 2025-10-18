#!/bin/bash
#SBATCH --job-name=eval_test_scales
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=logs/eval_test_scales_%j.out
#SBATCH --error=logs/eval_test_scales_%j.err

set -euo pipefail

mkdir -p logs

# Config (edit these if needed)
export CHECKPOINT=${CHECKPOINT:-/cluster/home/tawal01/ASR/2025-10-10-ASR/save/conv_global_mlp/epoch-best.pth}
export TEST_ROOT=${TEST_ROOT:-/cluster/home/tawal01/ASR/2025-10-10-ASR/data/fem_sr_analytic_paired/test}
export OUT_DIR=${OUT_DIR:-/cluster/home/tawal01/ASR/2025-10-10-ASR/results/test_eval/conv_global_mlp}
export SCALES=${SCALES:-"2 4 6 8"}

echo "Checkpoint: $CHECKPOINT"
echo "Test root:  $TEST_ROOT"
echo "Output dir: $OUT_DIR"
echo "Scales:     $SCALES"

module load cuda/12.2 || true
source /cluster/home/tawal01/ASR/venv/bin/activate
export MPLBACKEND=Agg

cd /cluster/home/tawal01/ASR/2025-10-10-ASR
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

mkdir -p "$OUT_DIR"

python - <<'PY'
import os, sys, json
import numpy as np
import torch
import matplotlib.pyplot as plt

from inference import load_model, load_test_sample, infer_at_resolution

checkpoint = os.environ.get('CHECKPOINT') or '/cluster/home/tawal01/ASR/2025-10-10-ASR/save/conv_global_mlp/epoch-best.pth'
test_root = os.environ.get('TEST_ROOT') or '/cluster/home/tawal01/ASR/2025-10-10-ASR/data/fem_sr_analytic_paired/test'
out_dir = os.environ.get('OUT_DIR') or '/cluster/home/tawal01/ASR/2025-10-10-ASR/results/test_eval/conv_global_mlp'
scales = [int(s) for s in (os.environ.get('SCALES') or '2 4 6 8').split()]
# Ensure scale 1 is included
if 1 not in scales:
    scales = [1] + scales

os.makedirs(out_dir, exist_ok=True)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

model = load_model(checkpoint)

# Discover sample ids from lr48 dir
lr_dir = os.path.join(test_root, 'lr48')
ids = sorted([int(os.path.splitext(f)[0]) for f in os.listdir(lr_dir) if f.endswith('.npy')])
print(f"Found {len(ids)} test samples")

# Determine available HR analytic/fem sizes for optional downsampling (e.g., for scale=1)
hr_dirs = [d for d in os.listdir(test_root) if d.startswith('hr') and d.endswith('_analytic')]
hr_sizes_available = []
for d in hr_dirs:
    try:
        h = int(d.split('_')[0][2:])
        hr_sizes_available.append(h)
    except:
        pass
hr_sizes_available = sorted(set(hr_sizes_available))
href = max(hr_sizes_available) if hr_sizes_available else (48 * max([s for s in scales if s != 1] or [8]))

scale_to_metrics = {}

for s in scales:
    H = 48 * s
    print(f"\n=== Evaluating scale {s}x (H={H}) ===")

    mse_model_analytic = []
    mse_fem_analytic = []
    mse_bicubic_analytic = []

    for sid in ids:
        # Load LR directly (avoid requiring hr48_analytic)
        lr_path = os.path.join(test_root, 'lr48', f'{sid:06d}.npy')
        lr = torch.from_numpy(np.load(lr_path))

        # Load HR analytic (from disk); if missing (e.g., H=48), downsample highest available
        hr_an_path = os.path.join(test_root, f"hr{H}_analytic", f"{sid:06d}.npy")
        if os.path.isfile(hr_an_path):
            hr_an = torch.from_numpy(np.load(hr_an_path))
        else:
            # Downsample from href analytic to H
            hr_ref = torch.from_numpy(np.load(os.path.join(test_root, f"hr{href}_analytic", f"{sid:06d}.npy")))  # (1,Href,Href)
            with torch.no_grad():
                hr_an = torch.nn.functional.interpolate(hr_ref.unsqueeze(0), size=(H, H), mode='area').squeeze(0)
        # Predict at HxH
        pred = infer_at_resolution(model, lr, (H, H), device=device)

        # Convert to numpy arrays
        pred_np = pred.numpy()
        hr_an_np = hr_an.squeeze().numpy()

        # Model vs analytic
        mse_model_analytic.append(float(np.mean((pred_np - hr_an_np) ** 2)))

        # FEM HR if exists
        hr_fem_path = os.path.join(test_root, f"hr{H}_fem", f"{sid:06d}.npy")
        if os.path.isfile(hr_fem_path):
            hr_fem = np.load(hr_fem_path).squeeze()
        else:
            # Downsample fem from href if available
            fem_ref_dir = os.path.join(test_root, f"hr{href}_fem")
            if os.path.isdir(fem_ref_dir):
                hr_fem_ref = torch.from_numpy(np.load(os.path.join(fem_ref_dir, f"{sid:06d}.npy")))
                with torch.no_grad():
                    hr_fem = torch.nn.functional.interpolate(hr_fem_ref.unsqueeze(0), size=(H, H), mode='area').squeeze(0).numpy()
            else:
                hr_fem = None
        if hr_fem is not None:
            mse_fem_analytic.append(float(np.mean((hr_fem - hr_an_np) ** 2)))

        # Bicubic baseline from LR
        with torch.no_grad():
            lr_bchw = lr.unsqueeze(0)
            bicubic = torch.nn.functional.interpolate(lr_bchw, size=(H, H), mode='bicubic', align_corners=False)
            bic_np = bicubic.squeeze().cpu().numpy()
        # Collect bicubic MSE (vs analytic only)
        mse_bicubic_analytic.append(float(np.mean((bic_np - hr_an_np) ** 2)))

    # Aggregate metrics
    metrics = {
        'scale': s,
        'H': H,
        'num_samples': len(ids),
        'model_vs_analytic_mse_mean': float(np.mean(mse_model_analytic)) if mse_model_analytic else None,
        'model_vs_analytic_mse_std': float(np.std(mse_model_analytic)) if mse_model_analytic else None,
        'fem_vs_analytic_mse_mean': float(np.mean(mse_fem_analytic)) if mse_fem_analytic else None,
        'fem_vs_analytic_mse_std': float(np.std(mse_fem_analytic)) if mse_fem_analytic else None,
        'bicubic_vs_analytic_mse_mean': float(np.mean(mse_bicubic_analytic)) if mse_bicubic_analytic else None,
        'bicubic_vs_analytic_mse_std': float(np.std(mse_bicubic_analytic)) if mse_bicubic_analytic else None,
    }
    scale_to_metrics[s] = metrics
    print(json.dumps(metrics, indent=2))

# Save CSV
csv_path = os.path.join(out_dir, 'metrics_vs_scale.csv')
with open(csv_path, 'w') as f:
    headers = ['scale','H','num_samples','model_vs_analytic_mse_mean','model_vs_analytic_mse_std','fem_vs_analytic_mse_mean','fem_vs_analytic_mse_std','bicubic_vs_analytic_mse_mean','bicubic_vs_analytic_mse_std']
    f.write(','.join(headers) + '\n')
    for s in scales:
        m = scale_to_metrics[s]
        row = [m['scale'], m['H'], m['num_samples'], m['model_vs_analytic_mse_mean'], m['model_vs_analytic_mse_std'], m['fem_vs_analytic_mse_mean'], m['fem_vs_analytic_mse_std'], m['bicubic_vs_analytic_mse_mean'], m['bicubic_vs_analytic_mse_std']]
        f.write(','.join('' if v is None else str(v) for v in row) + '\n')
print(f"Saved: {csv_path}")

# Plot log-log loss vs scale
x = np.array(scales, dtype=float)
y_model_an = np.array([scale_to_metrics[s]['model_vs_analytic_mse_mean'] for s in scales], dtype=float)
y_model_fem = np.array([scale_to_metrics[s]['model_vs_fem_mse_mean'] for s in scales], dtype=float)
y_fem_an = np.array([scale_to_metrics[s]['fem_vs_analytic_mse_mean'] for s in scales], dtype=float)
y_bic_an = np.array([scale_to_metrics[s]['bicubic_vs_analytic_mse_mean'] for s in scales], dtype=float)
y_bic_fem = np.array([scale_to_metrics[s]['bicubic_vs_fem_mse_mean'] for s in scales], dtype=float)

plt.figure(figsize=(8,6))
if np.all(~np.isnan(y_model_an)):
    plt.loglog(x, y_model_an, 'o-', label='Model vs Analytic (MSE)')
if np.all(~np.isnan(y_model_fem)):
    plt.loglog(x, y_model_fem, 's--', label='Model vs FEM HR (MSE)')
if np.all(~np.isnan(y_fem_an)):
    plt.loglog(x, y_fem_an, 'd-.', label='FEM HR vs Analytic (MSE)')
if np.all(~np.isnan(y_bic_an)):
    plt.loglog(x, y_bic_an, 'x-', label='Bicubic vs Analytic (MSE)')
if np.all(~np.isnan(y_bic_fem)):
    plt.loglog(x, y_bic_fem, 'v--', label='Bicubic vs FEM HR (MSE)')
plt.xlabel('Scale (S)')
plt.ylabel('MSE (log scale)')
plt.title('Loss vs Scale (log-log)')
plt.grid(True, which='both', alpha=0.3)
plt.legend()
fig_path = os.path.join(out_dir, 'loss_vs_scale.png')
plt.tight_layout()
plt.savefig(fig_path, dpi=150)
print(f"Saved: {fig_path}")

# Also dump JSON
json_path = os.path.join(out_dir, 'metrics_vs_scale.json')
with open(json_path, 'w') as f:
    json.dump({'metrics': scale_to_metrics, 'scales': scales}, f, indent=2)
print(f"Saved: {json_path}")

# Sample visualizations for a few IDs across scales
samples_dir = os.path.join(out_dir, 'samples')
os.makedirs(samples_dir, exist_ok=True)
for sid in ids[:3]:
    fig, axes = plt.subplots(1, len(scales) + 1, figsize=(4 * (len(scales) + 1), 4))
    # LR
    lr = torch.from_numpy(np.load(os.path.join(test_root, 'lr48', f'{sid:06d}.npy')))
    axes[0].imshow(lr.squeeze().numpy(), cmap='RdBu_r', vmin=-1, vmax=1)
    axes[0].set_title('LR (48x48)')
    axes[0].axis('off')

    for idx, s in enumerate(scales, start=1):
        H = 48 * s
        # HR FEM load or downsample
        hr_fem_path = os.path.join(test_root, f"hr{H}_fem", f"{sid:06d}.npy")
        if os.path.isfile(hr_fem_path):
            hr_fem_np = np.load(hr_fem_path).squeeze()
        else:
            fem_ref_dir = os.path.join(test_root, f"hr{href}_fem")
            if os.path.isdir(fem_ref_dir):
                hr_fem_ref = torch.from_numpy(np.load(os.path.join(fem_ref_dir, f"{sid:06d}.npy")))
                with torch.no_grad():
                    hr_fem_np = torch.nn.functional.interpolate(hr_fem_ref.unsqueeze(0), size=(H, H), mode='area').squeeze(0).numpy()
            else:
                hr_fem_np = None
        # Prediction and bicubic
        pred = infer_at_resolution(model, lr, (H, H), device=device).numpy()
        with torch.no_grad():
            lr_bchw = lr.unsqueeze(0)
            bicubic = torch.nn.functional.interpolate(lr_bchw, size=(H, H), mode='bicubic', align_corners=False)
            bic_np = bicubic.squeeze().cpu().numpy()

        title = f'Pred @ {s}x'
        if hr_fem_np is not None:
            mse_model_fem = float(np.mean((pred - hr_fem_np) ** 2))
            mse_bic_fem = float(np.mean((bic_np - hr_fem_np) ** 2))
            title += f"\nMSE vs FEM: {mse_model_fem:.2e}\nBic vs FEM: {mse_bic_fem:.2e}"
        axes[idx].imshow(pred, cmap='RdBu_r', vmin=-1, vmax=1)
        axes[idx].set_title(title)
        axes[idx].axis('off')

    plt.tight_layout()
    out_path = os.path.join(samples_dir, f'sample_{sid:06d}_scales.png')
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved sample panel: {out_path}")

PY

echo "Evaluation completed. Outputs in: $OUT_DIR"


