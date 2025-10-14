"""
Inference script to visualize model predictions vs ground truth.
"""

import argparse
import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

import models
from utils import make_coord


def load_model(checkpoint_path):
    """Load trained model from checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model = models.make(checkpoint['model'], load_sd=True)
    model.eval()
    return model


def load_sample(data_root, sample_id):
    """Load a specific LR/HR pair"""
    lr_path = os.path.join(data_root, 'lr', f'{sample_id:06d}.npy')
    hr_path = os.path.join(data_root, 'hr', f'{sample_id:06d}.npy')

    lr = np.load(lr_path)  # (1, H_lr, W_lr)
    hr = np.load(hr_path)  # (1, H_hr, W_hr)

    return torch.from_numpy(lr), torch.from_numpy(hr)


def infer_at_resolution(model, lr_input, target_resolution, device='cpu'):
    """
    Generate HR prediction at target resolution.

    Args:
        model: Trained model
        lr_input: (1, H_lr, W_lr) LR input
        target_resolution: (H, W) target resolution
        device: 'cuda' or 'cpu'
    """
    model = model.to(device)
    model.eval()

    # Add batch dimension
    lr_batch = lr_input.unsqueeze(0).to(device)  # (1, 1, H_lr, W_lr)

    # Generate coordinates for target resolution
    H_target, W_target = target_resolution
    coord = make_coord((H_target, W_target)).to(device)  # (H*W, 2)
    coord = coord.unsqueeze(0)  # (1, H*W, 2)

    # Cell size for target resolution
    cell = torch.ones_like(coord)
    cell[:, :, 0] *= 2 / H_target
    cell[:, :, 1] *= 2 / W_target

    # Compute scale factor
    lr_h, lr_w = lr_input.shape[-2:]
    scale_h = H_target / lr_h
    scale_w = W_target / lr_w
    scale = torch.tensor([scale_h]).to(device)  # Assume square scaling

    # Run inference
    with torch.no_grad():
        pred = model(lr_batch, coord, cell, scale)

    # Reshape to image
    pred = pred.view(1, H_target, W_target, 1)
    pred = pred.squeeze(0).squeeze(-1)  # (H, W)

    return pred.cpu()


def visualize_comparison(lr, hr, pred, save_path):
    """Create comparison visualization"""

    # Convert to numpy
    lr_np = lr.squeeze().numpy()
    hr_np = hr.squeeze().numpy()
    pred_np = pred.numpy()

    # Compute error (model @ HR)
    error = np.abs(pred_np - hr_np)
    mse = np.mean((pred_np - hr_np) ** 2)
    mae = np.mean(error)

    # Baselines
    # Bicubic upsample LR to HR and compute error vs HR
    with torch.no_grad():
        lr_bchw = lr.unsqueeze(0)  # (1,1,H_lr,W_lr)
        hr_bchw = hr.unsqueeze(0)  # (1,1,H_hr,W_hr)
        bicubic_hr = F.interpolate(lr_bchw, size=hr_np.shape, mode='bicubic', align_corners=False)
        bic_err = (bicubic_hr.squeeze().numpy() - hr_np)
        bic_mse = float((bic_err ** 2).mean())
        bic_mae = float(np.abs(bic_err).mean())

        # FEM LR error: downsample HR to LR, compare at LR grid
        hr_to_lr = F.interpolate(hr_bchw, size=lr.shape[-2:], mode='area')
        fem_err = (lr.squeeze().numpy() - hr_to_lr.squeeze().numpy())
        fem_mse = float((fem_err ** 2).mean())
        fem_mae = float(np.abs(fem_err).mean())

    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # LR input
    im1 = axes[0, 0].imshow(lr_np, cmap='RdBu_r', vmin=-1, vmax=1)
    axes[0, 0].set_title(f'LR Input\n{lr_np.shape[0]}×{lr_np.shape[1]}', fontsize=14)
    axes[0, 0].axis('off')
    plt.colorbar(im1, ax=axes[0, 0], fraction=0.046)

    # HR ground truth
    im2 = axes[0, 1].imshow(hr_np, cmap='RdBu_r', vmin=-1, vmax=1)
    axes[0, 1].set_title(f'HR Ground Truth\n{hr_np.shape[0]}×{hr_np.shape[1]}', fontsize=14)
    axes[0, 1].axis('off')
    plt.colorbar(im2, ax=axes[0, 1], fraction=0.046)

    # Prediction
    im3 = axes[0, 2].imshow(pred_np, cmap='RdBu_r', vmin=-1, vmax=1)
    axes[0, 2].set_title(f'Model Prediction\n{pred_np.shape[0]}×{pred_np.shape[1]}', fontsize=14)
    axes[0, 2].axis('off')
    plt.colorbar(im3, ax=axes[0, 2], fraction=0.046)

    # Error map
    im4 = axes[1, 0].imshow(error, cmap='hot', vmin=0, vmax=1)
    axes[1, 0].set_title(f'Absolute Error\nMAE={mae:.4f}', fontsize=14)
    axes[1, 0].axis('off')
    plt.colorbar(im4, ax=axes[1, 0], fraction=0.046)

    # Difference (signed)
    diff = pred_np - hr_np
    im5 = axes[1, 1].imshow(diff, cmap='RdBu_r', vmin=-1, vmax=1)
    axes[1, 1].set_title('Signed Error\n(Pred - GT)', fontsize=14)
    axes[1, 1].axis('off')
    plt.colorbar(im5, ax=axes[1, 1], fraction=0.046)

    # Statistics
    axes[1, 2].axis('off')
    stats_text = f"""
Metrics (HR grid):
  Model  MAE: {mae:.6f}
  Model  MSE: {mse:.6f}
  Bicubic MAE: {bic_mae:.6f}
  Bicubic MSE: {bic_mse:.6f}

FEM discretization (LR grid):
  FEM MAE: {fem_mae:.6f}
  FEM MSE: {fem_mse:.6f}

Data Range:
  LR:   [{lr_np.min():.3f}, {lr_np.max():.3f}]
  HR:   [{hr_np.min():.3f}, {hr_np.max():.3f}]
  Pred: [{pred_np.min():.3f}, {pred_np.max():.3f}]

Scale Factor:
  {hr_np.shape[0]}/{lr_np.shape[0]} = {hr_np.shape[0]//lr_np.shape[0]}×
    """

    axes[1, 2].text(0.1, 0.9, stats_text, transform=axes[1, 2].transAxes,
                   fontsize=12, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))

    plt.suptitle('Model Inference Results', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved visualization to: {save_path}")
    print(f"Model - MAE: {mae:.6f}, MSE: {mse:.6f}; Bicubic - MAE: {bic_mae:.6f}, MSE: {bic_mse:.6f}; FEM(LR) - MAE: {fem_mae:.6f}, MSE: {fem_mse:.6f}")

    return {
        'model_mse': float(mse),
        'model_mae': float(mae),
        'bicubic_mse': float(bic_mse),
        'bicubic_mae': float(bic_mae),
        'fem_lr_mse': float(fem_mse),
        'fem_lr_mae': float(fem_mae),
    }


def visualize_line_profiles(lr, hr, pred, save_path):
    """Visualize line profiles through the center"""

    lr_np = lr.squeeze().numpy()
    hr_np = hr.squeeze().numpy()
    pred_np = pred.numpy()

    # Get center row and column
    hr_h, hr_w = hr_np.shape
    center_row = hr_h // 2
    center_col = hr_w // 2

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Horizontal profile
    x_coords = np.linspace(-1, 1, hr_w)
    axes[0].plot(x_coords, hr_np[center_row, :], 'k-', linewidth=2, label='Ground Truth')
    axes[0].plot(x_coords, pred_np[center_row, :], 'r--', linewidth=2, label='Prediction')
    axes[0].set_xlabel('x coordinate', fontsize=12)
    axes[0].set_ylabel('Field value', fontsize=12)
    axes[0].set_title(f'Horizontal Profile (y=0)', fontsize=14)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Vertical profile
    y_coords = np.linspace(-1, 1, hr_h)
    axes[1].plot(y_coords, hr_np[:, center_col], 'k-', linewidth=2, label='Ground Truth')
    axes[1].plot(y_coords, pred_np[:, center_col], 'r--', linewidth=2, label='Prediction')
    axes[1].set_xlabel('y coordinate', fontsize=12)
    axes[1].set_ylabel('Field value', fontsize=12)
    axes[1].set_title(f'Vertical Profile (x=0)', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved line profiles to: {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Run inference and visualize results')
    parser.add_argument('--checkpoint', required=True, help='Path to model checkpoint (.pth)')
    parser.add_argument('--data-root', default='/cluster/home/tawal01/ASR/2025-10-10-ASR/data/fem_sr_analytic_paired/val',
                       help='Path to data directory')
    parser.add_argument('--sample-ids', nargs='+', type=int, default=[0, 1, 2, 3, 4],
                       help='Sample IDs to visualize')
    parser.add_argument('--output-dir', default='./results/inference',
                       help='Output directory for visualizations')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'],
                       help='Device to run on')

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    print(f"Loading model from: {args.checkpoint}")
    model = load_model(args.checkpoint)
    print(f"Model loaded successfully")

    # Get model name from checkpoint path
    model_name = os.path.basename(os.path.dirname(args.checkpoint))

    # Run inference on multiple samples
    all_mses = []
    all_maes = []
    all_bic_mses = []
    all_bic_maes = []
    all_fem_lr_mses = []
    all_fem_lr_maes = []
    all_ids = []

    for sample_id in args.sample_ids:
        print(f"\n{'='*60}")
        print(f"Processing sample {sample_id}")
        print(f"{'='*60}")

        # Load data
        lr, hr = load_sample(args.data_root, sample_id)
        print(f"LR shape: {lr.shape}, HR shape: {hr.shape}")

        # Infer at HR resolution
        hr_resolution = hr.shape[-2:]
        pred = infer_at_resolution(model, lr, hr_resolution, device=args.device)

        # Visualize comparison
        save_path = os.path.join(args.output_dir, f'{model_name}_sample{sample_id:03d}_comparison.png')
        metrics = visualize_comparison(lr, hr, pred, save_path)
        all_maes.append(metrics['model_mae'])
        all_mses.append(metrics['model_mse'])
        all_bic_maes.append(metrics['bicubic_mae'])
        all_bic_mses.append(metrics['bicubic_mse'])
        all_fem_lr_maes.append(metrics['fem_lr_mae'])
        all_fem_lr_mses.append(metrics['fem_lr_mse'])
        all_ids.append(sample_id)

        # Visualize line profiles
        profile_path = os.path.join(args.output_dir, f'{model_name}_sample{sample_id:03d}_profiles.png')
        visualize_line_profiles(lr, hr, pred, profile_path)

    # Summary statistics
    print(f"\n{'='*60}")
    print("SUMMARY STATISTICS")
    print(f"{'='*60}")
    print(f"Average Model  MAE: {np.mean(all_maes):.6f} ± {np.std(all_maes):.6f}")
    print(f"Average Model  MSE: {np.mean(all_mses):.6e} ± {np.std(all_mses):.6e}")
    print(f"Average Bicubic MAE: {np.mean(all_bic_maes):.6f} ± {np.std(all_bic_maes):.6f}")
    print(f"Average Bicubic MSE: {np.mean(all_bic_mses):.6e} ± {np.std(all_bic_mses):.6e}")
    print(f"Average FEM(LR) MAE: {np.mean(all_fem_lr_maes):.6f} ± {np.std(all_fem_lr_maes):.6f}")
    print(f"Average FEM(LR) MSE: {np.mean(all_fem_lr_mses):.6e} ± {np.std(all_fem_lr_mses):.6e}")
    print(f"\nResults saved to: {args.output_dir}")

    # Create summary plot
    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        xs = np.arange(len(all_ids))
        # MAE (model vs bicubic)
        axes[0].plot(xs, all_maes, 'r-o', linewidth=2, label='Model')
        axes[0].plot(xs, all_bic_maes, 'k--o', linewidth=2, label='Bicubic')
        axes[0].set_title('MAE per sample (HR)')
        axes[0].set_xlabel('sample idx')
        axes[0].set_ylabel('MAE')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_xticks(xs)
        axes[0].set_xticklabels([str(i) for i in all_ids], rotation=45)
        axes[0].legend()
        # MSE (log scale, model vs bicubic)
        axes[1].plot(xs, all_mses, 'b-o', linewidth=2, label='Model')
        axes[1].plot(xs, all_bic_mses, 'k--o', linewidth=2, label='Bicubic')
        axes[1].set_title('MSE per sample (HR, log)')
        axes[1].set_xlabel('sample idx')
        axes[1].set_ylabel('MSE')
        axes[1].set_yscale('log')
        axes[1].grid(True, which='both', alpha=0.3)
        axes[1].set_xticks(xs)
        axes[1].set_xticklabels([str(i) for i in all_ids], rotation=45)
        axes[1].legend()

        plt.suptitle('Inference Summary Metrics', fontsize=16)
        plt.tight_layout()
        summary_path = os.path.join(args.output_dir, 'summary_results.png')
        plt.savefig(summary_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved summary plot to: {summary_path}")
    except Exception as e:
        print(f"Failed to save summary plot: {e}")


if __name__ == '__main__':
    main()
