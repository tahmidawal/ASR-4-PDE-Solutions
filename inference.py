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
import yaml


def load_model(checkpoint_path):
    """Load trained model from checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model = models.make(checkpoint['model'], load_sd=True)
    model.eval()
    # Try to load saved config to read use_residual flag
    save_dir = os.path.dirname(checkpoint_path)
    cfg_path = os.path.join(save_dir, 'config.yaml')
    cfg = None
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, 'r') as f:
                cfg = yaml.load(f, Loader=yaml.FullLoader)
        except Exception:
            cfg = None
    return model, (cfg or {})


def load_sample(data_root, sample_id):
    """Load a specific LR/HR pair"""
    lr_path = os.path.join(data_root, 'lr', f'{sample_id:06d}.npy')
    hr_path = os.path.join(data_root, 'hr', f'{sample_id:06d}.npy')

    lr = np.load(lr_path)  # (1, H_lr, W_lr)
    hr = np.load(hr_path)  # (1, H_hr, W_hr)

    return torch.from_numpy(lr), torch.from_numpy(hr)


def load_test_sample(test_root, sample_id, hr_size: int, hr_kind: str = 'analytic'):
    """Load LR (fixed 48) and HR for test split with multi-resolution folders.

    Expects structure under test_root:
      - lr48/000000.npy
      - hr{H}_analytic/000000.npy or hr{H}_fem/000000.npy
    """
    lr_path = os.path.join(test_root, 'lr48', f'{sample_id:06d}.npy')
    hr_dir = f'hr{hr_size}_{"analytic" if hr_kind == "analytic" else "fem"}'
    hr_path = os.path.join(test_root, hr_dir, f'{sample_id:06d}.npy')
    lr = np.load(lr_path)
    # For H=48, hr{H}_analytic may not exist; caller should avoid requesting it
    hr = np.load(hr_path) if os.path.isfile(hr_path) else None
    return torch.from_numpy(lr), (torch.from_numpy(hr) if hr is not None else None)


def infer_at_resolution(model, lr_input, target_resolution, device='cpu', config_dict=None):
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

        # Residual-aware: if training used residuals, add bicubic baseline back
        use_residual = bool((config_dict or {}).get('use_residual', False))
        if use_residual:
            # Build bicubic baseline at HR grid and sample at coord (which is HR grid centers)
            up = F.interpolate(lr_batch, size=target_resolution, mode='bicubic', align_corners=False)
            base_q = F.grid_sample(up, coord.flip(-1).unsqueeze(1), mode='bilinear', align_corners=False)[:, :, 0, :]
            base_q = base_q.permute(0, 2, 1)  # (1, H*W, 1)
            pred = pred + base_q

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
                       help='Path to data directory (expects lr/ and hr/)')
    # Test split options (fixed LR=48, multiple HR resolutions)
    parser.add_argument('--test-root', default=None,
                       help='Path to test split root (expects lr48/ and hr{H}_{analytic|fem}/)')
    parser.add_argument('--test-hr-kind', default='analytic', choices=['analytic', 'fem'],
                       help='Which HR to compare against in test mode')
    parser.add_argument('--test-hr-size', type=int, default=None,
                       help='Target HR size H (e.g., 96, 192, 288, 384) for test mode')
    parser.add_argument('--test-scale', type=int, default=None,
                       help='Alternative to --test-hr-size; H will be 48 * scale')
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
    model, cfg = load_model(args.checkpoint)
    print(f"Model loaded successfully")

    # Get model name from checkpoint path
    model_name = os.path.basename(os.path.dirname(args.checkpoint))

    # Determine dataset mode
    use_test_mode = args.test_root is not None

    # Validate test mode arguments
    test_hr_size = None
    if use_test_mode:
        if (args.test_hr_size is None) and (args.test_scale is None):
            raise ValueError('In test mode, specify either --test-hr-size or --test-scale')
        test_hr_size = args.test_hr_size if args.test_hr_size is not None else int(48 * args.test_scale)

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
        if use_test_mode:
            lr, hr = load_test_sample(args.test_root, sample_id, test_hr_size, args.test_hr_kind)
            print(f"(test) LR shape: {lr.shape}, HR({args.test_hr_kind}) shape: {hr.shape}")
            target_resolution = (test_hr_size, test_hr_size)
        else:
            lr, hr = load_sample(args.data_root, sample_id)
            print(f"LR shape: {lr.shape}, HR shape: {hr.shape}")
            target_resolution = hr.shape[-2:]

        # Infer at target resolution
        pred = infer_at_resolution(model, lr, target_resolution, device=args.device, config_dict=cfg)

        # Visualize comparison
        suffix = 'test' if use_test_mode else 'val'
        hr_tag = f'{args.test_hr_kind}_{test_hr_size}' if use_test_mode else f'{target_resolution[0]}'
        save_path = os.path.join(args.output_dir, f'{model_name}_{suffix}_hr{hr_tag}_sample{sample_id:03d}_comparison.png')
        metrics = visualize_comparison(lr, hr, pred, save_path)
        all_maes.append(metrics['model_mae'])
        all_mses.append(metrics['model_mse'])
        all_bic_maes.append(metrics['bicubic_mae'])
        all_bic_mses.append(metrics['bicubic_mse'])
        all_fem_lr_maes.append(metrics['fem_lr_mae'])
        all_fem_lr_mses.append(metrics['fem_lr_mse'])
        all_ids.append(sample_id)

        # Visualize line profiles
        profile_path = os.path.join(args.output_dir, f'{model_name}_{suffix}_hr{hr_tag}_sample{sample_id:03d}_profiles.png')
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
