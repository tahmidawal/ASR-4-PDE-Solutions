#!/usr/bin/env python3
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Dict, Any, Tuple

# Reuse analytical source/solution and solver utilities
from eval_fem_analytical5 import (
    make_grid,
    solve_poisson_fem,
    AnalyticalPoissonSolver,
)


def load_sample_data(data_root: str, sample_id: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Load LR, HR, and metadata for a sample."""
    lr_path = os.path.join(data_root, 'lr', f"{sample_id:06d}.npy")
    hr_path = os.path.join(data_root, 'hr', f"{sample_id:06d}.npy")
    meta_path = os.path.join(data_root, 'meta.json')
    
    lr = np.load(lr_path)
    hr = np.load(hr_path)
    
    with open(meta_path, 'r') as f:
        meta_data = json.load(f)
    
    # Find the specific sample metadata
    sample_meta = None
    for sample in meta_data['samples']:
        if sample['id'] == sample_id:
            sample_meta = sample
            break
    
    if sample_meta is None:
        raise ValueError(f"Sample {sample_id} not found in metadata")
    
    return lr.squeeze(), hr.squeeze(), sample_meta


def compute_losses(u_pred: np.ndarray, u_true: np.ndarray) -> Dict[str, float]:
    """Compute various loss metrics between predicted and true solutions."""
    # Ensure same shape for comparison
    if u_pred.shape != u_true.shape:
        # Resize u_pred to match u_true
        from scipy.interpolate import RegularGridInterpolator
        
        h_pred, w_pred = u_pred.shape
        h_true, w_true = u_true.shape
        
        x_pred = np.linspace(-1, 1, w_pred)
        y_pred = np.linspace(-1, 1, h_pred)
        
        x_true = np.linspace(-1, 1, w_true)
        y_true = np.linspace(-1, 1, h_true)
        
        interpolator = RegularGridInterpolator((y_pred, x_pred), u_pred, 
                                             method='linear', bounds_error=False, fill_value=0)
        
        X_true, Y_true = np.meshgrid(x_true, y_true, indexing='ij')
        points = np.column_stack([Y_true.ravel(), X_true.ravel()])
        u_pred_resized = interpolator(points).reshape(h_true, w_true)
    else:
        u_pred_resized = u_pred
    
    # Compute losses
    mse = np.mean((u_pred_resized - u_true) ** 2)
    mae = np.mean(np.abs(u_pred_resized - u_true))
    l2_error = np.sqrt(np.sum((u_pred_resized - u_true) ** 2))
    
    # PSNR (assuming values are in reasonable range)
    if mse > 0:
        psnr = 20 * np.log10(np.max(np.abs(u_true)) / np.sqrt(mse))
    else:
        psnr = float('inf')
    
    return {
        'MSE': mse,
        'MAE': mae,
        'L2_Error': l2_error,
        'PSNR': psnr
    }


def visualize_sample(data_root: str, sample_id: int, save_dir: str = None):
    """Visualize one sample showing source, LR, HR, and analytical solutions with losses."""
    
    # Load data
    lr, hr, meta = load_sample_data(data_root, sample_id)
    
    # Get analytical solution for comparison
    solver = AnalyticalPoissonSolver()
    class_name = meta['class']
    params = meta['params']
    scale = meta['scale']
    hr_size = meta['hr_size']
    lr_size = meta['lr_size']
    
    # Generate analytical solutions at both resolutions
    X_hr, Y_hr, _ = make_grid(hr_size)
    X_lr, Y_lr, _ = make_grid(lr_size)
    
    # Get analytical solutions
    func_map = {
        'single_sine': solver.single_sine,
        'sine_pairs': solver.sine_pairs,
        'sine_superposition': solver.sine_superposition,
        'sine_grf': solver.sine_grf,
        'fourier_grf': solver.fourier_grf,
    }
    
    u_hr_analytical, f_hr = func_map[class_name](X_hr, Y_hr, params)
    u_lr_analytical, f_lr = func_map[class_name](X_lr, Y_lr, params)
    
    # Compute losses
    lr_losses = compute_losses(lr, u_lr_analytical)
    hr_losses = compute_losses(hr, u_hr_analytical)
    
    # Create visualization
    fig = plt.figure(figsize=(20, 12))
    gs = gridspec.GridSpec(2, 4, height_ratios=[1, 1], hspace=0.3, wspace=0.3)
    
    # Row 1: Source and LR comparison
    # Source (LR resolution)
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.contourf(X_lr, Y_lr, f_lr, levels=30, cmap='RdBu_r')
    ax1.contour(X_lr, Y_lr, f_lr, levels=10, colors='k', alpha=0.3, linewidths=0.5)
    ax1.set_title(f'Source f(x,y)\n(LR grid: {lr_size}×{lr_size})', fontsize=12)
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_aspect('equal')
    plt.colorbar(im1, ax=ax1, fraction=0.046)
    
    # LR FEM solution
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.contourf(X_lr, Y_lr, lr, levels=30, cmap='RdBu_r')
    ax2.contour(X_lr, Y_lr, lr, levels=10, colors='k', alpha=0.3, linewidths=0.5)
    ax2.set_title(f'LR FEM Solution\n(Scale: {scale}×)', fontsize=12)
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_aspect('equal')
    plt.colorbar(im2, ax=ax2, fraction=0.046)
    
    # LR Analytical solution
    ax3 = fig.add_subplot(gs[0, 2])
    im3 = ax3.contourf(X_lr, Y_lr, u_lr_analytical, levels=30, cmap='RdBu_r')
    ax3.contour(X_lr, Y_lr, u_lr_analytical, levels=10, colors='k', alpha=0.3, linewidths=0.5)
    ax3.set_title('LR Analytical Solution', fontsize=12)
    ax3.set_xlabel('x')
    ax3.set_ylabel('y')
    ax3.set_aspect('equal')
    plt.colorbar(im3, ax=ax3, fraction=0.046)
    
    # LR Error
    ax4 = fig.add_subplot(gs[0, 3])
    lr_error = np.abs(lr - u_lr_analytical)
    im4 = ax4.contourf(X_lr, Y_lr, lr_error, levels=30, cmap='hot')
    ax4.set_title('LR FEM vs Analytical Error', fontsize=12)
    ax4.set_xlabel('x')
    ax4.set_ylabel('y')
    ax4.set_aspect('equal')
    plt.colorbar(im4, ax=ax4, fraction=0.046)
    
    # Row 2: HR comparison
    # HR FEM solution
    ax5 = fig.add_subplot(gs[1, 0])
    im5 = ax5.contourf(X_hr, Y_hr, hr, levels=30, cmap='RdBu_r')
    ax5.contour(X_hr, Y_hr, hr, levels=10, colors='k', alpha=0.3, linewidths=0.5)
    ax5.set_title(f'HR FEM Solution\n({hr_size}×{hr_size})', fontsize=12)
    ax5.set_xlabel('x')
    ax5.set_ylabel('y')
    ax5.set_aspect('equal')
    plt.colorbar(im5, ax=ax5, fraction=0.046)
    
    # HR Analytical solution
    ax6 = fig.add_subplot(gs[1, 1])
    im6 = ax6.contourf(X_hr, Y_hr, u_hr_analytical, levels=30, cmap='RdBu_r')
    ax6.contour(X_hr, Y_hr, u_hr_analytical, levels=10, colors='k', alpha=0.3, linewidths=0.5)
    ax6.set_title('HR Analytical Solution', fontsize=12)
    ax6.set_xlabel('x')
    ax6.set_ylabel('y')
    ax6.set_aspect('equal')
    plt.colorbar(im6, ax=ax6, fraction=0.046)
    
    # HR Error
    ax7 = fig.add_subplot(gs[1, 2])
    hr_error = np.abs(hr - u_hr_analytical)
    im7 = ax7.contourf(X_hr, Y_hr, hr_error, levels=30, cmap='hot')
    ax7.set_title('HR FEM vs Analytical Error', fontsize=12)
    ax7.set_xlabel('x')
    ax7.set_ylabel('y')
    ax7.set_aspect('equal')
    plt.colorbar(im7, ax=ax7, fraction=0.046)
    
    # Loss metrics table
    ax8 = fig.add_subplot(gs[1, 3])
    ax8.axis('off')
    
    # Create loss summary text
    loss_text = f"""Loss Metrics Summary

LR FEM vs Analytical:
  MSE: {lr_losses['MSE']:.2e}
  MAE: {lr_losses['MAE']:.2e}
  L2 Error: {lr_losses['L2_Error']:.2e}
  PSNR: {lr_losses['PSNR']:.2f} dB

HR FEM vs Analytical:
  MSE: {hr_losses['MSE']:.2e}
  MAE: {hr_losses['MAE']:.2e}
  L2 Error: {hr_losses['L2_Error']:.2e}
  PSNR: {hr_losses['PSNR']:.2f} dB

Sample Info:
  Class: {class_name}
  Scale: {scale}×
  LR: {lr_size}×{lr_size}
  HR: {hr_size}×{hr_size}
  Params: {json.dumps(params, indent=2)}
"""
    
    ax8.text(0.05, 0.95, loss_text, transform=ax8.transAxes, fontsize=10,
              verticalalignment='top', fontfamily='monospace',
              bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    # Main title
    fig.suptitle(f'FEM Sample {sample_id:06d} Visualization\n{class_name} - Scale {scale}×', 
                  fontsize=16, fontweight='bold')
    
    # Save if requested
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f'sample_{sample_id:06d}_visualization.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    
    plt.show()
    
    return lr_losses, hr_losses


def visualize_all_samples(data_root: str, save_dir: str = None, max_samples: int = None):
    """Visualize all samples in the dataset."""
    
    meta_path = os.path.join(data_root, 'meta.json')
    with open(meta_path, 'r') as f:
        meta_data = json.load(f)
    
    samples = meta_data['samples']
    if max_samples:
        samples = samples[:max_samples]
    
    print(f"Visualizing {len(samples)} samples...")
    
    all_lr_losses = []
    all_hr_losses = []
    
    for i, sample in enumerate(samples):
        print(f"\nVisualizing sample {i+1}/{len(samples)}: {sample['id']}")
        try:
            lr_losses, hr_losses = visualize_sample(data_root, sample['id'], save_dir)
            all_lr_losses.append(lr_losses)
            all_hr_losses.append(hr_losses)
        except Exception as e:
            print(f"Error visualizing sample {sample['id']}: {e}")
            continue
    
    # Print summary statistics
    if all_lr_losses and all_hr_losses:
        print("\n" + "="*60)
        print("SUMMARY STATISTICS")
        print("="*60)
        
        # LR losses summary
        lr_mse = [loss['MSE'] for loss in all_lr_losses]
        lr_mae = [loss['MAE'] for loss in all_lr_losses]
        lr_psnr = [loss['PSNR'] for loss in all_lr_losses]
        
        print(f"LR FEM vs Analytical (n={len(all_lr_losses)}):")
        print(f"  MSE: {np.mean(lr_mse):.2e} ± {np.std(lr_mse):.2e}")
        print(f"  MAE: {np.mean(lr_mae):.2e} ± {np.std(lr_mae):.2e}")
        print(f"  PSNR: {np.mean(lr_psnr):.2f} ± {np.std(lr_psnr):.2f} dB")
        
        # HR losses summary
        hr_mse = [loss['MSE'] for loss in all_hr_losses]
        hr_mae = [loss['MAE'] for loss in all_hr_losses]
        hr_psnr = [loss['PSNR'] for loss in all_hr_losses]
        
        print(f"\nHR FEM vs Analytical (n={len(all_hr_losses)}):")
        print(f"  MSE: {np.mean(hr_mse):.2e} ± {np.std(hr_mse):.2e}")
        print(f"  MAE: {np.mean(hr_mae):.2e} ± {np.std(hr_mae):.2e}")
        print(f"  PSNR: {np.mean(hr_psnr):.2f} ± {np.std(hr_psnr):.2f} dB")
        
        # Convergence check (O(h²) behavior)
        print(f"\nConvergence Analysis:")
        print(f"  Expected: O(h²) convergence rate")
        print(f"  LR grid sizes: {[meta['lr_size'] for meta in samples]}")
        print(f"  HR grid size: {samples[0]['hr_size']}")
        
        # Check if errors decrease with resolution
        lr_errors = [loss['MSE'] for loss in all_lr_losses]
        hr_errors = [loss['MSE'] for loss in all_hr_losses]
        
        if len(set([meta['lr_size'] for meta in samples])) > 1:
            print(f"  Note: Multiple LR resolutions present for convergence analysis")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize FEM samples with source, solutions, and losses.')
    parser.add_argument('--data-root', type=str, required=True,
                        help='Path to dataset root (containing lr/, hr/, meta.json)')
    parser.add_argument('--sample-id', type=int, default=None,
                        help='Specific sample ID to visualize (if not provided, visualize all)')
    parser.add_argument('--save-dir', type=str, default=None,
                        help='Directory to save visualizations (optional)')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Maximum number of samples to visualize (for all mode)')
    
    args = parser.parse_args()
    
    if args.sample_id is not None:
        # Visualize specific sample
        visualize_sample(args.data_root, args.sample_id, args.save_dir)
    else:
        # Visualize all samples
        visualize_all_samples(args.data_root, args.save_dir, args.max_samples)


if __name__ == '__main__':
    main() 