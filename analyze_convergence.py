#!/usr/bin/env python3
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, List, Tuple

# Reuse analytical source/solution and solver utilities
from eval_fem_analytical5 import (
    make_grid,
    solve_poisson_fem,
    AnalyticalPoissonSolver,
)


def load_all_samples(data_root: str) -> List[Tuple[np.ndarray, np.ndarray, Dict[str, Any]]]:
    """Load all samples from the dataset."""
    meta_path = os.path.join(data_root, 'meta.json')
    with open(meta_path, 'r') as f:
        meta_data = json.load(f)
    
    samples = []
    for sample_meta in meta_data['samples']:
        sample_id = sample_meta['id']
        lr_path = os.path.join(data_root, 'lr', f"{sample_id:06d}.npy")
        hr_path = os.path.join(data_root, 'hr', f"{sample_id:06d}.npy")
        
        lr = np.load(lr_path).squeeze()
        hr = np.load(hr_path).squeeze()
        
        samples.append((lr, hr, sample_meta))
    
    return samples


def compute_sample_losses(lr: np.ndarray, hr: np.ndarray, meta: Dict[str, Any]) -> Dict[str, float]:
    """Compute losses for one sample."""
    solver = AnalyticalPoissonSolver()
    class_name = meta['class']
    params = meta['params']
    hr_size = meta['hr_size']
    lr_size = meta['lr_size']
    
    # Generate analytical solutions
    X_hr, Y_hr, _ = make_grid(hr_size)
    X_lr, Y_lr, _ = make_grid(lr_size)
    
    func_map = {
        'single_sine': solver.single_sine,
        'sine_pairs': solver.sine_pairs,
        'sine_superposition': solver.sine_superposition,
        'sine_grf': solver.sine_grf,
        'fourier_grf': solver.fourier_grf,
    }
    
    u_hr_analytical, _ = func_map[class_name](X_hr, Y_hr, params)
    u_lr_analytical, _ = func_map[class_name](X_lr, Y_lr, params)
    
    # Compute losses
    lr_mse = np.mean((lr - u_lr_analytical) ** 2)
    hr_mse = np.mean((hr - u_hr_analytical) ** 2)
    
    return {
        'lr_mse': lr_mse,
        'hr_mse': hr_mse,
        'lr_size': lr_size,
        'hr_size': hr_size,
        'scale': meta['scale'],
        'class': class_name
    }


def analyze_convergence(data_root: str, save_dir: str = None):
    """Analyze convergence behavior across all samples."""
    print("Loading samples...")
    samples = load_all_samples(data_root)
    
    print("Computing losses...")
    all_losses = []
    for i, (lr, hr, meta) in enumerate(samples):
        print(f"Processing sample {i+1}/{len(samples)}")
        losses = compute_sample_losses(lr, hr, meta)
        all_losses.append(losses)
    
    # Group by scale for convergence analysis
    scales = sorted(list(set([loss['scale'] for loss in all_losses])))
    print(f"\nFound scales: {scales}")
    
    # Create convergence plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: MSE vs grid size (h)
    ax1 = axes[0, 0]
    for scale in scales:
        scale_losses = [loss for loss in all_losses if loss['scale'] == scale]
        h_values = [2.0 / (loss['lr_size'] - 1) for loss in scale_losses]
        mse_values = [loss['lr_mse'] for loss in scale_losses]
        
        ax1.loglog(h_values, mse_values, 'o-', label=f'Scale {scale}×', markersize=8)
    
    # Add theoretical O(h²) line
    h_ref = np.array([0.01, 0.1])
    # Normalize to pass through the middle of the data
    mse_mid = np.mean([loss['lr_mse'] for loss in all_losses])
    h_mid = np.mean([2.0 / (loss['lr_size'] - 1) for loss in all_losses])
    constant = mse_mid / (h_mid ** 2)
    ax1.loglog(h_ref, constant * h_ref**2, 'k--', linewidth=2, label='O(h²)')
    
    ax1.set_xlabel('Grid spacing h')
    ax1.set_ylabel('MSE (LR FEM vs Analytical)')
    ax1.set_title('Convergence: MSE vs Grid Spacing')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot 2: MSE vs scale factor
    ax2 = axes[0, 1]
    scale_mse = {}
    for loss in all_losses:
        scale = loss['scale']
        if scale not in scale_mse:
            scale_mse[scale] = []
        scale_mse[scale].append(loss['lr_mse'])
    
    scales_sorted = sorted(scale_mse.keys())
    mean_mse = [np.mean(scale_mse[scale]) for scale in scales_sorted]
    std_mse = [np.std(scale_mse[scale]) for scale in scales_sorted]
    
    ax2.errorbar(scales_sorted, mean_mse, yerr=std_mse, fmt='o-', capsize=5, capthick=2)
    ax2.set_xlabel('Scale Factor')
    ax2.set_ylabel('Mean MSE (LR FEM vs Analytical)')
    ax2.set_title('MSE vs Scale Factor')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Class-wise MSE comparison
    ax3 = axes[1, 0]
    class_mse = {}
    for loss in all_losses:
        class_name = loss['class']
        if class_name not in class_mse:
            class_mse[class_name] = []
        class_mse[class_name].append(loss['lr_mse'])
    
    classes = list(class_mse.keys())
    class_means = [np.mean(class_mse[cls]) for cls in classes]
    class_stds = [np.std(class_mse[cls]) for cls in classes]
    
    bars = ax3.bar(classes, class_means, yerr=class_stds, capsize=5, alpha=0.7)
    ax3.set_xlabel('Function Class')
    ax3.set_ylabel('Mean MSE (LR FEM vs Analytical)')
    ax3.set_title('MSE by Function Class')
    ax3.tick_params(axis='x', rotation=45)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: Summary statistics
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Calculate summary statistics
    lr_mse_all = [loss['lr_mse'] for loss in all_losses]
    hr_mse_all = [loss['hr_mse'] for loss in all_losses]
    
    summary_text = f"""Dataset Summary Statistics

Total Samples: {len(all_losses)}
Scales: {scales}

LR FEM vs Analytical:
  Mean MSE: {np.mean(lr_mse_all):.2e}
  Std MSE: {np.std(lr_mse_all):.2e}
  Min MSE: {np.min(lr_mse_all):.2e}
  Max MSE: {np.max(lr_mse_all):.2e}

HR FEM vs Analytical:
  Mean MSE: {np.mean(hr_mse_all):.2e}
  Std MSE: {np.std(hr_mse_all):.2e}
  Min MSE: {np.min(hr_mse_all):.2e}
  Max MSE: {np.max(hr_mse_all):.2e}

Convergence Analysis:
  Expected: O(h²) rate
  Grid sizes: {sorted(list(set([loss['lr_size'] for loss in all_losses])))}
  HR size: {all_losses[0]['hr_size']}

Function Classes:
{chr(10).join([f"  {cls}: {len(class_mse[cls])} samples" for cls in classes])}
"""
    
    ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes, fontsize=10,
              verticalalignment='top', fontfamily='monospace',
              bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    
    # Save if requested
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'convergence_analysis.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved convergence analysis to {save_path}")
    
    plt.show()
    
    # Print detailed statistics
    print("\n" + "="*60)
    print("DETAILED CONVERGENCE ANALYSIS")
    print("="*60)
    
    for scale in scales:
        scale_losses = [loss for loss in all_losses if loss['scale'] == scale]
        lr_size = scale_losses[0]['lr_size']
        h = 2.0 / (lr_size - 1)
        mse_values = [loss['lr_mse'] for loss in scale_losses]
        
        print(f"\nScale {scale}× (LR: {lr_size}×{lr_size}, h = {h:.4f}):")
        print(f"  MSE: {np.mean(mse_values):.2e} ± {np.std(mse_values):.2e}")
        print(f"  Samples: {len(scale_losses)}")
    
    # Check O(h²) behavior
    print(f"\nConvergence Rate Analysis:")
    if len(scales) >= 2:
        # Compare consecutive scales
        for i in range(len(scales) - 1):
            scale1, scale2 = scales[i], scales[i+1]
            h1 = 2.0 / (384 // scale1 - 1)
            h2 = 2.0 / (384 // scale2 - 1)
            
            mse1 = np.mean([loss['lr_mse'] for loss in all_losses if loss['scale'] == scale1])
            mse2 = np.mean([loss['lr_mse'] for loss in all_losses if loss['scale'] == scale2])
            
            if mse1 > 0 and mse2 > 0:
                rate = np.log(mse1 / mse2) / np.log(h1 / h2)
                print(f"  {scale1}× → {scale2}×: rate = {rate:.2f} (expected: 2.0)")
    
    return all_losses


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Analyze FEM convergence behavior across all samples.')
    parser.add_argument('--data-root', type=str, required=True,
                        help='Path to dataset root (containing lr/, hr/, meta.json)')
    parser.add_argument('--save-dir', type=str, default=None,
                        help='Directory to save convergence analysis plots (optional)')
    
    args = parser.parse_args()
    
    analyze_convergence(args.data_root, args.save_dir)


if __name__ == '__main__':
    main() 