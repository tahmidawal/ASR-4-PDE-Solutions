#!/usr/bin/env python3

import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import yaml
import argparse

import models
import datasets
from utils import make_coord
from datasets.pde_solution_dataset import create_5_point_stencil_matrix, normalize_to_unit_range
from scipy.sparse.linalg import spsolve


def load_model(model_path, config_path=None):
    """Load trained model"""
    checkpoint = torch.load(model_path, map_location='cpu')
    model_spec = checkpoint['model']
    model = models.make(model_spec, load_sd=True)
    model = model.cuda()
    model.eval()
    return model


def generate_fem_solution(k1, k2, resolution=64):
    """Generate FEM solution for given k values"""
    A, h = create_5_point_stencil_matrix(resolution)
    
    # Create grid points for FEM (interior points only)
    x_fem = np.linspace(h, 1 - h, resolution)
    y_fem = np.linspace(h, 1 - h, resolution)
    X_fem, Y_fem = np.meshgrid(x_fem, y_fem)
    
    # Evaluate source term at interior points
    f = np.sin(2 * np.pi * k1 * X_fem) * np.sin(2 * np.pi * k2 * Y_fem)
    
    # Convert to column vector (row-major ordering)
    f_vec = f.reshape(-1, order='C')
    
    # Solve the linear system Au = f
    u_vec = spsolve(A, f_vec)
    
    # Reshape back to 2D
    u_fem = u_vec.reshape((resolution, resolution), order='C')
    
    # Normalize FEM solution to [-1, 1]
    u_fem_norm = normalize_to_unit_range(u_fem)
    
    # Convert to tensor with channel dimension
    fem_tensor = torch.FloatTensor(u_fem_norm).unsqueeze(0)  # (1, 64, 64)
    
    return fem_tensor


def generate_analytical_solution(k1, k2, resolution=256):
    """Generate analytical solution at high resolution"""
    # Create coordinate grids - USE SAME [0, 1] RANGE AS FEM!
    x = np.linspace(0, 1, resolution)
    y = np.linspace(0, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    # Analytical solution: u(x,y) = -sin(2πk₁x)sin(2πk₂y) / (4π²(k₁² + k₂²))
    u_analytical = -np.sin(2 * np.pi * k1 * X) * np.sin(2 * np.pi * k2 * Y) / (4 * np.pi**2 * (k1**2 + k2**2))
    
    # Normalize analytical solution to [-1, 1]
    u_analytical_norm = normalize_to_unit_range(u_analytical)
    
    # Convert to tensor with channel dimension
    analytical_tensor = torch.FloatTensor(u_analytical_norm).unsqueeze(0)  # (1, H, W)
    
    return analytical_tensor


def test_model_on_pde(model, fem_solution, scale_factor, hr_resolution):
    """Test model on FEM solution"""
    model.eval()
    
    with torch.no_grad():
        # Add batch dimension to input
        fem_batch = fem_solution.unsqueeze(0).cuda()  # (1, 1, 64, 64)
        
        # Generate features from FEM solution
        model.gen_feat(fem_batch)
        
        # Create coordinates for high-resolution output
        coord = make_coord((hr_resolution, hr_resolution)).cuda()
        coord = coord.unsqueeze(0)  # Add batch dimension: (1, H*W, 2)
        
        # Create cell information
        cell = torch.ones_like(coord)
        cell[:, :, 0] *= 2 / hr_resolution  # Cell width
        cell[:, :, 1] *= 2 / hr_resolution  # Cell height
        
        # Create scale information
        scale = torch.tensor([scale_factor], dtype=torch.float32).cuda()
        
        # Query high-resolution values
        pred = model.query_rgb(coord, cell, scale)
        
        # Reshape to image format
        pred = pred.view(1, hr_resolution, hr_resolution, 1)
        pred = pred.permute(0, 3, 1, 2).squeeze(0)  # (1, H, W)
        
    return pred.cpu()


def calculate_metrics(pred, gt):
    """Calculate L1 loss and PSNR"""
    l1_loss = torch.abs(pred - gt).mean().item()
    
    mse = torch.mean((pred - gt) ** 2).item()
    if mse == 0:
        psnr = float('inf')
    else:
        # For data in [-1, 1] range, peak value is 2
        psnr = 20 * np.log10(2.0 / np.sqrt(mse))
    
    return l1_loss, psnr


def visualize_results(fem, analytical, bicubic, pred, k1, k2, scale_factor, save_path):
    """Visualize and save comparison results"""
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    
    # FEM solution
    im1 = axes[0, 0].imshow(fem.squeeze().numpy(), cmap='viridis', vmin=-1, vmax=1)
    axes[0, 0].set_title(f'FEM Solution (64×64)\nk1={k1}, k2={k2}')
    axes[0, 0].axis('off')
    plt.colorbar(im1, ax=axes[0, 0], fraction=0.046)
    
    # Analytical solution (ground truth)
    im2 = axes[0, 1].imshow(analytical.squeeze().numpy(), cmap='viridis', vmin=-1, vmax=1)
    axes[0, 1].set_title(f'Analytical Solution ({analytical.shape[-1]}×{analytical.shape[-2]})')
    axes[0, 1].axis('off')
    plt.colorbar(im2, ax=axes[0, 1], fraction=0.046)
    
    # Bicubic upsampling
    im3 = axes[1, 0].imshow(bicubic.squeeze().numpy(), cmap='viridis', vmin=-1, vmax=1)
    axes[1, 0].set_title(f'Bicubic Upsampling ({scale_factor}×)')
    axes[1, 0].axis('off')
    plt.colorbar(im3, ax=axes[1, 0], fraction=0.046)
    
    # Model prediction
    im4 = axes[1, 1].imshow(pred.squeeze().numpy(), cmap='viridis', vmin=-1, vmax=1)
    axes[1, 1].set_title(f'Thera Prediction ({scale_factor}×)')
    axes[1, 1].axis('off')
    plt.colorbar(im4, ax=axes[1, 1], fraction=0.046)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Path to trained model')
    parser.add_argument('--output_dir', default='results/thera_pde', help='Output directory')
    parser.add_argument('--scale_factors', nargs='+', type=int, default=[2, 4, 6, 8], help='Scale factors to test')
    parser.add_argument('--k_values', nargs='+', type=int, default=[1, 2, 3, 4, 5, 6], help='k values to test')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load model
    print("Loading model...")
    model = load_model(args.model)
    
    # Test parameters
    fem_resolution = 64
    
    print(f"FEM Resolution: {fem_resolution}×{fem_resolution}")
    print(f"Scale factors: {args.scale_factors}")
    print(f"k values: {args.k_values}")
    print("=" * 60)
    
    results = []
    
    for scale_factor in args.scale_factors:
        hr_resolution = fem_resolution * scale_factor
        print(f"\nTesting scale factor: {scale_factor}× ({fem_resolution}×{fem_resolution} → {hr_resolution}×{hr_resolution})")
        
        for k1 in args.k_values:
            for k2 in args.k_values:
                print(f"  Testing k1={k1}, k2={k2}")
                
                # Generate FEM solution
                fem_solution = generate_fem_solution(k1, k2, fem_resolution)
                
                # Generate analytical solution (ground truth)
                analytical_solution = generate_analytical_solution(k1, k2, hr_resolution)
                
                # Bicubic upsampling
                bicubic_result = F.interpolate(
                    fem_solution.unsqueeze(0), 
                    scale_factor=scale_factor, 
                    mode='bicubic', 
                    align_corners=False
                ).squeeze(0)
                
                # Model prediction
                pred_result = test_model_on_pde(model, fem_solution, scale_factor, hr_resolution)
                
                # Calculate metrics
                bicubic_l1, bicubic_psnr = calculate_metrics(bicubic_result, analytical_solution)
                pred_l1, pred_psnr = calculate_metrics(pred_result, analytical_solution)
                
                print(f"    Bicubic  - L1: {bicubic_l1:.6f}, PSNR: {bicubic_psnr:.2f} dB")
                print(f"    Thera    - L1: {pred_l1:.6f}, PSNR: {pred_psnr:.2f} dB")
                
                # Save results
                results.append({
                    'scale': scale_factor,
                    'k1': k1,
                    'k2': k2,
                    'bicubic_l1': bicubic_l1,
                    'bicubic_psnr': bicubic_psnr,
                    'pred_l1': pred_l1,
                    'pred_psnr': pred_psnr
                })
                
                # Visualize first few cases
                if len(results) <= 12:
                    save_path = os.path.join(args.output_dir, f'pde_sr_{scale_factor}x_k{k1}_{k2}.png')
                    visualize_results(fem_solution, analytical_solution, bicubic_result, 
                                    pred_result, k1, k2, scale_factor, save_path)
    
    # Save results summary
    results_file = os.path.join(args.output_dir, 'pde_sr_results.txt')
    with open(results_file, 'w') as f:
        f.write("PDE Super-Resolution Results\n")
        f.write("=" * 80 + "\n\n")
        
        # Collect MSE values for plotting
        scale_factors_plot = []
        bicubic_mse_avg = []
        model_mse_avg = []
        
        for scale in args.scale_factors:
            f.write(f"Scale Factor: {scale}×\n")
            f.write("-" * 40 + "\n")
            
            scale_results = [r for r in results if r['scale'] == scale]
            
            # Calculate average metrics
            avg_bicubic_l1 = np.mean([r['bicubic_l1'] for r in scale_results])
            avg_bicubic_psnr = np.mean([r['bicubic_psnr'] for r in scale_results])
            avg_pred_l1 = np.mean([r['pred_l1'] for r in scale_results])
            avg_pred_psnr = np.mean([r['pred_psnr'] for r in scale_results])
            
            # Convert PSNR back to MSE for plotting
            # PSNR = 20 * log10(2 / sqrt(MSE)) for data in [-1, 1]
            # MSE = 4 / 10^(PSNR/10)
            avg_bicubic_mse = 4.0 / (10 ** (avg_bicubic_psnr / 10))
            avg_model_mse = 4.0 / (10 ** (avg_pred_psnr / 10))
            
            scale_factors_plot.append(scale)
            bicubic_mse_avg.append(avg_bicubic_mse)
            model_mse_avg.append(avg_model_mse)
            
            f.write(f"Average Bicubic  - L1: {avg_bicubic_l1:.6f}, PSNR: {avg_bicubic_psnr:.2f} dB\n")
            f.write(f"Average Thera    - L1: {avg_pred_l1:.6f}, PSNR: {avg_pred_psnr:.2f} dB\n")
            f.write(f"Improvement      - L1: {(avg_bicubic_l1 - avg_pred_l1)/avg_bicubic_l1*100:.1f}%, ")
            f.write(f"PSNR: +{avg_pred_psnr - avg_bicubic_psnr:.2f} dB\n\n")
            
            # Show individual results
            for r in scale_results[:5]:  # Show first 5
                f.write(f"  k1={r['k1']}, k2={r['k2']}: ")
                f.write(f"Bicubic PSNR={r['bicubic_psnr']:.2f}, ")
                f.write(f"Thera PSNR={r['pred_psnr']:.2f}\n")
            if len(scale_results) > 5:
                f.write(f"  ... and {len(scale_results)-5} more\n")
            f.write("\n")
    
    # Create log-log plot of MSE vs scale factor
    plt.figure(figsize=(10, 8))
    
    # Plot MSE values
    plt.loglog(scale_factors_plot, bicubic_mse_avg, 'o-', linewidth=2, markersize=10, 
               label='Bicubic', color='orange')
    plt.loglog(scale_factors_plot, model_mse_avg, 's-', linewidth=2, markersize=10, 
               label='Thera', color='blue')
    
    # Add grid
    plt.grid(True, which="both", ls="-", alpha=0.2)
    
    # Labels and title
    plt.xlabel('Scale Factor', fontsize=14)
    plt.ylabel('Mean Squared Error (MSE)', fontsize=14)
    plt.title('PDE Super-Resolution: MSE vs Scale Factor\n(64×64 FEM → High-Res Analytical)', fontsize=16)
    
    # Set x-axis ticks to show actual scale factors
    plt.xticks(scale_factors_plot, [f'{s}×' for s in scale_factors_plot])
    
    # Add legend
    plt.legend(fontsize=12, loc='upper left')
    
    # Add annotations showing improvement
    for i, scale in enumerate(scale_factors_plot):
        improvement = (bicubic_mse_avg[i] - model_mse_avg[i]) / bicubic_mse_avg[i] * 100
        y_pos = np.sqrt(bicubic_mse_avg[i] * model_mse_avg[i])  # Geometric mean for log scale
        plt.text(scale, y_pos, f'{improvement:.0f}%', 
                ha='center', va='bottom', fontsize=10, color='green')
    
    # Save the plot
    plot_path = os.path.join(args.output_dir, 'mse_vs_scale_loglog.png')
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Also create a linear-scale plot for comparison
    plt.figure(figsize=(10, 8))
    
    plt.plot(scale_factors_plot, bicubic_mse_avg, 'o-', linewidth=2, markersize=10, 
             label='Bicubic', color='orange')
    plt.plot(scale_factors_plot, model_mse_avg, 's-', linewidth=2, markersize=10, 
             label='Thera', color='blue')
    
    plt.grid(True, alpha=0.3)
    plt.xlabel('Scale Factor', fontsize=14)
    plt.ylabel('Mean Squared Error (MSE)', fontsize=14)
    plt.title('PDE Super-Resolution: MSE vs Scale Factor (Linear Scale)\n(64×64 FEM → High-Res Analytical)', fontsize=16)
    plt.xticks(scale_factors_plot)
    plt.legend(fontsize=12)
    
    # Save linear plot
    linear_plot_path = os.path.join(args.output_dir, 'mse_vs_scale_linear.png')
    plt.tight_layout()
    plt.savefig(linear_plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nResults saved to {args.output_dir}")
    print(f"- Summary: pde_sr_results.txt")
    print(f"- Log-log plot: mse_vs_scale_loglog.png")
    print(f"- Linear plot: mse_vs_scale_linear.png")
    print(f"- Sample visualizations: pde_sr_*x_k*_*.png")
    print("Inference completed!")


if __name__ == '__main__':
    main() 