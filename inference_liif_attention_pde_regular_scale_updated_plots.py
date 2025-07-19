import argparse
import os
import yaml
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.sparse.linalg import spsolve

import models
from utils import make_coord
from datasets.pde_solution_dataset import create_5_point_stencil_matrix, normalize_to_unit_range


def load_model(model_path, device='cuda'):
    """Load the trained LIIF-Attention model"""
    checkpoint = torch.load(model_path, map_location=device)
    model = models.make(checkpoint['model'], load_sd=True).to(device)
    model.eval()
    return model


def generate_pde_data(k1, k2, fem_size=64, device='cuda'):
    """Generate FEM solution and source term for given k values"""
    # Generate FEM solution
    N = fem_size
    A, h = create_5_point_stencil_matrix(N)
    
    x_fem = np.linspace(h, 1 - h, N)
    y_fem = np.linspace(h, 1 - h, N)
    X_fem, Y_fem = np.meshgrid(x_fem, y_fem)
    
    # Source term at FEM points
    f_fem = np.sin(2 * np.pi * k1 * X_fem) * np.sin(2 * np.pi * k2 * Y_fem)
    f_vec = f_fem.reshape(-1, order='C')
    
    # Solve FEM
    u_vec = spsolve(A, f_vec)
    u_fem = u_vec.reshape((N, N), order='C')
    
    # Normalize to match training data
    u_fem_norm = normalize_to_unit_range(u_fem)
    
    # Convert to tensor
    fem_tensor = torch.FloatTensor(u_fem_norm).unsqueeze(0).unsqueeze(0).to(device)
    
    # Generate high-res source term (for attention)
    source_res = 512
    x_source = np.linspace(0, 1, source_res)
    y_source = np.linspace(0, 1, source_res)
    X_source, Y_source = np.meshgrid(x_source, y_source)
    f_source = np.sin(2 * np.pi * k1 * X_source) * np.sin(2 * np.pi * k2 * Y_source)
    
    source_tensor = torch.FloatTensor(f_source).unsqueeze(0).unsqueeze(0).to(device)
    
    return fem_tensor, source_tensor


def generate_analytical_solution(k1, k2, resolution):
    """Generate analytical solution at given resolution using FEM coordinate system"""
    # Use same coordinate system as FEM (interior points only)
    h = 1.0 / (resolution + 1)  # Grid spacing
    x = np.linspace(h, 1 - h, resolution)  # Interior points only
    y = np.linspace(h, 1 - h, resolution)
    X, Y = np.meshgrid(x, y)
    
    # Analytical solution
    u_analytical = -np.sin(2 * np.pi * k1 * X) * np.sin(2 * np.pi * k2 * Y) / (4 * np.pi**2 * (k1**2 + k2**2))
    
    # Normalize to match training data
    from datasets.pde_solution_dataset import normalize_to_unit_range
    u_analytical_norm = normalize_to_unit_range(u_analytical)
        
    return u_analytical_norm


def super_resolve(model, fem_input, source_input, scale, device='cuda'):
    """Super-resolve using LIIF-Attention model"""
    h = int(fem_input.shape[-2] * scale)
    w = int(fem_input.shape[-1] * scale)
    
    coord = make_coord((h, w)).to(device).unsqueeze(0)
    cell = torch.ones_like(coord)
    cell[:, :, 0] *= 2 / h
    cell[:, :, 1] *= 2 / w
    
    scale_tensor = torch.tensor([scale], dtype=torch.float32).to(device)
    
    with torch.no_grad():
        pred = model(fem_input, source_input, coord, cell, scale=scale_tensor)
    
    # Reshape to image
    pred = pred.reshape(h, w, 1).squeeze(-1)
    
    return pred.cpu().numpy()


def bicubic_upsample(fem_input, scale):
    """Bicubic upsampling baseline"""
    h = int(fem_input.shape[-2] * scale)
    w = int(fem_input.shape[-1] * scale)
    
    bicubic = F.interpolate(fem_input, size=(h, w), mode='bicubic', align_corners=False)
    return bicubic.squeeze().cpu().numpy()


def compute_mse(pred, gt):
    """Compute MSE between prediction and ground truth"""
    return np.mean((pred - gt) ** 2)


def plot_results(scales, liif_mse_values, bicubic_mse_values, fem_actual_mse_values, save_path):
    """Plot MSE vs scale results for all methods"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Log-log plot
    ax1.loglog(scales, liif_mse_values, 'o-', linewidth=2, markersize=8, label='LIIF-Attention (Scale 1: FEM Input)', color='blue')
    ax1.loglog(scales, bicubic_mse_values, 's-', linewidth=2, markersize=8, label='Bicubic (Scale 1: FEM Input)', color='red')
    ax1.loglog(scales, fem_actual_mse_values, 'v-', linewidth=2, markersize=8, label='FEM (Actual Resolution)', color='orange')
    ax1.set_xlabel('Scale Factor', fontsize=12)
    ax1.set_ylabel('MSE vs Analytical Solution', fontsize=12)
    ax1.set_title('MSE vs Scale - Scale 1: FEM Input Quality, Scale >1: Super-Resolution', fontsize=14)
    ax1.grid(True, which='both', alpha=0.3)
    ax1.legend()
    
    # Linear plot
    ax2.plot(scales, liif_mse_values, 'o-', linewidth=2, markersize=8, label='LIIF-Attention (Scale 1: FEM Input)', color='blue')
    ax2.plot(scales, bicubic_mse_values, 's-', linewidth=2, markersize=8, label='Bicubic (Scale 1: FEM Input)', color='red')
    ax2.plot(scales, fem_actual_mse_values, 'v-', linewidth=2, markersize=8, label='FEM (Actual Resolution)', color='orange')
    ax2.set_xlabel('Scale Factor', fontsize=12)
    ax2.set_ylabel('MSE vs Analytical Solution', fontsize=12)
    ax2.set_title('MSE vs Scale - Scale 1: FEM Input Quality, Scale >1: Super-Resolution', fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_loss_ratios(scales, liif_mse_values, bicubic_mse_values, fem_actual_mse_values, save_path):
    """Plot histogram of loss ratios between consecutive scales (lower_scale/higher_scale)"""
    # Define the scale pairs for ratio calculation (lower/higher)
    scale_pairs = []
    scale_labels = []
    
    for i in range(len(scales) - 1):
        lower_scale = scales[i]
        higher_scale = scales[i + 1]
        scale_pairs.append((lower_scale, higher_scale))
        scale_labels.append(f'{lower_scale}x/{higher_scale}x')
    
    # Find indices for these scales
    scale_indices = {}
    for scale in scales:
        scale_indices[scale] = scales.index(scale)
    
    # Calculate ratios for consecutive scales
    if len(scale_pairs) > 0:
        fig, axes = plt.subplots(1, len(scale_pairs), figsize=(6 * len(scale_pairs), 6))
        if len(scale_pairs) == 1:
            axes = [axes]  # Make it a list for consistency
        
        methods = ['LIIF-Attention', 'Bicubic', 'FEM (Actual Resolution)']
        colors = ['blue', 'red', 'orange']
        mse_data = [liif_mse_values, bicubic_mse_values, fem_actual_mse_values]
        
        for i, (lower_scale, higher_scale) in enumerate(scale_pairs):
            lower_idx = scale_indices[lower_scale]
            higher_idx = scale_indices[higher_scale]
            
            ratios = []
            method_labels = []
            
            for method, color, mse_values in zip(methods, colors, mse_data):
                if mse_values[higher_idx] > 0:  # Avoid division by zero
                    ratio = mse_values[lower_idx] / mse_values[higher_idx]  # lower/higher
                    ratios.append(ratio)
                    method_labels.append(method)
            
            # Create bar plot
            bars = axes[i].bar(range(len(ratios)), ratios, color=colors[:len(ratios)], alpha=0.7)
            axes[i].set_xlabel('Method', fontsize=12)
            axes[i].set_ylabel('Loss Ratio', fontsize=12)
            axes[i].set_title(f'Loss Ratio: {scale_labels[i]}', fontsize=14)
            axes[i].set_xticks(range(len(ratios)))
            axes[i].set_xticklabels(method_labels, rotation=45, ha='right')
            axes[i].grid(True, alpha=0.3)
            
            # Add value labels on bars
            for j, (bar, ratio) in enumerate(zip(bars, ratios)):
                axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{ratio:.3f}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        print("Warning: Cannot create loss ratio plot - need at least 2 scales")


def generate_fem_solution(k1, k2, resolution):
    """Generate FEM solution at specified resolution"""
    # Create FEM matrix for interior points
    A, h = create_5_point_stencil_matrix(resolution)
    
    # Create grid for interior points only (excluding boundaries)
    x_fem = np.linspace(h, 1 - h, resolution)
    y_fem = np.linspace(h, 1 - h, resolution)
    X_fem, Y_fem = np.meshgrid(x_fem, y_fem)
    
    # Create forcing function at interior points
    f_fem = np.sin(2 * np.pi * k1 * X_fem) * np.sin(2 * np.pi * k2 * Y_fem)
    
    # Solve FEM (flatten in row-major order)
    f_vec = f_fem.reshape(-1, order='C')
    u_vec = spsolve(A, f_vec)
    u_interior = u_vec.reshape((resolution, resolution), order='C')
    
    # Add boundary conditions (zeros) to get full grid
    u_full = np.zeros((resolution + 2, resolution + 2))
    u_full[1:-1, 1:-1] = u_interior
    
    # Normalize to match training data
    u_normalized = normalize_to_unit_range(u_full)
    
    return u_normalized


def generate_fem_and_source(k1, k2, resolution_lr=64, resolution_hr=512):
    """Generate FEM solution and source term for given k values"""
    # Generate FEM solution
    fem_solution = generate_fem_solution(k1, k2, resolution_lr)
    
    # Generate high-resolution source term
    x_hr = np.linspace(0, 1, resolution_hr)
    y_hr = np.linspace(0, 1, resolution_hr)
    X_hr, Y_hr = np.meshgrid(x_hr, y_hr)
    source_hr = np.sin(2 * np.pi * k1 * X_hr) * np.sin(2 * np.pi * k2 * Y_hr)
    
    # Normalize to match training data
    source_hr_normalized = normalize_to_unit_range(source_hr)
    
    return fem_solution, source_hr_normalized


def save_comparison_images(fem_input, liif_pred, bicubic_pred, fem_actual, gt, k1, k2, scale, save_dir):
    """Save visual comparison of all methods with MSE values and 1D cross-sections"""
    fig = plt.figure(figsize=(30, 12))
    
    # Create grid for subplots
    gs = fig.add_gridspec(3, 5, height_ratios=[1, 1, 0.5], hspace=0.3, wspace=0.3)
    
    # FEM input (upsampled for visualization)
    fem_vis = F.interpolate(fem_input, size=liif_pred.shape, mode='bilinear', align_corners=False)
    fem_vis = fem_vis.squeeze().cpu().numpy()
    
    # Compute MSE values
    fem_mse = compute_mse(fem_vis, gt)
    liif_mse = compute_mse(liif_pred, gt)
    bicubic_mse = compute_mse(bicubic_pred, gt)
    fem_actual_mse = compute_mse(fem_actual, gt)
    
    # First row: 2D images
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(fem_vis, cmap='viridis', vmin=-1, vmax=1)
    ax1.set_title(f'FEM Input (64x64)\nMSE: {fem_mse:.6f}', fontsize=12)
    ax1.axis('off')
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(liif_pred, cmap='viridis', vmin=-1, vmax=1)
    ax2.set_title(f'LIIF-Attention ({liif_pred.shape[0]}x{liif_pred.shape[1]})\nMSE: {liif_mse:.6f}', fontsize=12)
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    
    ax3 = fig.add_subplot(gs[0, 2])
    im3 = ax3.imshow(bicubic_pred, cmap='viridis', vmin=-1, vmax=1)
    ax3.set_title(f'Bicubic ({bicubic_pred.shape[0]}x{bicubic_pred.shape[1]})\nMSE: {bicubic_mse:.6f}', fontsize=12)
    ax3.axis('off')
    plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)
    
    ax4 = fig.add_subplot(gs[0, 3])
    im4 = ax4.imshow(fem_actual, cmap='viridis', vmin=-1, vmax=1)
    ax4.set_title(f'FEM Actual ({fem_actual.shape[0]}x{fem_actual.shape[1]})\nMSE: {fem_actual_mse:.6f}', fontsize=12)
    ax4.axis('off')
    plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)
    
    ax5 = fig.add_subplot(gs[0, 4])
    im5 = ax5.imshow(gt, cmap='viridis', vmin=-1, vmax=1)
    ax5.set_title(f'Ground Truth ({gt.shape[0]}x{gt.shape[1]})\nMSE: 0.0', fontsize=12)
    ax5.axis('off')
    plt.colorbar(im5, ax=ax5, fraction=0.046, pad=0.04)
    
    # Second row: Error maps
    ax6 = fig.add_subplot(gs[1, 0])
    error_fem = np.abs(fem_vis - gt)
    im6 = ax6.imshow(error_fem, cmap='hot', vmin=0, vmax=0.5)
    ax6.set_title(f'FEM Input Error\nMax: {np.max(error_fem):.4f}', fontsize=12)
    ax6.axis('off')
    plt.colorbar(im6, ax=ax6, fraction=0.046, pad=0.04)
    
    ax7 = fig.add_subplot(gs[1, 1])
    error_liif = np.abs(liif_pred - gt)
    im7 = ax7.imshow(error_liif, cmap='hot', vmin=0, vmax=0.5)
    ax7.set_title(f'LIIF-Attention Error\nMax: {np.max(error_liif):.4f}', fontsize=12)
    ax7.axis('off')
    plt.colorbar(im7, ax=ax7, fraction=0.046, pad=0.04)
    
    ax8 = fig.add_subplot(gs[1, 2])
    error_bicubic = np.abs(bicubic_pred - gt)
    im8 = ax8.imshow(error_bicubic, cmap='hot', vmin=0, vmax=0.5)
    ax8.set_title(f'Bicubic Error\nMax: {np.max(error_bicubic):.4f}', fontsize=12)
    ax8.axis('off')
    plt.colorbar(im8, ax=ax8, fraction=0.046, pad=0.04)
    
    ax9 = fig.add_subplot(gs[1, 3])
    error_fem_actual = np.abs(fem_actual - gt)
    im9 = ax9.imshow(error_fem_actual, cmap='hot', vmin=0, vmax=0.5)
    ax9.set_title(f'FEM Actual Error\nMax: {np.max(error_fem_actual):.4f}', fontsize=12)
    ax9.axis('off')
    plt.colorbar(im9, ax=ax9, fraction=0.046, pad=0.04)
    
    # Leave the last subplot in second row empty
    ax10 = fig.add_subplot(gs[1, 4])
    ax10.axis('off')
    
    # Third row: 1D cross-sections (horizontal slice at y=height//2)
    ax_cross = fig.add_subplot(gs[2, :])
    
    # Get center slice
    center_y = gt.shape[0] // 2
    
    # Extract 1D slices
    x_coords = np.arange(gt.shape[1])
    fem_slice = fem_vis[center_y, :]
    liif_slice = liif_pred[center_y, :]
    bicubic_slice = bicubic_pred[center_y, :]
    fem_actual_slice = fem_actual[center_y, :]
    gt_slice = gt[center_y, :]
    
    # Plot 1D cross-sections
    ax_cross.plot(x_coords, gt_slice, 'k-', linewidth=2, label='Ground Truth', alpha=0.8)
    ax_cross.plot(x_coords, fem_slice, 'g--', linewidth=2, label=f'FEM Input (MSE: {fem_mse:.6f})', alpha=0.8)
    ax_cross.plot(x_coords, liif_slice, 'b-', linewidth=2, label=f'LIIF-Attention (MSE: {liif_mse:.6f})', alpha=0.8)
    ax_cross.plot(x_coords, bicubic_slice, 'r--', linewidth=2, label=f'Bicubic (MSE: {bicubic_mse:.6f})', alpha=0.8)
    ax_cross.plot(x_coords, fem_actual_slice, 'm-.', linewidth=2, label=f'FEM Actual (MSE: {fem_actual_mse:.6f})', alpha=0.8)
    
    ax_cross.set_xlabel('x coordinate', fontsize=12)
    ax_cross.set_ylabel('Solution value', fontsize=12)
    ax_cross.set_title(f'1D Cross-section at y={center_y} (center)', fontsize=14)
    ax_cross.grid(True, alpha=0.3)
    ax_cross.legend(fontsize=10)
    ax_cross.set_ylim([-1.2, 1.2])
    
    plt.suptitle(f'k1={k1}, k2={k2}, Scale={scale}x - MSE Comparison', fontsize=16)
    
    filename = f'comparison_k1_{k1}_k2_{k2}_scale_{scale}.png'
    plt.savefig(os.path.join(save_dir, filename), dpi=150, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Inference for LIIF-Attention on PDE solutions')
    parser.add_argument('--model', required=True, help='Path to trained model checkpoint')
    parser.add_argument('--k_combinations', type=int, nargs='+', 
                       default=[1, 2, 3, 4, 5, 6],
                       help='k values to test (will test all combinations)')
    parser.add_argument('--scales', type=float, nargs='+', 
                       default=[1, 2, 3, 4, 5, 6, 7, 8],
                       help='Scale factors to test')
    parser.add_argument('--output_dir', default='./results/liif_attention_pde_inference',
                       help='Directory to save results')
    parser.add_argument('--device', default='cuda', help='Device to use')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load model
    print(f"Loading model from {args.model}")
    model = load_model(args.model, args.device)
    
    # Generate all k combinations
    k_combinations = [(k1, k2) for k1 in args.k_combinations for k2 in args.k_combinations]
    print(f"Testing {len(k_combinations)} k combinations: {k_combinations}")
    
    # Test different scales
    liif_mse_values = []
    bicubic_mse_values = []
    fem_actual_mse_values = [] # Added for FEM Actual Resolution MSE
    
    for scale in args.scales:
        print(f"\nTesting scale {scale}x...")
        
        scale_liif_mse = []
        scale_bicubic_mse = []
        scale_fem_actual_mse = [] # Initialize for FEM Actual Resolution MSE
        
        for i, (k1, k2) in enumerate(k_combinations):
            print(f"  k1={k1}, k2={k2} ({i+1}/{len(k_combinations)})")
            
            # Generate input data (training data)
            fem_input, source_input = generate_pde_data(k1, k2, device=args.device)
            
            # Generate HIGH-RESOLUTION ground truth once (consistent reference)
            gt_high_res = generate_analytical_solution(k1, k2, 512)  # High resolution reference
            
            # Downsample to target resolution for fair comparison
            resolution = int(64 * scale)
            if resolution != 512:
                gt_tensor = torch.from_numpy(gt_high_res).unsqueeze(0).unsqueeze(0).float()
                gt_resized = F.interpolate(gt_tensor, size=(resolution, resolution), mode='bicubic', align_corners=False)
                gt = gt_resized.squeeze().numpy()
            else:
                gt = gt_high_res
            
            # Generate the actual FEM solution at 64x64 (baseline quality)
            fem_solution_64 = generate_fem_solution(k1, k2, 64)
            if fem_solution_64.shape != (64, 64):
                fem_solution_tensor = torch.from_numpy(fem_solution_64).unsqueeze(0).unsqueeze(0).float()
                fem_solution_resized = F.interpolate(fem_solution_tensor, size=(64, 64), mode='bilinear', align_corners=False)
                fem_solution_64 = fem_solution_resized.squeeze().numpy()
            
            # Always use the model's prediction for LIIF
            liif_pred = super_resolve(model, fem_input, source_input, scale, args.device)
            
            # Bicubic uses actual FEM solution
            fem_solution_tensor = torch.from_numpy(fem_solution_64).unsqueeze(0).unsqueeze(0).float().to(args.device)
            bicubic_pred = bicubic_upsample(fem_solution_tensor, scale)
            
            # Generate FEM solution at actual resolution
            fem_actual = generate_fem_solution(k1, k2, resolution)
            
            # Resize FEM solution to match ground truth resolution if needed
            if fem_actual.shape != gt.shape:
                fem_actual_tensor = torch.from_numpy(fem_actual).unsqueeze(0).unsqueeze(0).float()
                fem_actual_resized = F.interpolate(fem_actual_tensor, size=gt.shape, mode='bilinear', align_corners=False)
                fem_actual = fem_actual_resized.squeeze().numpy()
            
            # Compute MSE for all methods (always compared to analytical solution)
            liif_mse = compute_mse(liif_pred, gt)
            bicubic_mse = compute_mse(bicubic_pred, gt)
            fem_actual_mse = compute_mse(fem_actual, gt)
            
            scale_liif_mse.append(liif_mse)
            scale_bicubic_mse.append(bicubic_mse)
            scale_fem_actual_mse.append(fem_actual_mse)
            
            # Save comparison images for all scales >= 2 and selected k combinations
            if scale >= 2 and (k1, k2) in [(2, 3), (3, 4), (4, 5)]:
                save_comparison_images(fem_input, liif_pred, bicubic_pred, fem_actual, gt, k1, k2, scale, args.output_dir)
        
        # Average across all k combinations
        mean_liif_mse = np.mean(scale_liif_mse)
        mean_bicubic_mse = np.mean(scale_bicubic_mse)
        mean_fem_actual_mse = np.mean(scale_fem_actual_mse) # Average FEM Actual Resolution MSE
        
        liif_mse_values.append(mean_liif_mse)
        bicubic_mse_values.append(mean_bicubic_mse)
        fem_actual_mse_values.append(mean_fem_actual_mse) # Append FEM Actual Resolution MSE
        
        if scale == 1:
            print(f"  Mean FEM Input Quality (all methods): {mean_liif_mse:.6f}")
            print(f"  Mean FEM (Actual Resolution) MSE: {mean_fem_actual_mse:.6f}")
            print(f"  Note: At scale 1, LIIF-Attention and Bicubic both show FEM input quality")
        else:
            print(f"  Mean LIIF-Attention MSE: {mean_liif_mse:.6f}")
            print(f"  Mean Bicubic MSE: {mean_bicubic_mse:.6f}")
            print(f"  Mean FEM (Actual Resolution) MSE: {mean_fem_actual_mse:.6f}")
            print(f"  Improvement (Bicubic/LIIF): {mean_bicubic_mse/mean_liif_mse:.2f}x")
            print(f"  Improvement (FEM Actual/LIIF): {mean_fem_actual_mse/mean_liif_mse:.2f}x")
    
    # Plot MSE vs scale for all methods
    plot_path = os.path.join(args.output_dir, 'mse_vs_scale_comparison.png')
    plot_results(args.scales, liif_mse_values, bicubic_mse_values, fem_actual_mse_values, plot_path)

    # Plot loss ratios
    loss_ratio_path = os.path.join(args.output_dir, 'loss_ratio_comparison.png')
    plot_loss_ratios(args.scales, liif_mse_values, bicubic_mse_values, fem_actual_mse_values, loss_ratio_path)
    
    # Save numerical results
    results_file = os.path.join(args.output_dir, 'results_comparison.txt')
    with open(results_file, 'w') as f:
        f.write(f"LIIF-Attention vs Bicubic PDE Inference Results\n")
        f.write(f"k combinations tested: {k_combinations}\n")
        f.write(f"Number of combinations: {len(k_combinations)}\n")
        f.write("Scale\tLIIF-Attention MSE\tBicubic MSE\tFEM (Actual Resolution) MSE\tImprovement (Bicubic/LIIF)\tImprovement (FEM Actual/LIIF)\n")
        for scale, liif_mse, bicubic_mse, fem_actual_mse in zip(args.scales, liif_mse_values, bicubic_mse_values, fem_actual_mse_values):
            improvement_bicubic = bicubic_mse / liif_mse if liif_mse > 0 else float('inf')
            improvement_fem_actual = fem_actual_mse / liif_mse if liif_mse > 0 else float('inf')
            f.write(f"{scale}\t{liif_mse:.6e}\t{bicubic_mse:.6e}\t{fem_actual_mse:.6e}\t{improvement_bicubic:.2f}x\t{improvement_fem_actual:.2f}x\n")
    
    print(f"\nResults saved to {args.output_dir}")
    print(f"Overall improvement over bicubic: {np.mean([b/l for b, l in zip(bicubic_mse_values, liif_mse_values)]):.2f}x")


if __name__ == '__main__':
    main() 