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
from utils import make_coord, to_pixel_samples
from inference_thera_math import bicubic_upsampling, calculate_metrics


def load_model_gpu(model_path):
    """Load trained model on GPU"""
    checkpoint = torch.load(model_path, map_location='cpu')
    model_spec = checkpoint['model']
    model = models.make(model_spec, load_sd=True)
    model = model.cuda()
    model.eval()
    return model


def test_model_on_function_gpu(model, lr_func, scale_factor, hr_resolution):
    """Test model on a low-resolution function (GPU version)"""
    model.eval()
    
    with torch.no_grad():
        # Add batch dimension to input
        lr_func_batch = lr_func.unsqueeze(0).cuda()  # (1, 1, H, W)
        
        # Generate features from low-resolution input
        model.gen_feat(lr_func_batch)
        
        # Create coordinates for high-resolution output
        coord = make_coord((hr_resolution, hr_resolution)).cuda()
        coord = coord.unsqueeze(0)  # Add batch dimension: (1, H*W, 2)
        
        # Create cell information
        cell = torch.ones_like(coord)
        cell[:, :, 0] *= 2 / hr_resolution
        cell[:, :, 1] *= 2 / hr_resolution
        
        # Create scale information
        scale = torch.tensor([scale_factor], dtype=torch.float32).cuda()
        
        # Query high-resolution values
        pred = model.query_rgb(coord, cell, scale)
        
        # Reshape to image format
        pred = pred.view(1, hr_resolution, hr_resolution, 1)
        pred = pred.permute(0, 3, 1, 2).squeeze(0)  # (1, H, W)
        
    return pred.cpu()


def create_gaussian_mixture(resolution=256, n_gaussians=3):
    """Create a mixture of 2D Gaussians"""
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    func = np.zeros_like(X)
    
    for _ in range(n_gaussians):
        # Random center
        x0 = np.random.uniform(-0.7, 0.7)
        y0 = np.random.uniform(-0.7, 0.7)
        # Random width
        sigma = np.random.uniform(0.1, 0.3)
        # Random amplitude
        amp = np.random.uniform(0.5, 1.0)
        
        func += amp * np.exp(-((X-x0)**2 + (Y-y0)**2) / (2*sigma**2))
    
    # Normalize to [-1, 1]
    func = 2 * (func - func.min()) / (func.max() - func.min()) - 1
    
    return torch.FloatTensor(func).unsqueeze(0)


def create_polynomial_surface(resolution=256, max_degree=4):
    """Create a polynomial surface"""
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    # Random polynomial
    func = np.zeros_like(X)
    n_terms = np.random.randint(3, 6)
    
    for _ in range(n_terms):
        deg_x = np.random.randint(0, max_degree+1)
        deg_y = np.random.randint(0, max_degree+1)
        coeff = np.random.uniform(-0.5, 0.5)
        func += coeff * (X**deg_x) * (Y**deg_y)
    
    # Normalize to [-1, 1]
    func = 2 * (func - func.min()) / (func.max() - func.min()) - 1
    
    return torch.FloatTensor(func).unsqueeze(0)


def create_non_diagonal_sine(k1, k2, resolution=256):
    """Create non-diagonal sine pattern"""
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    func = np.sin(2 * np.pi * k1 * X) * np.sin(2 * np.pi * k2 * Y)
    
    return torch.FloatTensor(func).unsqueeze(0)


def create_chirp_pattern(resolution=256):
    """Create a 2D chirp pattern (frequency-varying sinusoid)"""
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    # Frequency increases from center to edges
    R = np.sqrt(X**2 + Y**2)
    freq = 2 + 10 * R  # Frequency from 2 to 12
    
    func = np.sin(2 * np.pi * freq * X) * np.sin(2 * np.pi * freq * Y)
    
    return torch.FloatTensor(func).unsqueeze(0)


def create_step_function(resolution=256):
    """Create a smoothed step function"""
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    # Circular step
    func = np.zeros_like(X)
    func[X**2 + Y**2 < 0.5] = 1
    func[X**2 + Y**2 < 0.3] = -1
    
    # Smooth with small Gaussian filter to avoid perfect discontinuities
    from scipy.ndimage import gaussian_filter
    func = gaussian_filter(func, sigma=1.0)
    
    return torch.FloatTensor(func).unsqueeze(0)


def create_sine_step_function(resolution=256):
    """Create step function from sine superposition (matches training data)"""
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    # Generate sine superposition
    n_components = np.random.randint(2, 5)
    func = np.zeros_like(X)
    
    # Random weights
    weights = np.random.rand(n_components)
    weights /= weights.sum()
    
    # Generate k pairs
    for i in range(n_components):
        k1 = np.random.randint(1, 9)
        k2 = np.random.randint(1, 9)
        phase1 = np.random.uniform(0, 2*np.pi)
        phase2 = np.random.uniform(0, 2*np.pi)
        func += weights[i] * np.sin(2*np.pi*k1*X + phase1) * np.sin(2*np.pi*k2*Y + phase2)
    
    # Convert to step function
    threshold = np.random.uniform(-0.2, 0.2)
    step_func = np.where(func > threshold, 1.0, -1.0)
    
    # Optional smoothing
    if np.random.rand() > 0.5:
        from scipy.ndimage import gaussian_filter
        sigma = np.random.uniform(0.5, 1.5)
        step_func = gaussian_filter(step_func, sigma=sigma)
    
    return torch.FloatTensor(step_func).unsqueeze(0)


def create_sine_superposition(resolution=256):
    """Create sine superposition (matches training data)"""
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    # Generate 2-4 components
    n_components = np.random.randint(2, 5)
    func = np.zeros_like(X)
    
    # Random weights
    weights = np.random.rand(n_components)
    weights /= weights.sum()
    
    # Generate k pairs
    for i in range(n_components):
        k1 = np.random.randint(1, 9)
        k2 = np.random.randint(1, 9)
        phase1 = np.random.uniform(0, 2*np.pi)
        phase2 = np.random.uniform(0, 2*np.pi)
        func += weights[i] * np.sin(2*np.pi*k1*X + phase1) * np.sin(2*np.pi*k2*Y + phase2)
    
    return torch.FloatTensor(func).unsqueeze(0)


def create_sine_grf(resolution=256):
    """Create GRF using sine superposition as basis (matches training data)"""
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    # Create multiple sine layers
    n_components = np.random.randint(3, 6)
    layers = []
    
    for _ in range(n_components):
        layer = np.zeros_like(X)
        # Each layer has random number of sine components
        n_sines = np.random.randint(2, 4)
        for _ in range(n_sines):
            k1 = np.random.uniform(1, 8)
            k2 = np.random.uniform(1, 8)
            phase1 = np.random.uniform(0, 2*np.pi)
            phase2 = np.random.uniform(0, 2*np.pi)
            amp = np.random.uniform(0.5, 1.5)
            layer += amp * np.sin(2*np.pi*k1*X + phase1) * np.sin(2*np.pi*k2*Y + phase2)
        layers.append(layer)
    
    # Combine layers with random weights
    weights = np.random.exponential(scale=0.5, size=n_components)
    weights /= weights.sum()
    
    func = np.zeros_like(X)
    for i, layer in enumerate(layers):
        # Apply random spatial modulation
        modulation = np.exp(-((X**2 + Y**2) * np.random.uniform(0.1, 1.0)))
        func += weights[i] * layer * modulation
    
    # Add some noise for texture
    from scipy.ndimage import gaussian_filter
    noise = np.random.randn(*X.shape) * 0.1
    func += gaussian_filter(noise, sigma=2.0)
    
    # Normalize
    if func.max() - func.min() > 1e-8:
        func = 2 * (func - func.min()) / (func.max() - func.min()) - 1
    
    return torch.FloatTensor(func).unsqueeze(0)


def calculate_metrics_extended(pred, gt):
    """Calculate L1 loss, MSE, MAE, and PSNR"""
    l1_loss = F.l1_loss(pred, gt).item()
    mse = F.mse_loss(pred, gt).item()
    mae = torch.mean(torch.abs(pred - gt)).item()
    
    # Calculate PSNR
    if mse == 0:
        psnr = float('inf')
    else:
        psnr = 20 * np.log10(1.0 / np.sqrt(mse))
    
    return l1_loss, mse, mae, psnr


def visualize_comparison(gt, lr, bicubic, model_pred, func_name, scale, metrics, save_path):
    """Create comparison visualization with error maps"""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    
    # Convert tensors to numpy
    gt_np = gt.squeeze().numpy()
    lr_np = lr.squeeze().numpy()
    bicubic_np = bicubic.squeeze().numpy()
    model_np = model_pred.squeeze().numpy()
    
    # Row 1: Images
    vmin, vmax = gt_np.min(), gt_np.max()
    
    # Ground truth
    im1 = axes[0, 0].imshow(gt_np, cmap='viridis', vmin=vmin, vmax=vmax)
    axes[0, 0].set_title(f'Ground Truth\n{gt_np.shape[0]}×{gt_np.shape[1]}')
    axes[0, 0].axis('off')
    
    # Low resolution
    im2 = axes[0, 1].imshow(lr_np, cmap='viridis', vmin=vmin, vmax=vmax)
    axes[0, 1].set_title(f'Low Resolution\n{lr_np.shape[0]}×{lr_np.shape[1]}')
    axes[0, 1].axis('off')
    
    # Bicubic
    im3 = axes[0, 2].imshow(bicubic_np, cmap='viridis', vmin=vmin, vmax=vmax)
    axes[0, 2].set_title(f'Bicubic {scale}×\nPSNR: {metrics["bicubic_psnr"]:.2f}')
    axes[0, 2].axis('off')
    
    # Model prediction
    im4 = axes[0, 3].imshow(model_np, cmap='viridis', vmin=vmin, vmax=vmax)
    axes[0, 3].set_title(f'Thera {scale}×\nPSNR: {metrics["model_psnr"]:.2f}')
    axes[0, 3].axis('off')
    
    # Row 2: Error maps
    # Bicubic error
    bicubic_error = np.abs(bicubic_np - gt_np)
    im5 = axes[1, 2].imshow(bicubic_error, cmap='hot', vmin=0, vmax=0.5)
    axes[1, 2].set_title(f'Bicubic Error\nMAE: {metrics["bicubic_mae"]:.4f}')
    axes[1, 2].axis('off')
    
    # Model error
    model_error = np.abs(model_np - gt_np)
    im6 = axes[1, 3].imshow(model_error, cmap='hot', vmin=0, vmax=0.5)
    axes[1, 3].set_title(f'Thera Error\nMAE: {metrics["model_mae"]:.4f}')
    axes[1, 3].axis('off')
    
    # Hide unused subplots
    axes[1, 0].axis('off')
    axes[1, 1].axis('off')
    
    # Add metrics text
    metrics_text = f"Function: {func_name}\n"
    metrics_text += f"Scale: {scale}×\n\n"
    metrics_text += "Bicubic:\n"
    metrics_text += f"  L1: {metrics['bicubic_l1']:.6f}\n"
    metrics_text += f"  MSE: {metrics['bicubic_mse']:.6f}\n"
    metrics_text += f"  MAE: {metrics['bicubic_mae']:.6f}\n\n"
    metrics_text += "Thera:\n"
    metrics_text += f"  L1: {metrics['model_l1']:.6f}\n"
    metrics_text += f"  MSE: {metrics['model_mse']:.6f}\n"
    metrics_text += f"  MAE: {metrics['model_mae']:.6f}\n\n"
    metrics_text += f"Improvement:\n"
    metrics_text += f"  PSNR: +{metrics['model_psnr'] - metrics['bicubic_psnr']:.2f} dB"
    
    axes[1, 0].text(0.1, 0.5, metrics_text, transform=axes[1, 0].transAxes,
                    fontsize=10, verticalalignment='center', fontfamily='monospace')
    
    # Colorbars
    plt.colorbar(im1, ax=axes[0, :], orientation='horizontal', fraction=0.05, pad=0.1)
    plt.colorbar(im5, ax=axes[1, 2:], orientation='horizontal', fraction=0.05, pad=0.1)
    
    plt.suptitle(f'{func_name} - Scale {scale}×', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def test_diverse_functions(model, scale_factors=[2, 4, 8], input_resolution=64):
    """Test model on diverse mathematical functions"""
    
    # Define test functions
    test_functions = [
        # In-distribution: Single sine (diagonal)
        ('single_sine_3', lambda res: create_non_diagonal_sine(3, 3, res)),
        ('single_sine_5', lambda res: create_non_diagonal_sine(5, 5, res)),
        
        # In-distribution: Non-diagonal sine pairs
        ('non_diag_2_5', lambda res: create_non_diagonal_sine(2, 5, res)),
        ('non_diag_3_7', lambda res: create_non_diagonal_sine(3, 7, res)),
        
        # In-distribution: Sine superpositions
        ('sine_superpos', lambda res: create_sine_superposition(res)),
        
        # In-distribution: Sine-based step functions
        ('sine_step', lambda res: create_sine_step_function(res)),
        
        # In-distribution: Sine-based GRF
        ('sine_grf', lambda res: create_sine_grf(res)),
        
        # Out-of-distribution: Gaussian mixtures
        ('gaussian_mix', lambda res: create_gaussian_mixture(res, n_gaussians=3)),
        
        # Out-of-distribution: Polynomial surfaces
        ('polynomial', lambda res: create_polynomial_surface(res, max_degree=4)),
        
        # Out-of-distribution: Chirp pattern
        ('chirp', lambda res: create_chirp_pattern(res)),
        
        # Out-of-distribution: Circular step function
        ('circular_step', lambda res: create_step_function(res)),
    ]
    
    results = []
    
    for scale_factor in scale_factors:
        hr_resolution = input_resolution * scale_factor
        print(f"\nTesting scale factor: {scale_factor}× ({input_resolution}×{input_resolution} → {hr_resolution}×{hr_resolution})")
        
        for func_name, func_generator in test_functions:
            print(f"  Testing function: {func_name}")
            
            # Generate high-res ground truth
            gt_func = func_generator(hr_resolution)
            
            # Downsample to create low-res input
            lr_func = F.interpolate(gt_func.unsqueeze(0), size=(input_resolution, input_resolution), 
                                  mode='bilinear', align_corners=False).squeeze(0)
            
            # Bicubic upsampling
            bicubic_result = bicubic_upsampling(lr_func, scale_factor)
            
            # Model prediction
            model_result = test_model_on_function_gpu(model, lr_func, scale_factor, hr_resolution)
            
            # Calculate extended metrics
            bicubic_l1, bicubic_mse, bicubic_mae, bicubic_psnr = calculate_metrics_extended(bicubic_result, gt_func)
            model_l1, model_mse, model_mae, model_psnr = calculate_metrics_extended(model_result, gt_func)
            
            # Store results
            result = {
                'function': func_name,
                'scale': scale_factor,
                'bicubic_l1': bicubic_l1,
                'bicubic_mse': bicubic_mse,
                'bicubic_mae': bicubic_mae,
                'bicubic_psnr': bicubic_psnr,
                'model_l1': model_l1,
                'model_mse': model_mse,
                'model_mae': model_mae,
                'model_psnr': model_psnr,
                'improvement_l1': (bicubic_l1 - model_l1) / bicubic_l1 * 100,  # Percentage improvement
                'improvement_psnr': model_psnr - bicubic_psnr  # dB improvement
            }
            results.append(result)
            
            # Create visualization
            os.makedirs('results/generalization_test/visualizations', exist_ok=True)
            vis_path = f'results/generalization_test/visualizations/{func_name}_scale{scale_factor}.png'
            visualize_comparison(gt_func, lr_func, bicubic_result, model_result, 
                               func_name, scale_factor, result, vis_path)
            
            print(f"    Bicubic  - L1: {bicubic_l1:.6f}, MSE: {bicubic_mse:.6f}, MAE: {bicubic_mae:.6f}, PSNR: {bicubic_psnr:.2f} dB")
            print(f"    Model    - L1: {model_l1:.6f}, MSE: {model_mse:.6f}, MAE: {model_mae:.6f}, PSNR: {model_psnr:.2f} dB")
            print(f"    Improvement: L1: {result['improvement_l1']:.1f}%, PSNR: +{result['improvement_psnr']:.2f} dB")
    
    return results


def create_error_distribution_plot(results, output_path):
    """Create error distribution plots comparing MSE and MAE"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Organize data by scale
    scales = sorted(list(set(r['scale'] for r in results)))
    functions = sorted(list(set(r['function'] for r in results)))
    
    # Plot 1: MSE comparison by scale
    ax = axes[0, 0]
    x = np.arange(len(functions))
    width = 0.35
    
    for i, scale in enumerate(scales):
        scale_results = [r for r in results if r['scale'] == scale]
        bicubic_mse = [r['bicubic_mse'] for r in scale_results]
        model_mse = [r['model_mse'] for r in scale_results]
        
        offset = (i - len(scales)/2) * width
        ax.bar(x + offset, bicubic_mse, width/2, label=f'Bicubic {scale}x', alpha=0.7)
        ax.bar(x + offset + width/2, model_mse, width/2, label=f'Thera {scale}x', alpha=0.7)
    
    ax.set_xlabel('Function Type')
    ax.set_ylabel('MSE')
    ax.set_title('Mean Squared Error Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(functions, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: MAE comparison by scale  
    ax = axes[0, 1]
    for i, scale in enumerate(scales):
        scale_results = [r for r in results if r['scale'] == scale]
        bicubic_mae = [r['bicubic_mae'] for r in scale_results]
        model_mae = [r['model_mae'] for r in scale_results]
        
        offset = (i - len(scales)/2) * width
        ax.bar(x + offset, bicubic_mae, width/2, alpha=0.7)
        ax.bar(x + offset + width/2, model_mae, width/2, alpha=0.7)
    
    ax.set_xlabel('Function Type')
    ax.set_ylabel('MAE')
    ax.set_title('Mean Absolute Error Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(functions, rotation=45, ha='right')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Error reduction percentage
    ax = axes[1, 0]
    for func in functions:
        func_results = [r for r in results if r['function'] == func]
        scales_plot = [r['scale'] for r in func_results]
        mse_reduction = [(r['bicubic_mse'] - r['model_mse'])/r['bicubic_mse'] * 100 for r in func_results]
        ax.plot(scales_plot, mse_reduction, 'o-', label=func, markersize=8)
    
    ax.set_xlabel('Scale Factor')
    ax.set_ylabel('MSE Reduction (%)')
    ax.set_title('Relative MSE Improvement')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Plot 4: Summary statistics table
    ax = axes[1, 1]
    ax.axis('off')
    
    # Calculate average improvements
    avg_mse_improvement = np.mean([(r['bicubic_mse'] - r['model_mse'])/r['bicubic_mse'] * 100 for r in results])
    avg_mae_improvement = np.mean([(r['bicubic_mae'] - r['model_mae'])/r['bicubic_mae'] * 100 for r in results])
    
    table_data = []
    for scale in scales:
        scale_results = [r for r in results if r['scale'] == scale]
        avg_mse = np.mean([r['model_mse'] for r in scale_results])
        avg_mae = np.mean([r['model_mae'] for r in scale_results])
        avg_psnr = np.mean([r['model_psnr'] for r in scale_results])
        table_data.append([f'{scale}x', f'{avg_mse:.6f}', f'{avg_mae:.6f}', f'{avg_psnr:.2f}'])
    
    table = ax.table(cellText=table_data,
                     colLabels=['Scale', 'Avg MSE', 'Avg MAE', 'Avg PSNR'],
                     cellLoc='center',
                     loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    ax.text(0.5, 0.2, f'Overall MSE Improvement: {avg_mse_improvement:.1f}%\nOverall MAE Improvement: {avg_mae_improvement:.1f}%',
            transform=ax.transAxes, ha='center', fontsize=12)
    
    plt.suptitle('Error Analysis: Thera vs Bicubic', fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path.replace('.png', '_errors.png'), dpi=150, bbox_inches='tight')
    plt.close()


def create_summary_plot(results, output_path):
    """Create summary plot of generalization performance"""
    import pandas as pd
    
    # Convert to DataFrame for easier plotting
    df = pd.DataFrame(results)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: L1 loss by function type and scale
    ax = axes[0, 0]
    functions = df['function'].unique()
    scales = sorted(df['scale'].unique())
    x = np.arange(len(functions))
    width = 0.25
    
    for i, scale in enumerate(scales):
        scale_data = df[df['scale'] == scale]
        model_l1 = [scale_data[scale_data['function'] == f]['model_l1'].values[0] for f in functions]
        bicubic_l1 = [scale_data[scale_data['function'] == f]['bicubic_l1'].values[0] for f in functions]
        
        ax.bar(x - width/2 + i*width/2, model_l1, width/2, label=f'Model {scale}x', alpha=0.8)
        ax.bar(x + i*width/2, bicubic_l1, width/2, label=f'Bicubic {scale}x', alpha=0.5)
    
    ax.set_xlabel('Function Type')
    ax.set_ylabel('L1 Loss')
    ax.set_title('L1 Loss by Function Type')
    ax.set_xticks(x)
    ax.set_xticklabels(functions, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: PSNR improvement over bicubic
    ax = axes[0, 1]
    for func in functions:
        func_data = df[df['function'] == func]
        scales_plot = func_data['scale'].values
        improvements = func_data['improvement_psnr'].values
        ax.plot(scales_plot, improvements, 'o-', label=func, markersize=8)
    
    ax.set_xlabel('Scale Factor')
    ax.set_ylabel('PSNR Improvement (dB)')
    ax.set_title('PSNR Improvement over Bicubic')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Plot 3: Average performance by function category
    ax = axes[1, 0]
    categories = {
        'In-dist (single sine)': ['single_sine_3', 'single_sine_5'],
        'In-dist (sine pairs)': ['non_diag_2_5', 'non_diag_3_7'],
        'In-dist (sine superpos)': ['sine_superpos'],
        'In-dist (sine-based)': ['sine_step', 'sine_grf'],
        'Out-of-dist (smooth)': ['gaussian_mix', 'polynomial'],
        'Out-of-dist (complex)': ['chirp', 'circular_step']
    }
    
    cat_performance = []
    for cat_name, cat_funcs in categories.items():
        cat_data = df[df['function'].isin(cat_funcs)]
        avg_improvement = cat_data['improvement_psnr'].mean()
        cat_performance.append((cat_name, avg_improvement))
    
    cat_names, improvements = zip(*cat_performance)
    colors = ['darkgreen', 'green', 'mediumseagreen', 'lightgreen', 'orange', 'red']
    bars = ax.bar(cat_names, improvements, color=colors, alpha=0.7)
    ax.set_ylabel('Average PSNR Improvement (dB)')
    ax.set_title('Generalization Performance by Category')
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax.set_xticklabels(cat_names, rotation=45, ha='right')
    
    # Add value labels on bars
    for bar, val in zip(bars, improvements):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.2f}', ha='center', va='bottom' if val > 0 else 'top')
    
    # Plot 4: Summary statistics
    ax = axes[1, 1]
    ax.axis('off')
    summary_text = "Summary Statistics:\n\n"
    summary_text += f"Total functions tested: {len(functions)}\n"
    summary_text += f"Scale factors: {scales}\n\n"
    
    avg_improvement_all = df['improvement_psnr'].mean()
    summary_text += f"Overall avg PSNR improvement: {avg_improvement_all:.2f} dB\n\n"
    
    # Performance breakdown
    summary_text += "Performance breakdown:\n"
    better_count = len(df[df['improvement_psnr'] > 0])
    worse_count = len(df[df['improvement_psnr'] < 0])
    summary_text += f"  Better than bicubic: {better_count}/{len(df)} ({better_count/len(df)*100:.1f}%)\n"
    summary_text += f"  Worse than bicubic: {worse_count}/{len(df)} ({worse_count/len(df)*100:.1f}%)\n"
    
    ax.text(0.1, 0.9, summary_text, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', fontfamily='monospace')
    
    plt.suptitle('Model Generalization Analysis', fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Path to trained model')
    parser.add_argument('--output_dir', default='results/generalization_test', help='Output directory')
    parser.add_argument('--scale_factors', nargs='+', type=int, default=[2, 4, 8], help='Scale factors to test')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load model
    print("Loading model...")
    model = load_model_gpu(args.model)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Test on diverse functions
    print("\nTesting model generalization on diverse functions...")
    results = test_diverse_functions(model, scale_factors=args.scale_factors)
    
    # Save detailed results
    results_file = os.path.join(args.output_dir, 'generalization_results.txt')
    with open(results_file, 'w') as f:
        f.write("Model Generalization Test Results\n")
        f.write("=" * 80 + "\n\n")
        
        for result in results:
            f.write(f"Function: {result['function']}, Scale: {result['scale']}x\n")
            f.write(f"  Bicubic:\n")
            f.write(f"    L1:   {result['bicubic_l1']:.6f}\n")
            f.write(f"    MSE:  {result['bicubic_mse']:.6f}\n")
            f.write(f"    MAE:  {result['bicubic_mae']:.6f}\n")
            f.write(f"    PSNR: {result['bicubic_psnr']:.2f} dB\n")
            f.write(f"  Thera Model:\n")
            f.write(f"    L1:   {result['model_l1']:.6f}\n")
            f.write(f"    MSE:  {result['model_mse']:.6f}\n")
            f.write(f"    MAE:  {result['model_mae']:.6f}\n")
            f.write(f"    PSNR: {result['model_psnr']:.2f} dB\n")
            f.write(f"  Improvement:\n")
            f.write(f"    L1:   {result['improvement_l1']:.1f}%\n")
            f.write(f"    PSNR: +{result['improvement_psnr']:.2f} dB\n")
            f.write("\n")
    
    # Create summary plots
    plot_path = os.path.join(args.output_dir, 'generalization_summary.png')
    create_summary_plot(results, plot_path)
    
    # Create error distribution plots
    create_error_distribution_plot(results, plot_path)
    
    print(f"\nResults saved to {args.output_dir}")
    print("Visualizations created in {args.output_dir}/visualizations/")
    print("Generalization test completed!")


if __name__ == '__main__':
    main()