#!/usr/bin/env python3

import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import yaml
import argparse
from datetime import datetime

import models
import datasets
from utils import make_coord, to_pixel_samples
from inference_thera_math import bicubic_upsampling, calculate_metrics
from scipy.ndimage import gaussian_filter
from eval_fem_analytical5 import AnalyticalPoissonSolver, make_grid


def load_model_gpu(model_path):
    """Load trained model on GPU"""
    checkpoint = torch.load(model_path, map_location='cpu')
    model_spec = checkpoint['model']
    model = models.make(model_spec, load_sd=True)
    model = model.cuda()
    model.eval()
    return model


def test_model_on_function_gpu(model, lr_func, scale_factor, hr_resolution):
    """Test model on a low-resolution function (GPU version) with bilinear residual baseline"""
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
        
        # Query high-resolution residual
        pred = model.query_rgb(coord, cell, scale)
        
        # Add bilinear baseline (residual learning inference)
        base_hr = torch.nn.functional.interpolate(lr_func_batch, scale_factor=scale_factor, mode='bilinear', align_corners=False)
        base_samp = torch.nn.functional.grid_sample(
            base_hr, coord.flip(-1).unsqueeze(1), mode='bilinear', align_corners=False
        )[:, :, 0, :].permute(0, 2, 1)
        pred = pred + base_samp
        
        # Reshape to image format
        pred = pred.view(1, hr_resolution, hr_resolution, 1)
        pred = pred.permute(0, 3, 1, 2).squeeze(0)  # (1, H, W)
        
    return pred.cpu()


# ============= Single Sine Functions =============
def create_single_sine_indist(k, resolution=256):
    """Create single sine function (in-distribution)"""
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    func = np.sin(2 * np.pi * k * X) * np.sin(2 * np.pi * k * Y)
    
    return torch.FloatTensor(func).unsqueeze(0)


def create_single_sine_outdist(resolution=256):
    """Create single sine with k>8 (out-of-distribution)"""
    k = np.random.randint(9, 12)  # k > 8 is outside training
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    func = np.sin(2 * np.pi * k * X) * np.sin(2 * np.pi * k * Y)
    
    return torch.FloatTensor(func).unsqueeze(0)


# ============= Non-diagonal Sine Pairs =============
def create_sine_pair_indist(k1, k2, resolution=256):
    """Create non-diagonal sine pair (in-distribution)"""
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    func = np.sin(2 * np.pi * k1 * X) * np.sin(2 * np.pi * k2 * Y)
    
    return torch.FloatTensor(func).unsqueeze(0)


def create_sine_pair_outdist(resolution=256):
    """Create sine pair with very different frequencies (out-of-distribution)"""
    k1 = np.random.randint(1, 3)
    k2 = np.random.randint(10, 15)  # Very large frequency difference
    
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    func = np.sin(2 * np.pi * k1 * X) * np.sin(2 * np.pi * k2 * Y)
    
    return torch.FloatTensor(func).unsqueeze(0)


# ============= Sine Superpositions =============
def create_sine_superposition_indist(resolution=256):
    """Create sine superposition (in-distribution)"""
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    # 2-4 components as in training
    n_components = np.random.randint(2, 5)
    func = np.zeros_like(X)
    
    weights = np.random.rand(n_components)
    weights /= weights.sum()
    
    for i in range(n_components):
        k1 = np.random.randint(1, 9)
        k2 = np.random.randint(1, 9)
        phase1 = np.random.uniform(0, 2*np.pi)
        phase2 = np.random.uniform(0, 2*np.pi)
        func += weights[i] * np.sin(2*np.pi*k1*X + phase1) * np.sin(2*np.pi*k2*Y + phase2)
    
    return torch.FloatTensor(func).unsqueeze(0)


def create_sine_superposition_outdist(resolution=256):
    """Create sine superposition with many components (out-of-distribution)"""
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    # Many more components than training
    n_components = np.random.randint(6, 10)
    func = np.zeros_like(X)
    
    weights = np.random.rand(n_components)
    weights /= weights.sum()
    
    for i in range(n_components):
        k1 = np.random.uniform(0.5, 12)  # Wider frequency range
        k2 = np.random.uniform(0.5, 12)
        phase1 = np.random.uniform(0, 2*np.pi)
        phase2 = np.random.uniform(0, 2*np.pi)
        func += weights[i] * np.sin(2*np.pi*k1*X + phase1) * np.sin(2*np.pi*k2*Y + phase2)
    
    # Normalize
    if func.max() - func.min() > 1e-8:
        func = 2 * (func - func.min()) / (func.max() - func.min()) - 1
    
    return torch.FloatTensor(func).unsqueeze(0)


# ============= Step Functions from Sine =============
def create_sine_step_indist(resolution=256):
    """Create step function from sine superposition (in-distribution)"""
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    # Same as training
    n_components = np.random.randint(2, 5)
    func = np.zeros_like(X)
    
    weights = np.random.rand(n_components)
    weights /= weights.sum()
    
    for i in range(n_components):
        k1 = np.random.randint(1, 9)
        k2 = np.random.randint(1, 9)
        phase1 = np.random.uniform(0, 2*np.pi)
        phase2 = np.random.uniform(0, 2*np.pi)
        func += weights[i] * np.sin(2*np.pi*k1*X + phase1) * np.sin(2*np.pi*k2*Y + phase2)
    
    # Convert to step
    threshold = np.random.uniform(-0.2, 0.2)
    step_func = np.where(func > threshold, 1.0, -1.0)
    
    # Optional smoothing
    if np.random.rand() > 0.5:
        sigma = np.random.uniform(0.5, 1.5)
        step_func = gaussian_filter(step_func, sigma=sigma)
    
    return torch.FloatTensor(step_func).unsqueeze(0)


def create_sine_step_outdist(resolution=256):
    """Create multi-level step function (out-of-distribution)"""
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    # Create sine base
    n_components = np.random.randint(3, 6)
    func = np.zeros_like(X)
    
    for i in range(n_components):
        k1 = np.random.uniform(1, 10)
        k2 = np.random.uniform(1, 10)
        phase1 = np.random.uniform(0, 2*np.pi)
        phase2 = np.random.uniform(0, 2*np.pi)
        func += np.sin(2*np.pi*k1*X + phase1) * np.sin(2*np.pi*k2*Y + phase2)
    
    # Multi-level quantization (not in training)
    levels = np.linspace(-1, 1, 5)  # 5 levels instead of 2
    step_func = np.zeros_like(func)
    for i in range(len(levels)-1):
        mask = (func >= levels[i]) & (func < levels[i+1])
        step_func[mask] = (levels[i] + levels[i+1]) / 2
    
    # Light smoothing
    step_func = gaussian_filter(step_func, sigma=0.8)
    
    return torch.FloatTensor(step_func).unsqueeze(0)


# ============= GRFs from Sine =============
def create_sine_grf_indist(resolution=256):
    """Create GRF using sine superposition (in-distribution)"""
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    # Same as training
    n_components = np.random.randint(3, 6)
    layers = []
    
    for _ in range(n_components):
        layer = np.zeros_like(X)
        n_sines = np.random.randint(2, 4)
        for _ in range(n_sines):
            k1 = np.random.uniform(1, 8)
            k2 = np.random.uniform(1, 8)
            phase1 = np.random.uniform(0, 2*np.pi)
            phase2 = np.random.uniform(0, 2*np.pi)
            amp = np.random.uniform(0.5, 1.5)
            layer += amp * np.sin(2*np.pi*k1*X + phase1) * np.sin(2*np.pi*k2*Y + phase2)
        layers.append(layer)
    
    # Combine with exponential weights
    weights = np.random.exponential(scale=0.5, size=n_components)
    weights /= weights.sum()
    
    func = np.zeros_like(X)
    for i, layer in enumerate(layers):
        modulation = np.exp(-((X**2 + Y**2) * np.random.uniform(0.1, 1.0)))
        func += weights[i] * layer * modulation
    
    # Add noise
    noise = np.random.randn(*X.shape) * 0.1
    func += gaussian_filter(noise, sigma=2.0)
    
    # Normalize
    if func.max() - func.min() > 1e-8:
        func = 2 * (func - func.min()) / (func.max() - func.min()) - 1
    
    return torch.FloatTensor(func).unsqueeze(0)


def create_sine_grf_outdist(resolution=256):
    """Create GRF with anisotropic patterns (out-of-distribution)"""
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    
    # Anisotropic sine components
    n_components = np.random.randint(4, 8)
    func = np.zeros_like(X)
    
    for i in range(n_components):
        # Strong directional bias
        angle = np.random.uniform(0, np.pi)
        k_parallel = np.random.uniform(1, 10)
        k_perp = np.random.uniform(0.1, 1)  # Much smaller perpendicular frequency
        
        # Rotated coordinates
        X_rot = X * np.cos(angle) + Y * np.sin(angle)
        Y_rot = -X * np.sin(angle) + Y * np.cos(angle)
        
        phase = np.random.uniform(0, 2*np.pi)
        layer = np.sin(2*np.pi*k_parallel*X_rot + phase) * np.sin(2*np.pi*k_perp*Y_rot)
        
        # Random amplitude modulation
        amp_mod = np.exp(-((X**2 + Y**2) * np.random.uniform(0, 2)))
        func += layer * amp_mod * np.random.uniform(0.5, 1.5)
    
    # Add structured noise
    noise_x = np.sin(15 * X) * np.random.randn()
    noise_y = np.sin(15 * Y) * np.random.randn()
    func += 0.1 * (noise_x + noise_y)
    
    # Normalize
    if func.max() - func.min() > 1e-8:
        func = 2 * (func - func.min()) / (func.max() - func.min()) - 1
    
    return torch.FloatTensor(func).unsqueeze(0)


# ============= Real GRFs (spectral synthesis) =============
def _generate_grf(resolution=256, alpha=2.5, anisotropy=None, seed=None):
    """Generate a Gaussian random field via spectral synthesis.
    alpha controls smoothness (higher = smoother). anisotropy can be a tuple (ax, ay) to stretch spectrum.
    Returns a FloatTensor in range [-1, 1]."""
    rng = np.random.RandomState(seed) if seed is not None else np.random
    noise = rng.randn(resolution, resolution)
    fx = np.fft.fftfreq(resolution)
    fy = np.fft.fftfreq(resolution)
    kx, ky = np.meshgrid(fx, fy, indexing='xy')
    if anisotropy is not None:
        ax, ay = anisotropy
        kx = kx / max(ax, 1e-6)
        ky = ky / max(ay, 1e-6)
    k2 = kx * kx + ky * ky
    k0 = 1.0 / resolution
    spectrum = (k2 + k0 * k0) ** (-alpha / 2.0)
    spectrum[0, 0] = 0.0
    noise_fft = np.fft.fft2(noise)
    # Use sqrt of PSD for amplitude shaping
    field_fft = noise_fft * np.sqrt(spectrum)
    field = np.fft.ifft2(field_fft).real
    fmin, fmax = field.min(), field.max()
    if fmax - fmin > 1e-8:
        field = 2 * (field - fmin) / (fmax - fmin) - 1
    return torch.FloatTensor(field).unsqueeze(0)

# Matérn-based GRF (smoother control via nu and length scale)
def _generate_grf_matern(resolution=256, nu=2.5, ell=0.3, anisotropy=None, seed=None):
    """Generate a 2D GRF with Matérn covariance via spectral synthesis.
    - nu: smoothness parameter (>0). Larger nu => smoother.
    - ell: correlation length (relative to domain size). Larger ell => smoother/coarser patterns.
    - anisotropy: optional tuple (ell_x, ell_y) for anisotropic correlation lengths.
    Returns a FloatTensor in [-1, 1]."""
    rng = np.random.RandomState(seed) if seed is not None else np.random
    noise = rng.randn(resolution, resolution)
    fx = np.fft.fftfreq(resolution)
    fy = np.fft.fftfreq(resolution)
    kx, ky = np.meshgrid(fx, fy, indexing='xy')
    # Length scales per axis
    if anisotropy is not None:
        ell_x, ell_y = anisotropy
    else:
        ell_x = ell_y = ell
    # Angular frequency squared (convert cycles/pixel to radians/pixel)
    w2 = (2 * np.pi) ** 2 * ((kx / max(ell_x, 1e-6)) ** 2 + (ky / max(ell_y, 1e-6)) ** 2)
    # For 2D (d=2), PSD ~ (2*nu + w^2)^(-(nu + d/2)) = (2*nu + w^2)^(-(nu + 1))
    psd = (2.0 * nu + w2) ** (-(nu + 1.0))
    psd[0, 0] = 0.0
    noise_fft = np.fft.fft2(noise)
    field_fft = noise_fft * np.sqrt(psd)
    field = np.fft.ifft2(field_fft).real
    fmin, fmax = field.min(), field.max()
    if fmax - fmin > 1e-8:
        field = 2 * (field - fmin) / (fmax - fmin) - 1
    return torch.FloatTensor(field).unsqueeze(0)

# Very-smooth squared-exponential GRF via Gaussian blur of white noise
# This matches the "blobby" look you sent

def _generate_grf_smooth_se(resolution=256, sigma_frac=(0.06, 0.12), anisotropy_range=(0.8, 1.4), seed=None):
    rng = np.random.RandomState(seed) if seed is not None else np.random
    img = rng.randn(resolution, resolution).astype(np.float32)
    # Choose smoothing sigma in pixels
    sig_base = resolution * rng.uniform(*sigma_frac)
    # Mild anisotropy by different sigmas per axis
    ax_ratio = rng.uniform(*anisotropy_range)
    sigma_y = sig_base
    sigma_x = sig_base * ax_ratio
    smooth = gaussian_filter(img, sigma=(sigma_y, sigma_x))
    # Normalize to [-1, 1]
    vmin, vmax = smooth.min(), smooth.max()
    if vmax - vmin > 1e-8:
        smooth = 2 * (smooth - vmin) / (vmax - vmin) - 1
    return torch.FloatTensor(smooth).unsqueeze(0)


def create_real_grf_indist(resolution=256):
    """Create smoother Matérn GRF (in-distribution)."""
    nu = np.random.uniform(2.0, 4.0)      # smoother than previous
    ell = np.random.uniform(0.25, 0.5)    # larger length scale => smoother/coarser
    return _generate_grf_matern(resolution=resolution, nu=nu, ell=ell, anisotropy=None)


def create_real_grf_outdist(resolution=256):
    """Create very smooth squared-exponential GRF (out-of-distribution only)."""
    # Strong smoothing for large, blobby structures; mild anisotropy
    return _generate_grf_smooth_se(resolution=resolution, sigma_frac=(0.05, 0.09), anisotropy_range=(0.9, 1.4))


# ============= Curved Shapes =============
def create_shape_O(resolution=256, inner_radius_frac=0.25, outer_radius_frac=0.35):
    """Create an 'O' ring shape as continuous field in [-1, 1]."""
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    R = np.sqrt(X * X + Y * Y)
    ring = ((R >= inner_radius_frac) & (R <= outer_radius_frac)).astype(np.float32)
    smooth = gaussian_filter(ring, sigma=resolution * 0.01)
    if smooth.max() - smooth.min() > 1e-8:
        smooth = 2 * (smooth - smooth.min()) / (smooth.max() - smooth.min()) - 1
    return torch.FloatTensor(smooth).unsqueeze(0)


def create_shape_squiggly_T(resolution=256, wiggle_freq=5, wiggle_amp=0.05):
    """Create a 'squiggly T' shape: a top bar and a vertical stem with sinusoidal wiggle."""
    x = np.linspace(-1, 1, resolution)
    y = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x, y)
    bar = (np.abs(Y - 0.6) < 0.05) & (np.abs(X) < 0.6)
    x_center = wiggle_amp * np.sin(2 * np.pi * wiggle_freq * (0.5 * (Y + 1.0)))
    stem = (Y < 0.6) & (Y > -0.8) & (np.abs(X - x_center) < 0.05)
    img = (bar | stem).astype(np.float32)
    smooth = gaussian_filter(img, sigma=resolution * 0.01)
    if smooth.max() - smooth.min() > 1e-8:
        smooth = 2 * (smooth - smooth.min()) / (smooth.max() - smooth.min()) - 1
    return torch.FloatTensor(smooth).unsqueeze(0)


def calculate_metrics_extended(pred, gt):
    """Calculate L1 loss, MSE, MAE, and PSNR. Ensures shape compatibility by squeezing singleton batch/channel dims."""
    # Make both tensors 2D (H, W)
    if pred.dim() == 3 and pred.size(0) == 1:
        pred = pred.squeeze(0)
    if gt.dim() == 3 and gt.size(0) == 1:
        gt = gt.squeeze(0)
    if pred.dim() == 4 and pred.size(0) == 1:
        pred = pred.squeeze(0)
    if gt.dim() == 4 and gt.size(0) == 1:
        gt = gt.squeeze(0)
    if pred.dim() == 3 and pred.size(0) == 1:
        pred = pred.squeeze(0)
    if gt.dim() == 3 and gt.size(0) == 1:
        gt = gt.squeeze(0)
    
    l1_loss = F.l1_loss(pred, gt).item()
    mse = F.mse_loss(pred, gt).item()
    mae = torch.mean(torch.abs(pred - gt)).item()
    
    # Calculate PSNR with dynamic peak based on GT range
    if mse == 0:
        psnr = float('inf')
    else:
        gt_min = gt.min().item()
        gt_max = gt.max().item()
        peak = 2.0 if (gt_min < -0.5 or gt_max > 1.0) else 1.0
        psnr = 20 * np.log10(peak / np.sqrt(mse))
    
    return l1_loss, mse, mae, psnr


def create_class_comparison_plot(results_class, class_name, output_dir):
    """Create comparison plot for a specific function class"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Organize data
    scales = sorted(list(set(r['scale'] for r in results_class)))
    in_dist_results = [r for r in results_class if r['distribution'] == 'in']
    out_dist_results = [r for r in results_class if r['distribution'] == 'out']
    
    # Plot 1: PSNR comparison
    ax = axes[0, 0]
    x = np.arange(len(scales))
    width = 0.35
    
    # In-distribution
    if in_dist_results:
        in_bicubic_psnr = [np.mean([r['bicubic_psnr'] for r in in_dist_results if r['scale'] == s]) for s in scales]
        in_model_psnr = [np.mean([r['model_psnr'] for r in in_dist_results if r['scale'] == s]) for s in scales]
        
        ax.bar(x - width/2, in_bicubic_psnr, width/2, label='Bicubic (in-dist)', alpha=0.7, color='lightblue')
        ax.bar(x, in_model_psnr, width/2, label='EDSR + INR (in-dist)', alpha=0.7, color='darkblue')
    
    # Out-of-distribution
    if out_dist_results:
        out_bicubic_psnr = [np.mean([r['bicubic_psnr'] for r in out_dist_results if r['scale'] == s]) for s in scales]
        out_model_psnr = [np.mean([r['model_psnr'] for r in out_dist_results if r['scale'] == s]) for s in scales]
        
        ax.bar(x + width/2, out_bicubic_psnr, width/2, label='Bicubic (out-dist)', alpha=0.7, color='lightcoral')
        ax.bar(x + width, out_model_psnr, width/2, label='EDSR + INR (out-dist)', alpha=0.7, color='darkred')
    
    ax.set_xlabel('Scale Factor')
    ax.set_ylabel('PSNR (dB)')
    ax.set_title(f'{class_name}: PSNR Comparison')
    ax.set_xticks(x + width/4)
    ax.set_xticklabels([f'{s}x' for s in scales])
    if in_dist_results or out_dist_results:
        ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: PSNR Improvement
    ax = axes[0, 1]
    if in_dist_results:
        in_improvements = []
        for s in scales:
            scale_results = [r for r in in_dist_results if r['scale'] == s]
            if scale_results:
                avg_imp = np.mean([r['improvement_psnr'] for r in scale_results])
                in_improvements.append(avg_imp)
            else:
                in_improvements.append(0)
        ax.plot(scales, in_improvements, 'o-', label='In-distribution', markersize=10, linewidth=2, color='darkblue')
    
    if out_dist_results:
        out_improvements = []
        for s in scales:
            scale_results = [r for r in out_dist_results if r['scale'] == s]
            if scale_results:
                avg_imp = np.mean([r['improvement_psnr'] for r in scale_results])
                out_improvements.append(avg_imp)
            else:
                out_improvements.append(0)
        ax.plot(scales, out_improvements, 's-', label='Out-of-distribution', markersize=10, linewidth=2, color='darkred')
    
    ax.set_xlabel('Scale Factor')
    ax.set_ylabel('PSNR Improvement over Bicubic (dB)')
    ax.set_title(f'{class_name}: PSNR Improvement')
    if in_dist_results or out_dist_results:
        ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Plot 3: MSE comparison (log-log scale)
    ax = axes[0, 2]
    if in_dist_results:
        in_bicubic_mse = [np.mean([r['bicubic_mse'] for r in in_dist_results if r['scale'] == s]) for s in scales]
        in_model_mse = [np.mean([r['model_mse'] for r in in_dist_results if r['scale'] == s]) for s in scales]
        
        ax.loglog(scales, in_bicubic_mse, 'o--', label='Bicubic (in-dist)', markersize=8, color='lightblue')
        ax.loglog(scales, in_model_mse, 'o-', label='EDSR + INR (in-dist)', markersize=8, color='darkblue')
    
    if out_dist_results:
        out_bicubic_mse = [np.mean([r['bicubic_mse'] for r in out_dist_results if r['scale'] == s]) for s in scales]
        out_model_mse = [np.mean([r['model_mse'] for r in out_dist_results if r['scale'] == s]) for s in scales]
        
        ax.loglog(scales, out_bicubic_mse, 's--', label='Bicubic (out-dist)', markersize=8, color='lightcoral')
        ax.loglog(scales, out_model_mse, 's-', label='EDSR + INR (out-dist)', markersize=8, color='darkred')
    
    ax.set_xlabel('Scale Factor')
    ax.set_ylabel('MSE')
    ax.set_title(f'{class_name}: MSE Comparison (Log-Log Scale)')
    if in_dist_results or out_dist_results:
        ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    
    # Plot 4: MAE comparison
    ax = axes[1, 0]
    if in_dist_results:
        in_bicubic_mae = [np.mean([r['bicubic_mae'] for r in in_dist_results if r['scale'] == s]) for s in scales]
        in_model_mae = [np.mean([r['model_mae'] for r in in_dist_results if r['scale'] == s]) for s in scales]
        
        ax.plot(scales, in_bicubic_mae, 'o--', label='Bicubic (in-dist)', markersize=8, color='lightblue')
        ax.plot(scales, in_model_mae, 'o-', label='EDSR + INR (in-dist)', markersize=8, color='darkblue')
    
    if out_dist_results:
        out_bicubic_mae = [np.mean([r['bicubic_mae'] for r in out_dist_results if r['scale'] == s]) for s in scales]
        out_model_mae = [np.mean([r['model_mae'] for r in out_dist_results if r['scale'] == s]) for s in scales]
        
        ax.plot(scales, out_bicubic_mae, 's--', label='Bicubic (out-dist)', markersize=8, color='lightcoral')
        ax.plot(scales, out_model_mae, 's-', label='EDSR + INR (out-dist)', markersize=8, color='darkred')
    
    ax.set_xlabel('Scale Factor')
    ax.set_ylabel('MAE')
    ax.set_title(f'{class_name}: MAE Comparison')
    if in_dist_results or out_dist_results:
        ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 5: Relative improvement
    ax = axes[1, 1]
    width = 0.35
    x = np.arange(len(scales))
    
    if in_dist_results:
        in_mse_reduction = []
        for s in scales:
            scale_results = [r for r in in_dist_results if r['scale'] == s]
            if scale_results:
                avg_red = np.mean([(r['bicubic_mse'] - r['model_mse'])/r['bicubic_mse'] * 100 
                                 for r in scale_results])
                in_mse_reduction.append(avg_red)
            else:
                in_mse_reduction.append(0)
        ax.bar(x - width/2, in_mse_reduction, width, label='In-distribution', alpha=0.7, color='darkblue')
    
    if out_dist_results:
        out_mse_reduction = []
        for s in scales:
            scale_results = [r for r in out_dist_results if r['scale'] == s]
            if scale_results:
                avg_red = np.mean([(r['bicubic_mse'] - r['model_mse'])/r['bicubic_mse'] * 100 
                                 for r in scale_results])
                out_mse_reduction.append(avg_red)
            else:
                out_mse_reduction.append(0)
        ax.bar(x + width/2, out_mse_reduction, width, label='Out-of-distribution', alpha=0.7, color='darkred')
    
    ax.set_xlabel('Scale Factor')
    ax.set_ylabel('MSE Reduction (%)')
    ax.set_title(f'{class_name}: Relative MSE Improvement')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{s}x' for s in scales])
    if in_dist_results or out_dist_results:
        ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Plot 6: Summary statistics
    ax = axes[1, 2]
    ax.axis('off')
    
    summary_text = f"{class_name} Summary\n" + "="*30 + "\n\n"
    
    if in_dist_results:
        avg_imp_in = np.mean([r['improvement_psnr'] for r in in_dist_results])
        avg_mse_in = np.mean([r['model_mse'] for r in in_dist_results])
        summary_text += "In-distribution:\n"
        summary_text += f"  Avg PSNR improvement: {avg_imp_in:.2f} dB\n"
        summary_text += f"  Avg MSE: {avg_mse_in:.6f}\n"
        summary_text += f"  Samples: {len(in_dist_results)}\n\n"
    
    if out_dist_results:
        avg_imp_out = np.mean([r['improvement_psnr'] for r in out_dist_results])
        avg_mse_out = np.mean([r['model_mse'] for r in out_dist_results])
        summary_text += "Out-of-distribution:\n"
        summary_text += f"  Avg PSNR improvement: {avg_imp_out:.2f} dB\n"
        summary_text += f"  Avg MSE: {avg_mse_out:.6f}\n"
        summary_text += f"  Samples: {len(out_dist_results)}\n\n"
    
    if in_dist_results and out_dist_results:
        summary_text += "Generalization gap:\n"
        summary_text += f"  PSNR: {avg_imp_in - avg_imp_out:.2f} dB\n"
        summary_text += f"  MSE ratio: {avg_mse_out/avg_mse_in:.2f}x"
    
    ax.text(0.1, 0.9, summary_text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace')
    
    plt.suptitle(f'{class_name} Performance Analysis', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{class_name.lower().replace(" ", "_")}_analysis.png'), 
                dpi=150, bbox_inches='tight')
    plt.close()


def create_loglog_mse_plot(results_class, class_name, output_dir):
    """Create log-log plot of MSE vs scale factor"""
    fig, ax1 = plt.subplots(1, 1, figsize=(8, 6))
    
    # Organize data
    scales = sorted(list(set(r['scale'] for r in results_class)))
    
    in_dist_results = [r for r in results_class if r['distribution'] == 'in']
    out_dist_results = [r for r in results_class if r['distribution'] == 'out']
    training_results = [r for r in results_class if r['distribution'] == 'training']
    
    # Plot 1: Log-log MSE vs Scale
    for results, label, color, marker in [
        (training_results, 'Training', 'green', 'o'),
        (in_dist_results, 'In-dist', 'blue', 's'),
        (out_dist_results, 'Out-dist', 'red', '^')
    ]:
        if results:
            # Low resolution, Bicubic, FEM, and Model
            lr_mse = []
            bicubic_mse = []
            fem_mse = []
            model_mse = []
            
            for s in scales:
                scale_results = [r for r in results if r['scale'] == s]
                if scale_results:
                    lr_mse.append(np.mean([r.get('lr_mse', np.nan) for r in scale_results]))
                    bicubic_mse.append(np.mean([r.get('bicubic_mse', np.nan) for r in scale_results]))
                    model_mse.append(np.mean([r.get('model_mse', np.nan) for r in scale_results]))
                    fem_vals = [r.get('fem_mse', np.nan) for r in scale_results if r.get('fem_mse') is not None]
                    fem_mse.append(np.mean(fem_vals) if fem_vals else np.nan)
            
            # Plot lines
            if bicubic_mse and len(bicubic_mse) == len(scales):
                ax1.loglog(scales, lr_mse, f'{marker}:', label=f'Bilinear ({label})', 
                          markersize=8, color=color, alpha=0.3)
                ax1.loglog(scales, bicubic_mse, f'{marker}--', label=f'Bicubic ({label})', 
                          markersize=8, color=color, alpha=0.5)
                if any(np.isfinite(fem_mse)):
                    fem_plot = np.array(fem_mse, dtype=float)
                    ax1.loglog(scales, fem_plot, f'{marker}-.', label=f'FEM ({label})', 
                               markersize=8, color=color, alpha=0.7)
                ax1.loglog(scales, model_mse, f'{marker}-', label=f'EDSR + INR ({label})', 
                          markersize=8, color=color)
                
                # Calculate slope for model using finite points
                finite_idx = [i for i, v in enumerate(model_mse) if np.isfinite(v) and v > 0]
                if len(finite_idx) >= 2:
                    log_scales = np.log([scales[i] for i in finite_idx])
                    log_mse = np.log([model_mse[i] for i in finite_idx])
                    slope, _ = np.polyfit(log_scales, log_mse, 1)
                    ax1.text(scales[finite_idx[-1]], model_mse[finite_idx[-1]], f'slope={slope:.2f}', 
                            fontsize=9, ha='left', va='bottom', color=color)
    
    ax1.set_xlabel('Scale Factor')
    ax1.set_ylabel('MSE')
    ax1.set_title(f'{class_name}: Log-Log MSE vs Scale')
    ax1.grid(True, which="both", ls="-", alpha=0.2)
    if training_results or in_dist_results or out_dist_results:
        ax1.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{class_name.lower().replace(" ", "_")}_loglog_mse.png'), 
                dpi=150, bbox_inches='tight')
    plt.close()


def test_training_samples(model, scale_factors=[2, 4, 8], input_resolution=64, samples_per_class=5, output_base_dir=None, eval_scale=None):
    """Test model on actual training data samples"""
    from datasets.generalized_math import GeneralizedMathDataset
    
    # Set evaluation scale to the max provided if not explicitly given
    if eval_scale is None:
        eval_scale = max(scale_factors) if len(scale_factors) > 0 else 8
    eval_hr_resolution = input_resolution * eval_scale
    
    # Create dataset instance with same config as training
    dataset = GeneralizedMathDataset(
        resolution=384,  # Match training
        num_functions=samples_per_class * 5,  # 5 classes
        repeat=1,
        cache='in_memory',
        function_weights={
            'sine_single': 0.20,
            'sine_pair': 0.20,
            'sine_superposition': 0.20,
            'sine_step': 0.20,
            'sine_grf': 0.20
        }
    )
    
    results = []
    class_names = ['sine_single', 'sine_pair', 'sine_superposition', 'sine_step', 'sine_grf']
    pretty_names = {
        'sine_single': 'Single Sine',
        'sine_pair': 'Sine Pairs',
        'sine_superposition': 'Sine Superposition',
        'sine_step': 'Sine Step',
        'sine_grf': 'Sine GRF'
    }
    
    print("\nTesting on training data samples...")
    
    for scale_factor in scale_factors:
        hr_resolution = input_resolution * scale_factor
        print(f"\nScale {scale_factor}x ({input_resolution}×{input_resolution} → {hr_resolution}×{hr_resolution}); evaluation at {eval_hr_resolution}×{eval_hr_resolution}")
        
        # Test samples from each class
        for class_idx, class_name in enumerate(class_names):
            print(f"  Testing {pretty_names[class_name]}...")
            
            # Get samples from this class
            samples_tested = 0
            for i in range(len(dataset)):
                if dataset.function_types[i] == class_name and samples_tested < samples_per_class:
                    # Get function from dataset (384x384)
                    func_384 = dataset[i]
                    
                    # Create high-resolution ground truth at evaluation grid
                    if eval_hr_resolution != 384:
                        gt_func_eval = F.interpolate(func_384.unsqueeze(0), size=(eval_hr_resolution, eval_hr_resolution), 
                                                  mode='bilinear', align_corners=False).squeeze(0)
                    else:
                        gt_func_eval = func_384
                    
                    # Downsample to create low-res input (fixed LR size)
                    lr_func = F.interpolate(gt_func_eval.unsqueeze(0), size=(input_resolution, input_resolution), 
                                          mode='bilinear', align_corners=False).squeeze(0)
                    
                    # Bicubic upsampling to native prediction scale, then resample to eval grid
                    bicubic_native = bicubic_upsampling(lr_func, scale_factor)
                    if hr_resolution != eval_hr_resolution:
                        bicubic_result = F.interpolate(bicubic_native.unsqueeze(0), size=(eval_hr_resolution, eval_hr_resolution), 
                                                       mode='bicubic', align_corners=False).squeeze(0)
                    else:
                        bicubic_result = bicubic_native
                    
                    # Model prediction at native prediction scale, then resample to eval grid
                    model_native = test_model_on_function_gpu(model, lr_func, scale_factor, hr_resolution)
                    if hr_resolution != eval_hr_resolution:
                        model_result = F.interpolate(model_native.unsqueeze(0), size=(eval_hr_resolution, eval_hr_resolution), 
                                                     mode='bilinear', align_corners=False).squeeze(0)
                    else:
                        model_result = model_native
                    
                    # Calculate metrics vs evaluation-grid ground truth
                    bicubic_l1, bicubic_mse, bicubic_mae, bicubic_psnr = calculate_metrics_extended(bicubic_result, gt_func_eval)
                    model_l1, model_mse, model_mae, model_psnr = calculate_metrics_extended(model_result, gt_func_eval)
                    
                    # Calculate low resolution metrics (upsampled to match eval GT size for comparison)
                    # Ensure lr_func is in the right format: [N, C, H, W]
                    if lr_func.dim() == 2:
                        lr_func_4d = lr_func.unsqueeze(0).unsqueeze(0)
                    elif lr_func.dim() == 3:
                        lr_func_4d = lr_func.unsqueeze(0)
                    else:
                        lr_func_4d = lr_func
                    
                    lr_upsampled = F.interpolate(lr_func_4d, 
                                               size=(eval_hr_resolution, eval_hr_resolution), 
                                               mode='bilinear', align_corners=False).squeeze(0)
                    # Ensure it's 2D for metrics calculation
                    if lr_upsampled.dim() == 3:
                        lr_upsampled = lr_upsampled.squeeze(0)
                    lr_l1, lr_mse, lr_mae, lr_psnr = calculate_metrics_extended(lr_upsampled, gt_func_eval)
                    
                    # Store results
                    result = {
                        'class': pretty_names[class_name],
                        'function': f'{class_name}_train_{samples_tested}',
                        'distribution': 'training',
                        'scale': scale_factor,
                        'lr_l1': lr_l1,
                        'lr_mse': lr_mse,
                        'lr_mae': lr_mae,
                        'lr_psnr': lr_psnr,
                        'bicubic_l1': bicubic_l1,
                        'bicubic_mse': bicubic_mse,
                        'bicubic_mae': bicubic_mae,
                        'bicubic_psnr': bicubic_psnr,
                        'model_l1': model_l1,
                        'model_mse': model_mse,
                        'model_mae': model_mae,
                        'model_psnr': model_psnr,
                        'improvement_l1': (bicubic_l1 - model_l1) / bicubic_l1 * 100 if bicubic_l1 != 0 else 0.0,
                        'improvement_psnr': model_psnr - bicubic_psnr
                    }
                    
                    results.append(result)
                    samples_tested += 1
                    
                    print(f"    Sample {samples_tested}: PSNR improvement +{result['improvement_psnr']:.2f} dB")
                    
                    # Save visualization for selected examples
                    if scale_factor == 4 and output_base_dir and samples_tested == 1:  # Save first example at 4x
                        examples_dir = os.path.join(output_base_dir, 'training_data', 'visualizations')
                        os.makedirs(examples_dir, exist_ok=True)
                        save_example_visualization(gt_func_eval, lr_func, bicubic_result, model_result,
                                                 pretty_names[class_name], f'{class_name}_train_{samples_tested}', 
                                                 scale_factor, result,
                                                 os.path.join(examples_dir, f'{class_name}_training_4x.png'))
    
    return results


def test_all_function_classes(model, scale_factors=[2, 4, 8], input_resolution=64, output_base_dir=None, eval_scale=None):
    """Test model on all function classes with in/out distribution examples"""
    
    # Define evaluation grid
    if eval_scale is None:
        eval_scale = max(scale_factors) if len(scale_factors) > 0 else 8
    eval_hr_resolution = input_resolution * eval_scale
    
    # Define all test cases
    test_cases = {
        'Single Sine': [
            ('single_sine_k3_in', lambda res: create_single_sine_indist(3, res), 'in'),
            ('single_sine_k5_in', lambda res: create_single_sine_indist(5, res), 'in'),
            ('single_sine_k7_in', lambda res: create_single_sine_indist(7, res), 'in'),
            ('single_sine_high_k_out', lambda res: create_single_sine_outdist(res), 'out'),
        ],
        'Sine Pairs': [
            ('sine_pair_2_5_in', lambda res: create_sine_pair_indist(2, 5, res), 'in'),
            ('sine_pair_3_7_in', lambda res: create_sine_pair_indist(3, 7, res), 'in'),
            ('sine_pair_4_6_in', lambda res: create_sine_pair_indist(4, 6, res), 'in'),
            ('sine_pair_extreme_out', lambda res: create_sine_pair_outdist(res), 'out'),
        ],
        'Sine Superposition': [
            ('sine_super_in1', lambda res: create_sine_superposition_indist(res), 'in'),
            ('sine_super_in2', lambda res: create_sine_superposition_indist(res), 'in'),
            ('sine_super_in3', lambda res: create_sine_superposition_indist(res), 'in'),
            ('sine_super_many_out', lambda res: create_sine_superposition_outdist(res), 'out'),
        ],
        'Sine Step': [
            ('sine_step_in1', lambda res: create_sine_step_indist(res), 'in'),
            ('sine_step_in2', lambda res: create_sine_step_indist(res), 'in'),
            ('sine_step_in3', lambda res: create_sine_step_indist(res), 'in'),
            ('sine_step_multi_out', lambda res: create_sine_step_outdist(res), 'out'),
        ],
        'Sine GRF': [
            ('sine_grf_in1', lambda res: create_sine_grf_indist(res), 'in'),
            ('sine_grf_in2', lambda res: create_sine_grf_indist(res), 'in'),
            ('sine_grf_in3', lambda res: create_sine_grf_indist(res), 'in'),
            ('sine_grf_aniso_out', lambda res: create_sine_grf_outdist(res), 'out'),
        ],
        'Real GRF': [
            ('real_grf_out1', lambda res: create_real_grf_outdist(res), 'out'),
            ('real_grf_out2', lambda res: create_real_grf_outdist(res), 'out'),
        ],
        'Curved Shapes': [
            ('shape_O', lambda res: create_shape_O(res), 'in'),
            ('shape_squiggly_T', lambda res: create_shape_squiggly_T(res), 'out'),
        ],
    }
    
    all_results = []
    
    for class_name, class_tests in test_cases.items():
        print(f"\nTesting {class_name}...")
        class_results = []
        
        for scale_factor in scale_factors:
            hr_resolution = input_resolution * scale_factor
            print(f"  Scale {scale_factor}x ({input_resolution}×{input_resolution} → {hr_resolution}×{hr_resolution}); evaluation at {eval_hr_resolution}×{eval_hr_resolution}")
            
            for test_name, func_generator, distribution in class_tests:
                print(f"    Testing {test_name} ({distribution}-distribution)...")
                
                # Generate high-res ground truth on evaluation grid (constant across scales)
                gt_func_eval = func_generator(eval_hr_resolution)
                
                # Downsample to create low-res input (fixed LR size)
                lr_func = F.interpolate(gt_func_eval.unsqueeze(0), size=(input_resolution, input_resolution), 
                                      mode='bilinear', align_corners=False).squeeze(0)
                
                # Bicubic upsampling to native prediction scale, then resample to eval grid
                bicubic_native = bicubic_upsampling(lr_func, scale_factor)
                if hr_resolution != eval_hr_resolution:
                    bicubic_result = F.interpolate(bicubic_native.unsqueeze(0), size=(eval_hr_resolution, eval_hr_resolution), 
                                                   mode='bicubic', align_corners=False).squeeze(0)
                else:
                    bicubic_result = bicubic_native
                
                # Model prediction at native prediction scale, then resample to eval grid
                model_native = test_model_on_function_gpu(model, lr_func, scale_factor, hr_resolution)
                if hr_resolution != eval_hr_resolution:
                    model_result = F.interpolate(model_native.unsqueeze(0), size=(eval_hr_resolution, eval_hr_resolution), 
                                                 mode='bilinear', align_corners=False).squeeze(0)
                else:
                    model_result = model_native
                
                # Calculate metrics vs evaluation-grid ground truth
                bicubic_l1, bicubic_mse, bicubic_mae, bicubic_psnr = calculate_metrics_extended(bicubic_result, gt_func_eval)
                model_l1, model_mse, model_mae, model_psnr = calculate_metrics_extended(model_result, gt_func_eval)
                
                # Calculate low resolution metrics (upsampled to match eval GT size for comparison)
                # Ensure lr_func is in the right format: [N, C, H, W]
                if lr_func.dim() == 2:
                    lr_func_4d = lr_func.unsqueeze(0).unsqueeze(0)
                elif lr_func.dim() == 3:
                    lr_func_4d = lr_func.unsqueeze(0)
                else:
                    lr_func_4d = lr_func
                
                lr_upsampled = F.interpolate(lr_func_4d, 
                                           size=(eval_hr_resolution, eval_hr_resolution), 
                                           mode='bilinear', align_corners=False).squeeze(0)
                # Ensure it's 2D for metrics calculation
                if lr_upsampled.dim() == 3:
                    lr_upsampled = lr_upsampled.squeeze(0)
                lr_l1, lr_mse, lr_mae, lr_psnr = calculate_metrics_extended(lr_upsampled, gt_func_eval)
                
                # Store results
                result = {
                    'class': class_name,
                    'function': test_name,
                    'distribution': distribution,
                    'scale': scale_factor,
                    'input_resolution': input_resolution,
                    'hr_resolution': hr_resolution,
                    'lr_l1': lr_l1,
                    'lr_mse': lr_mse,
                    'lr_mae': lr_mae,
                    'lr_psnr': lr_psnr,
                    'bicubic_l1': bicubic_l1,
                    'bicubic_mse': bicubic_mse,
                    'bicubic_mae': bicubic_mae,
                    'bicubic_psnr': bicubic_psnr,
                    'model_l1': model_l1,
                    'model_mse': model_mse,
                    'model_mae': model_mae,
                    'model_psnr': model_psnr,
                    'improvement_l1': (bicubic_l1 - model_l1) / bicubic_l1 * 100 if bicubic_l1 != 0 else 0.0,
                    'improvement_psnr': model_psnr - bicubic_psnr
                }
                
                class_results.append(result)
                all_results.append(result)
                
                print(f"      Bicubic PSNR: {bicubic_psnr:.2f} dB")
                print(f"      Model PSNR: {model_psnr:.2f} dB")
                print(f"      Improvement: +{result['improvement_psnr']:.2f} dB")
                
                # Save visualizations for selected examples
                if scale_factor == 4 and output_base_dir:  # Save one example at 4x for each distribution type
                    if distribution == 'in':
                        examples_dir = os.path.join(output_base_dir, 'test_data_in_distribution', 'visualizations')
                    elif distribution == 'out':
                        examples_dir = os.path.join(output_base_dir, 'test_data_out_of_distribution', 'visualizations')
                    else:  # training
                        examples_dir = os.path.join(output_base_dir, 'training_data', 'visualizations')
                    
                    os.makedirs(examples_dir, exist_ok=True)
                    save_example_visualization(gt_func_eval, lr_func, bicubic_result, model_result,
                                             class_name, test_name, scale_factor, result,
                                             os.path.join(examples_dir, f'{class_name.lower()}_{test_name}_4x.png'))
        
        # Don't create plots here - they will be created in main()
    
    return all_results


def test_eval_fem_analytical_classes(model, scale_factors=[2, 4, 8], input_resolution=64, output_base_dir=None, eval_scale=None):
    """Test model on the five analytical classes defined in eval_fem_analytical5.py, using [-1,1] normalization."""
    # Determine evaluation resolution
    if eval_scale is None:
        eval_scale = max(scale_factors) if len(scale_factors) > 0 else 8
    eval_hr_resolution = input_resolution * eval_scale

    solver = AnalyticalPoissonSolver()

    def gen_normed_analytical_u(func, params, N):
        X, Y, _ = make_grid(N)
        u, f = func(X, Y, params)
        # Per-sample min-max normalize u to [-1,1]
        umin, umax = u.min(), u.max()
        if umax - umin < 1e-12:
            u = np.zeros_like(u)
        else:
            u = 2.0 * (u - umin) / (umax - umin) - 1.0
        return torch.from_numpy(u).float().unsqueeze(0)

    test_sets = {
        'Single Sine': (solver.single_sine, [
            {'k': 2}, {'k': 4}, {'k': 6}, {'k': 8}, {'k': 10}
        ]),
        'Sine Pairs': (solver.sine_pairs, [
            {'k1': 1, 'k2': 3}, {'k1': 2, 'k2': 5}, {'k1': 3, 'k2': 7}, {'k1': 4, 'k2': 2}, {'k1': 5, 'k2': 8}
        ]),
        'Sine Superposition': (solver.sine_superposition, [
            {'weights': [0.5, 0.3, 0.2], 'kx_list': [1, 3, 5], 'ky_list': [2, 4, 1]},
            {'weights': [0.4, 0.4, 0.2], 'kx_list': [2, 4, 6], 'ky_list': [1, 3, 5]},
            {'weights': [0.6, 0.3, 0.1], 'kx_list': [1, 2, 8], 'ky_list': [1, 5, 2]},
            {'weights': [0.33, 0.33, 0.34], 'kx_list': [3, 5, 7], 'ky_list': [2, 4, 6]},
            {'weights': [0.25, 0.25, 0.25, 0.25], 'kx_list': [1, 2, 3, 4], 'ky_list': [4, 3, 2, 1]},
        ]),
        'Sine GRF': (solver.sine_grf, [
            {'n_modes': 30, 'correlation_length': 0.2, 'seed': 42},
            {'n_modes': 50, 'correlation_length': 0.3, 'seed': 123},
            {'n_modes': 40, 'correlation_length': 0.4, 'seed': 456},
            {'n_modes': 60, 'correlation_length': 0.25, 'seed': 789},
            {'n_modes': 45, 'correlation_length': 0.35, 'seed': 101},
        ]),
        'Fourier GRF': (solver.fourier_grf, [
            {'correlation_length': 0.15, 'n_terms': 10, 'seed': 42},
            {'correlation_length': 0.2, 'n_terms': 12, 'seed': 123},
            {'correlation_length': 0.25, 'n_terms': 15, 'seed': 456},
            {'correlation_length': 0.3, 'n_terms': 8, 'seed': 789},
            {'correlation_length': 0.18, 'n_terms': 14, 'seed': 101},
        ]),
    }

    results = []

    print("\nTesting analytical PDE classes (eval_fem_analytical5.py)...")
    for class_name, (func, params_list) in test_sets.items():
        print(f"  {class_name} ...")
        for scale_factor in scale_factors:
            hr_resolution = input_resolution * scale_factor
            print(f"    Scale {scale_factor}x ({input_resolution}→{hr_resolution}); eval at {eval_hr_resolution}")
            for idx, params in enumerate(params_list):
                gt_func_eval = gen_normed_analytical_u(func, params, eval_hr_resolution)

                lr_func = F.interpolate(gt_func_eval.unsqueeze(0), size=(input_resolution, input_resolution),
                                       mode='bilinear', align_corners=False).squeeze(0)

                bicubic_native = bicubic_upsampling(lr_func, scale_factor)
                if hr_resolution != eval_hr_resolution:
                    bicubic_result = F.interpolate(bicubic_native.unsqueeze(0), size=(eval_hr_resolution, eval_hr_resolution),
                                                   mode='bicubic', align_corners=False).squeeze(0)
                else:
                    bicubic_result = bicubic_native

                model_native = test_model_on_function_gpu(model, lr_func, scale_factor, hr_resolution)
                if hr_resolution != eval_hr_resolution:
                    model_result = F.interpolate(model_native.unsqueeze(0), size=(eval_hr_resolution, eval_hr_resolution),
                                                 mode='bilinear', align_corners=False).squeeze(0)
                else:
                    model_result = model_native

                bicubic_l1, bicubic_mse, bicubic_mae, bicubic_psnr = calculate_metrics_extended(bicubic_result, gt_func_eval)
                model_l1, model_mse, model_mae, model_psnr = calculate_metrics_extended(model_result, gt_func_eval)

                if lr_func.dim() == 2:
                    lr_func_4d = lr_func.unsqueeze(0).unsqueeze(0)
                elif lr_func.dim() == 3:
                    lr_func_4d = lr_func.unsqueeze(0)
                else:
                    lr_func_4d = lr_func
                lr_upsampled = F.interpolate(lr_func_4d, size=(eval_hr_resolution, eval_hr_resolution),
                                             mode='bilinear', align_corners=False).squeeze(0)
                if lr_upsampled.dim() == 3:
                    lr_upsampled = lr_upsampled.squeeze(0)
                lr_l1, lr_mse, lr_mae, lr_psnr = calculate_metrics_extended(lr_upsampled, gt_func_eval)

                result = {
                    'class': class_name,
                    'function': f'{class_name.lower().replace(" ", "_")}_{idx}',
                    'distribution': 'in',  # treat as in-dist for plotting integration
                    'scale': scale_factor,
                    'input_resolution': input_resolution,
                    'hr_resolution': hr_resolution,
                    'lr_l1': lr_l1,
                    'lr_mse': lr_mse,
                    'lr_mae': lr_mae,
                    'lr_psnr': lr_psnr,
                    'bicubic_l1': bicubic_l1,
                    'bicubic_mse': bicubic_mse,
                    'bicubic_mae': bicubic_mae,
                    'bicubic_psnr': bicubic_psnr,
                    'model_l1': model_l1,
                    'model_mse': model_mse,
                    'model_mae': model_mae,
                    'model_psnr': model_psnr,
                    'improvement_l1': (bicubic_l1 - model_l1) / bicubic_l1 * 100 if bicubic_l1 != 0 else 0.0,
                    'improvement_psnr': model_psnr - bicubic_psnr
                }
                results.append(result)

                if scale_factor == 4 and output_base_dir:
                    examples_dir = os.path.join(output_base_dir, 'pde_analytical', 'visualizations')
                    os.makedirs(examples_dir, exist_ok=True)
                    save_example_visualization(gt_func_eval, lr_func, bicubic_result, model_result,
                                               class_name, result['function'], scale_factor, result,
                                               os.path.join(examples_dir, f'{class_name.lower().replace(" ", "_")}_{idx}_4x.png'))

    return results


def save_example_visualization(gt, lr, bicubic, model_pred, class_name, func_name, scale, metrics, save_path, fem=None):
    """Save example visualization"""
    # Determine layout based on whether FEM is provided
    num_cols = 6 if fem is not None else 5
    fig, axes = plt.subplots(1, num_cols, figsize=(4 * num_cols, 4))
    
    # Convert tensors to numpy
    gt_np = gt.squeeze().numpy()
    lr_np = lr.squeeze().numpy()
    bicubic_np = bicubic.squeeze().numpy()
    model_np = model_pred.squeeze().numpy()
    fem_np = fem.squeeze().numpy() if fem is not None else None
    
    vmin, vmax = gt_np.min(), gt_np.max()
    
    # Ground truth
    im = axes[0].imshow(gt_np, cmap='viridis', vmin=vmin, vmax=vmax)
    axes[0].set_title(f'Ground Truth\n{gt_np.shape[0]}×{gt_np.shape[1]}')
    axes[0].axis('off')
    plt.colorbar(im, ax=axes[0], fraction=0.046)
    
    # Low resolution
    im = axes[1].imshow(lr_np, cmap='viridis', vmin=vmin, vmax=vmax)
    axes[1].set_title(f'Low Resolution\n{lr_np.shape[0]}×{lr_np.shape[1]}')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046)
    
    # Bicubic
    im = axes[2].imshow(bicubic_np, cmap='viridis', vmin=vmin, vmax=vmax)
    axes[2].set_title(f'Bicubic {scale}×\nPSNR: {metrics["bicubic_psnr"]:.2f}')
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2], fraction=0.046)
    
    # Model
    im = axes[3].imshow(model_np, cmap='viridis', vmin=vmin, vmax=vmax)
    axes[3].set_title(f'EDSR + INR {scale}×\nPSNR: {metrics["model_psnr"]:.2f}')
    axes[3].axis('off')
    plt.colorbar(im, ax=axes[3], fraction=0.046)
    
    next_idx = 4
    if fem_np is not None:
        # FEM solution at HR
        im = axes[next_idx].imshow(fem_np, cmap='viridis', vmin=vmin, vmax=vmax)
        fem_psnr = metrics.get('fem_psnr', None)
        if fem_psnr is not None:
            axes[next_idx].set_title(f'FEM Solution\nPSNR: {fem_psnr:.2f}')
        else:
            axes[next_idx].set_title('FEM Solution')
        axes[next_idx].axis('off')
        plt.colorbar(im, ax=axes[next_idx], fraction=0.046)
        next_idx += 1
    
    # Error map for model
    error_map = np.abs(model_np - gt_np)
    im = axes[next_idx].imshow(error_map, cmap='hot', vmin=0, vmax=0.5)
    axes[next_idx].set_title(f'EDSR + INR Error\nMAE: {metrics["model_mae"]:.4f}')
    axes[next_idx].axis('off')
    plt.colorbar(im, ax=axes[next_idx], fraction=0.046)
    
    plt.suptitle(f'{class_name}: {func_name}', fontsize=14)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_overall_summary_plot_mse(all_results, output_path):
    """Create overall summary plot comparing all classes using MSE"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Get unique classes and scales
    classes = ['Single Sine', 'Sine Pairs', 'Sine Superposition', 'Sine GRF', 'Fourier GRF']
    scales = sorted(list(set(r['scale'] for r in all_results)))
    
    # Plot 1: Average MSE by class
    ax = axes[0, 0]
    x = np.arange(len(classes))
    width = 0.35
    
    in_mse_lr = []
    in_mse_bicubic = []
    in_mse_model = []
    out_mse_lr = []
    out_mse_bicubic = []
    out_mse_model = []
    
    for class_name in classes:
        class_results = [r for r in all_results if r['class'] == class_name]
        
        # In-distribution
        in_dist = [r for r in class_results if r['distribution'] == 'in']
        if in_dist:
            in_mse_lr.append(np.mean([r['lr_mse'] for r in in_dist]))
            in_mse_bicubic.append(np.mean([r['bicubic_mse'] for r in in_dist]))
            in_mse_model.append(np.mean([r['model_mse'] for r in in_dist]))
        else:
            in_mse_lr.append(0)
            in_mse_bicubic.append(0)
            in_mse_model.append(0)
        
        # Out-of-distribution (not used here, keep zeros for layout)
        out_mse_lr.append(0)
        out_mse_bicubic.append(0)
        out_mse_model.append(0)
    
    # Plot grouped bars
    bar_width = width/3
    ax.bar(x - 5*bar_width/2, in_mse_lr, bar_width, label='Bilinear (in)', alpha=0.3, color='lightblue')
    ax.bar(x - 3*bar_width/2, in_mse_bicubic, bar_width, label='Bicubic (in)', alpha=0.5, color='lightblue')
    ax.bar(x - bar_width/2, in_mse_model, bar_width, label='EDSR + INR (in)', alpha=0.8, color='darkblue')
    
    ax.set_xlabel('Function Class')
    ax.set_ylabel('Average MSE')
    ax.set_title('MSE by Function Class')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    # Plot 2: MSE vs Scale (log-log)
    ax = axes[0, 1]
    for class_name in classes:
        class_results = [r for r in all_results if r['class'] == class_name and r['distribution'] == 'in']
        if class_results:
            scale_mse = []
            for s in scales:
                scale_data = [r['model_mse'] for r in class_results if r['scale'] == s]
                scale_mse.append(np.mean(scale_data) if scale_data else np.nan)
            if any(not np.isnan(x) for x in scale_mse):
                ax.loglog(scales, scale_mse, 'o-', label=class_name, markersize=8, linewidth=2)
    
    ax.set_xlabel('Scale Factor')
    ax.set_ylabel('MSE')
    ax.set_title('In-distribution MSE vs Scale (Log-Log)')
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    
    # Plot 3: MSE Reduction (%)
    ax = axes[1, 0]
    reductions = []
    for class_name in classes:
        class_results = [r for r in all_results if r['class'] == class_name and r['distribution'] == 'in']
        if class_results:
            bicubic_mse = np.mean([r['bicubic_mse'] for r in class_results])
            model_mse = np.mean([r['model_mse'] for r in class_results])
            reduction = (bicubic_mse - model_mse) / bicubic_mse * 100
            reductions.append(reduction)
        else:
            reductions.append(0)
    
    colors = ['darkgreen' if r > 50 else 'green' if r > 30 else 'orange' if r > 10 else 'red' for r in reductions]
    bars = ax.bar(classes, reductions, color=colors, alpha=0.7)
    ax.set_ylabel('MSE Reduction (%)')
    ax.set_title('MSE Reduction vs Bicubic (In-distribution)')
    ax.set_xticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Add value labels
    for bar, val in zip(bars, reductions):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%', ha='center', va='bottom' if val > 0 else 'top')
    
    # Plot 4: Overall summary
    ax = axes[1, 1]
    ax.axis('off')
    
    summary_text = "Overall Summary\n" + "="*40 + "\n\n"
    
    # Overall statistics
    all_in = [r for r in all_results if r['distribution'] == 'in']
    all_out = [r for r in all_results if r['distribution'] == 'out']
    
    summary_text += f"Total test cases: {len(all_results)}\n"
    summary_text += f"  In-distribution: {len(all_in)}\n"
    summary_text += f"  Out-of-distribution: {len(all_out)}\n\n"
    
    # Average MSE
    if all_in:
        avg_mse_bicubic_in = np.mean([r['bicubic_mse'] for r in all_in])
        avg_mse_model_in = np.mean([r['model_mse'] for r in all_in])
        mse_reduction_in = (avg_mse_bicubic_in - avg_mse_model_in) / avg_mse_bicubic_in * 100
    else:
        avg_mse_bicubic_in = avg_mse_model_in = mse_reduction_in = 0
        
    if all_out:
        avg_mse_bicubic_out = np.mean([r['bicubic_mse'] for r in all_out])
        avg_mse_model_out = np.mean([r['model_mse'] for r in all_out])
        mse_reduction_out = (avg_mse_bicubic_out - avg_mse_model_out) / avg_mse_bicubic_out * 100
    else:
        avg_mse_bicubic_out = avg_mse_model_out = mse_reduction_out = 0
    
    summary_text += "Average MSE:\n"
    summary_text += f"In-distribution:\n"
    summary_text += f"  Bicubic: {avg_mse_bicubic_in:.6f}\n"
    summary_text += f"  EDSR + INR: {avg_mse_model_in:.6f}\n"
    summary_text += f"  Reduction: {mse_reduction_in:.1f}%\n\n"
    summary_text += f"Out-of-distribution:\n"
    summary_text += f"  Bicubic: {avg_mse_bicubic_out:.6f}\n"
    summary_text += f"  EDSR + INR: {avg_mse_model_out:.6f}\n"
    summary_text += f"  Reduction: {mse_reduction_out:.1f}%\n"
    
    # Best and worst cases
    best_case = max(all_results, key=lambda x: x['improvement_psnr'])
    worst_case = min(all_results, key=lambda x: x['improvement_psnr'])
    
    summary_text += f"Best case: {best_case['function']}\n"
    summary_text += f"  Improvement: {best_case['improvement_psnr']:.2f} dB\n\n"
    summary_text += f"Worst case: {worst_case['function']}\n"
    summary_text += f"  Improvement: {worst_case['improvement_psnr']:.2f} dB"
    
    ax.text(0.1, 0.9, summary_text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace')
    
    plt.suptitle('Model Generalization Analysis - MSE Summary', fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_overall_summary_plot_l1(all_results, output_path):
    """Create overall summary plot comparing all classes using L1 loss"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Get unique classes and scales
    classes = ['Single Sine', 'Sine Pairs', 'Sine Superposition', 'Sine GRF', 'Fourier GRF']
    scales = sorted(list(set(r['scale'] for r in all_results)))
    
    # Plot 1: Average L1 loss by class
    ax = axes[0, 0]
    x = np.arange(len(classes))
    width = 0.35
    
    in_l1_lr = []
    in_l1_bicubic = []
    in_l1_model = []
    
    for class_name in classes:
        class_results = [r for r in all_results if r['class'] == class_name]
        
        # In-distribution
        in_dist = [r for r in class_results if r['distribution'] == 'in']
        if in_dist:
            in_l1_lr.append(np.mean([r['lr_l1'] for r in in_dist]))
            in_l1_bicubic.append(np.mean([r['bicubic_l1'] for r in in_dist]))
            in_l1_model.append(np.mean([r['model_l1'] for r in in_dist]))
        else:
            in_l1_lr.append(0)
            in_l1_bicubic.append(0)
            in_l1_model.append(0)
    
    # Plot grouped bars
    bar_width = width/3
    ax.bar(x - 3*bar_width/2, in_l1_lr, bar_width, label='Bilinear (in)', alpha=0.3, color='lightblue')
    ax.bar(x - bar_width/2, in_l1_bicubic, bar_width, label='Bicubic (in)', alpha=0.5, color='lightblue')
    ax.bar(x + bar_width/2, in_l1_model, bar_width, label='EDSR + INR (in)', alpha=0.8, color='darkblue')
    
    ax.set_xlabel('Function Class')
    ax.set_ylabel('Average L1 Loss')
    ax.set_title('L1 Loss by Function Class')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    # Plot 2: L1 vs Scale (log-log)
    ax = axes[0, 1]
    for class_name in classes:
        class_results = [r for r in all_results if r['class'] == class_name and r['distribution'] == 'in']
        if class_results:
            scale_l1 = []
            for s in scales:
                scale_data = [r['model_l1'] for r in class_results if r['scale'] == s]
                scale_l1.append(np.mean(scale_data) if scale_data else np.nan)
            if any(not np.isnan(x) for x in scale_l1):
                ax.loglog(scales, scale_l1, 'o-', label=class_name, markersize=8, linewidth=2)
    
    ax.set_xlabel('Scale Factor')
    ax.set_ylabel('L1 Loss')
    ax.set_title('In-distribution L1 Loss vs Scale (Log-Log)')
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    
    # Plot 3: L1 Reduction (%)
    ax = axes[1, 0]
    reductions = []
    for class_name in classes:
        class_results = [r for r in all_results if r['class'] == class_name and r['distribution'] == 'in']
        if class_results:
            bicubic_l1 = np.mean([r['bicubic_l1'] for r in class_results])
            model_l1 = np.mean([r['model_l1'] for r in class_results])
            reduction = (bicubic_l1 - model_l1) / bicubic_l1 * 100
            reductions.append(reduction)
        else:
            reductions.append(0)
    
    colors = ['darkgreen' if r > 50 else 'green' if r > 30 else 'orange' if r > 10 else 'red' for r in reductions]
    bars = ax.bar(classes, reductions, color=colors, alpha=0.7)
    ax.set_ylabel('L1 Reduction (%)')
    ax.set_title('L1 Loss Reduction vs Bicubic (In-distribution)')
    ax.set_xticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Add value labels
    for bar, val in zip(bars, reductions):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%', ha='center', va='bottom' if val > 0 else 'top')
    
    # Plot 4: Overall summary
    ax = axes[1, 1]
    ax.axis('off')
    
    summary_text = "Overall Summary\n" + "="*40 + "\n\n"
    
    # Overall statistics
    all_in = [r for r in all_results if r['distribution'] == 'in']
    all_out = [r for r in all_results if r['distribution'] == 'out']
    
    summary_text += f"Total test cases: {len(all_results)}\n"
    summary_text += f"  In-distribution: {len(all_in)}\n"
    summary_text += f"  Out-of-distribution: {len(all_out)}\n\n"
    
    # Average L1
    if all_in:
        avg_l1_bicubic_in = np.mean([r['bicubic_l1'] for r in all_in])
        avg_l1_model_in = np.mean([r['model_l1'] for r in all_in])
        l1_reduction_in = (avg_l1_bicubic_in - avg_l1_model_in) / avg_l1_bicubic_in * 100
    else:
        avg_l1_bicubic_in = avg_l1_model_in = l1_reduction_in = 0
        
    if all_out:
        avg_l1_bicubic_out = np.mean([r['bicubic_l1'] for r in all_out])
        avg_l1_model_out = np.mean([r['model_l1'] for r in all_out])
        l1_reduction_out = (avg_l1_bicubic_out - avg_l1_model_out) / avg_l1_bicubic_out * 100
    else:
        avg_l1_bicubic_out = avg_l1_model_out = l1_reduction_out = 0
    
    summary_text += "Average L1 Loss:\n"
    summary_text += f"In-distribution:\n"
    summary_text += f"  Bicubic: {avg_l1_bicubic_in:.6f}\n"
    summary_text += f"  EDSR + INR: {avg_l1_model_in:.6f}\n"
    summary_text += f"  Reduction: {l1_reduction_in:.1f}%\n\n"
    summary_text += f"Out-of-distribution:\n"
    summary_text += f"  Bicubic: {avg_l1_bicubic_out:.6f}\n"
    summary_text += f"  EDSR + INR: {avg_l1_model_out:.6f}\n"
    summary_text += f"  Reduction: {l1_reduction_out:.1f}%\n"
    
    ax.text(0.1, 0.9, summary_text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace')
    
    plt.suptitle('Model Generalization Analysis - L1 Summary', fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_combined_loglog_mse_plots(all_results, output_dir):
    """Create combined log-log MSE plots for all classes in one figure"""
    classes = ['Single Sine', 'Sine Pairs', 'Sine Superposition', 'Sine GRF', 'Fourier GRF']
    
    # Create main figure with subplots for each class (dynamic grid)
    import math
    num_classes = len(classes)
    cols = 3
    rows = int(math.ceil(num_classes / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    axes = axes.flatten()
    
    for idx, class_name in enumerate(classes):
        ax = axes[idx]
        class_results = [r for r in all_results if r['class'] == class_name]
        
        if class_results:
            # Organize data
            scales = sorted(list(set(r['scale'] for r in class_results)))
            if 1 not in scales:
                scales = [1] + scales
            
            in_dist_results = [r for r in class_results if r['distribution'] == 'in']
            
            results = in_dist_results
            label = 'In-dist'
            color = 'blue'
            marker = 's'
            if results:
                lr_mse = []
                bicubic_mse = []
                model_mse = []
                
                for s in scales:
                    if s == 1:
                        any_scale_results = [r for r in results if r.get('lr_mse') is not None]
                        if any_scale_results:
                            avg_lr_mse = np.mean([r['lr_mse'] for r in any_scale_results])
                            lr_mse.append(avg_lr_mse)
                            bicubic_mse.append(avg_lr_mse)
                            model_mse.append(avg_lr_mse)
                    else:
                        scale_results = [r for r in results if r['scale'] == s]
                        if scale_results:
                            lr_mse.append(np.mean([r['lr_mse'] for r in scale_results]))
                            bicubic_mse.append(np.mean([r['bicubic_mse'] for r in scale_results]))
                            model_mse.append(np.mean([r['model_mse'] for r in scale_results]))
                
                if bicubic_mse and len(bicubic_mse) == len(scales):
                    ax.loglog(scales, lr_mse, f'{marker}:', label=f'Bilinear ({label})', 
                              markersize=8, color=color, alpha=0.3)
                    ax.loglog(scales, bicubic_mse, f'{marker}--', label=f'Bicubic ({label})', 
                              markersize=8, color=color, alpha=0.5)
                    ax.loglog(scales, model_mse, f'{marker}-', label=f'EDSR + INR ({label})', 
                              markersize=8, color=color)
                    
                    # Calculate slope for model
                    if len(scales) > 1:
                        log_scales = np.log(scales)
                        log_mse = np.log(model_mse)
                        slope, _ = np.polyfit(log_scales, log_mse, 1)
                        ax.text(scales[-1], model_mse[-1], f'slope={slope:.2f}', 
                                fontsize=9, ha='left', va='bottom', color=color)
        
            ax.set_xlabel('Scale Factor')
            ax.set_ylabel('MSE')
            ax.set_title(f'{class_name}')
            ax.grid(True, which="both", ls="-", alpha=0.2)
            ax.legend(fontsize=8)
        else:
            ax.axis('off')
    
    # Hide any unused axes
    for j in range(len(classes), len(axes)):
        axes[j].axis('off')
    
    plt.suptitle('Log-Log MSE vs Scale Factor - PDE Analytical Classes', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'combined_loglog_1_mse_pde_classes.png'), 
                dpi=150, bbox_inches='tight')
    plt.close()


def create_combined_loglog_mse_plots_for_dist(all_results, output_dir):
    """Create three separate combined class grids filtered by distribution: training, in, out.
    Uses the same per-class curves as the main combined plot. Excludes classes with no data
    for the given distribution (e.g., excludes 'Curved Shapes' for in-distribution)."""
    import math
    distributions = [
        ('training', 'Training', 'training'),
        ('in', 'In-Distribution', 'in'),
        ('out', 'Out-of-Distribution', 'out'),
    ]
    base_classes = ['Single Sine', 'Sine Pairs', 'Sine Superposition', 'Sine Step', 'Sine GRF', 'Fourier GRF', 'Real GRF', 'Curved Shapes']
    
    for dist_key, dist_label, dist_field in distributions:
        # Determine classes that have data for this distribution
        cls_with_data = []
        for cname in base_classes:
            if dist_field == 'in' and cname == 'Curved Shapes':
                continue  # explicitly exclude Curved Shapes for in-distribution
            if any((r['class'] == cname and r['distribution'] == dist_field) for r in all_results):
                cls_with_data.append(cname)
        if not cls_with_data:
            continue
        
        cols = 3
        rows = int(math.ceil(len(cls_with_data) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5.5 * rows))
        axes = np.array(axes).reshape(-1) if isinstance(axes, np.ndarray) else np.array([axes])
        
        for idx, class_name in enumerate(cls_with_data):
            ax = axes[idx]
            class_results = [r for r in all_results if r['class'] == class_name and r['distribution'] == dist_field]
            if not class_results:
                ax.axis('off')
                continue
            
            scales = sorted(list(set(r['scale'] for r in class_results)))
            if 1 not in scales:
                scales = [1] + scales
            
            lr_mse = []
            bicubic_mse = []
            model_mse = []
            for s in scales:
                if s == 1:
                    any_scale_results = [r for r in class_results if r.get('lr_mse') is not None]
                    if any_scale_results:
                        avg_lr_mse = np.mean([r['lr_mse'] for r in any_scale_results])
                        lr_mse.append(avg_lr_mse)
                        bicubic_mse.append(avg_lr_mse)
                        model_mse.append(avg_lr_mse)
                else:
                    scale_results = [r for r in class_results if r['scale'] == s]
                    if scale_results:
                        lr_mse.append(np.mean([r['lr_mse'] for r in scale_results]))
                        bicubic_mse.append(np.mean([r['bicubic_mse'] for r in scale_results]))
                        model_mse.append(np.mean([r['model_mse'] for r in scale_results]))
            
            if bicubic_mse and len(bicubic_mse) == len(scales):
                ax.loglog(scales, lr_mse, 'o:', label='Bilinear', markersize=8, color='gray', alpha=0.4)
                ax.loglog(scales, bicubic_mse, 's--', label='Bicubic', markersize=8, color='tab:blue', alpha=0.7)
                ax.loglog(scales, model_mse, '^-', label='EDSR + INR', markersize=8, color='tab:orange')
                if len(scales) > 1:
                    slope, _ = np.polyfit(np.log(scales), np.log(model_mse), 1)
                    ax.text(scales[-1], model_mse[-1], f'slope={slope:.2f}', fontsize=9, ha='left', va='bottom')
            
            ax.set_xlabel('Scale Factor')
            ax.set_ylabel('MSE')
            ax.set_title(f'{class_name} ({dist_label})')
            ax.grid(True, which='both', ls='-', alpha=0.2)
            ax.legend(fontsize=8)
        
        # Hide unused axes
        for j in range(len(cls_with_data), rows * cols):
            axes[j].axis('off')
        
        plt.suptitle(f'Log-Log MSE vs Scale Factor - {dist_label}', fontsize=16)
        plt.tight_layout()
        out_name = f'combined_loglog_1_mse_all_classes_{dist_key}.png'
        plt.savefig(os.path.join(output_dir, out_name), dpi=150, bbox_inches='tight')
        plt.close()


def create_loglog_mse_by_distribution(all_results, output_dir):
    """Create separate log-log MSE plots (only in-distribution available)."""
    classes = ['Single Sine', 'Sine Pairs', 'Sine Superposition', 'Sine GRF', 'Fourier GRF']
    distributions = [
        ('in', 'In-Distribution Data', 'blue')
    ]
    
    fig, axes = plt.subplots(1, 1, figsize=(8, 6))
    axes = [axes]
    
    for idx, (dist_type, dist_label, base_color) in enumerate(distributions):
        ax = axes[idx]
        dist_results = [r for r in all_results if r['distribution'] == dist_type]
        
        if dist_results:
            scales = sorted(list(set(r['scale'] for r in dist_results)))
            if 1 not in scales:
                scales = [1] + scales
            
            for class_idx, class_name in enumerate(classes):
                class_results = [r for r in dist_results if r['class'] == class_name]
                
                if class_results:
                    lr_mse = []
                    bicubic_mse = []
                    model_mse = []
                    
                    for s in scales:
                        if s == 1:
                            any_scale_results = [r for r in class_results if r.get('lr_mse') is not None]
                            if any_scale_results:
                                avg_lr_mse = np.mean([r['lr_mse'] for r in any_scale_results])
                                lr_mse.append(avg_lr_mse)
                                bicubic_mse.append(avg_lr_mse)
                                model_mse.append(avg_lr_mse)
                        else:
                            scale_results = [r for r in class_results if r['scale'] == s]
                            if scale_results:
                                lr_mse.append(np.mean([r['lr_mse'] for r in scale_results]))
                                bicubic_mse.append(np.mean([r['bicubic_mse'] for r in scale_results]))
                                model_mse.append(np.mean([r['model_mse'] for r in scale_results]))
                    
                    marker = ['o', 's', '^', 'D', 'v'][class_idx % 5]
                    color = plt.cm.Blues(0.8 - 0.1 * (class_idx % 5))
                    ax.loglog(scales, lr_mse, f'{marker}:', label=f'{class_name} (Bilinear)', 
                              markersize=6, color=color, alpha=0.3)
                    ax.loglog(scales, bicubic_mse, f'{marker}--', label=f'{class_name} (Bicubic)', 
                              markersize=6, color=color, alpha=0.5)
                    ax.loglog(scales, model_mse, f'{marker}-', label=f'{class_name} (EDSR + INR)', 
                              markersize=6, color=color)
        
        ax.set_xlabel('Scale Factor')
        ax.set_ylabel('MSE')
        ax.set_title(dist_label)
        ax.grid(True, which="both", ls="-", alpha=0.2)
        ax.legend(fontsize=8, ncol=1, loc='best')
    
    plt.suptitle('Log-Log MSE vs Scale Factor (PDE Analytical Classes)', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'combined_loglog_1_mse_pde_by_distribution.png'), 
                dpi=150, bbox_inches='tight')
    plt.close()


def create_overall_summary_plot_mse_out_dist(all_results, output_path):
    """Create overall summary plot for out-of-distribution data using MSE"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Get unique classes and scales
    classes = ['Single Sine', 'Sine Pairs', 'Sine Superposition', 'Sine Step', 'Sine GRF', 'Fourier GRF', 'Real GRF', 'Curved Shapes']
    scales = sorted(list(set(r['scale'] for r in all_results)))
    
    # Filter only out-of-distribution results
    out_results = [r for r in all_results if r['distribution'] == 'out']
    
    # Plot 1: Average MSE by class (out-of-distribution only)
    ax = axes[0, 0]
    x = np.arange(len(classes))
    width = 0.35
    
    out_mse_lr = []
    out_mse_bicubic = []
    out_mse_model = []
    
    for class_name in classes:
        class_results = [r for r in out_results if r['class'] == class_name]
        if class_results:
            out_mse_lr.append(np.mean([r['lr_mse'] for r in class_results]))
            out_mse_bicubic.append(np.mean([r['bicubic_mse'] for r in class_results]))
            out_mse_model.append(np.mean([r['model_mse'] for r in class_results]))
        else:
            out_mse_lr.append(0)
            out_mse_bicubic.append(0)
            out_mse_model.append(0)
    
    # Plot 3 bars per class
    bar_width = width/3
    ax.bar(x - bar_width, out_mse_lr, bar_width, label='Bilinear', alpha=0.3, color='lightcoral')
    ax.bar(x, out_mse_bicubic, bar_width, label='Bicubic', alpha=0.5, color='lightcoral')
    ax.bar(x + bar_width, out_mse_model, bar_width, label='EDSR + INR', alpha=0.8, color='darkred')
    
    ax.set_xlabel('Function Class')
    ax.set_ylabel('Average MSE')
    ax.set_title('Out-of-Distribution MSE by Function Class')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    # Plot 2: MSE vs Scale (log-log) for out-of-distribution
    ax = axes[0, 1]
    for class_name in classes:
        class_results = [r for r in out_results if r['class'] == class_name]
        if class_results:
            scale_mse = []
            for s in scales:
                scale_data = [r['model_mse'] for r in class_results if r['scale'] == s]
                scale_mse.append(np.mean(scale_data) if scale_data else np.nan)
            if any(not np.isnan(x) for x in scale_mse):
                ax.loglog(scales, scale_mse, 'o-', label=class_name, markersize=8, linewidth=2)
    
    ax.set_xlabel('Scale Factor')
    ax.set_ylabel('MSE')
    ax.set_title('Out-of-Distribution MSE vs Scale (Log-Log)')
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    
    # Plot 3: MSE Reduction (%) for out-of-distribution
    ax = axes[1, 0]
    reductions = []
    for class_name in classes:
        class_results = [r for r in out_results if r['class'] == class_name]
        if class_results:
            bicubic_mse = np.mean([r['bicubic_mse'] for r in class_results])
            model_mse = np.mean([r['model_mse'] for r in class_results])
            reduction = (bicubic_mse - model_mse) / bicubic_mse * 100
            reductions.append(reduction)
        else:
            reductions.append(0)
    
    colors = ['darkgreen' if r > 50 else 'green' if r > 30 else 'orange' if r > 10 else 'red' for r in reductions]
    bars = ax.bar(classes, reductions, color=colors, alpha=0.7)
    ax.set_ylabel('MSE Reduction (%)')
    ax.set_title('MSE Reduction vs Bicubic (Out-of-Distribution)')
    ax.set_xticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Add value labels
    for bar, val in zip(bars, reductions):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%', ha='center', va='bottom' if val > 0 else 'top')
    
    # Plot 4: Out-of-distribution summary
    ax = axes[1, 1]
    ax.axis('off')
    
    summary_text = "Out-of-Distribution Summary\n" + "="*40 + "\n\n"
    
    summary_text += f"Total out-of-distribution cases: {len(out_results)}\n\n"
    
    # Per-class statistics
    summary_text += "Per-class performance:\n"
    for class_name in classes:
        class_results = [r for r in out_results if r['class'] == class_name]
        if class_results:
            avg_imp = np.mean([r['improvement_psnr'] for r in class_results])
            avg_mse = np.mean([r['model_mse'] for r in class_results])
            summary_text += f"  {class_name}: {avg_imp:.2f} dB, MSE: {avg_mse:.6f}\n"
    
    # Average MSE
    if out_results:
        avg_mse_bicubic = np.mean([r['bicubic_mse'] for r in out_results])
        avg_mse_model = np.mean([r['model_mse'] for r in out_results])
        mse_reduction = (avg_mse_bicubic - avg_mse_model) / avg_mse_bicubic * 100
        
        summary_text += f"\nOverall performance:\n"
        summary_text += f"  Bicubic MSE: {avg_mse_bicubic:.6f}\n"
        summary_text += f"  EDSR + INR MSE: {avg_mse_model:.6f}\n"
        summary_text += f"  MSE Reduction: {mse_reduction:.1f}%\n"
        
        # Best and worst cases
        best_case = max(out_results, key=lambda x: x['improvement_psnr'])
        worst_case = min(out_results, key=lambda x: x['improvement_psnr'])
        
        summary_text += f"\nBest case: {best_case['function']}\n"
        summary_text += f"  Improvement: {best_case['improvement_psnr']:.2f} dB\n"
        summary_text += f"Worst case: {worst_case['function']}\n"
        summary_text += f"  Improvement: {worst_case['improvement_psnr']:.2f} dB"
    
    ax.text(0.1, 0.9, summary_text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace')
    
    plt.suptitle('Out-of-Distribution Performance Analysis - MSE Summary', fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_overall_summary_plot_l1_out_dist(all_results, output_path):
    """Create overall summary plot for out-of-distribution data using L1 loss"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Get unique classes and scales
    classes = ['Single Sine', 'Sine Pairs', 'Sine Superposition', 'Sine Step', 'Sine GRF', 'Fourier GRF', 'Real GRF', 'Curved Shapes']
    scales = sorted(list(set(r['scale'] for r in all_results)))
    
    # Filter only out-of-distribution results
    out_results = [r for r in all_results if r['distribution'] == 'out']
    
    # Plot 1: Average L1 loss by class (out-of-distribution only)
    ax = axes[0, 0]
    x = np.arange(len(classes))
    width = 0.35
    
    out_l1_lr = []
    out_l1_bicubic = []
    out_l1_model = []
    
    for class_name in classes:
        class_results = [r for r in out_results if r['class'] == class_name]
        if class_results:
            out_l1_lr.append(np.mean([r['lr_l1'] for r in class_results]))
            out_l1_bicubic.append(np.mean([r['bicubic_l1'] for r in class_results]))
            out_l1_model.append(np.mean([r['model_l1'] for r in class_results]))
        else:
            out_l1_lr.append(0)
            out_l1_bicubic.append(0)
            out_l1_model.append(0)
    
    # Plot 3 bars per class
    bar_width = width/3
    ax.bar(x - bar_width, out_l1_lr, bar_width, label='Bilinear', alpha=0.3, color='lightcoral')
    ax.bar(x, out_l1_bicubic, bar_width, label='Bicubic', alpha=0.5, color='lightcoral')
    ax.bar(x + bar_width, out_l1_model, bar_width, label='EDSR + INR', alpha=0.8, color='darkred')
    
    ax.set_xlabel('Function Class')
    ax.set_ylabel('Average L1 Loss')
    ax.set_title('Out-of-Distribution L1 Loss by Function Class')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    # Plot 2: L1 vs Scale (log-log) for out-of-distribution
    ax = axes[0, 1]
    for class_name in classes:
        class_results = [r for r in out_results if r['class'] == class_name]
        if class_results:
            scale_l1 = []
            for s in scales:
                scale_data = [r['model_l1'] for r in class_results if r['scale'] == s]
                scale_l1.append(np.mean(scale_data) if scale_data else np.nan)
            if any(not np.isnan(x) for x in scale_l1):
                ax.loglog(scales, scale_l1, 'o-', label=class_name, markersize=8, linewidth=2)
    
    ax.set_xlabel('Scale Factor')
    ax.set_ylabel('L1 Loss')
    ax.set_title('Out-of-Distribution L1 Loss vs Scale (Log-Log)')
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    
    # Plot 3: L1 Reduction (%) for out-of-distribution
    ax = axes[1, 0]
    reductions = []
    for class_name in classes:
        class_results = [r for r in out_results if r['class'] == class_name]
        if class_results:
            bicubic_l1 = np.mean([r['bicubic_l1'] for r in class_results])
            model_l1 = np.mean([r['model_l1'] for r in class_results])
            reduction = (bicubic_l1 - model_l1) / bicubic_l1 * 100
            reductions.append(reduction)
        else:
            reductions.append(0)
    
    colors = ['darkgreen' if r > 50 else 'green' if r > 30 else 'orange' if r > 10 else 'red' for r in reductions]
    bars = ax.bar(classes, reductions, color=colors, alpha=0.7)
    ax.set_ylabel('L1 Reduction (%)')
    ax.set_title('L1 Loss Reduction vs Bicubic (Out-of-Distribution)')
    ax.set_xticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Add value labels
    for bar, val in zip(bars, reductions):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%', ha='center', va='bottom' if val > 0 else 'top')
    
    # Plot 4: Out-of-distribution L1 summary
    ax = axes[1, 1]
    ax.axis('off')
    
    summary_text = "Out-of-Distribution L1 Summary\n" + "="*40 + "\n\n"
    
    summary_text += f"Total out-of-distribution cases: {len(out_results)}\n\n"
    
    # Per-class statistics
    summary_text += "Per-class performance:\n"
    for class_name in classes:
        class_results = [r for r in out_results if r['class'] == class_name]
        if class_results:
            avg_imp = np.mean([r['improvement_psnr'] for r in class_results])
            avg_l1 = np.mean([r['model_l1'] for r in class_results])
            summary_text += f"  {class_name}: {avg_imp:.2f} dB, L1: {avg_l1:.4f}\n"
    
    # Average L1
    if out_results:
        avg_l1_bicubic = np.mean([r['bicubic_l1'] for r in out_results])
        avg_l1_model = np.mean([r['model_l1'] for r in out_results])
        l1_reduction = (avg_l1_bicubic - avg_l1_model) / avg_l1_bicubic * 100
        
        summary_text += f"\nOverall performance:\n"
        summary_text += f"  Bicubic L1: {avg_l1_bicubic:.4f}\n"
        summary_text += f"  EDSR + INR L1: {avg_l1_model:.4f}\n"
        summary_text += f"  L1 Reduction: {l1_reduction:.1f}%\n"
        
        # Best and worst cases (by PSNR improvement)
        best_case = max(out_results, key=lambda x: x['improvement_psnr'])
        worst_case = min(out_results, key=lambda x: x['improvement_psnr'])
        
        summary_text += f"\nBest case: {best_case['function']}\n"
        summary_text += f"  Improvement: {best_case['improvement_psnr']:.2f} dB\n"
        summary_text += f"  L1: {best_case['model_l1']:.4f}\n"
        summary_text += f"Worst case: {worst_case['function']}\n"
        summary_text += f"  Improvement: {worst_case['improvement_psnr']:.2f} dB\n"
        summary_text += f"  L1: {worst_case['model_l1']:.4f}"
    
    ax.text(0.1, 0.9, summary_text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace')
    
    plt.suptitle('Out-of-Distribution Performance Analysis - L1 Summary', fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def test_fem_paired_val_dataset(model, val_root, output_base_dir=None, max_samples=None):
    """Evaluate on paired LR/HR validation samples stored as .npy under val_root.
    Expects directory layout with subdirs `lr/` and `hr/` containing 1xHxW float32 arrays.
    """
    from datasets.fem_paired_npy import FEMPairedNpy
    
    dataset = FEMPairedNpy(val_root)
    num_total = len(dataset)
    num_eval = num_total if (max_samples is None or max_samples <= 0) else min(max_samples, num_total)
    
    if output_base_dir is None:
        output_base_dir = 'results'
    out_dir = os.path.join(output_base_dir, 'paired_val')
    os.makedirs(out_dir, exist_ok=True)
    vis_dir = os.path.join(out_dir, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)
    
    print(f"\nTesting on paired validation dataset: {val_root}")
    print(f"Total samples: {num_total} | Evaluating: {num_eval}")
    
    results = []
    
    for idx in range(num_eval):
        lr_t, hr_t = dataset[idx]
        # Shapes: (1, H, W)
        h_lr = int(lr_t.shape[-2]); w_lr = int(lr_t.shape[-1])
        h_hr = int(hr_t.shape[-2]); w_hr = int(hr_t.shape[-1])
        
        if h_lr == 0 or h_hr == 0 or w_lr == 0 or w_hr == 0:
            continue
        if h_hr % h_lr != 0 or w_hr % w_lr != 0 or (h_hr // h_lr) != (w_hr // w_lr):
            # Skip non-integer or anisotropic scale cases
            continue
        scale_factor = int(h_hr // h_lr)
        
        # Model prediction at HR resolution
        pred = test_model_on_function_gpu(model, lr_t, scale_factor, h_hr)
        # Bicubic baseline upsampling
        bicubic = bicubic_upsampling(lr_t, scale_factor)
        
        # Metrics
        model_l1, model_mse, model_mae, model_psnr = calculate_metrics_extended(pred, hr_t)
        bic_l1, bic_mse, bic_mae, bic_psnr = calculate_metrics_extended(bicubic, hr_t)
        
        sample_id = None
        try:
            sample_id = dataset.ids[idx]
        except Exception:
            sample_id = f"{idx:06d}"
        
        results.append({
            'idx': idx,
            'id': sample_id,
            'scale': scale_factor,
            'lr_shape': (h_lr, w_lr),
            'hr_shape': (h_hr, w_hr),
            'bicubic_l1': bic_l1,
            'bicubic_mse': bic_mse,
            'bicubic_mae': bic_mae,
            'bicubic_psnr': bic_psnr,
            'model_l1': model_l1,
            'model_mse': model_mse,
            'model_mae': model_mae,
            'model_psnr': model_psnr,
            'improvement_psnr': model_psnr - bic_psnr,
        })
        
        # Save visualizations for first few samples
        if idx < 12:
            vis_path = os.path.join(vis_dir, f"sample_{sample_id}_s{scale_factor}x.png")
            save_example_visualization(
                gt=hr_t, lr=lr_t, bicubic=bicubic, model_pred=pred,
                class_name='Paired Val', func_name=f'sample_{sample_id}',
                scale=scale_factor,
                metrics={'bicubic_psnr': bic_psnr, 'model_psnr': model_psnr, 'model_mae': model_mae},
                save_path=vis_path
            )
    
    # Write summary
    txt_path = os.path.join(out_dir, 'results_summary.txt')
    with open(txt_path, 'w') as f:
        f.write(f"Validation results from {val_root}\n")
        f.write(f"Evaluated {len(results)} / {num_total} samples\n\n")
        # Per-scale aggregation
        scales = sorted(list(set(r['scale'] for r in results)))
        for s in scales:
            r_s = [r for r in results if r['scale'] == s]
            if not r_s:
                continue
            avg_bic_mse = float(np.mean([r['bicubic_mse'] for r in r_s]))
            avg_mod_mse = float(np.mean([r['model_mse'] for r in r_s]))
            avg_bic_l1 = float(np.mean([r['bicubic_l1'] for r in r_s]))
            avg_mod_l1 = float(np.mean([r['model_l1'] for r in r_s]))
            avg_bic_psnr = float(np.mean([r['bicubic_psnr'] for r in r_s]))
            avg_mod_psnr = float(np.mean([r['model_psnr'] for r in r_s]))
            avg_imp = float(np.mean([r['improvement_psnr'] for r in r_s]))
            f.write(f"Scale {s}x: MSE bicubic={avg_bic_mse:.6e}, model={avg_mod_mse:.6e}; L1 bicubic={avg_bic_l1:.6f}, model={avg_mod_l1:.6f}; PSNR bicubic={avg_bic_psnr:.3f} dB, model={avg_mod_psnr:.3f} dB, ΔPSNR={avg_imp:+.3f} dB\n")
        f.write("\nFirst 10 samples:\n")
        for r in results[:10]:
            f.write(f"id={r['id']} s={r['scale']}x | PSNR bicubic={r['bicubic_psnr']:.2f} dB, model={r['model_psnr']:.2f} dB, Δ={r['improvement_psnr']:+.2f} dB\n")
    
    print(f"Saved paired validation summary to {txt_path}")
    return results


def create_loglog_mse_vs_resolution(results_class, class_name, output_dir):
    """Create log-log plot of MSE vs output resolution (HR) for Bicubic vs EDSR + INR."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    
    # Use only in-distribution for clean class trends, if present
    in_dist_results = [r for r in results_class if r.get('distribution', 'in') == 'in']
    results = in_dist_results if in_dist_results else results_class
    
    # Aggregate by output resolution
    # Prefer explicit hr_resolution in results; otherwise infer via input_resolution * scale
    res_to_bic = {}
    res_to_mod = {}
    for r in results:
        hr_res = r.get('hr_resolution', None)
        if hr_res is None:
            inp_res = r.get('input_resolution', None)
            sc = r.get('scale', None)
            if inp_res is not None and sc is not None:
                hr_res = int(inp_res * sc)
        if hr_res is None:
            continue
        res_to_bic.setdefault(hr_res, []).append(r.get('bicubic_mse', np.nan))
        res_to_mod.setdefault(hr_res, []).append(r.get('model_mse', np.nan))
    
    if not res_to_bic:
        plt.close()
        return
    
    resolutions = sorted(res_to_bic.keys())
    bic_mse = [float(np.nanmean(res_to_bic[res])) for res in resolutions]
    mod_mse = [float(np.nanmean(res_to_mod[res])) for res in resolutions]
    
    ax.loglog(resolutions, bic_mse, 's--', label='Bicubic', markersize=8, color='tab:blue', alpha=0.7)
    ax.loglog(resolutions, mod_mse, 'o-', label='EDSR + INR', markersize=8, color='tab:orange')
    
    if len(resolutions) > 1 and all(m > 0 for m in mod_mse):
        slope, _ = np.polyfit(np.log(resolutions), np.log(mod_mse), 1)
        ax.text(resolutions[-1], mod_mse[-1], f'slope={slope:.2f}', fontsize=9, ha='left', va='bottom')
    
    ax.set_xlabel('Output Resolution (pixels)')
    ax.set_ylabel('MSE')
    ax.set_title(f'{class_name}: Log-Log MSE vs Resolution')
    ax.grid(True, which='both', ls='-', alpha=0.2)
    ax.legend()
    
    os.makedirs(output_dir, exist_ok=True)
    plt.tight_layout()
    out_path = os.path.join(output_dir, f"{class_name.lower().replace(' ', '_')}_loglog_mse_vs_resolution.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_loglog_mse_vs_resolution_paired(val_results, output_dir):
    """Create log-log plot of MSE vs output resolution (HR) for Bicubic vs EDSR + INR on paired val data."""
    if not val_results:
        return
    # Aggregate by HR resolution using hr_shape[0]
    res_to_bic = {}
    res_to_mod = {}
    for r in val_results:
        hr_shape = r.get('hr_shape', None)
        if not hr_shape:
            continue
        hr_res = int(hr_shape[0])
        res_to_bic.setdefault(hr_res, []).append(r.get('bicubic_mse', np.nan))
        res_to_mod.setdefault(hr_res, []).append(r.get('model_mse', np.nan))
    if not res_to_bic:
        return
    resolutions = sorted(res_to_bic.keys())
    bic_mse = [float(np.nanmean(res_to_bic[res])) for res in resolutions]
    mod_mse = [float(np.nanmean(res_to_mod[res])) for res in resolutions]
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    ax.loglog(resolutions, bic_mse, 's--', label='Bicubic', markersize=8, color='tab:blue', alpha=0.7)
    ax.loglog(resolutions, mod_mse, 'o-', label='EDSR + INR', markersize=8, color='tab:orange')
    if len(resolutions) > 1 and all(m > 0 for m in mod_mse):
        slope, _ = np.polyfit(np.log(resolutions), np.log(mod_mse), 1)
        ax.text(resolutions[-1], mod_mse[-1], f'slope={slope:.2f}', fontsize=9, ha='left', va='bottom')
    ax.set_xlabel('Output Resolution (pixels)')
    ax.set_ylabel('MSE')
    ax.set_title('Paired Val: Log-Log MSE vs Resolution')
    ax.grid(True, which='both', ls='-', alpha=0.2)
    ax.legend()
    os.makedirs(output_dir, exist_ok=True)
    plt.tight_layout()
    out_path = os.path.join(output_dir, 'paired_val_loglog_mse_vs_resolution.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def test_generated_paired_examples(model, scales=[2, 4, 6, 8], hr_size=384, num_per_class=5, output_base_dir=None, seed=1234):
    """Generate synthetic paired LR/HR examples using the same generator logic as the dataset,
    test the model vs bicubic across classes and scales, and save visualizations and plots.
    """
    from generate_fem_sr_data import sample_params, eval_analytical
    from eval_fem_analytical5 import AnalyticalPoissonSolver, solve_poisson_fem
    
    rng = np.random.default_rng(seed)
    solver = AnalyticalPoissonSolver()
    
    pretty_map = {
        'single_sine': 'Single Sine',
        'sine_pairs': 'Sine Pairs',
        'sine_superposition': 'Sine Superposition',
        'sine_grf': 'Sine GRF',
        'fourier_grf': 'Fourier GRF',
    }
    class_keys = list(pretty_map.keys())
    
    if output_base_dir is None:
        output_base_dir = 'results'
    out_dir = os.path.join(output_base_dir, 'generated_paired')
    vis_dir = os.path.join(out_dir, 'visualizations')
    class_dir = os.path.join(out_dir, 'class_analysis')
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs(class_dir, exist_ok=True)
    
    results = []
    
    print("\nGenerating synthetic paired examples and testing...")
    for class_key in class_keys:
        class_name = pretty_map[class_key]
        print(f"  {class_name}...")
        n_vis_saved = 0
        for scale in scales:
            if hr_size % scale != 0:
                print(f"    Skipping scale {scale}x (hr_size {hr_size} not divisible)")
                continue
            lr_size = hr_size // scale
            for ex in range(num_per_class):
                # Sample parameters and generate HR analytical u and LR FEM u
                params = sample_params(rng, class_key)
                u_hr, f_hr = eval_analytical(class_key, params, hr_size, solver)
                _, _f_lr = eval_analytical(class_key, params, lr_size, solver)
                u_lr = solve_poisson_fem(_f_lr)
                
                # Normalize both to [-1,1] using HR min/max as in dataset generator
                umin = u_hr.min(); umax = u_hr.max()
                if umax - umin < 1e-12:
                    u_hr_n = np.zeros_like(u_hr)
                    u_lr_n = np.zeros_like(u_lr)
                else:
                    u_hr_n = 2.0 * (u_hr - umin) / (umax - umin) - 1.0
                    u_lr_n = 2.0 * (u_lr - umin) / (umax - umin) - 1.0
                
                lr_t = torch.from_numpy(u_lr_n[None, ...].astype(np.float32))
                hr_t = torch.from_numpy(u_hr_n[None, ...].astype(np.float32))
                
                # Model prediction and bicubic
                model_pred = test_model_on_function_gpu(model, lr_t, scale, hr_size)
                bicubic = bicubic_upsampling(lr_t, scale)
                # Clamp predictions to [-1, 1] for consistent normalization
                model_pred = torch.clamp(model_pred, -1.0, 1.0)
                bicubic = torch.clamp(bicubic, -1.0, 1.0)
                
                # Metrics vs HR
                model_l1, model_mse, model_mae, model_psnr = calculate_metrics_extended(model_pred, hr_t)
                bic_l1, bic_mse, bic_mae, bic_psnr = calculate_metrics_extended(bicubic, hr_t)
                
                # LR upsampled metrics for plotting functions
                lr_up = F.interpolate(lr_t.unsqueeze(0), size=(hr_size, hr_size), mode='bilinear', align_corners=False).squeeze(0)
                lr_l1, lr_mse, lr_mae, lr_psnr = calculate_metrics_extended(lr_up, hr_t)
                
                results.append({
                    'class': class_name,
                    'function': f'{class_key}_{ex}',
                    'distribution': 'in',
                    'scale': int(scale),
                    'input_resolution': int(lr_size),
                    'hr_resolution': int(hr_size),
                    'lr_l1': lr_l1,
                    'lr_mse': lr_mse,
                    'lr_mae': lr_mae,
                    'lr_psnr': lr_psnr,
                    'bicubic_l1': bic_l1,
                    'bicubic_mse': bic_mse,
                    'bicubic_mae': bic_mae,
                    'bicubic_psnr': bic_psnr,
                    'model_l1': model_l1,
                    'model_mse': model_mse,
                    'model_mae': model_mae,
                    'model_psnr': model_psnr,
                    'improvement_l1': (bic_l1 - model_l1) / bic_l1 * 100 if bic_l1 != 0 else 0.0,
                    'improvement_psnr': model_psnr - bic_psnr,
                })
                
                # Save a few visualizations per class
                if n_vis_saved < 6:
                    save_example_visualization(
                        gt=hr_t, lr=lr_t, bicubic=bicubic, model_pred=model_pred,
                        class_name=class_name, func_name=f'{class_key}_s{scale}_ex{ex}',
                        scale=scale,
                        metrics={'bicubic_psnr': bic_psnr, 'model_psnr': model_psnr, 'model_mae': model_mae},
                        save_path=os.path.join(vis_dir, f'{class_key}_s{scale}_ex{ex}.png')
                    )
                    n_vis_saved += 1
    
    # Save simple summary
    with open(os.path.join(out_dir, 'results_summary.txt'), 'w') as f:
        f.write("Synthetic Paired Generation Results\n\n")
        for cname in pretty_map.values():
            f.write(f"{cname}:\n")
            for s in sorted(set(r['scale'] for r in results if r['class'] == cname)):
                rr = [r for r in results if r['class'] == cname and r['scale'] == s]
                if not rr:
                    continue
                f.write(f"  Scale {s}x: MSE bicubic={np.mean([x['bicubic_mse'] for x in rr]):.6e}, model={np.mean([x['model_mse'] for x in rr]):.6e}; L1 bicubic={np.mean([x['bicubic_l1'] for x in rr]):.6f}, model={np.mean([x['model_l1'] for x in rr]):.6f}; ΔPSNR={np.mean([x['improvement_psnr'] for x in rr]):+.3f} dB\n")
            f.write("\n")
    
    # Per-class log-log MSE vs scale
    for cname in pretty_map.values():
        class_results = [r for r in results if r['class'] == cname]
        if class_results:
            create_loglog_mse_plot(class_results, cname, class_dir)
            create_loglog_l1_plot(class_results, cname, class_dir)
    
    print(f"Saved synthetic generation outputs to {out_dir}")
    return results


def test_random_analytical5_generated_examples(model, scales=[2, 4, 6, 8], hr_size=384, num_per_class=10, output_base_dir=None, seed=1234):
    """Generate random samples per class using AnalyticalPoissonSolver methods (from eval_fem_analytical5.py),
    create paired LR/HR via FEM on LR, evaluate the model vs bicubic across scales, and save per-class log-log MSE plots.
    """
    from eval_fem_analytical5 import AnalyticalPoissonSolver, solve_poisson_fem

    rng = np.random.default_rng(seed)
    solver = AnalyticalPoissonSolver()

    class_keys = ['single_sine', 'sine_pairs', 'sine_superposition', 'sine_grf', 'fourier_grf']
    pretty_map = {
        'single_sine': 'Single Sine',
        'sine_pairs': 'Sine Pairs',
        'sine_superposition': 'Sine Superposition',
        'sine_grf': 'Sine GRF',
        'fourier_grf': 'Fourier GRF'
    }

    if output_base_dir is None:
        output_base_dir = 'results'
    out_dir = os.path.join(output_base_dir, 'analytical5_generated')
    vis_dir = os.path.join(out_dir, 'visualizations')
    class_dir = os.path.join(out_dir, 'class_analysis')
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs(class_dir, exist_ok=True)

    def sample_params(class_key):
        if class_key == 'single_sine':
            return {'k': int(np.random.randint(1, 11))}
        if class_key == 'sine_pairs':
            k1 = int(np.random.randint(1, 9))
            k2 = int(np.random.randint(1, 9))
            if k2 == k1:
                k2 = max(1, (k2 % 8) + 1)
            return {'k1': k1, 'k2': k2}
        if class_key == 'sine_superposition':
            n = int(np.random.randint(3, 5))
            weights = np.random.rand(n)
            weights = (weights / (weights.sum() + 1e-12)).tolist()
            kx_list = [int(np.random.randint(1, 9)) for _ in range(n)]
            ky_list = [int(np.random.randint(1, 9)) for _ in range(n)]
            return {'weights': weights, 'kx_list': kx_list, 'ky_list': ky_list}
        if class_key == 'sine_grf':
            n_modes = int(np.random.randint(30, 61))
            corr = float(np.random.uniform(0.2, 0.4))
            sd = int(np.random.randint(1, 10_000_000))
            return {'n_modes': n_modes, 'correlation_length': corr, 'seed': sd}
        if class_key == 'fourier_grf':
            n_terms = int(np.random.randint(8, 16))
            corr = float(np.random.uniform(0.15, 0.3))
            sd = int(np.random.randint(1, 10_000_000))
            return {'correlation_length': corr, 'n_terms': n_terms, 'seed': sd}
        raise ValueError(f'Unknown class_key: {class_key}')

    def eval_analytical(class_key, params, N):
        X, Y = np.meshgrid(np.linspace(-1, 1, N), np.linspace(-1, 1, N), indexing='ij')
        if class_key == 'single_sine':
            return solver.single_sine(X, Y, params)
        if class_key == 'sine_pairs':
            return solver.sine_pairs(X, Y, params)
        if class_key == 'sine_superposition':
            return solver.sine_superposition(X, Y, params)
        if class_key == 'sine_grf':
            return solver.sine_grf(X, Y, params)
        if class_key == 'fourier_grf':
            return solver.fourier_grf(X, Y, params)
        raise ValueError(f'Unknown class_key: {class_key}')

    results = []
    print("\nGenerating Analytical5-like paired samples and testing...")
    for class_key in class_keys:
        class_name = pretty_map[class_key]
        print(f"  {class_name}...")
        n_vis_saved = 0
        for scale in scales:
            if hr_size % scale != 0:
                print(f"    Skipping scale {scale}x (hr_size {hr_size} not divisible)")
                continue
            lr_size = hr_size // scale
            for ex in range(num_per_class):
                params = sample_params(class_key)
                u_hr, f_hr = eval_analytical(class_key, params, hr_size)
                _, f_lr = eval_analytical(class_key, params, lr_size)
                u_lr = solve_poisson_fem(f_lr)
                u_fem_hr = solve_poisson_fem(f_hr)
 
                umin = u_hr.min(); umax = u_hr.max()
                if umax - umin < 1e-12:
                    u_hr_n = np.zeros_like(u_hr)
                    u_lr_n = np.zeros_like(u_lr)
                    u_fem_hr_n = np.zeros_like(u_fem_hr)
                else:
                    u_hr_n = 2.0 * (u_hr - umin) / (umax - umin) - 1.0
                    u_lr_n = 2.0 * (u_lr - umin) / (umax - umin) - 1.0
                    u_fem_hr_n = 2.0 * (u_fem_hr - umin) / (umax - umin) - 1.0
 
                lr_t = torch.from_numpy(u_lr_n[None, ...].astype(np.float32))
                hr_t = torch.from_numpy(u_hr_n[None, ...].astype(np.float32))
                fem_hr_t = torch.from_numpy(u_fem_hr_n[None, ...].astype(np.float32))
 
                model_pred = test_model_on_function_gpu(model, lr_t, scale, hr_size)
                bicubic = bicubic_upsampling(lr_t, scale)
                # Clamp predictions to [-1, 1] for consistent normalization
                model_pred = torch.clamp(model_pred, -1.0, 1.0)
                bicubic = torch.clamp(bicubic, -1.0, 1.0)
 
                model_l1, model_mse, model_mae, model_psnr = calculate_metrics_extended(model_pred, hr_t)
                bic_l1, bic_mse, bic_mae, bic_psnr = calculate_metrics_extended(bicubic, hr_t)
                fem_l1, fem_mse, fem_mae, fem_psnr = calculate_metrics_extended(fem_hr_t, hr_t)
 
                lr_up = F.interpolate(lr_t.unsqueeze(0), size=(hr_size, hr_size), mode='bilinear', align_corners=False).squeeze(0)
                lr_l1, lr_mse, lr_mae, lr_psnr = calculate_metrics_extended(lr_up, hr_t)
 
                results.append({
                    'class': class_name,
                    'function': f'{class_key}_s{scale}_ex{ex}',
                    'distribution': 'in',
                    'scale': int(scale),
                    'input_resolution': int(lr_size),
                    'hr_resolution': int(hr_size),
                    'lr_l1': lr_l1,
                    'lr_mse': lr_mse,
                    'lr_mae': lr_mae,
                    'lr_psnr': lr_psnr,
                    'bicubic_l1': bic_l1,
                    'bicubic_mse': bic_mse,
                    'bicubic_mae': bic_mae,
                    'bicubic_psnr': bic_psnr,
                    'fem_l1': fem_l1,
                    'fem_mse': fem_mse,
                    'fem_mae': fem_mae,
                    'fem_psnr': fem_psnr,
                    'model_l1': model_l1,
                    'model_mse': model_mse,
                    'model_mae': model_mae,
                    'model_psnr': model_psnr,
                    'improvement_l1': (bic_l1 - model_l1) / bic_l1 * 100 if bic_l1 != 0 else 0.0,
                    'improvement_psnr': model_psnr - bic_psnr,
                })

                if n_vis_saved < 6:
                    save_example_visualization(
                        gt=hr_t, lr=lr_t, bicubic=bicubic, model_pred=model_pred,
                        class_name=class_name, func_name=f'{class_key}_s{scale}_ex{ex}',
                        scale=scale,
                        metrics={'bicubic_psnr': bic_psnr, 'model_psnr': model_psnr, 'model_mae': model_mae, 'fem_psnr': fem_psnr, 'fem_mse': fem_mse},
                        save_path=os.path.join(vis_dir, f'{class_key}_s{scale}_ex{ex}.png'),
                        fem=fem_hr_t
                    )
                    n_vis_saved += 1

    # Per-class log-log MSE vs scale
    for cname in pretty_map.values():
        class_results = [r for r in results if r['class'] == cname]
        if class_results:
            create_loglog_mse_plot(class_results, cname, class_dir)
            create_loglog_l1_plot(class_results, cname, class_dir)

    print(f"Saved Analytical5-like generation outputs to {out_dir}")
    return results


def create_loglog_l1_vs_resolution(results_class, class_name, output_dir):
    """Create log-log plot of L1 vs output resolution (HR) for Bilinear, Bicubic, FEM, and EDSR + INR."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    # Aggregate by output resolution
    res_to = {'bilinear': {}, 'bicubic': {}, 'fem': {}, 'model': {}}
    for r in results_class:
        hr_res = r.get('hr_resolution', None)
        if hr_res is None:
            inp_res = r.get('input_resolution', None)
            sc = r.get('scale', None)
            if inp_res is not None and sc is not None:
                hr_res = int(inp_res * sc)
        if hr_res is None:
            continue
        for key, field in [('bilinear', 'lr_l1'), ('bicubic', 'bicubic_l1'), ('fem', 'fem_l1'), ('model', 'model_l1')]:
            val = r.get(field, np.nan)
            res_to[key].setdefault(hr_res, []).append(val)
    resolutions = sorted(set().union(*[set(d.keys()) for d in res_to.values()]))
    if not resolutions:
        plt.close(); return
    series = {}
    for key, d in res_to.items():
        series[key] = [float(np.nanmean(d.get(res, [np.nan]))) for res in resolutions]
    if any(np.isfinite(series['bilinear'])):
        ax.loglog(resolutions, series['bilinear'], 'o:', label='Bilinear', markersize=8, alpha=0.4)
    if any(np.isfinite(series['bicubic'])):
        ax.loglog(resolutions, series['bicubic'], 's--', label='Bicubic', markersize=8, alpha=0.7)
    if any(np.isfinite(series['fem'])):
        ax.loglog(resolutions, series['fem'], 'd-.', label='FEM', markersize=8, alpha=0.7)
    if any(np.isfinite(series['model'])):
        ax.loglog(resolutions, series['model'], 'o-', label='EDSR + INR', markersize=8)
    ax.set_xlabel('Output Resolution (pixels)')
    ax.set_ylabel('L1 Loss')
    ax.set_title(f'{class_name}: Log-Log L1 vs Resolution')
    ax.grid(True, which='both', ls='-', alpha=0.2)
    ax.legend()
    os.makedirs(output_dir, exist_ok=True)
    plt.tight_layout()
    out_path = os.path.join(output_dir, f"{class_name.lower().replace(' ', '_')}_loglog_l1_vs_resolution.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_multiscale_visualization(class_name, func_name, f_sources, solutions_analytical, solutions_fem, upscaled_model, upscaled_bicubic, mses, save_path, l1s=None):
    """Create a per-sample multiscale visualization with colorbars.
    f_sources: dict scale-> 2D numpy analytical source f at that scale
    solutions_analytical: dict scale-> 2D numpy analytical u at that scale
    solutions_fem: dict scale-> 2D numpy FEM u at that scale (same scale)
    upscaled_model: dict scale-> 2D numpy model-upscaled from base (only scales>1)
    upscaled_bicubic: dict scale-> 2D numpy bicubic-upscaled from base (only scales>1)
    mses: dict with keys like ('model', scale), ('bicubic', scale), ('fem', scale) -> float
    """
    import math
    scales = sorted(solutions_analytical.keys())
    num_cols = len(scales)
    rows = 5  # Source f, Analytical u, FEM u, Model upscaled, Bicubic upscaled
    fig, axes = plt.subplots(rows, num_cols, figsize=(4 * num_cols, 4 * rows))
    # Determine common vmin/vmax from analytical u at max scale for stability
    vmax = max([solutions_analytical[s].max() for s in scales])
    vmin = min([solutions_analytical[s].min() for s in scales])
    for col, s in enumerate(scales):
        # Row 0: source f
        im = axes[0, col].imshow(f_sources[s], cmap='viridis')
        axes[0, col].set_title(f's={s}x: source f')
        axes[0, col].axis('off')
        plt.colorbar(im, ax=axes[0, col], fraction=0.046)
        # Row 1: analytical u
        im = axes[1, col].imshow(solutions_analytical[s], cmap='viridis', vmin=vmin, vmax=vmax)
        axes[1, col].set_title(f'Analytical u (N={solutions_analytical[s].shape[0]})')
        axes[1, col].axis('off')
        plt.colorbar(im, ax=axes[1, col], fraction=0.046)
        # Row 2: FEM u
        im = axes[2, col].imshow(solutions_fem[s], cmap='viridis', vmin=vmin, vmax=vmax)
        fem_mse = mses.get(('fem', s), None)
        fem_l1 = None if l1s is None else l1s.get(('fem', s), None)
        title = f'FEM u'
        if fem_mse is not None:
            title += f'  MSE={fem_mse:.3e}'
        if fem_l1 is not None:
            title += f'  L1={fem_l1:.3e}'
        axes[2, col].set_title(title)
        axes[2, col].axis('off')
        plt.colorbar(im, ax=axes[2, col], fraction=0.046)
        # Row 3: model upscaled (s>1)
        if s > 1 and s in upscaled_model:
            im = axes[3, col].imshow(upscaled_model[s], cmap='viridis', vmin=vmin, vmax=vmax)
            mse = mses.get(('model', s), None)
            l1 = None if l1s is None else l1s.get(('model', s), None)
            title = f'EDSNR({s})'
            if mse is not None:
                title += f'  MSE={mse:.3e}'
            if l1 is not None:
                title += f'  L1={l1:.3e}'
            axes[3, col].set_title(title)
            axes[3, col].axis('off')
            plt.colorbar(im, ax=axes[3, col], fraction=0.046)
        else:
            axes[3, col].axis('off')
        # Row 4: bicubic upscaled (s>1)
        if s > 1 and s in upscaled_bicubic:
            im = axes[4, col].imshow(upscaled_bicubic[s], cmap='viridis', vmin=vmin, vmax=vmax)
            mse = mses.get(('bicubic', s), None)
            l1 = None if l1s is None else l1s.get(('bicubic', s), None)
            title = f'Bicubic (x{s})'
            if mse is not None:
                title += f'  MSE={mse:.3e}'
            if l1 is not None:
                title += f'  L1={l1:.3e}'
            axes[4, col].set_title(title)
            axes[4, col].axis('off')
            plt.colorbar(im, ax=axes[4, col], fraction=0.046)
        else:
            axes[4, col].axis('off')
    plt.suptitle(f'{class_name}: {func_name}', fontsize=14)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def evaluate_multiscale_fem_sr(model, base_lr=48, scales=[1,2,4,6,8], num_per_class=10, output_base_dir=None, seed=1234):
    """Follow the plan: solve FEM at base and at each scale; upscale from base via model/bilinear/bicubic; compare to analytical at each scale; log results and plots."""
    from eval_fem_analytical5 import AnalyticalPoissonSolver, solve_poisson_fem
    rng = np.random.default_rng(seed)
    solver = AnalyticalPoissonSolver()
    class_keys = ['single_sine', 'sine_pairs', 'sine_superposition', 'sine_grf', 'fourier_grf']
    pretty_map = {
        'single_sine': 'Single Sine',
        'sine_pairs': 'Sine Pairs',
        'sine_superposition': 'Sine Superposition',
        'sine_grf': 'Sine GRF',
        'fourier_grf': 'Fourier GRF'
    }
    if output_base_dir is None:
        output_base_dir = 'results'
    out_dir = os.path.join(output_base_dir, 'fem_multiscale_plan')
    vis_dir = os.path.join(out_dir, 'visualizations')
    class_dir = os.path.join(out_dir, 'class_analysis')
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs(class_dir, exist_ok=True)

    def sample_params(class_key):
        if class_key == 'single_sine':
            return {'k': int(np.random.randint(1, 11))}
        if class_key == 'sine_pairs':
            k1 = int(np.random.randint(1, 9)); k2 = int(np.random.randint(1, 9));
            if k2 == k1: k2 = max(1, (k2 % 8) + 1)
            return {'k1': k1, 'k2': k2}
        if class_key == 'sine_superposition':
            n = int(np.random.randint(3, 5))
            weights = np.random.rand(n); weights = (weights / (weights.sum() + 1e-12)).tolist()
            kx_list = [int(np.random.randint(1, 9)) for _ in range(n)]
            ky_list = [int(np.random.randint(1, 9)) for _ in range(n)]
            return {'weights': weights, 'kx_list': kx_list, 'ky_list': ky_list}
        if class_key == 'sine_grf':
            return {'n_modes': int(np.random.randint(30, 61)), 'correlation_length': float(np.random.uniform(0.2, 0.4)), 'seed': int(np.random.randint(1, 10_000_000))}
        if class_key == 'fourier_grf':
            return {'n_terms': int(np.random.randint(8, 16)), 'correlation_length': float(np.random.uniform(0.15, 0.3)), 'seed': int(np.random.randint(1, 10_000_000))}
        raise ValueError('Unknown class_key')

    all_results = []
    for class_key in class_keys:
        class_name = pretty_map[class_key]
        for ex in range(num_per_class):
            params = sample_params(class_key)
            # Compute per-scale analytical u and f, and FEM u
            f_sources = {}
            analytical_u = {}
            fem_u = {}
            for s in scales:
                N = base_lr * s
                X, Y = np.meshgrid(np.linspace(-1, 1, N), np.linspace(-1, 1, N), indexing='ij')
                if class_key == 'single_sine': u_s, f_s = solver.single_sine(X, Y, params)
                elif class_key == 'sine_pairs': u_s, f_s = solver.sine_pairs(X, Y, params)
                elif class_key == 'sine_superposition': u_s, f_s = solver.sine_superposition(X, Y, params)
                elif class_key == 'sine_grf': u_s, f_s = solver.sine_grf(X, Y, params)
                elif class_key == 'fourier_grf': u_s, f_s = solver.fourier_grf(X, Y, params)
                else: raise ValueError('Unknown class_key')
                umin, umax = u_s.min(), u_s.max()
                if umax - umin < 1e-12:
                    u_s_n = np.zeros_like(u_s)
                else:
                    u_s_n = 2.0 * (u_s - umin) / (umax - umin) - 1.0
                u_fem_s = solve_poisson_fem(f_s)
                if umax - umin < 1e-12:
                    u_fem_s_n = np.zeros_like(u_fem_s)
                    f_s_n = np.zeros_like(f_s)
                else:
                    u_fem_s_n = 2.0 * (u_fem_s - umin) / (umax - umin) - 1.0
                    f_s_n = 2.0 * (f_s - f_s.min()) / (f_s.max() - f_s.min() + 1e-12) - 1.0
                analytical_u[s] = u_s_n
                fem_u[s] = u_fem_s_n
                f_sources[s] = f_s_n
            # Build LR tensor from base FEM (1x)
            lr_base = torch.from_numpy(fem_u[1][None, ...].astype(np.float32))
            # For each target scale, compute upscales and metrics vs analytical
            upscaled_model = {}
            upscaled_bic = {}
            for s in scales:
                N = base_lr * s
                hr_t = torch.from_numpy(analytical_u[s][None, ...].astype(np.float32))
                # Bilinear from base
                bilinear = F.interpolate(lr_base.unsqueeze(0), size=(N, N), mode='bilinear', align_corners=False).squeeze(0)
                bilinear = torch.clamp(bilinear, -1.0, 1.0)
                # Bicubic from base
                if s == 1:
                    bicubic = lr_base.clone()
                else:
                    bicubic = bicubic_upsampling(lr_base, s)
                bicubic = torch.clamp(bicubic, -1.0, 1.0)
                # Model from base (s=1 use lr)
                if s == 1:
                    model_pred = lr_base.clone()
                else:
                    model_pred = test_model_on_function_gpu(model, lr_base, s, N)
                    model_pred = torch.clamp(model_pred, -1.0, 1.0)
                # FEM at this scale
                fem_t = torch.from_numpy(fem_u[s][None, ...].astype(np.float32))
                # Metrics
                bil_l1, bil_mse, bil_mae, bil_psnr = calculate_metrics_extended(bilinear, hr_t)
                bic_l1, bic_mse, bic_mae, bic_psnr = calculate_metrics_extended(bicubic, hr_t)
                mod_l1, mod_mse, mod_mae, mod_psnr = calculate_metrics_extended(model_pred, hr_t)
                fem_l1, fem_mse, fem_mae, fem_psnr = calculate_metrics_extended(fem_t, hr_t)
                all_results.append({
                    'class': class_name,
                    'function': f'{class_key}_ex{ex}',
                    'distribution': 'in',
                    'scale': int(s),
                    'input_resolution': int(base_lr),
                    'hr_resolution': int(N),
                    'lr_l1': bil_l1,
                    'lr_mse': bil_mse,
                    'lr_mae': bil_mae,
                    'lr_psnr': bil_psnr,
                    'bicubic_l1': bic_l1,
                    'bicubic_mse': bic_mse,
                    'bicubic_mae': bic_mae,
                    'bicubic_psnr': bic_psnr,
                    'fem_l1': fem_l1,
                    'fem_mse': fem_mse,
                    'fem_mae': fem_mae,
                    'fem_psnr': fem_psnr,
                    'model_l1': mod_l1,
                    'model_mse': mod_mse,
                    'model_mae': mod_mae,
                    'model_psnr': mod_psnr,
                })
                if s > 1:
                    upscaled_model[s] = model_pred.squeeze().cpu().numpy()
                    upscaled_bic[s] = bicubic.squeeze().cpu().numpy()
            # Save per-sample visualization
            mses = {}
            l1s = {}
            for r in all_results[-len(scales):]:
                s = r['scale']
                mses[('model', s)] = r['model_mse']
                mses[('bicubic', s)] = r['bicubic_mse']
                mses[('fem', s)] = r['fem_mse']
                l1s[('model', s)] = r['model_l1']
                l1s[('bicubic', s)] = r['bicubic_l1']
                l1s[('fem', s)] = r['fem_l1']
            save_multiscale_visualization(
                class_name, f'{class_key}_ex{ex}',
                {s: f_sources[s] for s in scales},
                {s: analytical_u[s] for s in scales},
                {s: fem_u[s] for s in scales},
                upscaled_model, upscaled_bic, mses,
                os.path.join(vis_dir, f'{class_key}_ex{ex}.png'),
                l1s=l1s
            )
    # Per-class plots
    for cname in pretty_map.values():
        class_results = [r for r in all_results if r['class'] == cname]
        if class_results:
            create_loglog_mse_vs_scale(class_results, cname, os.path.join(class_dir, cname.lower().replace(' ', '_')))
            # Per-class plots (MSE vs scale, with and without FEM; plus vs-resolution)
            dest = os.path.join(class_dir, cname.lower().replace(' ', '_'))
            create_loglog_mse_vs_scale(class_results, cname, dest)
            create_loglog_l1_vs_scale(class_results, cname, dest)
            create_loglog_mse_vs_scale_with_fem(class_results, cname, dest)
            create_loglog_mse_vs_resolution(class_results, cname, dest)
            create_loglog_l1_vs_resolution(class_results, cname, dest)
    # Combined plots across classes
    create_combined_mse_vs_scale_plots(all_results, os.path.join(out_dir, 'combined_mse_vs_scale_with_fem.png'), include_fem=True)
    create_combined_mse_vs_scale_plots(all_results, os.path.join(out_dir, 'combined_mse_vs_scale_without_fem.png'), include_fem=False)
    # Simple summary file
    with open(os.path.join(out_dir, 'results_summary.txt'), 'w') as f:
        f.write('FEM Multiscale SR Plan Results\n')
        for cname in pretty_map.values():
            cr = [r for r in all_results if r['class'] == cname]
            if not cr: continue
            f.write(f'\n{cname}:\n')
            for s in sorted(set([r['scale'] for r in cr])):
                rr = [r for r in cr if r['scale'] == s]
                f.write(f"  s={s}x N={base_lr*s}: MSE bilinear={np.mean([x['lr_mse'] for x in rr]):.3e}, bicubic={np.mean([x['bicubic_mse'] for x in rr]):.3e}, FEM={np.mean([x['fem_mse'] for x in rr]):.3e}, model={np.mean([x['model_mse'] for x in rr]):.3e}; L1 bilinear={np.mean([x['lr_l1'] for x in rr]):.3e}, bicubic={np.mean([x['bicubic_l1'] for x in rr]):.3e}, FEM={np.mean([x['fem_l1'] for x in rr]):.3e}, model={np.mean([x['model_l1'] for x in rr]):.3e}\n")
    print(f"Saved FEM multiscale plan outputs to {out_dir}")
    return all_results


def create_loglog_mse_vs_scale(results_class, class_name, output_dir):
    """Create log-log plot of MSE vs scale (2,4,6,8) for Bilinear (from base FEM), Bicubic, and EDSR + INR."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    # Collect unique scales > 1
    scales = sorted({int(r['scale']) for r in results_class if r.get('scale', 0) and int(r['scale']) > 1})
    if not scales:
        plt.close(); return
    # Aggregate means per scale
    bilinear = []
    bicubic = []
    model = []
    for s in scales:
        rs = [r for r in results_class if int(r.get('scale', 0)) == s]
        if not rs:
            continue
        bilinear.append(float(np.mean([r.get('lr_mse', np.nan) for r in rs])))
        bicubic.append(float(np.mean([r.get('bicubic_mse', np.nan) for r in rs])))
        model.append(float(np.mean([r.get('model_mse', np.nan) for r in rs])))
    # Plot
    ax.loglog(scales, bilinear, 'o:', label='Bilinear (from 1x FEM)', markersize=8, alpha=0.4)
    ax.loglog(scales, bicubic, 's--', label='Bicubic (from 1x FEM)', markersize=8, alpha=0.7)
    ax.loglog(scales, model, 'o-', label='EDSR + INR (from 1x FEM)', markersize=8)
    ax.set_xlabel('Scale Factor')
    ax.set_ylabel('MSE')
    ax.set_title(f'{class_name}: Log-Log MSE vs Scale')
    ax.grid(True, which='both', ls='-', alpha=0.2)
    ax.legend()
    os.makedirs(output_dir, exist_ok=True)
    plt.tight_layout()
    out_path = os.path.join(output_dir, f"{class_name.lower().replace(' ', '_')}_loglog_mse_vs_scale.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_loglog_mse_vs_scale_with_fem(results_class, class_name, output_dir):
    """Create log-log plot of MSE vs scale (including 1,2,4,6,8) for Bilinear, Bicubic, EDSR + INR, and FEM."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    scales = sorted({int(r['scale']) for r in results_class if r.get('scale', None) is not None})
    if not scales:
        plt.close(); return
    bilinear = []
    bicubic = []
    model = []
    fem = []
    for s in scales:
        rs = [r for r in results_class if int(r.get('scale', 0)) == s]
        if not rs:
            continue
        bilinear.append(float(np.mean([r.get('lr_mse', np.nan) for r in rs])))
        bicubic.append(float(np.mean([r.get('bicubic_mse', np.nan) for r in rs])))
        model.append(float(np.mean([r.get('model_mse', np.nan) for r in rs])))
        fem.append(float(np.mean([r.get('fem_mse', np.nan) for r in rs])))
    ax.loglog(scales, bilinear, 'o:', label='Bilinear (from 1x FEM)', markersize=8, alpha=0.4)
    ax.loglog(scales, bicubic, 's--', label='Bicubic (from 1x FEM)', markersize=8, alpha=0.7)
    ax.loglog(scales, model, 'o-', label='EDSR + INR (from 1x FEM)', markersize=8)
    ax.loglog(scales, fem, 'd-.', label='FEM (direct solve)', markersize=8)
    ax.set_xlabel('Scale Factor')
    ax.set_ylabel('MSE')
    ax.set_title(f'{class_name}: Log-Log MSE vs Scale (with FEM)')
    ax.grid(True, which='both', ls='-', alpha=0.2)
    ax.legend()
    os.makedirs(output_dir, exist_ok=True)
    plt.tight_layout()
    out_path = os.path.join(output_dir, f"{class_name.lower().replace(' ', '_')}_loglog_mse_vs_scale_with_fem.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_combined_mse_vs_scale_plots(all_results, output_path, include_fem=True):
    """Create a combined 5-panel figure (one per class) showing log-log MSE vs scale curves.
    include_fem controls whether to include the FEM curve.
    """
    classes = ['Single Sine', 'Sine Pairs', 'Sine Superposition', 'Sine GRF', 'Fourier GRF']
    import math
    cols = 3
    rows = 2
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    axes = axes.flatten()
    for idx, class_name in enumerate(classes):
        ax = axes[idx]
        class_results = [r for r in all_results if r['class'] == class_name]
        if not class_results:
            ax.axis('off')
            continue
        scales = sorted({int(r['scale']) for r in class_results if r.get('scale', None) is not None})
        bilinear = []
        bicubic = []
        model = []
        fem = []
        for s in scales:
            rs = [r for r in class_results if int(r.get('scale', 0)) == s]
            if not rs:
                continue
            bilinear.append(float(np.mean([r.get('lr_mse', np.nan) for r in rs])))
            bicubic.append(float(np.mean([r.get('bicubic_mse', np.nan) for r in rs])))
            model.append(float(np.mean([r.get('model_mse', np.nan) for r in rs])))
            fem.append(float(np.mean([r.get('fem_mse', np.nan) for r in rs])))
        ax.loglog(scales, bilinear, 'o:', label='Bilinear', markersize=7, alpha=0.4)
        ax.loglog(scales, bicubic, 's--', label='Bicubic', markersize=7, alpha=0.7)
        ax.loglog(scales, model, 'o-', label='EDSR + INR', markersize=7)
        if include_fem:
            ax.loglog(scales, fem, 'd-.', label='FEM', markersize=7)
        ax.set_title(class_name)
        ax.set_xlabel('Scale')
        ax.set_ylabel('MSE')
        ax.grid(True, which='both', ls='-', alpha=0.2)
        ax.legend(fontsize=8)
    # Hide any extra axes
    for j in range(len(classes), len(axes)):
        axes[j].axis('off')
    title = 'Log-Log MSE vs Scale - With FEM' if include_fem else 'Log-Log MSE vs Scale - Without FEM'
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_loglog_l1_plot(results_class, class_name, output_dir):
    """Create log-log plot of L1 vs scale factor for Bilinear, Bicubic, and EDSR + INR."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    # Organize data
    scales = sorted(list(set(r['scale'] for r in results_class)))

    in_dist_results = [r for r in results_class if r.get('distribution', 'in') == 'in']
    results = in_dist_results if in_dist_results else results_class

    lr_l1 = []
    bicubic_l1 = []
    model_l1 = []
    for s in scales:
        scale_results = [r for r in results if r.get('scale') == s]
        if scale_results:
            lr_l1.append(np.mean([r.get('lr_l1', np.nan) for r in scale_results]))
            bicubic_l1.append(np.mean([r.get('bicubic_l1', np.nan) for r in scale_results]))
            model_l1.append(np.mean([r.get('model_l1', np.nan) for r in scale_results]))

    if lr_l1 and len(lr_l1) == len(scales):
        ax.loglog(scales, lr_l1, 'o:', label='Bilinear', markersize=8, color='gray', alpha=0.4)
    if bicubic_l1 and len(bicubic_l1) == len(scales):
        ax.loglog(scales, bicubic_l1, 's--', label='Bicubic', markersize=8, color='tab:blue', alpha=0.7)
    if model_l1 and len(model_l1) == len(scales):
        ax.loglog(scales, model_l1, 'o-', label='EDSR + INR', markersize=8, color='tab:orange')

    ax.set_xlabel('Scale Factor')
    ax.set_ylabel('L1 Loss')
    ax.set_title(f'{class_name}: L1 vs Scale (Log-Log)')
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    os.makedirs(output_dir, exist_ok=True)
    plt.tight_layout()
    out_path = os.path.join(output_dir, f"{class_name.lower().replace(' ', '_')}_loglog_l1.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_loglog_l1_vs_scale(results_class, class_name, output_dir):
    """Create log-log plot of L1 vs scale (2,4,6,8) for Bilinear (from base FEM), Bicubic, and EDSR + INR."""
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    scales = sorted({int(r['scale']) for r in results_class if r.get('scale', 0) and int(r['scale']) > 1})
    if not scales:
        plt.close(); return

    bilinear = []
    bicubic = []
    model = []
    for s in scales:
        rs = [r for r in results_class if int(r.get('scale', 0)) == s]
        if not rs:
            continue
        bilinear.append(float(np.mean([r.get('lr_l1', np.nan) for r in rs])))
        bicubic.append(float(np.mean([r.get('bicubic_l1', np.nan) for r in rs])))
        model.append(float(np.mean([r.get('model_l1', np.nan) for r in rs])))

    ax.loglog(scales, bilinear, 'o:', label='Bilinear (from 1x FEM)', markersize=8, alpha=0.4)
    ax.loglog(scales, bicubic, 's--', label='Bicubic (from 1x FEM)', markersize=8, alpha=0.7)
    ax.loglog(scales, model, 'o-', label='EDSR + INR (from 1x FEM)', markersize=8)
    ax.set_xlabel('Scale Factor')
    ax.set_ylabel('L1 Loss')
    ax.set_title(f'{class_name}: Log-Log L1 vs Scale')
    ax.grid(True, which='both', ls='-', alpha=0.2)
    ax.legend()

    os.makedirs(output_dir, exist_ok=True)
    plt.tight_layout()
    out_path = os.path.join(output_dir, f"{class_name.lower().replace(' ', '_')}_loglog_l1_vs_scale.png")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Path to trained model')
    parser.add_argument('--output_dir', default=None, help='Output directory (default: results/{timestamp})')
    parser.add_argument('--scale_factors', nargs='+', type=int, default=[2, 4, 8], help='Scale factors to test')
    parser.add_argument('--eval_scale', type=int, default=None, help='Evaluation scale (e.g., 8). If not set, uses max(scale_factors).')

    args = parser.parse_args()
    
    # Create timestamped output directory
    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        base_output_dir = f"results/{timestamp}"
    else:
        base_output_dir = args.output_dir
    
    # Load model
    print("Loading model...")
    model = load_model_gpu(args.model)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    
    # FEM multiscale evaluation per plan (base 48, scales 1,2,4,6,8)
    print("\n" + "="*80)
    print("FEM MULTISCALE SR EVALUATION (base 48, scales 1,2,4,6,8)")
    print("="*80)
    _ = evaluate_multiscale_fem_sr(model, base_lr=48, scales=[1,2,4,6,8], num_per_class=10, output_base_dir=base_output_dir, seed=1234)
    return


if __name__ == '__main__':
    main()