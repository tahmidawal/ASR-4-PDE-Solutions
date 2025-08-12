#!/usr/bin/env python3
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Tuple, List, Dict, Any
import time

try:
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    HAS_SCIPY = True
except:
    HAS_SCIPY = False
    print("Error: SciPy is required for this analysis.")
    exit(1)


def make_grid(N: int) -> Tuple[np.ndarray, np.ndarray, float]:
    """Create 2D grid on [-1, 1] x [-1, 1]"""
    h = 2.0 / (N - 1)
    x = np.linspace(-1.0, 1.0, N)
    y = np.linspace(-1.0, 1.0, N)
    X, Y = np.meshgrid(x, y, indexing='ij')
    return X, Y, h


def build_poisson_matrix(N: int, h: float) -> sp.csr_matrix:
    """Build sparse matrix for 2D Poisson with Dirichlet BC"""
    m = N - 2  # interior points per dimension
    main = np.full(m, 2.0 / (h*h))
    off1 = np.full(m - 1, -1.0 / (h*h))
    T = sp.diags([off1, main, off1], [-1, 0, 1], shape=(m, m), format='csr')
    I = sp.identity(m, format='csr')
    A = sp.kron(I, T) + sp.kron(T, I)
    return A.tocsr()


def solve_poisson_fem(f: np.ndarray) -> np.ndarray:
    """Solve Poisson equation using FEM"""
    N = f.shape[0]
    _, _, h = make_grid(N)
    
    b = f[1:-1, 1:-1].reshape(-1)
    A = build_poisson_matrix(N, h)
    u_interior = spla.spsolve(A, b)
    
    u = np.zeros_like(f)
    u[1:-1, 1:-1] = u_interior.reshape(N - 2, N - 2)
    return u


def interpolate_to_grid(u_coarse: np.ndarray, N_fine: int) -> np.ndarray:
    """Interpolate solution from coarse grid to fine grid for comparison"""
    from scipy.interpolate import RegularGridInterpolator
    
    N_coarse = u_coarse.shape[0]
    x_coarse = np.linspace(-1, 1, N_coarse)
    y_coarse = np.linspace(-1, 1, N_coarse)
    
    x_fine = np.linspace(-1, 1, N_fine)
    y_fine = np.linspace(-1, 1, N_fine)
    X_fine, Y_fine = np.meshgrid(x_fine, y_fine, indexing='ij')
    
    interpolator = RegularGridInterpolator((x_coarse, y_coarse), u_coarse, 
                                         method='linear', bounds_error=True)
    points = np.column_stack([X_fine.ravel(), Y_fine.ravel()])
    u_fine = interpolator(points).reshape(N_fine, N_fine)
    
    return u_fine


class AnalyticalPoissonSolver:
    """Generate analytical solutions for various forcing functions"""
    
    @staticmethod
    def single_sine(X: np.ndarray, Y: np.ndarray, params: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """Single sine mode"""
        k = params['k']
        f = np.sin(k * np.pi * (X + 1) / 2) * np.sin(k * np.pi * (Y + 1) / 2)
        eigenvalue = (np.pi**2 / 4) * (k**2 + k**2)
        u = f / eigenvalue
        return u, f
    
    @staticmethod
    def sine_pairs(X: np.ndarray, Y: np.ndarray, params: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """Sine pairs with different frequencies"""
        k1 = params['k1']
        k2 = params['k2']
        f = np.sin(k1 * np.pi * (X + 1) / 2) * np.sin(k2 * np.pi * (Y + 1) / 2)
        eigenvalue = (np.pi**2 / 4) * (k1**2 + k2**2)
        u = f / eigenvalue
        return u, f
    
    @staticmethod
    def sine_superposition(X: np.ndarray, Y: np.ndarray, params: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """Superposition of sine modes"""
        weights = params['weights']
        kx_list = params['kx_list']
        ky_list = params['ky_list']
        
        weights = np.array(weights)
        weights = weights / weights.sum()
        
        u = np.zeros_like(X)
        f = np.zeros_like(X)
        
        for w, kx, ky in zip(weights, kx_list, ky_list):
            f_component = np.sin(kx * np.pi * (X + 1) / 2) * np.sin(ky * np.pi * (Y + 1) / 2)
            eigenvalue = (np.pi**2 / 4) * (kx**2 + ky**2)
            u_component = f_component / eigenvalue
            
            u += w * u_component
            f += w * f_component
        
        return u, f
    
    @staticmethod
    def sine_grf(X: np.ndarray, Y: np.ndarray, params: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """GRF-like pattern using sine modes"""
        n_modes = params.get('n_modes', 40)
        correlation_length = params.get('correlation_length', 0.3)
        seed = params.get('seed', 42)
        
        rng = np.random.default_rng(seed)
        
        u = np.zeros_like(X)
        f = np.zeros_like(X)
        
        max_n = 15
        coeffs = np.zeros((max_n, max_n))
        
        for n in range(1, max_n + 1):
            for m in range(1, max_n + 1):
                k_mag = np.sqrt(n**2 + m**2)
                psd = np.exp(-k_mag * correlation_length * 0.3)
                coeffs[n-1, m-1] = rng.standard_normal() * psd
        
        coeffs = coeffs / (np.sqrt(np.sum(coeffs**2)) + 1e-10)
        
        for n in range(1, max_n + 1):
            for m in range(1, max_n + 1):
                coeff = coeffs[n-1, m-1]
                if abs(coeff) < 1e-10:
                    continue
                
                basis = np.sin(n * np.pi * (X + 1) / 2) * np.sin(m * np.pi * (Y + 1) / 2)
                f += coeff * basis
                
                eigenvalue = (np.pi**2 / 4) * (n**2 + m**2)
                u += coeff * basis / eigenvalue
        
        return u, f
    
    @staticmethod
    def fourier_grf(X: np.ndarray, Y: np.ndarray, params: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """Fourier series GRF"""
        correlation_length = params.get('correlation_length', 0.2)
        n_terms = params.get('n_terms', 12)
        seed = params.get('seed', 42)
        
        rng = np.random.default_rng(seed)
        
        u = np.zeros_like(X)
        f = np.zeros_like(X)
        
        for n in range(1, n_terms + 1):
            for m in range(1, n_terms + 1):
                k_magnitude = np.sqrt(n**2 + m**2)
                coeff = rng.standard_normal() * np.exp(-k_magnitude * correlation_length)
                
                basis = np.sin(n * np.pi * (X + 1) / 2) * np.sin(m * np.pi * (Y + 1) / 2)
                f += coeff * basis
                
                eigenvalue = (np.pi**2 / 4) * (n**2 + m**2)
                u += coeff * basis / eigenvalue
        
        return u, f


def plot_convergence_analysis(class_name: str, example_idx: int, params: Dict[str, Any],
                            analytical_func, resolutions: List[int], save_dir: str):
    """Create comprehensive plot for one example showing solutions and error bar charts"""
    
    # Create figure with custom layout
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(3, 5, height_ratios=[1.2, 1.2, 1], hspace=0.3, wspace=0.3)
    
    # First, get analytical solution at finest resolution for reference
    N_ref = 384  # Reference resolution
    X_ref, Y_ref, _ = make_grid(N_ref)
    u_analytical_ref, f_ref = analytical_func(X_ref, Y_ref, params)
    
    # Row 1: Analytical source and solution
    ax_source = fig.add_subplot(gs[0, 0:2])
    im = ax_source.contourf(X_ref, Y_ref, f_ref, levels=30, cmap='RdBu_r')
    ax_source.contour(X_ref, Y_ref, f_ref, levels=10, colors='k', alpha=0.3, linewidths=0.5)
    ax_source.set_title('Analytical Source f(x,y)', fontsize=12)
    ax_source.set_xlabel('x')
    ax_source.set_ylabel('y')
    ax_source.set_aspect('equal')
    plt.colorbar(im, ax=ax_source, fraction=0.046)
    
    ax_analytical = fig.add_subplot(gs[0, 3:5])
    im = ax_analytical.contourf(X_ref, Y_ref, u_analytical_ref, levels=30, cmap='RdBu_r')
    ax_analytical.contour(X_ref, Y_ref, u_analytical_ref, levels=10, colors='k', alpha=0.3, linewidths=0.5)
    ax_analytical.set_title('Analytical Solution u(x,y)', fontsize=12)
    ax_analytical.set_xlabel('x')
    ax_analytical.set_ylabel('y')
    ax_analytical.set_aspect('equal')
    plt.colorbar(im, ax=ax_analytical, fraction=0.046)
    
    # Row 2: FEM solutions at different resolutions
    errors_data = {
        'max_error': [],
        'mean_error': [],
        'rms_error': [],
        'l2_error': [],
        'median_error': []
    }
    h_values = []
    
    for idx, N in enumerate(resolutions):
        X, Y, h = make_grid(N)
        h_values.append(h)
        u_analytical, f = analytical_func(X, Y, params)
        
        # Solve with FEM
        start_time = time.time()
        u_fem = solve_poisson_fem(f)
        solve_time = time.time() - start_time
        
        # Compute error metrics
        error = np.abs(u_analytical - u_fem)
        error_interior = error[1:-1, 1:-1]  # Interior points only
        
        errors_data['max_error'].append(np.max(error))
        errors_data['mean_error'].append(np.mean(error_interior))
        errors_data['rms_error'].append(np.sqrt(np.mean(error**2)))
        errors_data['l2_error'].append(np.sqrt(np.sum(error**2) * h**2))
        errors_data['median_error'].append(np.median(error_interior))
        
        # Plot FEM solution
        ax = fig.add_subplot(gs[1, idx*2:(idx+1)*2-1])
        im = ax.contourf(X, Y, u_fem, levels=30, cmap='RdBu_r')
        ax.contour(X, Y, u_fem, levels=10, colors='k', alpha=0.3, linewidths=0.5)
        ax.set_title(f'FEM Solution (N={N})\nMax err: {errors_data["max_error"][-1]:.2e}', fontsize=11)
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_aspect('equal')
        plt.colorbar(im, ax=ax, fraction=0.046)
    
    # Row 3: Error bar charts
    ax_bars = fig.add_subplot(gs[2, :])
    
    # Set up bar chart
    x = np.arange(len(resolutions))
    width = 0.15
    
    # Create bars for different error metrics
    bars1 = ax_bars.bar(x - 2*width, errors_data['max_error'], width, label='Max Error', color='#1f77b4')
    bars2 = ax_bars.bar(x - width, errors_data['mean_error'], width, label='Mean Error', color='#ff7f0e')
    bars3 = ax_bars.bar(x, errors_data['rms_error'], width, label='RMS Error', color='#2ca02c')
    bars4 = ax_bars.bar(x + width, errors_data['l2_error'], width, label='L2 Error', color='#d62728')
    bars5 = ax_bars.bar(x + 2*width, errors_data['median_error'], width, label='Median Error', color='#9467bd')
    
    # Customize bar chart
    ax_bars.set_xlabel('Resolution')
    ax_bars.set_ylabel('Error')
    ax_bars.set_title('Error Metrics at Different Resolutions', fontsize=12)
    ax_bars.set_xticks(x)
    ax_bars.set_xticklabels([f'{N}×{N}' for N in resolutions])
    ax_bars.legend(loc='upper right')
    ax_bars.set_yscale('log')
    ax_bars.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            ax_bars.annotate(f'{height:.1e}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),  # 3 points vertical offset
                           textcoords="offset points",
                           ha='center', va='bottom',
                           fontsize=8, rotation=90)
    
    # Only label max and l2 errors to avoid crowding
    autolabel(bars1)
    autolabel(bars4)
    
    # Add convergence rate information
    if len(resolutions) >= 2:
        # Calculate convergence rates
        rate_max = np.log(errors_data['max_error'][-2] / errors_data['max_error'][-1]) / np.log(2)
        rate_l2 = np.log(errors_data['l2_error'][-2] / errors_data['l2_error'][-1]) / np.log(2)
        
        # Add text box with rates
        textstr = f'Convergence Rates:\nMax Error: {rate_max:.2f}\nL2 Error: {rate_l2:.2f}\n(Expected: ~2.0)'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax_bars.text(0.02, 0.98, textstr, transform=ax_bars.transAxes, fontsize=10,
                    verticalalignment='top', bbox=props)
    
    # Add parameters to title
    param_str = ', '.join([f'{k}={v}' for k, v in params.items() 
                          if not isinstance(v, list) and k != 'seed'][:3])
    fig.suptitle(f'{class_name} - Example {example_idx+1} ({param_str})', fontsize=14)
    
    # Save figure
    filename = os.path.join(save_dir, f'{class_name}_example_{example_idx+1}_convergence.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close(fig)
    
    return errors_data['max_error'], errors_data['rms_error']


def create_summary_plot(class_results: Dict[str, List[Tuple[List[float], List[float]]]], 
                       resolutions: List[int], save_dir: str):
    """Create summary plot showing convergence for all examples in each class"""
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    
    class_names = list(class_results.keys())
    
    for idx, class_name in enumerate(class_names):
        ax = axes[idx]
        
        # Plot max errors for each example
        for example_idx, (max_errors, rms_errors) in enumerate(class_results[class_name]):
            h_values = 2.0 / (np.array(resolutions) - 1)
            ax.loglog(h_values, max_errors, 'o-', label=f'Example {example_idx+1}', 
                     markersize=6, alpha=0.8)
        
        # Add reference slope
        h_ref = np.array([0.005, 0.05])
        ax.loglog(h_ref, 0.5 * h_ref**2, 'k--', alpha=0.5, label='O(h²)')
        
        ax.set_xlabel('h (mesh size)')
        ax.set_ylabel('Max Error')
        ax.set_title(f'{class_name}')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    
    # Hide extra subplot
    if len(class_names) < len(axes):
        axes[-1].set_visible(False)
    
    plt.suptitle('Convergence Summary for All Classes', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'convergence_summary_all_classes.png'), 
                dpi=150, bbox_inches='tight')
    plt.close(fig)


def create_convergence_loglog_plot(class_results: Dict[str, List[Tuple[List[float], List[float]]]], 
                                  resolutions: List[int], save_dir: str):
    """Create comprehensive log-log plots of FEM error vs resolution for all classes"""
    
    # Create a figure with 2x3 subplots (5 classes + 1 combined)
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 3, hspace=0.3, wspace=0.25)
    
    class_names = list(class_results.keys())
    colors_palette = plt.cm.tab10(np.linspace(0, 1, 10))
    
    # Store all data for combined plot
    all_class_data = {}
    
    # Individual class plots
    for idx, class_name in enumerate(class_names):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        
        # Collect data for this class
        class_h_values = []
        class_max_errors = []
        class_l2_errors = []
        
        # Plot each example
        for example_idx, (max_errors, rms_errors) in enumerate(class_results[class_name]):
            h_values = 2.0 / (np.array(resolutions) - 1)
            
            # Convert to numpy arrays for easier manipulation
            h_vals = np.array(h_values)
            max_err = np.array(max_errors)
            
            # Calculate L2 errors from RMS errors (approximation)
            l2_err = np.array(rms_errors) * np.sqrt((resolutions[0]-1)**2)
            
            # Plot with consistent styling
            color = colors_palette[example_idx]
            ax.loglog(resolutions, max_err, 'o-', color=color, 
                     label=f'Ex {example_idx+1}', markersize=7, 
                     linewidth=2, alpha=0.8)
            
            # Store for combined plot
            class_h_values.extend(h_values)
            class_max_errors.extend(max_errors)
            class_l2_errors.extend(rms_errors)
        
        all_class_data[class_name] = (class_h_values, class_max_errors, class_l2_errors)
        
        # Add reference lines
        res_ref = np.array([50, 300])
        h_ref = 2.0 / (res_ref - 1)
        # O(h²) reference line - adjust constant for visibility
        max_err_level = np.mean([err[0] for _, (err, _) in enumerate(class_results[class_name])])
        constant = max_err_level / (h_ref[0]**2)
        ax.loglog(res_ref, constant * h_ref**2, 'k--', alpha=0.5, 
                 label='O(h²)', linewidth=2)
        
        # Formatting
        ax.set_xlabel('Resolution N', fontsize=11)
        ax.set_ylabel('Maximum Error', fontsize=11)
        ax.set_title(f'{class_name}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, which='both', linestyle='-', linewidth=0.5)
        ax.legend(fontsize=9, loc='upper right', ncol=2)
        
        # Set axis limits for consistency
        ax.set_xlim(50, 300)
        ax.set_ylim(1e-6, 1e-1)
        
        # Add minor gridlines
        ax.grid(True, which='minor', alpha=0.1, linestyle=':', linewidth=0.5)
    
    # Combined plot in the last subplot
    ax_combined = fig.add_subplot(gs[1, 2])
    
    # Plot average for each class
    class_colors = {'single_sine': 'blue', 'sine_pairs': 'green', 
                   'sine_superposition': 'red', 'sine_grf': 'purple', 
                   'fourier_grf': 'orange'}
    
    for class_name, (h_vals, max_errs, l2_errs) in all_class_data.items():
        # Calculate average error for each resolution
        avg_errors_by_res = {}
        for res, h, err in zip(resolutions * 5, h_vals, max_errs):  # *5 for 5 examples
            if res not in avg_errors_by_res:
                avg_errors_by_res[res] = []
            avg_errors_by_res[res].append(err)
        
        resolutions_sorted = sorted(avg_errors_by_res.keys())
        avg_errors = [np.mean(avg_errors_by_res[res]) for res in resolutions_sorted]
        
        ax_combined.loglog(resolutions_sorted, avg_errors, 'o-', 
                          color=class_colors.get(class_name, 'gray'),
                          label=class_name, markersize=8, linewidth=2.5, alpha=0.9)
    
    # Add reference line
    res_ref = np.array([50, 300])
    h_ref = 2.0 / (res_ref - 1)
    ax_combined.loglog(res_ref, 0.01 * h_ref**2, 'k--', alpha=0.5, 
                      label='O(h²)', linewidth=2)
    
    ax_combined.set_xlabel('Resolution N', fontsize=11)
    ax_combined.set_ylabel('Average Maximum Error', fontsize=11)
    ax_combined.set_title('All Classes (Average)', fontsize=12, fontweight='bold')
    ax_combined.grid(True, alpha=0.3, which='both', linestyle='-', linewidth=0.5)
    ax_combined.grid(True, which='minor', alpha=0.1, linestyle=':', linewidth=0.5)
    ax_combined.legend(fontsize=9, loc='upper right')
    ax_combined.set_xlim(50, 300)
    
    # Main title
    fig.suptitle('FEM Convergence Analysis: Log-Log Plots of Error vs Resolution', 
                fontsize=16, fontweight='bold')
    
    # Save
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'fem_convergence_loglog_all_classes.png'), 
                dpi=200, bbox_inches='tight')
    plt.close(fig)
    
    # Create additional plot showing convergence rates
    fig2, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    bar_width = 0.15
    x_positions = np.arange(len(class_names))
    
    # Calculate convergence rates for each example
    for class_idx, class_name in enumerate(class_names):
        rates = []
        for example_idx, (max_errors, _) in enumerate(class_results[class_name]):
            if len(max_errors) >= 2:
                # Calculate rate between last two resolutions
                rate = np.log(max_errors[-2] / max_errors[-1]) / \
                       np.log((resolutions[-1]-1) / (resolutions[-2]-1))
                rates.append(rate)
        
        # Plot rates as scatter points with jitter
        x_jitter = x_positions[class_idx] + np.random.normal(0, 0.05, len(rates))
        ax.scatter(x_jitter, rates, s=100, alpha=0.7, 
                  color=class_colors.get(class_name, 'gray'),
                  label=class_name if class_idx == 0 else "")
        
        # Plot average rate as horizontal line
        avg_rate = np.mean(rates)
        ax.hlines(avg_rate, x_positions[class_idx] - 0.3, 
                 x_positions[class_idx] + 0.3, 
                 colors=class_colors.get(class_name, 'gray'), 
                 linewidth=3, alpha=0.9)
    
    # Add ideal rate line
    ax.axhline(y=2.0, color='black', linestyle='--', linewidth=2, 
              alpha=0.5, label='Ideal O(h²) rate = 2.0')
    
    ax.set_xticks(x_positions)
    ax.set_xticklabels(class_names, rotation=15, ha='right')
    ax.set_ylabel('Convergence Rate', fontsize=12)
    ax.set_title('Convergence Rates by Class', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(1.5, 2.5)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'fem_convergence_rates_by_class.png'), 
                dpi=150, bbox_inches='tight')
    plt.close(fig2)


def main():
    print("Multi-Class Poisson FEM Convergence Analysis")
    print("=" * 60)
    
    # Create output directory
    save_dir = 'poisson_convergence_analysis'
    os.makedirs(save_dir, exist_ok=True)
    
    # Define resolutions to test
    resolutions = [64, 128, 256]
    
    # Initialize solver
    solver = AnalyticalPoissonSolver()
    
    # Define test cases for each class
    test_cases = {
        'single_sine': {
            'func': solver.single_sine,
            'examples': [
                {'k': 2},
                {'k': 4},
                {'k': 6},
                {'k': 8},
                {'k': 10}
            ]
        },
        'sine_pairs': {
            'func': solver.sine_pairs,
            'examples': [
                {'k1': 1, 'k2': 3},
                {'k1': 2, 'k2': 5},
                {'k1': 3, 'k2': 7},
                {'k1': 4, 'k2': 2},
                {'k1': 5, 'k2': 8}
            ]
        },
        'sine_superposition': {
            'func': solver.sine_superposition,
            'examples': [
                {'weights': [0.5, 0.3, 0.2], 'kx_list': [1, 3, 5], 'ky_list': [2, 4, 1]},
                {'weights': [0.4, 0.4, 0.2], 'kx_list': [2, 4, 6], 'ky_list': [1, 3, 5]},
                {'weights': [0.6, 0.3, 0.1], 'kx_list': [1, 2, 8], 'ky_list': [1, 5, 2]},
                {'weights': [0.33, 0.33, 0.34], 'kx_list': [3, 5, 7], 'ky_list': [2, 4, 6]},
                {'weights': [0.25, 0.25, 0.25, 0.25], 'kx_list': [1, 2, 3, 4], 'ky_list': [4, 3, 2, 1]}
            ]
        },
        'sine_grf': {
            'func': solver.sine_grf,
            'examples': [
                {'n_modes': 30, 'correlation_length': 0.2, 'seed': 42},
                {'n_modes': 50, 'correlation_length': 0.3, 'seed': 123},
                {'n_modes': 40, 'correlation_length': 0.4, 'seed': 456},
                {'n_modes': 60, 'correlation_length': 0.25, 'seed': 789},
                {'n_modes': 45, 'correlation_length': 0.35, 'seed': 101}
            ]
        },
        'fourier_grf': {
            'func': solver.fourier_grf,
            'examples': [
                {'correlation_length': 0.15, 'n_terms': 10, 'seed': 42},
                {'correlation_length': 0.2, 'n_terms': 12, 'seed': 123},
                {'correlation_length': 0.25, 'n_terms': 15, 'seed': 456},
                {'correlation_length': 0.3, 'n_terms': 8, 'seed': 789},
                {'correlation_length': 0.18, 'n_terms': 14, 'seed': 101}
            ]
        }
    }
    
    # Store results for summary
    class_results = {}
    
    # Process each class
    for class_name, class_info in test_cases.items():
        print(f"\nProcessing {class_name}...")
        class_results[class_name] = []
        
        for example_idx, params in enumerate(class_info['examples']):
            print(f"  Example {example_idx + 1}/{len(class_info['examples'])}")
            
            max_errors, rms_errors = plot_convergence_analysis(
                class_name, example_idx, params, 
                class_info['func'], resolutions, save_dir
            )
            
            class_results[class_name].append((max_errors, rms_errors))
            
            # Print convergence info
            if len(max_errors) >= 2:
                rate = np.log(max_errors[-2] / max_errors[-1]) / np.log(2)
                print(f"    Max errors: {max_errors}")
                print(f"    Convergence rate: {rate:.2f}")
    
    # Create summary plot
    print("\nCreating summary plots...")
    create_summary_plot(class_results, resolutions, save_dir)
    
    # Create comprehensive log-log convergence plot
    create_convergence_loglog_plot(class_results, resolutions, save_dir)
    
    print(f"\nAll plots saved to '{save_dir}/' directory")
    print("\nGenerated plots:")
    print("  - Individual convergence plots for each example")
    print("  - convergence_summary_all_classes.png")
    print("  - fem_convergence_loglog_all_classes.png")
    print("  - fem_convergence_rates_by_class.png")
    print("\nExpected convergence rate for linear FEM: ~2.0")
    print("Lower rates may indicate:")
    print("  - High-frequency content (pollution effect)")
    print("  - Insufficient resolution for the given problem")
    print("  - Numerical issues near boundaries")


if __name__ == '__main__':
    main()