#!/usr/bin/env python3
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Tuple, List, Dict, Any
import warnings
warnings.filterwarnings('ignore')

try:
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    HAS_SCIPY = True
except:
    HAS_SCIPY = False
    print("Warning: SciPy not available. FEM solutions will be skipped.")


def make_grid(N: int) -> Tuple[np.ndarray, np.ndarray, float]:
    """Create 2D grid on [-1, 1] x [-1, 1]"""
    h = 2.0 / (N - 1)
    x = np.linspace(-1.0, 1.0, N)
    y = np.linspace(-1.0, 1.0, N)
    X, Y = np.meshgrid(x, y, indexing='ij')
    return X, Y, h


def build_poisson_matrix(N: int, h: float) -> sp.csr_matrix:
    """Build sparse matrix for 2D Poisson with Dirichlet BC"""
    if not HAS_SCIPY:
        return None
    m = N - 2  # interior points per dimension
    main = np.full(m, 2.0 / (h*h))
    off1 = np.full(m - 1, -1.0 / (h*h))
    T = sp.diags([off1, main, off1], [-1, 0, 1], shape=(m, m), format='csr')
    I = sp.identity(m, format='csr')
    A = sp.kron(I, T) + sp.kron(T, I)
    return A.tocsr()


def solve_poisson_fem(f: np.ndarray) -> np.ndarray:
    """Solve Poisson equation using FEM"""
    if not HAS_SCIPY:
        return np.zeros_like(f)
    
    N = f.shape[0]
    _, _, h = make_grid(N)
    
    b = f[1:-1, 1:-1].reshape(-1)
    A = build_poisson_matrix(N, h)
    u_interior = spla.spsolve(A, b)
    
    u = np.zeros_like(f)
    u[1:-1, 1:-1] = u_interior.reshape(N - 2, N - 2)
    return u


class AnalyticalPoissonSolver:
    """Generate analytical solutions for various forcing functions"""
    
    @staticmethod
    def single_sine(X: np.ndarray, Y: np.ndarray, k: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """Single sine mode: f = sin(kπ(x+1)/2) * sin(kπ(y+1)/2)"""
        f = np.sin(k * np.pi * (X + 1) / 2) * np.sin(k * np.pi * (Y + 1) / 2)
        eigenvalue = (np.pi**2 / 4) * (k**2 + k**2)
        u = f / eigenvalue
        return u, f
    
    @staticmethod
    def sine_pairs(X: np.ndarray, Y: np.ndarray, k1: int = 2, k2: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """Sine pairs: f = sin(k1π(x+1)/2) * sin(k2π(y+1)/2)"""
        f = np.sin(k1 * np.pi * (X + 1) / 2) * np.sin(k2 * np.pi * (Y + 1) / 2)
        eigenvalue = (np.pi**2 / 4) * (k1**2 + k2**2)
        u = f / eigenvalue
        return u, f
    
    @staticmethod
    def sine_superposition(X: np.ndarray, Y: np.ndarray, 
                          weights: List[float] = None,
                          kx_list: List[int] = None, 
                          ky_list: List[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Superposition of sine modes"""
        if weights is None:
            weights = [0.5, 0.3, 0.2]
            kx_list = [1, 3, 5]
            ky_list = [2, 4, 1]
        
        weights = np.array(weights)
        weights = weights / weights.sum()  # Normalize
        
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
    def sine_grf(X: np.ndarray, Y: np.ndarray, 
                 n_modes: int = 50,
                 correlation_length: float = 0.3,
                 seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """GRF-like pattern using sine modes with proper boundary conditions"""
        if seed is not None:
            rng = np.random.default_rng(seed)
        else:
            rng = np.random.default_rng()
        
        u = np.zeros_like(X)
        f = np.zeros_like(X)
        
        # Generate random coefficients for a fixed set of basis functions
        # This ensures we use proper sine basis that satisfies BC
        max_n = 15  # Maximum frequency in each direction
        
        # Create coefficient matrix with appropriate spectral decay
        coeffs = np.zeros((max_n, max_n))
        
        for n in range(1, max_n + 1):
            for m in range(1, max_n + 1):
                # Frequency magnitude
                k_mag = np.sqrt(n**2 + m**2)
                
                # Power spectral density with correlation length
                # Higher correlation_length = smoother field
                psd = np.exp(-k_mag * correlation_length * 0.3)
                
                # Random coefficient with appropriate variance
                coeffs[n-1, m-1] = rng.standard_normal() * psd
        
        # Normalize to control overall magnitude
        coeffs = coeffs / (np.sqrt(np.sum(coeffs**2)) + 1e-10)
        
        # Build the solution using sine basis
        for n in range(1, max_n + 1):
            for m in range(1, max_n + 1):
                coeff = coeffs[n-1, m-1]
                if abs(coeff) < 1e-10:
                    continue
                
                # Basis function (satisfies BC)
                basis = np.sin(n * np.pi * (X + 1) / 2) * np.sin(m * np.pi * (Y + 1) / 2)
                
                # Add to forcing
                f += coeff * basis
                
                # Analytical solution for this mode
                eigenvalue = (np.pi**2 / 4) * (n**2 + m**2)
                u += coeff * basis / eigenvalue
        
        return u, f
    
    @staticmethod
    def fourier_grf(X: np.ndarray, Y: np.ndarray,
                    correlation_length: float = 0.2,
                    n_terms: int = 15,
                    seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """Fourier series GRF with truncated terms"""
        if seed is not None:
            rng = np.random.default_rng(seed)
        else:
            rng = np.random.default_rng()
        
        u = np.zeros_like(X)
        f = np.zeros_like(X)
        
        for n in range(1, n_terms + 1):
            for m in range(1, n_terms + 1):
                # Magnitude-based decay
                k_magnitude = np.sqrt(n**2 + m**2)
                coeff = rng.standard_normal() * np.exp(-k_magnitude * correlation_length)
                
                # Basis function
                basis = np.sin(n * np.pi * (X + 1) / 2) * np.sin(m * np.pi * (Y + 1) / 2)
                
                # Add to forcing
                f += coeff * basis
                
                # Analytical solution
                eigenvalue = (np.pi**2 / 4) * (n**2 + m**2)
                u += coeff * basis / eigenvalue
        
        return u, f


def plot_comparison(X: np.ndarray, Y: np.ndarray, 
                   u_analytical: np.ndarray, f: np.ndarray,
                   u_fem: np.ndarray, title: str):
    """Plot source, analytical solution, FEM solution, and error"""
    fig = plt.figure(figsize=(16, 4))
    gs = gridspec.GridSpec(1, 4, width_ratios=[1, 1, 1, 1])
    
    # Common colormap settings
    cmap = 'RdBu_r'
    
    # Source term
    ax1 = fig.add_subplot(gs[0])
    im1 = ax1.contourf(X, Y, f, levels=30, cmap=cmap)
    ax1.contour(X, Y, f, levels=10, colors='k', alpha=0.3, linewidths=0.5)
    ax1.set_title('Source f(x,y)')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_aspect('equal')
    plt.colorbar(im1, ax=ax1, fraction=0.046)
    
    # Analytical solution
    ax2 = fig.add_subplot(gs[1])
    im2 = ax2.contourf(X, Y, u_analytical, levels=30, cmap=cmap)
    ax2.contour(X, Y, u_analytical, levels=10, colors='k', alpha=0.3, linewidths=0.5)
    ax2.set_title('Analytical Solution')
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_aspect('equal')
    plt.colorbar(im2, ax=ax2, fraction=0.046)
    
    # FEM solution
    ax3 = fig.add_subplot(gs[2])
    if HAS_SCIPY and u_fem is not None:
        im3 = ax3.contourf(X, Y, u_fem, levels=30, cmap=cmap)
        ax3.contour(X, Y, u_fem, levels=10, colors='k', alpha=0.3, linewidths=0.5)
        ax3.set_title('FEM Solution')
    else:
        ax3.text(0.5, 0.5, 'FEM not available\n(SciPy required)', 
                ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('FEM Solution')
    ax3.set_xlabel('x')
    ax3.set_ylabel('y')
    ax3.set_aspect('equal')
    if HAS_SCIPY and u_fem is not None:
        plt.colorbar(im3, ax=ax3, fraction=0.046)
    
    # Error
    ax4 = fig.add_subplot(gs[3])
    if HAS_SCIPY and u_fem is not None:
        error = np.abs(u_analytical - u_fem)
        im4 = ax4.contourf(X, Y, error, levels=30, cmap='viridis')
        ax4.contour(X, Y, error, levels=10, colors='k', alpha=0.3, linewidths=0.5)
        ax4.set_title(f'|Error| (max={np.max(error):.2e})')
        plt.colorbar(im4, ax=ax4, fraction=0.046)
    else:
        ax4.text(0.5, 0.5, 'Error not available\n(SciPy required)', 
                ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('|Analytical - FEM|')
    ax4.set_xlabel('x')
    ax4.set_ylabel('y')
    ax4.set_aspect('equal')
    
    plt.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    return fig


def main():
    # Grid settings
    N = 128  # Grid resolution
    X, Y, h = make_grid(N)
    
    # Create output directory
    os.makedirs('poisson_comparisons', exist_ok=True)
    
    solver = AnalyticalPoissonSolver()
    
    # Test cases for each class
    test_cases = {
        'single_sine': [
            {'k': 2},
            {'k': 4},
            {'k': 6},
            {'k': 8},
            {'k': 10}
        ],
        'sine_pairs': [
            {'k1': 1, 'k2': 3},
            {'k1': 2, 'k2': 5},
            {'k1': 3, 'k2': 7},
            {'k1': 4, 'k2': 2},
            {'k1': 5, 'k2': 8}
        ],
        'sine_superposition': [
            {'weights': [0.5, 0.3, 0.2], 'kx_list': [1, 3, 5], 'ky_list': [2, 4, 1]},
            {'weights': [0.4, 0.4, 0.2], 'kx_list': [2, 4, 6], 'ky_list': [1, 3, 5]},
            {'weights': [0.6, 0.3, 0.1], 'kx_list': [1, 2, 8], 'ky_list': [1, 5, 2]},
            {'weights': [0.33, 0.33, 0.34], 'kx_list': [3, 5, 7], 'ky_list': [2, 4, 6]},
            {'weights': [0.25, 0.25, 0.25, 0.25], 'kx_list': [1, 2, 3, 4], 'ky_list': [4, 3, 2, 1]}
        ],
        'sine_grf': [
            {'n_modes': 30, 'correlation_length': 0.2, 'seed': 42},
            {'n_modes': 50, 'correlation_length': 0.3, 'seed': 123},
            {'n_modes': 40, 'correlation_length': 0.4, 'seed': 456},
            {'n_modes': 60, 'correlation_length': 0.25, 'seed': 789},
            {'n_modes': 45, 'correlation_length': 0.35, 'seed': 101}
        ],
        'fourier_grf': [
            {'correlation_length': 0.15, 'n_terms': 10, 'seed': 42},
            {'correlation_length': 0.2, 'n_terms': 12, 'seed': 123},
            {'correlation_length': 0.25, 'n_terms': 15, 'seed': 456},
            {'correlation_length': 0.3, 'n_terms': 8, 'seed': 789},
            {'correlation_length': 0.18, 'n_terms': 14, 'seed': 101}
        ]
    }
    
    # Process each class
    for class_name, cases in test_cases.items():
        print(f"\nProcessing {class_name}...")
        
        for idx, params in enumerate(cases):
            # Get analytical solution
            if class_name == 'single_sine':
                u_analytical, f = solver.single_sine(X, Y, **params)
            elif class_name == 'sine_pairs':
                u_analytical, f = solver.sine_pairs(X, Y, **params)
            elif class_name == 'sine_superposition':
                u_analytical, f = solver.sine_superposition(X, Y, **params)
            elif class_name == 'sine_grf':
                u_analytical, f = solver.sine_grf(X, Y, **params)
            elif class_name == 'fourier_grf':
                u_analytical, f = solver.fourier_grf(X, Y, **params)
            
            # Get FEM solution
            u_fem = solve_poisson_fem(f) if HAS_SCIPY else None
            
            # Create title with parameters
            param_str = ', '.join([f'{k}={v}' for k, v in params.items() 
                                 if not isinstance(v, list)])
            title = f'{class_name} - Example {idx+1} ({param_str})'
            
            # Plot comparison
            fig = plot_comparison(X, Y, u_analytical, f, u_fem, title)
            
            # Save figure
            filename = f'poisson_comparisons/{class_name}_example_{idx+1}.png'
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            print(f"  Saved {filename}")
            
            # Print error statistics if FEM is available
            if HAS_SCIPY and u_fem is not None:
                error = np.abs(u_analytical - u_fem)
                print(f"    Max error: {np.max(error):.2e}, Mean error: {np.mean(error):.2e}")
    
    print("\nAll comparisons saved to 'poisson_comparisons/' directory")
    
    # Create a summary figure showing one example from each class
    print("\nCreating summary figure...")
    fig, axes = plt.subplots(5, 4, figsize=(16, 20))
    
    for row, (class_name, cases) in enumerate(test_cases.items()):
        # Use first example from each class
        params = cases[0]
        
        # Get solutions
        if class_name == 'single_sine':
            u_analytical, f = solver.single_sine(X, Y, **params)
        elif class_name == 'sine_pairs':
            u_analytical, f = solver.sine_pairs(X, Y, **params)
        elif class_name == 'sine_superposition':
            u_analytical, f = solver.sine_superposition(X, Y, **params)
        elif class_name == 'sine_grf':
            u_analytical, f = solver.sine_grf(X, Y, **params)
        elif class_name == 'fourier_grf':
            u_analytical, f = solver.fourier_grf(X, Y, **params)
        
        u_fem = solve_poisson_fem(f) if HAS_SCIPY else None
        
        # Plot in summary
        axes[row, 0].contourf(X, Y, f, levels=20, cmap='RdBu_r')
        axes[row, 0].set_title(f'{class_name}\nSource')
        axes[row, 0].set_aspect('equal')
        
        axes[row, 1].contourf(X, Y, u_analytical, levels=20, cmap='RdBu_r')
        axes[row, 1].set_title('Analytical')
        axes[row, 1].set_aspect('equal')
        
        if HAS_SCIPY and u_fem is not None:
            axes[row, 2].contourf(X, Y, u_fem, levels=20, cmap='RdBu_r')
            axes[row, 2].set_title('FEM')
            
            error = np.abs(u_analytical - u_fem)
            im = axes[row, 3].contourf(X, Y, error, levels=20, cmap='viridis')
            axes[row, 3].set_title(f'Error (max={np.max(error):.1e})')
        else:
            axes[row, 2].text(0.5, 0.5, 'N/A', ha='center', va='center', 
                            transform=axes[row, 2].transAxes)
            axes[row, 3].text(0.5, 0.5, 'N/A', ha='center', va='center',
                            transform=axes[row, 3].transAxes)
        
        axes[row, 2].set_aspect('equal')
        axes[row, 3].set_aspect('equal')
    
    plt.suptitle('Poisson Equation: Analytical vs FEM Solutions', fontsize=16)
    plt.tight_layout()
    plt.savefig('poisson_comparisons/summary_all_classes.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    
    print("Summary figure saved to 'poisson_comparisons/summary_all_classes.png'")


if __name__ == '__main__':
    main()