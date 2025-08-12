#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Tuple, List, Dict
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


class AnalyticalPoissonSolver:
    """Generate analytical solutions for various forcing functions"""
    
    @staticmethod
    def smooth_sine(X: np.ndarray, Y: np.ndarray, k1: int = 2, k2: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """Smooth test case for optimal convergence"""
        f = np.sin(k1 * np.pi * (X + 1) / 2) * np.sin(k2 * np.pi * (Y + 1) / 2)
        eigenvalue = (np.pi**2 / 4) * (k1**2 + k2**2)
        u = f / eigenvalue
        return u, f
    
    @staticmethod
    def sine_superposition(X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Superposition of multiple modes"""
        weights = [0.5, 0.3, 0.2]
        kx_list = [1, 3, 5]
        ky_list = [2, 4, 1]
        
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
    def high_frequency(X: np.ndarray, Y: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """High frequency test case (harder for coarse grids)"""
        f = np.sin(k * np.pi * (X + 1) / 2) * np.sin(k * np.pi * (Y + 1) / 2)
        eigenvalue = (np.pi**2 / 4) * (k**2 + k**2)
        u = f / eigenvalue
        return u, f


def compute_errors(u_analytical: np.ndarray, u_fem: np.ndarray, h: float) -> Dict[str, float]:
    """Compute various error norms"""
    error = u_analytical - u_fem
    
    # L∞ (maximum) error
    l_inf = np.max(np.abs(error))
    
    # L2 error (discrete)
    l2 = np.sqrt(np.sum(error**2) * h**2)
    
    # Relative L2 error
    l2_rel = l2 / (np.sqrt(np.sum(u_analytical**2) * h**2) + 1e-12)
    
    # H1 seminorm error (gradient error) - approximate using finite differences
    error_x = (error[2:, 1:-1] - error[:-2, 1:-1]) / (2*h)
    error_y = (error[1:-1, 2:] - error[1:-1, :-2]) / (2*h)
    h1_semi = np.sqrt(np.sum(error_x**2 + error_y**2) * h**2)
    
    return {
        'l_inf': l_inf,
        'l2': l2,
        'l2_rel': l2_rel,
        'h1_semi': h1_semi
    }


def convergence_study(test_name: str, analytical_func, resolutions: List[int]) -> Dict:
    """Perform convergence study for a given test case"""
    print(f"\nConvergence study for: {test_name}")
    print("="*60)
    
    results = {
        'resolutions': resolutions,
        'h_values': [],
        'errors': {
            'l_inf': [],
            'l2': [],
            'l2_rel': [],
            'h1_semi': []
        },
        'times': []
    }
    
    for N in resolutions:
        print(f"\nResolution: {N}x{N}")
        
        # Create grid
        X, Y, h = make_grid(N)
        results['h_values'].append(h)
        
        # Get analytical solution
        u_analytical, f = analytical_func(X, Y)
        
        # Solve with FEM
        start_time = time.time()
        u_fem = solve_poisson_fem(f)
        solve_time = time.time() - start_time
        results['times'].append(solve_time)
        
        # Compute errors
        errors = compute_errors(u_analytical, u_fem, h)
        
        # Store results
        for error_type, value in errors.items():
            results['errors'][error_type].append(value)
        
        # Print results
        print(f"  h = {h:.6f}")
        print(f"  Solve time: {solve_time:.3f} seconds")
        print(f"  L∞ error: {errors['l_inf']:.2e}")
        print(f"  L2 error: {errors['l2']:.2e}")
        print(f"  Relative L2 error: {errors['l2_rel']:.2e}")
        print(f"  H1 seminorm error: {errors['h1_semi']:.2e}")
        
        # Compute convergence rates if we have at least 2 data points
        if len(results['errors']['l2']) >= 2:
            rate_l2 = np.log(results['errors']['l2'][-2] / results['errors']['l2'][-1]) / \
                      np.log(results['h_values'][-2] / results['h_values'][-1])
            rate_linf = np.log(results['errors']['l_inf'][-2] / results['errors']['l_inf'][-1]) / \
                        np.log(results['h_values'][-2] / results['h_values'][-1])
            rate_h1 = np.log(results['errors']['h1_semi'][-2] / results['errors']['h1_semi'][-1]) / \
                      np.log(results['h_values'][-2] / results['h_values'][-1])
            
            print(f"  Convergence rates:")
            print(f"    L∞: {rate_linf:.2f}")
            print(f"    L2: {rate_l2:.2f}")
            print(f"    H1: {rate_h1:.2f}")
    
    return results


def plot_convergence(all_results: Dict[str, Dict], save_prefix: str = "convergence"):
    """Create convergence plots"""
    
    # Figure 1: Error vs h for all test cases
    fig1, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()
    
    error_types = ['l_inf', 'l2', 'l2_rel', 'h1_semi']
    error_labels = ['L∞ Error', 'L2 Error', 'Relative L2 Error', 'H1 Seminorm Error']
    
    for idx, (error_type, label) in enumerate(zip(error_types, error_labels)):
        ax = axes[idx]
        
        for test_name, results in all_results.items():
            h_values = np.array(results['h_values'])
            errors = np.array(results['errors'][error_type])
            
            ax.loglog(h_values, errors, 'o-', label=test_name, markersize=8)
        
        # Add reference slopes
        h_ref = np.array([0.001, 0.1])
        if error_type == 'h1_semi':
            # H1 seminorm typically converges as O(h)
            ax.loglog(h_ref, 0.5 * h_ref, 'k--', alpha=0.5, label='O(h)')
        else:
            # L2 and L∞ converge as O(h²)
            ax.loglog(h_ref, 0.5 * h_ref**2, 'k--', alpha=0.5, label='O(h²)')
        
        ax.set_xlabel('h (mesh size)')
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_title(f'{label} Convergence')
    
    plt.tight_layout()
    plt.savefig(f'{save_prefix}_errors.png', dpi=150, bbox_inches='tight')
    plt.close(fig1)
    
    # Figure 2: Convergence rates
    fig2, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    for test_name, results in all_results.items():
        h_values = np.array(results['h_values'])
        l2_errors = np.array(results['errors']['l2'])
        
        # Compute convergence rates
        rates = []
        h_midpoints = []
        for i in range(1, len(h_values)):
            rate = np.log(l2_errors[i-1] / l2_errors[i]) / np.log(h_values[i-1] / h_values[i])
            rates.append(rate)
            h_midpoints.append(np.sqrt(h_values[i-1] * h_values[i]))
        
        if rates:
            ax.semilogx(h_midpoints, rates, 'o-', label=test_name, markersize=8)
    
    ax.axhline(y=2, color='k', linestyle='--', alpha=0.5, label='Expected rate (2.0)')
    ax.set_xlabel('h (mesh size)')
    ax.set_ylabel('L2 Convergence Rate')
    ax.set_title('Convergence Rate Analysis')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_ylim(1.5, 2.5)
    
    plt.tight_layout()
    plt.savefig(f'{save_prefix}_rates.png', dpi=150, bbox_inches='tight')
    plt.close(fig2)
    
    # Figure 3: Solution comparison at different resolutions
    fig3 = plt.figure(figsize=(16, 12))
    
    # Use smooth sine case for visualization
    solver = AnalyticalPoissonSolver()
    resolutions_viz = [64, 128, 256, 384]
    
    for idx, N in enumerate(resolutions_viz):
        X, Y, h = make_grid(N)
        u_analytical, f = solver.smooth_sine(X, Y)
        u_fem = solve_poisson_fem(f)
        error = np.abs(u_analytical - u_fem)
        
        # Source
        ax1 = plt.subplot(4, 4, idx*4 + 1)
        im1 = ax1.contourf(X, Y, f, levels=20, cmap='RdBu_r')
        ax1.set_title(f'Source (N={N})')
        ax1.set_aspect('equal')
        plt.colorbar(im1, ax=ax1, fraction=0.046)
        
        # Analytical
        ax2 = plt.subplot(4, 4, idx*4 + 2)
        im2 = ax2.contourf(X, Y, u_analytical, levels=20, cmap='RdBu_r')
        ax2.set_title(f'Analytical')
        ax2.set_aspect('equal')
        plt.colorbar(im2, ax=ax2, fraction=0.046)
        
        # FEM
        ax3 = plt.subplot(4, 4, idx*4 + 3)
        im3 = ax3.contourf(X, Y, u_fem, levels=20, cmap='RdBu_r')
        ax3.set_title(f'FEM')
        ax3.set_aspect('equal')
        plt.colorbar(im3, ax=ax3, fraction=0.046)
        
        # Error
        ax4 = plt.subplot(4, 4, idx*4 + 4)
        im4 = ax4.contourf(X, Y, error, levels=20, cmap='viridis')
        ax4.set_title(f'Error (max={np.max(error):.2e})')
        ax4.set_aspect('equal')
        plt.colorbar(im4, ax=ax4, fraction=0.046)
    
    plt.suptitle('FEM Solutions at Different Resolutions', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'{save_prefix}_solutions.png', dpi=150, bbox_inches='tight')
    plt.close(fig3)
    
    print(f"\nPlots saved as:")
    print(f"  - {save_prefix}_errors.png")
    print(f"  - {save_prefix}_rates.png") 
    print(f"  - {save_prefix}_solutions.png")


def main():
    print("FEM Convergence Analysis for 2D Poisson Equation")
    print("=" * 60)
    
    # Define resolutions to test
    resolutions = [64, 128, 256, 384]
    
    # Define test cases
    solver = AnalyticalPoissonSolver()
    test_cases = {
        'Smooth Sine (k=2,3)': lambda X, Y: solver.smooth_sine(X, Y, k1=2, k2=3),
        'Superposition': lambda X, Y: solver.sine_superposition(X, Y),
        'High Frequency (k=10)': lambda X, Y: solver.high_frequency(X, Y, k=10)
    }
    
    # Run convergence studies
    all_results = {}
    for test_name, test_func in test_cases.items():
        results = convergence_study(test_name, test_func, resolutions)
        all_results[test_name] = results
    
    # Create plots
    plot_convergence(all_results)
    
    # Print summary
    print("\n" + "="*60)
    print("CONVERGENCE SUMMARY")
    print("="*60)
    print("\nExpected convergence rates for linear FEM:")
    print("  - L2 error: O(h²) → rate ≈ 2.0")
    print("  - L∞ error: O(h²) → rate ≈ 2.0")
    print("  - H1 seminorm: O(h) → rate ≈ 1.0")
    print("\nObserved rates (from finest two resolutions):")
    
    for test_name, results in all_results.items():
        print(f"\n{test_name}:")
        
        h = results['h_values']
        for error_type in ['l2', 'l_inf', 'h1_semi']:
            errors = results['errors'][error_type]
            if len(errors) >= 2:
                rate = np.log(errors[-2] / errors[-1]) / np.log(h[-2] / h[-1])
                print(f"  {error_type}: {rate:.2f}")
    
    print("\n" + "="*60)
    print("COMPUTATIONAL EFFICIENCY")
    print("="*60)
    
    for test_name, results in all_results.items():
        print(f"\n{test_name}:")
        for i, (N, t) in enumerate(zip(results['resolutions'], results['times'])):
            dofs = (N-2)**2  # degrees of freedom
            print(f"  {N}x{N} grid: {t:.3f}s ({dofs} DOFs, {dofs/t:.0f} DOF/s)")


if __name__ == '__main__':
    main()