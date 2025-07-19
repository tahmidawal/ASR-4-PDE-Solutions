import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags, csr_matrix
from scipy.sparse.linalg import spsolve
import time

def create_5_point_stencil_matrix(N):
    """
    Create the sparse matrix A for the 5-point stencil discretization of -∇²u = f
    on a unit square [0,1]x[0,1] with homogeneous Dirichlet boundary conditions.
    
    N: number of interior grid points in each direction
    """
    h = 1.0 / (N + 1)  # grid spacing
    h2 = h * h
    
    # Total number of interior points
    n = N * N
    
    # Create the matrix using diagonals
    # Main diagonal: 4/h²
    main_diag = 4.0 / h2 * np.ones(n)
    
    # Off-diagonals: -1/h²
    # For the x-direction connections
    off_diag_1 = -1.0 / h2 * np.ones(n - 1)
    # Remove connections at the boundaries between rows
    for i in range(1, N):
        off_diag_1[i * N - 1] = 0
    
    # For the y-direction connections
    off_diag_N = -1.0 / h2 * np.ones(n - N)
    
    # Construct the sparse matrix
    diagonals = [main_diag, off_diag_1, off_diag_1, off_diag_N, off_diag_N]
    offsets = [0, -1, 1, -N, N]
    A = diags(diagonals, offsets, shape=(n, n), format='csr')
    
    return A, h

def source_function(X, Y, k1, k2):
    """
    Source term: f(x,y) = sin(2πk₁x)sin(2πk₂y)
    """
    return np.sin(2 * np.pi * k1 * X) * np.sin(2 * np.pi * k2 * Y)

def analytical_solution(X, Y, k1, k2):
    """
    Analytical solution to -∇²u = sin(2πk₁x)sin(2πk₂y)
    u(x,y) = sin(2πk₁x)sin(2πk₂y) / (4π²(k₁² + k₂²))
    """
    return np.sin(2 * np.pi * k1 * X) * np.sin(2 * np.pi * k2 * Y) / (4 * np.pi**2 * (k1**2 + k2**2))

def calculate_psnr(u_fem, u_exact):
    """
    Calculate Peak Signal-to-Noise Ratio (PSNR) between FEM and exact solutions
    """
    # Normalize solutions to [0, 1] range for PSNR calculation
    u_fem_norm = (u_fem - u_fem.min()) / (u_fem.max() - u_fem.min())
    u_exact_norm = (u_exact - u_exact.min()) / (u_exact.max() - u_exact.min())
    
    mse = np.mean((u_fem_norm - u_exact_norm)**2)
    if mse == 0:
        return float('inf')
    
    # Maximum possible value is 1 for normalized data
    psnr = 20 * np.log10(1.0 / np.sqrt(mse))
    return psnr

def solve_poisson_fem(N, k1=1, k2=1):
    """
    Solve the Poisson equation -∇²u = f using FEM with 5-point stencil
    
    N: number of interior grid points in each direction
    k1, k2: wave numbers for the source term
    """
    # Create the stiffness matrix and get grid spacing
    A, h = create_5_point_stencil_matrix(N)
    
    # Create grid points (interior points only)
    x = np.linspace(h, 1 - h, N)
    y = np.linspace(h, 1 - h, N)
    X, Y = np.meshgrid(x, y)
    
    # Evaluate source term at interior points
    f = source_function(X, Y, k1, k2)
    
    # Convert to column vector (row-major ordering)
    f_vec = f.reshape(-1, order='C')
    
    # Solve the linear system Au = f
    u_vec = spsolve(A, f_vec)
    
    # Reshape back to 2D
    u_fem = u_vec.reshape((N, N), order='C')
    
    # Get analytical solution at interior points
    u_exact = analytical_solution(X, Y, k1, k2)
    
    # Calculate errors
    error_L2 = h * np.sqrt(np.sum((u_fem - u_exact)**2))
    error_Linf = np.max(np.abs(u_fem - u_exact))
    
    # Calculate PSNR
    psnr = calculate_psnr(u_fem, u_exact)
    
    return X, Y, u_fem, u_exact, error_L2, error_Linf, psnr, h

def plot_k_comparison(k_values, grid_sizes):
    """
    Plot comparison for different k values
    """
    fig, axes = plt.subplots(len(k_values), 3, figsize=(15, 5*len(k_values)))
    if len(k_values) == 1:
        axes = axes.reshape(1, -1)
    
    for i, (k1, k2) in enumerate(k_values):
        # Solve for the finest grid to visualize
        X, Y, u_fem, u_exact, _, _, _, _ = solve_poisson_fem(grid_sizes[-1], k1, k2)
        
        # FEM solution
        im1 = axes[i, 0].contourf(X, Y, u_fem, levels=50, cmap='viridis')
        axes[i, 0].set_title(f'FEM Solution (k₁={k1}, k₂={k2})')
        axes[i, 0].set_xlabel('x')
        axes[i, 0].set_ylabel('y')
        plt.colorbar(im1, ax=axes[i, 0])
        
        # Exact solution
        im2 = axes[i, 1].contourf(X, Y, u_exact, levels=50, cmap='viridis')
        axes[i, 1].set_title(f'Exact Solution')
        axes[i, 1].set_xlabel('x')
        axes[i, 1].set_ylabel('y')
        plt.colorbar(im2, ax=axes[i, 1])
        
        # Error
        error = np.abs(u_fem - u_exact)
        im3 = axes[i, 2].contourf(X, Y, error, levels=50, cmap='hot')
        axes[i, 2].set_title(f'Absolute Error')
        axes[i, 2].set_xlabel('x')
        axes[i, 2].set_ylabel('y')
        plt.colorbar(im3, ax=axes[i, 2])
    
    plt.tight_layout()
    return fig

def k_study(k_values, grid_sizes):
    """
    Perform study for different k values
    """
    results = {}
    
    print("K-Value Study with PSNR Analysis")
    print("="*100)
    
    for k1, k2 in k_values:
        print(f"\n\nk₁={k1}, k₂={k2}")
        print("-"*100)
        print(f"{'Grid Size':^12} | {'h':^12} | {'L2 Error':^15} | {'L∞ Error':^15} | {'PSNR (dB)':^12}")
        print("-"*100)
        
        k_results = []
        for N in grid_sizes:
            start_time = time.time()
            X, Y, u_fem, u_exact, error_L2, error_Linf, psnr, h = solve_poisson_fem(N, k1, k2)
            solve_time = time.time() - start_time
            
            k_results.append({
                'N': N,
                'h': h,
                'L2_error': error_L2,
                'Linf_error': error_Linf,
                'PSNR': psnr,
                'time': solve_time
            })
            
            print(f"{N:>5}x{N:<5} | {h:^12.6f} | {error_L2:^15.6e} | {error_Linf:^15.6e} | {psnr:^12.2f}")
        
        results[(k1, k2)] = k_results
        
        # Calculate convergence rates
        print("\nConvergence Rates:")
        for i in range(1, len(grid_sizes)):
            rate_L2 = np.log(k_results[i-1]['L2_error'] / k_results[i]['L2_error']) / \
                      np.log(k_results[i-1]['h'] / k_results[i]['h'])
            rate_Linf = np.log(k_results[i-1]['Linf_error'] / k_results[i]['Linf_error']) / \
                        np.log(k_results[i-1]['h'] / k_results[i]['h'])
            print(f"  {grid_sizes[i-1]}x{grid_sizes[i-1]} to {grid_sizes[i]}x{grid_sizes[i]}: "
                  f"L2 rate = {rate_L2:.3f}, L∞ rate = {rate_Linf:.3f}")
    
    return results

def plot_psnr_comparison(results, grid_sizes):
    """
    Plot PSNR comparison for different k values
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # PSNR vs Grid Size
    for (k1, k2), k_results in results.items():
        psnr_values = [r['PSNR'] for r in k_results]
        ax1.plot(grid_sizes, psnr_values, 'o-', label=f'k₁={k1}, k₂={k2}', linewidth=2, markersize=8)
    
    ax1.set_xlabel('Grid Size N')
    ax1.set_ylabel('PSNR (dB)')
    ax1.set_title('PSNR vs Grid Resolution')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_xscale('log', base=2)
    
    # Error vs h for different k values
    for (k1, k2), k_results in results.items():
        h_values = [r['h'] for r in k_results]
        l2_errors = [r['L2_error'] for r in k_results]
        ax2.loglog(h_values, l2_errors, 'o-', label=f'k₁={k1}, k₂={k2}', linewidth=2, markersize=8)
    
    # Add reference line for O(h²)
    h_ref = np.array([r['h'] for r in list(results.values())[0]])
    ax2.loglog(h_ref, h_ref**2 * 0.1, 'k--', label='O(h²)', alpha=0.5)
    
    ax2.set_xlabel('Grid spacing h')
    ax2.set_ylabel('L₂ Error')
    ax2.set_title('L₂ Error Convergence')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    return fig

if __name__ == "__main__":
    # Define k values to test
    k_values = [
        (1, 1),
        (2, 2),
        (3, 3),
        (2, 3),
        (4, 5)
    ]
    
    # Grid sizes
    grid_sizes = [64, 128, 256, 512]
    
    # Perform k-value study
    results = k_study(k_values, grid_sizes)
    
    # Create comparison plots
    fig1 = plot_k_comparison(k_values, grid_sizes)
    fig1.savefig('FEM_plots/poisson_fem_k_solutions.png', dpi=150, bbox_inches='tight')
    plt.close(fig1)
    
    fig2 = plot_psnr_comparison(results, grid_sizes)
    fig2.savefig('FEM_plots/poisson_fem_psnr_comparison.png', dpi=150, bbox_inches='tight')
    plt.close(fig2)
    
    # Print summary table
    print("\n\nSummary: PSNR Values (dB) for Different k Values and Grid Sizes")
    print("="*80)
    print(f"{'k₁, k₂':^10} | ", end="")
    for N in grid_sizes:
        print(f"{N:^10} | ", end="")
    print("\n" + "-"*80)
    
    for (k1, k2), k_results in results.items():
        print(f"{f'({k1}, {k2})':^10} | ", end="")
        for r in k_results:
            print(f"{r['PSNR']:^10.2f} | ", end="")
        print()
    print("="*80)