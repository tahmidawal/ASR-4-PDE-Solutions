import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
import time

def create_5_point_stencil_matrix(N):
    """
    Create the sparse matrix A for the 5-point stencil discretization of ∇²u = f
    on a unit square [0,1]x[0,1] with homogeneous Dirichlet boundary conditions.
    
    Note: This is for the POSITIVE Laplacian (∇²u = f)
    N: number of interior grid points in each direction
    """
    h = 1.0 / (N + 1)  # grid spacing
    h2 = h * h
    
    # Total number of interior points
    n = N * N
    
    # Create the matrix using diagonals
    # Main diagonal: -4/h² (sign change from negative Laplacian)
    main_diag = -4.0 / h2 * np.ones(n)
    
    # Off-diagonals: 1/h² (sign change from negative Laplacian)
    # For the x-direction connections
    off_diag_1 = 1.0 / h2 * np.ones(n - 1)
    # Remove connections at the boundaries between rows
    for i in range(1, N):
        off_diag_1[i * N - 1] = 0
    
    # For the y-direction connections
    off_diag_N = 1.0 / h2 * np.ones(n - N)
    
    # Construct the sparse matrix
    diagonals = [main_diag, off_diag_1, off_diag_1, off_diag_N, off_diag_N]
    offsets = [0, -1, 1, -N, N]
    A = diags(diagonals, offsets, shape=(n, n), format='csr')
    
    return A, h

def source_function(X, Y, k1, k2):
    """
    Source term: f(x,y) = sin(2πk₁x)sin(2πk₂y)
    
    This source term:
    - Oscillates with frequency k1 in x-direction and k2 in y-direction
    - Has amplitude ranging from -1 to 1
    - Is zero at the boundaries (x=0,1 or y=0,1)
    - Creates k1 full periods in x and k2 full periods in y
    """
    return np.sin(2 * np.pi * k1 * X) * np.sin(2 * np.pi * k2 * Y)

def analytical_solution(X, Y, k1, k2):
    """
    Analytical solution to ∇²u = sin(2πk₁x)sin(2πk₂y)
    u(x,y) = -sin(2πk₁x)sin(2πk₂y) / (4π²(k₁² + k₂²))
    
    Note the negative sign compared to -∇²u = f
    The solution amplitude is scaled by -1/(4π²(k₁² + k₂²)):
    - Higher frequencies (larger k) result in smaller amplitude solutions
    - The solution has OPPOSITE sign compared to the source term
    """
    return -np.sin(2 * np.pi * k1 * X) * np.sin(2 * np.pi * k2 * Y) / (4 * np.pi**2 * (k1**2 + k2**2))

def normalize_to_unit_range(u):
    """
    Normalize solution to [-1, 1] range
    """
    u_max = np.max(np.abs(u))
    if u_max > 0:
        return u / u_max
    return u

def calculate_psnr(u_fem, u_exact):
    """
    Calculate Peak Signal-to-Noise Ratio (PSNR) between FEM and exact solutions
    Both solutions should already be normalized to [-1, 1]
    """
    mse = np.mean((u_fem - u_exact)**2)
    if mse == 0:
        return float('inf')
    
    # Maximum possible value is 2 for data in [-1, 1] range
    # PSNR = 20 * log10(peak_value / rmse)
    peak_value = 2.0  # peak-to-peak range for [-1, 1]
    psnr = 20 * np.log10(peak_value / np.sqrt(mse))
    return psnr

def solve_poisson_fem_normalized(N, k1=1, k2=1):
    """
    Solve the Poisson equation ∇²u = f using FEM with 5-point stencil
    and normalize the solution to [-1, 1]
    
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
    
    # Store original solutions for analysis
    u_fem_original = u_fem.copy()
    u_exact_original = u_exact.copy()
    
    # Normalize both solutions to [-1, 1]
    u_fem_norm = normalize_to_unit_range(u_fem)
    u_exact_norm = normalize_to_unit_range(u_exact)
    
    # Calculate errors on normalized solutions
    error_L2 = h * np.sqrt(np.sum((u_fem_norm - u_exact_norm)**2))
    error_Linf = np.max(np.abs(u_fem_norm - u_exact_norm))
    
    # Calculate PSNR on normalized solutions
    psnr = calculate_psnr(u_fem_norm, u_exact_norm)
    
    # Calculate scaling factor
    scale_factor = np.max(np.abs(u_exact_original))
    
    return X, Y, u_fem_norm, u_exact_norm, error_L2, error_Linf, psnr, h, scale_factor, f

def analyze_equation_change():
    """
    Analyze how changing from -∇²u = f to ∇²u = f affects the solution
    """
    print("\nAnalysis of Equation Change: -∇²u = f  →  ∇²u = f")
    print("="*80)
    print("\nFor the Poisson equation: ∇²u = f")
    print("where f(x,y) = sin(2πk₁x)sin(2πk₂y)")
    print("\nThe analytical solution is:")
    print("u(x,y) = -f(x,y) / (4π²(k₁² + k₂²))")
    print("\nKey differences from -∇²u = f:")
    print("1. The solution has OPPOSITE sign compared to the source term")
    print("2. Where f > 0, the solution u < 0 (and vice versa)")
    print("3. The spatial pattern is inverted (peaks become valleys)")
    print("4. The amplitude scaling factor remains 1/(4π²(k₁² + k₂²))")
    print("\nPhysical interpretation:")
    print("- For -∇²u = f: positive source creates positive curvature (bowl shape)")
    print("- For ∇²u = f: positive source creates negative curvature (dome shape)")
    print("\nScaling factors for different k values (magnitude only):")
    print("-"*40)
    
    k_values = [(1,1), (2,2), (3,3), (2,3), (4,5)]
    for k1, k2 in k_values:
        scale = 1.0 / (4 * np.pi**2 * (k1**2 + k2**2))
        max_amplitude = scale  # Since max of |sin| is 1
        print(f"k₁={k1}, k₂={k2}: |scale| = {scale:.6f}, max|u| = {max_amplitude:.6f}")
    print("="*80)

def plot_results_normalized(X, Y, u_fem, u_exact, f, N, k1, k2):
    """
    Plot the normalized FEM solution, exact solution, source term, and error
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Source term
    im0 = axes[0, 0].contourf(X, Y, f, levels=50, cmap='RdBu_r', vmin=-1, vmax=1)
    axes[0, 0].set_title(f'Source Term f (k₁={k1}, k₂={k2})')
    axes[0, 0].set_xlabel('x')
    axes[0, 0].set_ylabel('y')
    cbar0 = plt.colorbar(im0, ax=axes[0, 0])
    cbar0.set_label('f(x,y)')
    
    # FEM solution (normalized)
    im1 = axes[0, 1].contourf(X, Y, u_fem, levels=50, cmap='RdBu_r', vmin=-1, vmax=1)
    axes[0, 1].set_title(f'Normalized FEM Solution ({N}x{N})')
    axes[0, 1].set_xlabel('x')
    axes[0, 1].set_ylabel('y')
    cbar1 = plt.colorbar(im1, ax=axes[0, 1])
    cbar1.set_label('u(x,y) normalized')
    
    # Exact solution (normalized)
    im2 = axes[1, 0].contourf(X, Y, u_exact, levels=50, cmap='RdBu_r', vmin=-1, vmax=1)
    axes[1, 0].set_title(f'Normalized Exact Solution')
    axes[1, 0].set_xlabel('x')
    axes[1, 0].set_ylabel('y')
    cbar2 = plt.colorbar(im2, ax=axes[1, 0])
    cbar2.set_label('u(x,y) normalized')
    
    # Error
    error = np.abs(u_fem - u_exact)
    im3 = axes[1, 1].contourf(X, Y, error, levels=50, cmap='hot')
    axes[1, 1].set_title(f'Absolute Error (normalized)')
    axes[1, 1].set_xlabel('x')
    axes[1, 1].set_ylabel('y')
    cbar3 = plt.colorbar(im3, ax=axes[1, 1])
    cbar3.set_label('|error|')
    
    # Add text annotation about sign inversion
    fig.text(0.5, 0.02, 'Note: Solution has opposite sign to source term (∇²u = f)', 
             ha='center', fontsize=12, style='italic')
    
    plt.tight_layout()
    return fig

def convergence_study_normalized(grid_sizes, k1=1, k2=1):
    """
    Perform convergence study for different grid sizes with normalized solutions
    """
    errors_L2 = []
    errors_Linf = []
    h_values = []
    scale_factors = []
    
    print(f"\nNormalized Convergence Study for k1={k1}, k2={k2} (∇²u = f)")
    print("="*60)
    
    for N in grid_sizes:
        print(f"Solving Poisson equation with {N}x{N} grid...")
        start_time = time.time()
        
        X, Y, u_fem, u_exact, error_L2, error_Linf, psnr, h, scale_factor, f = solve_poisson_fem_normalized(N, k1, k2)
        
        solve_time = time.time() - start_time
        errors_L2.append(error_L2)
        errors_Linf.append(error_Linf)
        h_values.append(h)
        scale_factors.append(scale_factor)
        
        print(f"  Solve time: {solve_time:.3f} seconds")
        print(f"  Original solution scale: {scale_factor:.6f}")
        print(f"  L2 error (normalized): {error_L2:.6e}")
        print(f"  L∞ error (normalized): {error_Linf:.6e}")
        print(f"  PSNR: {psnr:.2f} dB")
        
        # Plot results for this resolution
        fig = plot_results_normalized(X, Y, u_fem, u_exact, f, N, k1, k2)
        plt.savefig(f'poisson_fem_positive_{N}x{N}_k{k1}_{k2}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    # Calculate convergence rates
    print("\nConvergence Rates (Normalized):")
    print("-"*60)
    for i in range(1, len(grid_sizes)):
        rate_L2 = np.log(errors_L2[i-1] / errors_L2[i]) / np.log(h_values[i-1] / h_values[i])
        rate_Linf = np.log(errors_Linf[i-1] / errors_Linf[i]) / np.log(h_values[i-1] / h_values[i])
        print(f"{grid_sizes[i-1]}x{grid_sizes[i-1]} to {grid_sizes[i]}x{grid_sizes[i]}: "
              f"L2 rate = {rate_L2:.3f}, L∞ rate = {rate_Linf:.3f}")
    
    return errors_L2, errors_Linf, h_values, scale_factors

def plot_comparison_negative_positive():
    """
    Create a comparison plot showing the difference between -∇²u = f and ∇²u = f
    """
    # Create a simple example
    N = 100
    k1, k2 = 2, 2
    x = np.linspace(0, 1, N)
    y = np.linspace(0, 1, N)
    X, Y = np.meshgrid(x, y)
    
    # Source term
    f = np.sin(2 * np.pi * k1 * X) * np.sin(2 * np.pi * k2 * Y)
    
    # Solutions
    u_negative = f / (4 * np.pi**2 * (k1**2 + k2**2))  # -∇²u = f
    u_positive = -f / (4 * np.pi**2 * (k1**2 + k2**2))  # ∇²u = f
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Source term
    im0 = axes[0].contourf(X, Y, f, levels=50, cmap='RdBu_r')
    axes[0].set_title('Source Term f(x,y)')
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('y')
    plt.colorbar(im0, ax=axes[0], label='f')
    
    # Solution for -∇²u = f
    im1 = axes[1].contourf(X, Y, u_negative, levels=50, cmap='RdBu_r')
    axes[1].set_title('Solution: -∇²u = f')
    axes[1].set_xlabel('x')
    axes[1].set_ylabel('y')
    plt.colorbar(im1, ax=axes[1], label='u')
    
    # Solution for ∇²u = f
    im2 = axes[2].contourf(X, Y, u_positive, levels=50, cmap='RdBu_r')
    axes[2].set_title('Solution: ∇²u = f')
    axes[2].set_xlabel('x')
    axes[2].set_ylabel('y')
    plt.colorbar(im2, ax=axes[2], label='u')
    
    plt.suptitle(f'Comparison: Effect of Laplacian Sign (k₁={k1}, k₂={k2})', fontsize=14)
    plt.tight_layout()
    plt.savefig('poisson_equation_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    # Analyze equation change
    analyze_equation_change()
    
    # Create comparison plot
    plot_comparison_negative_positive()
    
    # Define grid sizes for convergence study
    grid_sizes = [64, 128, 256, 512]
    
    # Test different k values
    k_values = [(1, 1), (2, 2), (3, 3), (2, 3), (4, 5)]
    
    all_results = {}
    
    for k1, k2 in k_values:
        errors_L2, errors_Linf, h_values, scale_factors = convergence_study_normalized(grid_sizes, k1, k2)
        all_results[(k1, k2)] = {
            'errors_L2': errors_L2,
            'errors_Linf': errors_Linf,
            'h_values': h_values,
            'scale_factors': scale_factors
        }
    
    # Create summary plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # L2 error convergence
    for (k1, k2), results in all_results.items():
        ax1.loglog(results['h_values'], results['errors_L2'], 'o-', 
                   label=f'k₁={k1}, k₂={k2}', linewidth=2, markersize=8)
    
    # Add reference line for O(h²)
    h_ref = all_results[(1,1)]['h_values']
    ax1.loglog(h_ref, [h**2 * 0.001 for h in h_ref], 'k--', label='O(h²)', alpha=0.5)
    
    ax1.set_xlabel('Grid spacing h')
    ax1.set_ylabel('L₂ Error (normalized solutions)')
    ax1.set_title('L₂ Error Convergence for ∇²u = f')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Solution scaling vs k
    k_total = [k1**2 + k2**2 for k1, k2 in k_values]
    theoretical_scale = [1.0 / (4 * np.pi**2 * k) for k in k_total]
    actual_scale = [results['scale_factors'][0] for results in all_results.values()]
    
    ax2.semilogy(k_total, theoretical_scale, 'o-', label='Theoretical: 1/(4π²(k₁²+k₂²))', 
                 linewidth=2, markersize=8)
    ax2.semilogy(k_total, actual_scale, 's--', label='Actual max|u|', 
                 linewidth=2, markersize=8)
    ax2.set_xlabel('k₁² + k₂²')
    ax2.set_ylabel('Solution Scale Factor')
    ax2.set_title('Solution Amplitude vs Frequency (∇²u = f)')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('poisson_fem_positive_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("\n\nSummary: For ∇²u = f, the solution has OPPOSITE sign to the source term.")
    print("This creates an inverted pattern where peaks in f become valleys in u.")