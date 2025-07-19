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

def solve_poisson_fem(N, k1=1, k2=1):
    """
    Solve the Poisson equation -∇²u = f using FEM with 5-point stencil
    
    N: number of interior grid points in each direction
    k1, k2: wave numbers for the source term
    """
    print(f"Solving Poisson equation with {N}x{N} grid...")
    start_time = time.time()
    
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
    
    solve_time = time.time() - start_time
    print(f"  Solve time: {solve_time:.3f} seconds")
    print(f"  L2 error: {error_L2:.6e}")
    print(f"  L∞ error: {error_Linf:.6e}")
    
    return X, Y, u_fem, u_exact, error_L2, error_Linf, h

def plot_results(X, Y, u_fem, u_exact, N):
    """
    Plot the FEM solution, exact solution, and error
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # FEM solution
    im1 = axes[0].contourf(X, Y, u_fem, levels=50, cmap='viridis')
    axes[0].set_title(f'FEM Solution ({N}x{N})')
    axes[0].set_xlabel('x')
    axes[0].set_ylabel('y')
    plt.colorbar(im1, ax=axes[0])
    
    # Exact solution
    im2 = axes[1].contourf(X, Y, u_exact, levels=50, cmap='viridis')
    axes[1].set_title(f'Exact Solution')
    axes[1].set_xlabel('x')
    axes[1].set_ylabel('y')
    plt.colorbar(im2, ax=axes[1])
    
    # Error
    error = np.abs(u_fem - u_exact)
    im3 = axes[2].contourf(X, Y, error, levels=50, cmap='hot')
    axes[2].set_title(f'Absolute Error')
    axes[2].set_xlabel('x')
    axes[2].set_ylabel('y')
    plt.colorbar(im3, ax=axes[2])
    
    plt.tight_layout()
    return fig

def convergence_study(grid_sizes, k1=1, k2=1):
    """
    Perform convergence study for different grid sizes
    """
    errors_L2 = []
    errors_Linf = []
    h_values = []
    
    print(f"\nConvergence Study for k1={k1}, k2={k2}")
    print("="*60)
    
    for N in grid_sizes:
        X, Y, u_fem, u_exact, error_L2, error_Linf, h = solve_poisson_fem(N, k1, k2)
        errors_L2.append(error_L2)
        errors_Linf.append(error_Linf)
        h_values.append(h)
        
        # Plot results for this resolution
        fig = plot_results(X, Y, u_fem, u_exact, N)
        plt.savefig(f'FEM_plots/poisson_fem_{N}x{N}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    # Calculate convergence rates
    print("\nConvergence Rates:")
    print("-"*60)
    for i in range(1, len(grid_sizes)):
        rate_L2 = np.log(errors_L2[i-1] / errors_L2[i]) / np.log(h_values[i-1] / h_values[i])
        rate_Linf = np.log(errors_Linf[i-1] / errors_Linf[i]) / np.log(h_values[i-1] / h_values[i])
        print(f"{grid_sizes[i-1]}x{grid_sizes[i-1]} to {grid_sizes[i]}x{grid_sizes[i]}: "
              f"L2 rate = {rate_L2:.3f}, L∞ rate = {rate_Linf:.3f}")
    
    # Plot convergence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # L2 error
    ax1.loglog(h_values, errors_L2, 'o-', label='L2 error')
    ax1.loglog(h_values, [h**2 for h in h_values], 'k--', label='O(h²)')
    ax1.set_xlabel('Grid spacing h')
    ax1.set_ylabel('L2 Error')
    ax1.set_title('L2 Error Convergence')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # L∞ error
    ax2.loglog(h_values, errors_Linf, 'o-', label='L∞ error')
    ax2.loglog(h_values, [h**2 for h in h_values], 'k--', label='O(h²)')
    ax2.set_xlabel('Grid spacing h')
    ax2.set_ylabel('L∞ Error')
    ax2.set_title('L∞ Error Convergence')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('FEM_plots/poisson_fem_convergence.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    return errors_L2, errors_Linf, h_values

if __name__ == "__main__":
    # Define grid sizes for convergence study
    grid_sizes = [64, 128, 256, 512]
    
    # Wave numbers for the source term
    k1, k2 = 1, 1
    
    # Perform convergence study
    errors_L2, errors_Linf, h_values = convergence_study(grid_sizes, k1, k2)
    
    # Print summary table
    print("\nSummary Table:")
    print("="*80)
    print(f"{'Grid Size':^12} | {'h':^12} | {'L2 Error':^15} | {'L∞ Error':^15}")
    print("-"*80)
    for i, N in enumerate(grid_sizes):
        print(f"{N:>5}x{N:<5} | {h_values[i]:^12.6f} | {errors_L2[i]:^15.6e} | {errors_Linf[i]:^15.6e}")
    print("="*80)