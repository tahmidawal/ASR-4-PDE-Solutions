import torch
import numpy as np
from torch.utils.data import Dataset
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from datasets import register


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
    # Main diagonal: -4/h² for positive Laplacian
    main_diag = -4.0 / h2 * np.ones(n)
    
    # Off-diagonals: 1/h²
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


def normalize_to_unit_range(u):
    """Normalize solution to [-1, 1] range"""
    u_max = np.max(np.abs(u))
    if u_max > 0:
        return u / u_max
    return u


@register('pde-solution-attention')
class PDESolutionAttentionDataset(Dataset):
    """
    Dataset for PDE solutions with source term for attention-based model
    Returns:
    - FEM solution at 64x64
    - Analytical solution at high resolution
    - Source term at high resolution (for attention)
    - k1, k2 values
    """
    
    def __init__(self, k_values=[1, 2, 3, 4, 5, 6], fem_resolution=64, 
                 target_resolution=256, source_resolution=256,
                 num_functions=1000, repeat=1, cache='in_memory'):
        """
        Args:
            k_values: List of frequency values for k1 and k2
            fem_resolution: Resolution for FEM solver (fixed at 64)
            target_resolution: Resolution for analytical solution
            source_resolution: Resolution for source term (can be different from target)
            num_functions: Number of functions to generate
            repeat: Number of times to repeat the dataset
            cache: Caching strategy ('in_memory', 'none')
        """
        self.k_values = k_values
        self.fem_resolution = fem_resolution
        self.target_resolution = target_resolution
        self.source_resolution = source_resolution
        self.num_functions = num_functions
        self.repeat = repeat
        self.cache = cache
        
        # Generate all k1, k2 combinations
        self.k_combinations = []
        for k1 in k_values:
            for k2 in k_values:
                self.k_combinations.append((k1, k2))
        
        print(f"PDE solution attention dataset: Using {len(self.k_combinations)} combinations")
        print(f"FEM: {fem_resolution}x{fem_resolution}, Target: {target_resolution}x{target_resolution}")
        print(f"Source: {source_resolution}x{source_resolution}")
        
        # Pre-compute FEM matrix (same for all functions)
        self.A, self.h = create_5_point_stencil_matrix(fem_resolution)
        
        # Pre-generate functions if caching in memory
        if cache == 'in_memory':
            self.fem_solutions = []
            self.analytical_solutions = []
            self.source_terms = []
            self.k_values_list = []
            for i in range(num_functions):
                fem_sol, analytical_sol, source_term, (k1, k2) = self._generate_solutions(i)
                self.fem_solutions.append(fem_sol)
                self.analytical_solutions.append(analytical_sol)
                self.source_terms.append(source_term)
                self.k_values_list.append((k1, k2))
    
    def _generate_solutions(self, idx):
        """Generate FEM solution, analytical solution, and source term"""
        # Select k1, k2 combination
        k1, k2 = self.k_combinations[idx % len(self.k_combinations)]
        
        # 1. Generate FEM solution at 64x64
        N = self.fem_resolution
        h = self.h
        x_fem = np.linspace(h, 1 - h, N)
        y_fem = np.linspace(h, 1 - h, N)
        X_fem, Y_fem = np.meshgrid(x_fem, y_fem)
        
        # Evaluate source term at interior points
        f_fem = np.sin(2 * np.pi * k1 * X_fem) * np.sin(2 * np.pi * k2 * Y_fem)
        
        # Convert to column vector (row-major ordering)
        f_vec = f_fem.reshape(-1, order='C')
        
        # Solve the linear system Au = f
        u_vec = spsolve(self.A, f_vec)
        
        # Reshape back to 2D
        u_fem = u_vec.reshape((N, N), order='C')
        
        # Normalize FEM solution to [-1, 1]
        u_fem_norm = normalize_to_unit_range(u_fem)
        
        # Convert to tensor with channel dimension
        fem_tensor = torch.FloatTensor(u_fem_norm).unsqueeze(0)  # (1, 64, 64)
        
        # 2. Generate analytical solution at target resolution
        x_analytical = np.linspace(0, 1, self.target_resolution)
        y_analytical = np.linspace(0, 1, self.target_resolution)
        X_analytical, Y_analytical = np.meshgrid(x_analytical, y_analytical)
        
        # Analytical solution: u(x,y) = -sin(2πk₁x)sin(2πk₂y) / (4π²(k₁² + k₂²))
        u_analytical = -np.sin(2 * np.pi * k1 * X_analytical) * np.sin(2 * np.pi * k2 * Y_analytical) / (4 * np.pi**2 * (k1**2 + k2**2))
        
        # Normalize analytical solution to [-1, 1]
        u_analytical_norm = normalize_to_unit_range(u_analytical)
        
        # Convert to tensor with channel dimension
        analytical_tensor = torch.FloatTensor(u_analytical_norm).unsqueeze(0)  # (1, H, W)
        
        # 3. Generate source term at source resolution (for attention)
        x_source = np.linspace(0, 1, self.source_resolution)
        y_source = np.linspace(0, 1, self.source_resolution)
        X_source, Y_source = np.meshgrid(x_source, y_source)
        
        # Source term: f(x,y) = sin(2πk₁x)sin(2πk₂y)
        f_source = np.sin(2 * np.pi * k1 * X_source) * np.sin(2 * np.pi * k2 * Y_source)
        
        # Normalize source term
        f_source_norm = f_source  # Keep in [-1, 1] naturally
        
        # Convert to tensor with channel dimension
        source_tensor = torch.FloatTensor(f_source_norm).unsqueeze(0)  # (1, source_res, source_res)
        
        return fem_tensor, analytical_tensor, source_tensor, (k1, k2)
    
    def __len__(self):
        return self.num_functions * self.repeat
    
    def __getitem__(self, idx):
        # Handle repeat
        actual_idx = idx % self.num_functions
        
        if self.cache == 'in_memory':
            fem = self.fem_solutions[actual_idx]
            analytical = self.analytical_solutions[actual_idx]
            source = self.source_terms[actual_idx]
            k1, k2 = self.k_values_list[actual_idx]
        else:
            fem, analytical, source, (k1, k2) = self._generate_solutions(actual_idx)
        
        return {
            'fem_solution': fem,
            'analytical_solution': analytical,
            'source_term': source,
            'k1': k1,
            'k2': k2
        } 