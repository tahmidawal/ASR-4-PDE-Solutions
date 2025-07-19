import torch
import torch.nn.functional as F
import numpy as np
from scipy.sparse.linalg import spsolve
from scipy.sparse import diags, kron, eye
import random

from datasets import register
from .pde_solution_dataset import create_5_point_stencil_matrix, normalize_to_unit_range


def create_gaussian_source(X, Y, centers, widths, amplitudes):
    """Create a sum of Gaussian sources"""
    f = np.zeros_like(X)
    for c, w, a in zip(centers, widths, amplitudes):
        f += a * np.exp(-((X - c[0])**2 + (Y - c[1])**2) / (2 * w**2))
    return f


def create_polynomial_source(X, Y, coeffs):
    """Create polynomial source function"""
    f = np.zeros_like(X)
    for i, row in enumerate(coeffs):
        for j, c in enumerate(row):
            f += c * (X**i) * (Y**j)
    return f


def create_mixed_source(X, Y, k1, k2):
    """Create mixed sin/cos source"""
    f = np.sin(2 * np.pi * k1 * X) * np.cos(2 * np.pi * k2 * Y)
    f += np.cos(2 * np.pi * k2 * X) * np.sin(2 * np.pi * k1 * Y)
    return f / 2


def create_superposition_source(X, Y, k_pairs):
    """Create superposition of multiple frequencies"""
    f = np.zeros_like(X)
    for k1, k2, phase1, phase2 in k_pairs:
        f += np.sin(2 * np.pi * k1 * X + phase1) * np.sin(2 * np.pi * k2 * Y + phase2)
    return f / len(k_pairs)


@register('pde-solution-attention-diverse')
class PDESolutionAttentionDiverseDataset(torch.utils.data.Dataset):
    """Diverse PDE dataset with various source functions and boundary conditions"""
    
    def __init__(self, k_values=[1, 2, 3, 4, 5, 6], fem_resolution=64,
                 target_resolution=256, source_resolution=256,
                 num_functions=1000, function_types=['sin'],
                 noise_level=0.0, boundary_types=['dirichlet'],
                 cache='in_memory'):
        
        self.k_values = k_values
        self.fem_resolution = fem_resolution
        self.target_resolution = target_resolution
        self.source_resolution = source_resolution
        self.num_functions = num_functions
        self.function_types = function_types
        self.noise_level = noise_level
        self.boundary_types = boundary_types
        self.cache = cache
        
        # Pre-compute FEM matrix
        self.A, self.h = create_5_point_stencil_matrix(fem_resolution)
        
        # Generate all k combinations
        self.k_combinations = [(k1, k2) for k1 in k_values for k2 in k_values]
        
        # Pre-generate if caching
        if cache == 'in_memory':
            self.cached_data = []
            print(f"Pre-generating {num_functions} diverse PDE solutions...")
            for i in range(num_functions):
                if i % 1000 == 0:
                    print(f"Generated {i}/{num_functions}")
                self.cached_data.append(self._generate_solutions(i))
    
    def _generate_source_function(self, X, Y, idx):
        """Generate diverse source functions"""
        # Choose function type
        func_type = random.choice(self.function_types)
        
        if func_type == 'sin':
            k1, k2 = self.k_combinations[idx % len(self.k_combinations)]
            f = np.sin(2 * np.pi * k1 * X) * np.sin(2 * np.pi * k2 * Y)
            return f, k1, k2
            
        elif func_type == 'cos':
            k1, k2 = self.k_combinations[idx % len(self.k_combinations)]
            f = np.cos(2 * np.pi * k1 * X) * np.cos(2 * np.pi * k2 * Y)
            return f, k1, k2
            
        elif func_type == 'mixed':
            k1, k2 = self.k_combinations[idx % len(self.k_combinations)]
            f = create_mixed_source(X, Y, k1, k2)
            return f, k1, k2
            
        elif func_type == 'superposition':
            # Superposition of multiple frequencies
            n_components = random.randint(2, 4)  # Reduced from 5 for simplicity
            k_pairs = []
            for _ in range(n_components):
                k1 = random.choice(self.k_values)
                k2 = random.choice(self.k_values)
                phase1 = random.uniform(0, 2 * np.pi)
                phase2 = random.uniform(0, 2 * np.pi)
                k_pairs.append((k1, k2, phase1, phase2))
            f = create_superposition_source(X, Y, k_pairs)
            # Return average k values for superposition
            avg_k1 = np.mean([k[0] for k in k_pairs])
            avg_k2 = np.mean([k[1] for k in k_pairs])
            return f, avg_k1, avg_k2
    
    def _solve_pde_with_boundary(self, f_vec, boundary_type='dirichlet'):
        """Solve PDE with different boundary conditions"""
        if boundary_type == 'dirichlet':
            # Standard Dirichlet (zero) boundary conditions
            u_vec = spsolve(self.A, f_vec)
            
        elif boundary_type == 'neumann':
            # Modify matrix for Neumann (zero gradient) boundary conditions
            # This is a simplified version - proper implementation would modify the stencil
            A_neumann = self.A.copy()
            # Add small regularization to make it non-singular
            A_neumann += 1e-10 * eye(A_neumann.shape[0])
            u_vec = spsolve(A_neumann, f_vec)
            
        elif boundary_type == 'mixed':
            # Mixed boundary conditions (Dirichlet on two sides, Neumann on two)
            # Simplified implementation
            u_vec = spsolve(self.A, f_vec)
            # Apply some post-processing to simulate mixed conditions
            u_2d = u_vec.reshape((self.fem_resolution, self.fem_resolution))
            u_2d[0, :] *= 0.5  # Reduce influence at boundaries
            u_2d[-1, :] *= 0.5
            u_vec = u_2d.reshape(-1)
        
        return u_vec
    
    def _generate_solutions(self, idx):
        """Generate FEM solution, analytical approximation, and source term"""
        # Generate coordinates
        N = self.fem_resolution
        h = self.h
        x_fem = np.linspace(h, 1 - h, N)
        y_fem = np.linspace(h, 1 - h, N)
        X_fem, Y_fem = np.meshgrid(x_fem, y_fem)
        
        # Generate diverse source function
        f_fem, k1, k2 = self._generate_source_function(X_fem, Y_fem, idx)
        
        # Add noise if specified
        if self.noise_level > 0:
            noise = np.random.randn(*f_fem.shape) * self.noise_level
            f_fem += noise
        
        # Choose boundary condition type
        boundary_type = random.choice(self.boundary_types)
        
        # Solve PDE
        f_vec = f_fem.reshape(-1, order='C')
        u_vec = self._solve_pde_with_boundary(f_vec, boundary_type)
        u_fem = u_vec.reshape((N, N), order='C')
        
        # Normalize FEM solution
        u_fem_norm = normalize_to_unit_range(u_fem)
        fem_tensor = torch.FloatTensor(u_fem_norm).unsqueeze(0)
        
        # Generate high-resolution analytical approximation
        # For diverse functions, we use the FEM solution as ground truth
        # interpolated to high resolution
        u_fem_tensor = torch.FloatTensor(u_fem_norm).unsqueeze(0).unsqueeze(0)
        analytical_tensor = F.interpolate(u_fem_tensor, 
                                        size=(self.target_resolution, self.target_resolution),
                                        mode='bicubic', align_corners=False)
        analytical_tensor = analytical_tensor.squeeze(0)
        
        # Add some smoothing to the analytical solution
        # This simulates the continuous nature of the true solution
        kernel_size = 5
        sigma = 1.0
        kernel = torch.ones(1, 1, kernel_size, kernel_size) / (kernel_size * kernel_size)
        analytical_tensor = F.conv2d(analytical_tensor.unsqueeze(0), kernel, padding=kernel_size//2)
        analytical_tensor = analytical_tensor.squeeze(0)
        
        # Generate high-resolution source term
        x_source = np.linspace(0, 1, self.source_resolution)
        y_source = np.linspace(0, 1, self.source_resolution)
        X_source, Y_source = np.meshgrid(x_source, y_source)
        f_source, _, _ = self._generate_source_function(X_source, Y_source, idx)
        
        # Normalize source term
        f_source_norm = normalize_to_unit_range(f_source)
        source_tensor = torch.FloatTensor(f_source_norm).unsqueeze(0)
        
        return fem_tensor, analytical_tensor, source_tensor, k1, k2
    
    def __len__(self):
        return self.num_functions
    
    def __getitem__(self, idx):
        if self.cache == 'in_memory':
            fem_sol, analytical_sol, source_term, k1, k2 = self.cached_data[idx]
        else:
            fem_sol, analytical_sol, source_term, k1, k2 = self._generate_solutions(idx)
        
        # Return with keys expected by the wrapper
        return {
            'fem_solution': fem_sol,
            'analytical_solution': analytical_sol,
            'source_term': source_term,
            'k1': k1,
            'k2': k2
        } 