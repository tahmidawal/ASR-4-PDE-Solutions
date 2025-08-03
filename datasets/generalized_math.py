import torch
import numpy as np
from torch.utils.data import Dataset
from scipy.ndimage import gaussian_filter
from scipy import special

from datasets import register


@register('generalized-math')
class GeneralizedMathDataset(Dataset):
    """
    Generalized dataset for diverse mathematical functions including:
    - Sine functions (single, pairs, superpositions)
    - Gaussian Random Fields
    - Polynomial surfaces
    - Heat/wave equation solutions
    - Smoothed discontinuous functions
    """
    
    def __init__(self, resolution=384, num_functions=1000, repeat=1, 
                 cache='in_memory', function_weights=None):
        """
        Args:
            resolution: Resolution of generated functions
            num_functions: Number of functions to generate
            repeat: Number of times to repeat the dataset
            cache: Caching strategy ('in_memory' or 'none')
            function_weights: Dict of weights for each function type
        """
        self.resolution = resolution
        self.num_functions = num_functions
        self.repeat = repeat
        self.cache = cache
        
        # Default weights if not provided
        if function_weights is None:
            self.function_weights = {
                'sine_single': 0.15,      # 15% single sine
                'sine_pair': 0.15,        # 15% non-diagonal sine pairs
                'sine_superposition': 0.20, # 20% sine superpositions
                'grf': 0.20,              # 20% Gaussian Random Fields
                'polynomial': 0.15,       # 15% polynomials
                'heat_wave': 0.10,        # 10% heat/wave solutions
                'discontinuous': 0.05     # 5% discontinuous
            }
        else:
            self.function_weights = function_weights
            
        # Normalize weights
        total = sum(self.function_weights.values())
        self.function_weights = {k: v/total for k, v in self.function_weights.items()}
        
        # Create function type distribution
        self.function_types = []
        self.function_generators = {
            'sine_single': self._generate_sine_single,
            'sine_pair': self._generate_sine_pair,
            'sine_superposition': self._generate_sine_superposition,
            'sine_step': self._generate_sine_step,
            'sine_grf': self._generate_sine_grf,
            'grf': self._generate_grf,
            'polynomial': self._generate_polynomial,
            'heat_wave': self._generate_heat_wave,
            'discontinuous': self._generate_discontinuous
        }
        
        # Assign function types based on weights
        for func_type, weight in self.function_weights.items():
            count = int(num_functions * weight)
            self.function_types.extend([func_type] * count)
        
        # Fill remaining with most common type
        while len(self.function_types) < num_functions:
            self.function_types.append('sine_superposition')
        
        # Shuffle for good distribution
        np.random.shuffle(self.function_types)
        
        print(f"Generalized Math Dataset initialized:")
        for func_type, weight in self.function_weights.items():
            print(f"  {func_type}: {weight*100:.1f}% ({int(num_functions*weight)} functions)")
        
        # Pre-generate if caching
        if cache == 'in_memory':
            self.functions = []
            for i in range(num_functions):
                func = self._generate_function(i)
                self.functions.append(func)
    
    def _generate_function(self, idx):
        """Generate a mathematical function based on assigned type"""
        func_type = self.function_types[idx]
        generator = self.function_generators[func_type]
        return generator()
    
    def _generate_sine_single(self):
        """Generate single sine function sin(2πkx)sin(2πky)"""
        k = np.random.randint(1, 9)  # k from 1 to 8
        
        x = np.linspace(-1, 1, self.resolution)
        y = np.linspace(-1, 1, self.resolution)
        X, Y = np.meshgrid(x, y)
        
        func = np.sin(2 * np.pi * k * X) * np.sin(2 * np.pi * k * Y)
        
        return torch.FloatTensor(func).unsqueeze(0)
    
    def _generate_sine_pair(self):
        """Generate non-diagonal sine pair sin(2πk1x)sin(2πk2y)"""
        k1 = np.random.randint(1, 9)
        k2 = np.random.randint(1, 9)
        while k1 == k2:  # Ensure non-diagonal
            k2 = np.random.randint(1, 9)
        
        x = np.linspace(-1, 1, self.resolution)
        y = np.linspace(-1, 1, self.resolution)
        X, Y = np.meshgrid(x, y)
        
        func = np.sin(2 * np.pi * k1 * X) * np.sin(2 * np.pi * k2 * Y)
        
        return torch.FloatTensor(func).unsqueeze(0)
    
    def _generate_sine_superposition(self):
        """Generate superposition of 2-4 sine functions"""
        n_components = np.random.randint(2, 5)
        
        x = np.linspace(-1, 1, self.resolution)
        y = np.linspace(-1, 1, self.resolution)
        X, Y = np.meshgrid(x, y)
        
        func = np.zeros_like(X)
        
        # Random weights
        weights = np.random.rand(n_components)
        weights /= weights.sum()
        
        # Generate k pairs
        k_pairs = []
        for _ in range(n_components):
            k1 = np.random.randint(1, 9)
            k2 = np.random.randint(1, 9)
            k_pairs.append((k1, k2))
        
        # Create superposition
        for i, (k1, k2) in enumerate(k_pairs):
            phase1 = np.random.uniform(0, 2*np.pi)
            phase2 = np.random.uniform(0, 2*np.pi)
            func += weights[i] * np.sin(2*np.pi*k1*X + phase1) * np.sin(2*np.pi*k2*Y + phase2)
        
        return torch.FloatTensor(func).unsqueeze(0)
    
    def _generate_grf(self):
        """Generate Gaussian Random Field using spectral method"""
        # Power spectrum parameters
        alpha = np.random.uniform(1.5, 3.5)  # Spectral slope
        scale = np.random.uniform(0.1, 0.5)  # Correlation length
        
        # Create frequency grid
        kx = np.fft.fftfreq(self.resolution, d=2.0/self.resolution)
        ky = np.fft.fftfreq(self.resolution, d=2.0/self.resolution)
        kx, ky = np.meshgrid(kx, ky)
        k = np.sqrt(kx**2 + ky**2)
        
        # Power spectrum: P(k) ~ k^(-alpha)
        power_spectrum = np.where(k > 0, (k * scale)**(-alpha), 0)
        power_spectrum[0, 0] = 0  # Zero mean
        
        # Generate random phases
        phases = np.random.uniform(0, 2*np.pi, (self.resolution, self.resolution))
        
        # Create complex field in Fourier space
        fourier_field = np.sqrt(power_spectrum) * np.exp(1j * phases)
        
        # Ensure Hermitian symmetry for real output
        fourier_field[self.resolution//2:, :] = np.conj(fourier_field[self.resolution//2:0:-1, :])
        
        # Inverse FFT to get real space field
        field = np.real(np.fft.ifft2(fourier_field))
        
        # Normalize to [-1, 1]
        field = 2 * (field - field.min()) / (field.max() - field.min()) - 1
        
        return torch.FloatTensor(field).unsqueeze(0)
    
    def _generate_polynomial(self):
        """Generate 2D polynomial surface"""
        x = np.linspace(-1, 1, self.resolution)
        y = np.linspace(-1, 1, self.resolution)
        X, Y = np.meshgrid(x, y)
        
        max_degree = 5
        func = np.zeros_like(X)
        n_terms = np.random.randint(3, 7)
        
        for _ in range(n_terms):
            deg_x = np.random.randint(0, max_degree + 1)
            deg_y = np.random.randint(0, max_degree + 1)
            coeff = np.random.uniform(-0.5, 0.5)
            func += coeff * (X**deg_x) * (Y**deg_y)
        
        # Normalize to [-1, 1]
        if func.max() - func.min() > 1e-8:
            func = 2 * (func - func.min()) / (func.max() - func.min()) - 1
        
        return torch.FloatTensor(func).unsqueeze(0)
    
    def _generate_heat_wave(self):
        """Generate heat or wave equation solution"""
        x = np.linspace(-1, 1, self.resolution)
        y = np.linspace(-1, 1, self.resolution)
        X, Y = np.meshgrid(x, y)
        
        if np.random.rand() > 0.5:
            # Heat equation solution
            # Initial condition: sum of Gaussians
            n_sources = np.random.randint(1, 4)
            initial = np.zeros_like(X)
            
            for _ in range(n_sources):
                x0 = np.random.uniform(-0.8, 0.8)
                y0 = np.random.uniform(-0.8, 0.8)
                sigma = np.random.uniform(0.05, 0.2)
                amp = np.random.uniform(0.5, 1.0)
                initial += amp * np.exp(-((X-x0)**2 + (Y-y0)**2) / (2*sigma**2))
            
            # Apply diffusion
            time = np.random.uniform(0.01, 0.1)
            sigma_diffusion = np.sqrt(2 * time) * self.resolution / 4
            func = gaussian_filter(initial, sigma=sigma_diffusion)
        else:
            # Wave equation - standing wave
            m = np.random.randint(1, 6)
            n = np.random.randint(1, 6)
            time = np.random.uniform(0, 2*np.pi)
            omega = np.pi * np.sqrt(m**2 + n**2)
            
            func = np.sin(m * np.pi * (X + 1) / 2) * np.sin(n * np.pi * (Y + 1) / 2) * np.cos(omega * time)
        
        # Normalize
        if func.max() - func.min() > 1e-8:
            func = 2 * (func - func.min()) / (func.max() - func.min()) - 1
        
        return torch.FloatTensor(func).unsqueeze(0)
    
    def _generate_discontinuous(self):
        """Generate smoothed discontinuous function"""
        x = np.linspace(-1, 1, self.resolution)
        y = np.linspace(-1, 1, self.resolution)
        X, Y = np.meshgrid(x, y)
        
        func_type = np.random.choice(['circles', 'stripes', 'checkerboard'])
        
        if func_type == 'circles':
            # Concentric circles
            R = np.sqrt(X**2 + Y**2)
            freq = np.random.randint(3, 8)
            func = np.sign(np.sin(freq * np.pi * R))
        elif func_type == 'stripes':
            # Diagonal stripes
            angle = np.random.uniform(0, np.pi)
            freq = np.random.randint(3, 8)
            Z = X * np.cos(angle) + Y * np.sin(angle)
            func = np.sign(np.sin(freq * np.pi * Z))
        else:
            # Checkerboard
            freq = np.random.randint(2, 6)
            func = np.sign(np.sin(freq * np.pi * X) * np.sin(freq * np.pi * Y))
        
        # Smooth with small Gaussian
        sigma = np.random.uniform(0.5, 1.5)
        func = gaussian_filter(func, sigma=sigma)
        
        return torch.FloatTensor(func).unsqueeze(0)
    
    def __len__(self):
        return self.num_functions * self.repeat
    
    def __getitem__(self, idx):
        actual_idx = idx % self.num_functions
        
        if self.cache == 'in_memory':
            return self.functions[actual_idx]
        else:
            return self._generate_function(actual_idx)
    
    def _generate_sine_step(self):
        """Generate step function from sine superposition"""
        # First generate a sine superposition
        n_components = np.random.randint(2, 5)
        
        x = np.linspace(-1, 1, self.resolution)
        y = np.linspace(-1, 1, self.resolution)
        X, Y = np.meshgrid(x, y)
        
        func = np.zeros_like(X)
        
        # Random weights
        weights = np.random.rand(n_components)
        weights /= weights.sum()
        
        # Generate k pairs
        k_pairs = []
        for _ in range(n_components):
            k1 = np.random.randint(1, 9)
            k2 = np.random.randint(1, 9)
            k_pairs.append((k1, k2))
        
        # Create superposition
        for i, (k1, k2) in enumerate(k_pairs):
            phase1 = np.random.uniform(0, 2*np.pi)
            phase2 = np.random.uniform(0, 2*np.pi)
            func += weights[i] * np.sin(2*np.pi*k1*X + phase1) * np.sin(2*np.pi*k2*Y + phase2)
        
        # Convert to step function
        threshold = np.random.uniform(-0.2, 0.2)  # Random threshold
        step_func = np.where(func > threshold, 1.0, -1.0)
        
        # Optional smoothing
        if np.random.rand() > 0.5:
            sigma = np.random.uniform(0.5, 1.5)
            step_func = gaussian_filter(step_func, sigma=sigma)
        
        return torch.FloatTensor(step_func).unsqueeze(0)
    
    def _generate_sine_grf(self):
        """Generate GRF using sine superposition as basis"""
        # Generate sine superposition
        n_components = np.random.randint(3, 6)
        
        x = np.linspace(-1, 1, self.resolution)
        y = np.linspace(-1, 1, self.resolution)
        X, Y = np.meshgrid(x, y)
        
        # Create multiple sine layers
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
        
        # Combine layers with random weights to create GRF-like pattern
        weights = np.random.exponential(scale=0.5, size=n_components)
        weights /= weights.sum()
        
        func = np.zeros_like(X)
        for i, layer in enumerate(layers):
            # Apply random spatial modulation
            modulation = np.exp(-((X**2 + Y**2) * np.random.uniform(0.1, 1.0)))
            func += weights[i] * layer * modulation
        
        # Add some noise for texture
        noise = np.random.randn(*X.shape) * 0.1
        func += gaussian_filter(noise, sigma=2.0)
        
        # Normalize
        if func.max() - func.min() > 1e-8:
            func = 2 * (func - func.min()) / (func.max() - func.min()) - 1
        
        return torch.FloatTensor(func).unsqueeze(0)