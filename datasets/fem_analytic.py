import numpy as np
import torch
from torch.utils.data import Dataset

from datasets import register
from eval_fem_analytical5 import AnalyticalPoissonSolver


@register('fem-analytic')
class FEMAnalyticDataset(Dataset):
    """
    Analytical PDE-based dataset producing HR scalar fields (1 x H x W).
    Classes: single_sine, sine_pairs, sine_superposition, sine_grf, fourier_grf
    Matches the API of generalized-math and supports function_weights.
    """

    def __init__(
        self,
        resolution: int = 384,
        num_functions: int = 1000,
        repeat: int = 1,
        cache: str = 'in_memory',
        function_weights: dict | None = None,
        # Frequency controls
        high_freq_bias: float = 0.5,  # Probability to sample high-frequency variant
        low_k_range: tuple[int, int] = (1, 8),
        high_k_range: tuple[int, int] = (8, 20),
        grf_cl_low: tuple[float, float] = (0.25, 0.5),   # higher corr length -> smoother
        grf_cl_high: tuple[float, float] = (0.10, 0.25), # lower corr length -> higher freq
        fourier_terms_low: tuple[int, int] = (8, 16),
        fourier_terms_high: tuple[int, int] = (16, 30),
    ):
        self.resolution = resolution
        self.num_functions = num_functions
        self.repeat = repeat
        self.cache = cache
        self.high_freq_bias = float(np.clip(high_freq_bias, 0.0, 1.0))
        self.low_k_range = low_k_range
        self.high_k_range = high_k_range
        self.grf_cl_low = grf_cl_low
        self.grf_cl_high = grf_cl_high
        self.fourier_terms_low = fourier_terms_low
        self.fourier_terms_high = fourier_terms_high

        # Default class weights if not provided (match existing config keys)
        if function_weights is None:
            self.function_weights = {
                'sine_single': 0.20,
                'sine_pair': 0.20,
                'sine_superposition': 0.20,
                'sine_grf': 0.20,
                'fourier_grf': 0.20,
            }
        else:
            self.function_weights = function_weights

        # Normalize weights
        total = sum(self.function_weights.values())
        self.function_weights = {k: v / total for k, v in self.function_weights.items()}

        # Build list of types to sample uniformly
        self.function_types = []
        for func_type, weight in self.function_weights.items():
            count = int(num_functions * weight)
            self.function_types.extend([func_type] * max(1, count))
        while len(self.function_types) < num_functions:
            # Fill with most common type
            self.function_types.append(max(self.function_weights, key=self.function_weights.get))
        
        self.rng = np.random.default_rng(12345)
        self.solver = AnalyticalPoissonSolver()

        if cache == 'in_memory':
            self.functions = []
            for i in range(num_functions):
                func = self._generate_function(i)
                self.functions.append(func)

    def __len__(self):
        return self.num_functions * self.repeat

    def __getitem__(self, idx):
        actual_idx = idx % self.num_functions
        if self.cache == 'in_memory':
            return self.functions[actual_idx]
        else:
            return self._generate_function(actual_idx)

    def _pick_k(self) -> int:
        if self.rng.random() < self.high_freq_bias:
            return int(self.rng.integers(self.high_k_range[0], self.high_k_range[1] + 1))
        else:
            return int(self.rng.integers(self.low_k_range[0], self.low_k_range[1] + 1))

    def _pick_grf_cl(self) -> float:
        if self.rng.random() < self.high_freq_bias:
            return float(self.rng.uniform(self.grf_cl_high[0], self.grf_cl_high[1]))
        else:
            return float(self.rng.uniform(self.grf_cl_low[0], self.grf_cl_low[1]))

    def _pick_fourier_terms(self) -> int:
        if self.rng.random() < self.high_freq_bias:
            return int(self.rng.integers(self.fourier_terms_high[0], self.fourier_terms_high[1] + 1))
        else:
            return int(self.rng.integers(self.fourier_terms_low[0], self.fourier_terms_low[1] + 1))

    def _generate_function(self, idx):
        func_type = self.function_types[idx]
        N = self.resolution

        # Sample parameters to cover low & high frequencies
        if func_type == 'sine_single':
            k = self._pick_k()
            X, Y = self._grid(N)
            u, _ = self.solver.single_sine(X, Y, {'k': k})
            return torch.FloatTensor(u).unsqueeze(0)

        if func_type == 'sine_pair':
            k1 = self._pick_k(); k2 = self._pick_k()
            if k2 == k1:
                k2 = max(1, (k2 % max(self.high_k_range[1], self.low_k_range[1])) + 1)
            X, Y = self._grid(N)
            u, _ = self.solver.sine_pairs(X, Y, {'k1': k1, 'k2': k2})
            return torch.FloatTensor(u).unsqueeze(0)

        if func_type == 'sine_superposition':
            n_comp = int(self.rng.integers(3, 7))
            weights = self.rng.random(n_comp)
            weights = (weights / (weights.sum() + 1e-12)).tolist()
            kx_list = [self._pick_k() for _ in range(n_comp)]
            ky_list = [self._pick_k() for _ in range(n_comp)]
            X, Y = self._grid(N)
            u, _ = self.solver.sine_superposition(
                X, Y, {'weights': weights, 'kx_list': kx_list, 'ky_list': ky_list}
            )
            return torch.FloatTensor(u).unsqueeze(0)

        if func_type == 'sine_grf':
            cl = self._pick_grf_cl()
            seed = int(self.rng.integers(0, 10_000_000))
            X, Y = self._grid(N)
            u, _ = self.solver.sine_grf(X, Y, {'correlation_length': cl, 'n_modes': 50, 'seed': seed})
            return torch.FloatTensor(u).unsqueeze(0)

        if func_type == 'fourier_grf':
            cl = self._pick_grf_cl()
            n_terms = self._pick_fourier_terms()
            seed = int(self.rng.integers(0, 10_000_000))
            X, Y = self._grid(N)
            u, _ = self.solver.fourier_grf(X, Y, {'correlation_length': cl, 'n_terms': n_terms, 'seed': seed})
            return torch.FloatTensor(u).unsqueeze(0)

        # Fallback: zeros
        return torch.zeros(1, N, N)

    def _grid(self, N: int):
        x = np.linspace(-1.0, 1.0, N)
        y = np.linspace(-1.0, 1.0, N)
        X, Y = np.meshgrid(x, y, indexing='ij')
        return X, Y 