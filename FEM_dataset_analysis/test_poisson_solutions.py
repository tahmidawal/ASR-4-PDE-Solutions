"""
Test Poisson equation solutions for all 5 dataset classes
Generates source functions, analytical solutions, FEM solutions at different resolutions
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Callable, List

from fem_poisson_solver import StructuredGridFEMPoisson
from scipy.fft import dstn, idstn
from scipy.ndimage import gaussian_filter


def make_source_generators() -> Dict[str, Callable[[int], np.ndarray]]:
    """
    Return functions that, given a resolution, evaluate f(x,y) on that grid.
    Ensures consistency across resolutions (no downsampling artifacts).
    Mirrors the definitions in `datasets/generalized_math.py` but with
    parameters sampled once (seeded) and fixed across resolutions.
    """
    rng = np.random.default_rng(42)

    # --- Sample once for reproducibility across resolutions ---
    # sine_single
    k_single = int(rng.integers(1, 9))  # 1..8 inclusive

    # sine_pair (non-diagonal)
    k1_pair = int(rng.integers(1, 9))
    k2_pair = int(rng.integers(1, 9))
    while k2_pair == k1_pair:
        k2_pair = int(rng.integers(1, 9))

    # sine_superposition
    n_components_super = int(rng.integers(2, 5))  # 2..4
    weights_super = rng.random(n_components_super)
    weights_super = weights_super / (weights_super.sum() + 1e-12)
    k_pairs_super = [(int(rng.integers(1, 9)), int(rng.integers(1, 9))) for _ in range(n_components_super)]
    phases_super = [(rng.uniform(0, 2*np.pi), rng.uniform(0, 2*np.pi)) for _ in range(n_components_super)]

    # sine_step (builds superposition → threshold → optional smoothing)
    n_components_step = int(rng.integers(2, 5))
    weights_step = rng.random(n_components_step)
    weights_step = weights_step / (weights_step.sum() + 1e-12)
    k_pairs_step = [(int(rng.integers(1, 9)), int(rng.integers(1, 9))) for _ in range(n_components_step)]
    phases_step = [(rng.uniform(0, 2*np.pi), rng.uniform(0, 2*np.pi)) for _ in range(n_components_step)]
    threshold_step = rng.uniform(-0.2, 0.2)
    do_smooth_step = rng.random() > 0.5
    sigma_step = rng.uniform(0.5, 1.5) if do_smooth_step else None

    # sine_grf (multi-layer sine mixture with modulation + noise)
    n_layers_grf = int(rng.integers(3, 6))
    layers_meta = []
    for _ in range(n_layers_grf):
        n_sines = int(rng.integers(2, 4))
        sines = []
        for _ in range(n_sines):
            k1 = rng.uniform(1, 8)
            k2 = rng.uniform(1, 8)
            p1 = rng.uniform(0, 2*np.pi)
            p2 = rng.uniform(0, 2*np.pi)
            amp = rng.uniform(0.5, 1.5)
            sines.append((amp, k1, k2, p1, p2))
        layers_meta.append({
            'sines': sines,
            'mod_scale': rng.uniform(0.1, 1.0),
        })
    layer_weights = rng.exponential(scale=0.5, size=n_layers_grf)
    layer_weights = layer_weights / (layer_weights.sum() + 1e-12)
    noise_sigma = 2.0
    noise_amp = 0.1

    # sine-series step solution class parameters
    max_odd_harmonic =  nine = 9  # use odd harmonics up to 9
    odd_harmonics = [h for h in range(1, max_odd_harmonic + 1) if h % 2 == 1]
    square_coeff_prefactor = (4.0 / np.pi) ** 2

    def grid_xy(n: int):
        x = np.linspace(-1, 1, n)
        y = np.linspace(-1, 1, n)
        return np.meshgrid(x, y)

    def sine_single(n: int) -> np.ndarray:
        X, Y = grid_xy(n)
        return np.sin(2 * np.pi * k_single * X) * np.sin(2 * np.pi * k_single * Y)

    def sine_pair(n: int) -> np.ndarray:
        X, Y = grid_xy(n)
        return np.sin(2 * np.pi * k1_pair * X) * np.sin(2 * np.pi * k2_pair * Y)

    def sine_superposition(n: int) -> np.ndarray:
        X, Y = grid_xy(n)
        f = np.zeros_like(X)
        for w, (k1, k2), (p1, p2) in zip(weights_super, k_pairs_super, phases_super):
            f += w * np.sin(2 * np.pi * k1 * X + p1) * np.sin(2 * np.pi * k2 * Y + p2)
        return f

    def sine_step(n: int) -> np.ndarray:
        X, Y = grid_xy(n)
        # Build superposition as in dataset
        s = np.zeros_like(X)
        for w, (k1, k2), (p1, p2) in zip(weights_step, k_pairs_step, phases_step):
            s += w * np.sin(2*np.pi*k1*X + p1) * np.sin(2*np.pi*k2*Y + p2)
        # Threshold to {-1, 1}
        step = np.where(s > threshold_step, 1.0, -1.0)
        # Optional smoothing
        if do_smooth_step and sigma_step is not None:
            step = gaussian_filter(step, sigma=sigma_step)
        return step

    def sine_grf(n: int) -> np.ndarray:
        X, Y = grid_xy(n)
        f = np.zeros_like(X)
        for w, meta in zip(layer_weights, layers_meta):
            layer = np.zeros_like(X)
            for amp, k1, k2, p1, p2 in meta['sines']:
                layer += amp * np.sin(2*np.pi*k1*X + p1) * np.sin(2*np.pi*k2*Y + p2)
            modulation = np.exp(- (X*X + Y*Y) * meta['mod_scale'])
            f += w * layer * modulation
        # Add smoothed noise and normalize to [-1, 1]
        f += gaussian_filter(rng.standard_normal(X.shape) * noise_amp, sigma=noise_sigma)
        f = f / (np.max(np.abs(f)) + 1e-12)
        return f

    def sine_series_step_solution(n: int) -> np.ndarray:
        """Return f = ∇² u_step, where u_step is a step-like function built from a truncated sine series.
        u_step ≈ square_wave_x * square_wave_y with odd harmonics only, enforcing u=0 on the boundary.
        """
        X, Y = grid_xy(n)
        thetax = np.pi * (X + 1.0) / 2.0
        thetay = np.pi * (Y + 1.0) / 2.0

        # Build source by applying Laplacian to each sine basis term
        f = np.zeros_like(X)
        for p in odd_harmonics:
            for q in odd_harmonics:
                coeff_pq = square_coeff_prefactor * (1.0 / (p * q))
                basis = np.sin(p * thetax) * np.sin(q * thetay)
                lam_pq = (np.pi ** 2 / 4.0) * (p * p + q * q)
                f += -lam_pq * coeff_pq * basis
        return f

    return {
        'sine_single': sine_single,
        'sine_pair': sine_pair,
        'sine_superposition': sine_superposition,
        'sine_step': sine_step,
        'sine_grf': sine_grf,
        'sine_series_step_solution': sine_series_step_solution,
    }


def analytical_dirichlet_via_dst(source: np.ndarray) -> np.ndarray:
    """
    High-accuracy analytical surrogate using sine-transform expansion up to Nyquist.
    Uses orthonormal DST-I on the interior (Dirichlet zeros at boundary), divides by
    continuous eigenvalues λ_mn = (π^2/4)(m^2+n^2), and reconstructs with IDST-I.
    Complexity: O(n^2 log n). Accurate for smooth f; step-like sources converge slower.
    """
    n = source.shape[0]
    if n < 3:
        return np.copy(source)
    f_int = source[1:-1, 1:-1]
    Ni = f_int.shape[0]

    # Orthonormal DST-I in both axes
    Fhat = dstn(f_int, type=1, norm='ortho')

    m = np.arange(1, Ni + 1)[:, None]
    k = np.arange(1, Ni + 1)[None, :]
    lam = (np.pi ** 2 / 4.0) * (m * m + k * k)

    Uhat = Fhat / lam
    u_int = idstn(Uhat, type=1, norm='ortho')

    u = np.zeros_like(source)
    u[1:-1, 1:-1] = u_int
    return u


def run_experiment():
    resolutions = [48, 96, 192, 384]
    classes = ['sine_single', 'sine_pair', 'sine_superposition', 'sine_step', 'sine_grf', 'sine_series_step_solution']

    output_dir = Path(__file__).parent
    generators = make_source_generators()

    # Display uses the finest resolution
    res_disp = max(resolutions)

    # Main comparison figure: Source | Analytical | FEM(Dir) at 4 resolutions
    fig, axes = plt.subplots(len(classes), 2 + len(resolutions), figsize=(22, 19))

    errors_dir: Dict[str, List[float]] = {c: [] for c in classes}

    for row, cname in enumerate(classes):
        # Finest-res visuals
        source_disp = generators[cname](res_disp)
        im = axes[row, 0].imshow(source_disp, cmap='RdBu_r', aspect='equal', vmin=-1, vmax=1)
        axes[row, 0].set_title(f"{cname}\nsource f")
        axes[row, 0].axis('off')
        plt.colorbar(im, ax=axes[row, 0], fraction=0.046, pad=0.04)

        ana_disp = analytical_dirichlet_via_dst(source_disp)
        im = axes[row, 1].imshow(ana_disp, cmap='RdBu_r', aspect='equal')
        axes[row, 1].set_title("Analytical (Dirichlet)")
        axes[row, 1].axis('off')
        plt.colorbar(im, ax=axes[row, 1], fraction=0.046, pad=0.04)

        # Error vs resolution using per-res evaluation and analytical recompute
        for col, res in enumerate(resolutions):
            src_res = generators[cname](res)
            ana_res = analytical_dirichlet_via_dst(src_res)

            solver_dir = StructuredGridFEMPoisson(res, bc_type='dirichlet')
            u_dir = solver_dir.solve(src_res)
            err_dir = np.linalg.norm(u_dir - ana_res) / (np.linalg.norm(ana_res) + 1e-12)
            errors_dir[cname].append(err_dir)

            im = axes[row, 2 + col].imshow(u_dir, cmap='RdBu_r', aspect='equal')
            axes[row, 2 + col].set_title(f"FEM/FD Dir {res}x{res}\nerr={err_dir:.2e}")
            axes[row, 2 + col].axis('off')
            plt.colorbar(im, ax=axes[row, 2 + col], fraction=0.046, pad=0.04)

    fig.suptitle('Poisson: Source → Analytical (Dirichlet) → FEM/FD Dirichlet across resolutions', fontsize=14)
    fig.tight_layout()
    out_a = output_dir / 'poisson_fem_dirichlet_all_classes.png'
    fig.savefig(out_a, dpi=150, bbox_inches='tight')
    plt.close(fig)

    # Error vs resolution plot (Dirichlet)
    fig2, ax = plt.subplots(figsize=(9, 6))
    colors = plt.cm.tab10(np.linspace(0, 0.8, len(classes)))
    markers = ['o', 's', '^', 'D', 'v', 'P']
    for i, cname in enumerate(classes):
        ax.loglog(resolutions, errors_dir[cname], marker=markers[i % len(markers)], color=colors[i % len(colors)], label=cname.replace('_', ' '))
    # O(h^2) reference
    h = np.array([1.0 / r for r in resolutions])
    ref = (h / h[0]) ** 2
    ax.loglog(resolutions, 0.1 * ref, 'k--', alpha=0.4, label='O(h^2)')
    ax.set_xlabel('resolution N')
    ax.set_ylabel('relative L2 error (Dirichlet)')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend()
    out_b = output_dir / 'loss_vs_resolution_dirichlet.png'
    fig2.savefig(out_b, dpi=150, bbox_inches='tight')
    plt.close(fig2)

    print('Saved:')
    print(f'  - {out_a}')
    print(f'  - {out_b}')


if __name__ == '__main__':
    run_experiment()