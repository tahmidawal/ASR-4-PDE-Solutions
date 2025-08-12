"""
Test Poisson equation solutions for all 5 dataset classes (Neumann BC)
Generates source functions, analytical solutions, FEM solutions at different resolutions
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Callable, List

from fem_poisson_solver import StructuredGridFEMPoisson
from scipy.fft import dctn, idctn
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

    return {
        'sine_single': sine_single,
        'sine_pair': sine_pair,
        'sine_superposition': sine_superposition,
        'sine_step': sine_step,
        'sine_grf': sine_grf,
    }


def analytical_neumann_via_dct(source: np.ndarray) -> np.ndarray:
    """
    Analytical surrogate for homogeneous Neumann using orthonormal DCT-I on full grid.
    - Enforce compatibility (remove mean from f)
    - Divide by eigenvalues λ_{mn} = (π^2/4)(m^2+n^2) for m,n >= 0 with λ_{00}=0
    - Inverse DCT-I and remove mean to pick the mean-free representative
    """
    n = source.shape[0]
    if n < 2:
        return np.copy(source)

    f = np.asarray(source, dtype=np.float64)
    f = f - f.mean()

    Fhat = dctn(f, type=1, norm='ortho')

    m = np.arange(0, n)[:, None]
    k = np.arange(0, n)[None, :]
    lam = (np.pi ** 2 / 4.0) * (m * m + k * k)

    Uhat = np.zeros_like(Fhat)
    mask = (lam > 0)
    Uhat[mask] = Fhat[mask] / lam[mask]
    Uhat[0, 0] = 0.0  # nullspace mode

    u = idctn(Uhat, type=1, norm='ortho')
    u = u - u.mean()
    return u


def run_experiment():
    resolutions = [48, 96, 192, 384]
    classes = ['sine_single', 'sine_pair', 'sine_superposition', 'sine_step', 'sine_grf']

    output_dir = Path(__file__).parent
    generators = make_source_generators()

    # Display uses the finest resolution
    res_disp = max(resolutions)

    # Main comparison figure: Source | Analytical | FEM(Neu) at 4 resolutions
    fig, axes = plt.subplots(len(classes), 2 + len(resolutions), figsize=(20, 16))

    errors_neu: Dict[str, List[float]] = {c: [] for c in classes}

    for row, cname in enumerate(classes):
        # Finest-res visuals
        source_disp = generators[cname](res_disp)
        im = axes[row, 0].imshow(source_disp, cmap='RdBu_r', aspect='equal', vmin=-1, vmax=1)
        axes[row, 0].set_title(f"{cname}\nsource f")
        axes[row, 0].axis('off')
        plt.colorbar(im, ax=axes[row, 0], fraction=0.046, pad=0.04)

        ana_disp = analytical_neumann_via_dct(source_disp)
        im = axes[row, 1].imshow(ana_disp, cmap='RdBu_r', aspect='equal')
        axes[row, 1].set_title("Analytical (Neumann)")
        axes[row, 1].axis('off')
        plt.colorbar(im, ax=axes[row, 1], fraction=0.046, pad=0.04)

        # Error vs resolution using per-res evaluation and analytical recompute
        for col, res in enumerate(resolutions):
            src_res = generators[cname](res)
            ana_res = analytical_neumann_via_dct(src_res)

            solver_neu = StructuredGridFEMPoisson(res, bc_type='neumann')
            u_neu = solver_neu.solve(src_res)
            err_neu = np.linalg.norm(u_neu - ana_res) / (np.linalg.norm(ana_res) + 1e-12)
            errors_neu[cname].append(err_neu)

            im = axes[row, 2 + col].imshow(u_neu, cmap='RdBu_r', aspect='equal')
            axes[row, 2 + col].set_title(f"FEM/FD Neu {res}x{res}\nerr={err_neu:.2e}")
            axes[row, 2 + col].axis('off')
            plt.colorbar(im, ax=axes[row, 2 + col], fraction=0.046, pad=0.04)

    fig.suptitle('Poisson: Source → Analytical (Neumann) → FEM/FD Neumann across resolutions', fontsize=14)
    fig.tight_layout()
    out_a = output_dir / 'poisson_fem_neumann_all_classes.png'
    fig.savefig(out_a, dpi=150, bbox_inches='tight')
    plt.close(fig)

    # Error vs resolution plot (Neumann)
    fig2, ax = plt.subplots(figsize=(9, 6))
    colors = plt.cm.tab10(np.linspace(0, 0.8, len(classes)))
    markers = ['o', 's', '^', 'D', 'v']
    for i, cname in enumerate(classes):
        ax.loglog(resolutions, errors_neu[cname], marker=markers[i], color=colors[i], label=cname.replace('_', ' '))
    # O(h^2) reference
    h = np.array([1.0 / r for r in resolutions])
    ref = (h / h[0]) ** 2
    ax.loglog(resolutions, 0.1 * ref, 'k--', alpha=0.4, label='O(h^2)')
    ax.set_xlabel('resolution N')
    ax.set_ylabel('relative L2 error (Neumann)')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend()
    out_b = output_dir / 'loss_vs_resolution_neumann.png'
    fig2.savefig(out_b, dpi=150, bbox_inches='tight')
    plt.close(fig2)

    print('Saved:')
    print(f'  - {out_a}')
    print(f'  - {out_b}')


if __name__ == '__main__':
    run_experiment() 