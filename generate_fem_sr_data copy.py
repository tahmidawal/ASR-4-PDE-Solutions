#!/usr/bin/env python3
import os
import argparse
import json
import numpy as np
from typing import Dict, Any, Tuple

# Reuse analytical source/solution and solver utilities
from eval_fem_analytical5 import (
    make_grid,
    solve_poisson_fem,
    AnalyticalPoissonSolver,
)


CLASS_NAMES = [
    'single_sine',
    'sine_pairs',
    'sine_superposition',
    'sine_grf',
    'fourier_grf',
]

# Integer scales that divide 384 for perfectly aligned LR<->HR pairs
DEFAULT_SCALES = [2, 3, 4, 6, 8]


def sample_params(rng: np.random.Generator, class_name: str) -> Dict[str, Any]:
    """Sample parameters with higher-frequency bias and more randomness."""
    if class_name == 'single_sine':
        # Higher frequency range
        return {'k': int(rng.integers(8, 21))}  # 8..20

    if class_name == 'sine_pairs':
        k1 = int(rng.integers(6, 21))  # 6..20
        k2 = int(rng.integers(6, 21))
        if k2 == k1:
            k2 = max(1, (k2 % 20) + 1)
        return {'k1': k1, 'k2': k2}

    if class_name == 'sine_superposition':
        # More components, higher k range, random weights
        n_comp = int(rng.integers(3, 7))  # 3..6
        weights = rng.random(n_comp)
        weights = (weights / (weights.sum() + 1e-12)).tolist()
        kx_list = [int(rng.integers(6, 21)) for _ in range(n_comp)]
        ky_list = [int(rng.integers(6, 21)) for _ in range(n_comp)]
        return {
            'weights': weights,
            'kx_list': kx_list,
            'ky_list': ky_list,
        }

    if class_name == 'sine_grf':
        # Smaller correlation length -> more high-frequency content; random seed
        cl = float(rng.uniform(0.05, 0.25))
        seed = int(rng.integers(0, 10_000_000))
        return {
            'n_modes': int(rng.integers(40, 81)),  # recorded only
            'correlation_length': cl,
            'seed': seed,
        }

    if class_name == 'fourier_grf':
        # More terms and smaller correlation length -> richer high-freq content
        cl = float(rng.uniform(0.10, 0.25))
        n_terms = int(rng.integers(15, 31))
        seed = int(rng.integers(0, 10_000_000))
        return {
            'correlation_length': cl,
            'n_terms': n_terms,
            'seed': seed,
        }

    raise ValueError(f"Unknown class: {class_name}")


def eval_analytical(class_name: str, params: Dict[str, Any], N: int,
                    solver: AnalyticalPoissonSolver) -> Tuple[np.ndarray, np.ndarray]:
    X, Y, _ = make_grid(N)
    func_map = {
        'single_sine': solver.single_sine,
        'sine_pairs': solver.sine_pairs,
        'sine_superposition': solver.sine_superposition,
        'sine_grf': solver.sine_grf,
        'fourier_grf': solver.fourier_grf,
    }
    u, f = func_map[class_name](X, Y, params)
    return u, f


def generate_sample(out_root: str, sample_idx: int, class_name: str, params: Dict[str, Any],
                    hr_size: int, scale: int, solver: AnalyticalPoissonSolver) -> Dict[str, Any]:
    """Generate one paired LR/HR sample and save as .npy (channels-first 1xHxW)."""
    assert hr_size % scale == 0, f"hr_size {hr_size} must be divisible by scale {scale}"
    lr_size = hr_size // scale

    # HR analytical
    u_hr, f_hr = eval_analytical(class_name, params, hr_size, solver)

    # LR FEM solve using the same source on LR grid
    _, _, _ = make_grid(lr_size)
    u_dummy, f_lr = eval_analytical(class_name, params, lr_size, solver)
    _ = u_dummy  # not used
    u_lr = solve_poisson_fem(f_lr)

    # Save as 1xHxW float32
    os.makedirs(os.path.join(out_root, 'lr'), exist_ok=True)
    os.makedirs(os.path.join(out_root, 'hr'), exist_ok=True)

    lr_path = os.path.join(out_root, 'lr', f"{sample_idx:06d}.npy")
    hr_path = os.path.join(out_root, 'hr', f"{sample_idx:06d}.npy")

    np.save(lr_path, u_lr[None, ...].astype(np.float32))
    np.save(hr_path, u_hr[None, ...].astype(np.float32))

    meta = {
        'id': sample_idx,
        'class': class_name,
        'params': params,
        'scale': int(scale),
        'hr_size': int(hr_size),
        'lr_size': int(lr_size),
    }
    return meta


def main():
    parser = argparse.ArgumentParser(description='Generate FEM-analytic SR dataset (paired LR/HR).')
    parser.add_argument('--out', type=str, required=False,
                        default='/u/tawal/ASR4PDE_0811/data/fem_sr_analytic/train',
                        help='Output directory root for the split (will create lr/ and hr/).')
    parser.add_argument('--num-samples', type=int, default=20, help='Number of samples to generate.')
    parser.add_argument('--hr-size', type=int, default=384, help='HR grid size (must match training HR).')
    parser.add_argument('--scales', type=int, nargs='+', default=DEFAULT_SCALES,
                        help='Integer scales dividing HR (e.g., 2 3 4 6 8).')
    parser.add_argument('--seed', type=int, default=1234, help='Random seed for reproducibility.')

    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    # Validate scales
    for s in args.scales:
        if args.hr_size % s != 0:
            raise ValueError(f"HR size {args.hr_size} must be divisible by scale {s}")

    os.makedirs(args.out, exist_ok=True)

    solver = AnalyticalPoissonSolver()

    # Balance classes (as close as possible) across num-samples
    class_cycle = (CLASS_NAMES * ((args.num_samples + len(CLASS_NAMES) - 1) // len(CLASS_NAMES)))[:args.num_samples]
    rng.shuffle(class_cycle)

    metas = []
    for i, class_name in enumerate(class_cycle):
        params = sample_params(rng, class_name)
        scale = int(rng.choice(args.scales))
        meta = generate_sample(args.out, i, class_name, params, args.hr_size, scale, solver)
        metas.append(meta)
        print(f"[{i+1}/{args.num_samples}] class={class_name}, scale={scale}, params={json.dumps(params)}")

    # Save metadata
    meta_path = os.path.join(args.out, 'meta.json')
    with open(meta_path, 'w') as f:
        json.dump({'samples': metas}, f, indent=2)

    print(f"\nDone. Saved {len(metas)} samples to {args.out} (lr/ and hr/).")


if __name__ == '__main__':
    main() 