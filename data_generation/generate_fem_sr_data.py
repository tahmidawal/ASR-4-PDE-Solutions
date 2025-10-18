#!/usr/bin/env python3
import os
import argparse
import json
import numpy as np
from typing import Dict, Any, Tuple

# Reuse analytical source/solution and solver utilities
from data_generation.eval_fem_analytical5 import (
    make_grid,
    solve_poisson_fem,
    AnalyticalPoissonSolver,
)


CLASS_NAMES = [
    'single_sine',
    'sine_pairs',
    'sine_superposition',
    # 'sine_grf',        # Commented out
    # 'fourier_grf',     # Commented out
]

# Integer scales that divide 384 for perfectly aligned LR<->HR pairs
DEFAULT_SCALES = [2, 3, 4, 6, 8]


def sample_params(rng: np.random.Generator, class_name: str) -> Dict[str, Any]:
    """Sample parameters with higher-frequency bias and more randomness."""
    if class_name == 'single_sine':
        return {'k': int(rng.integers(8, 21))}

    if class_name == 'sine_pairs':
        k1 = int(rng.integers(6, 21))
        k2 = int(rng.integers(6, 21))
        if k2 == k1:
            k2 = max(1, (k2 % 20) + 1)
        return {'k1': k1, 'k2': k2}

    if class_name == 'sine_superposition':
        n_comp = int(rng.integers(3, 7))
        weights = rng.random(n_comp)
        weights = (weights / (weights.sum() + 1e-12)).tolist()
        kx_list = [int(rng.integers(6, 21)) for _ in range(n_comp)]
        ky_list = [int(rng.integers(6, 21)) for _ in range(n_comp)]
        return {
            'weights': weights,
            'kx_list': kx_list,
            'ky_list': ky_list,
        }

    # if class_name == 'sine_grf':
    #     cl = float(rng.uniform(0.05, 0.25))
    #     seed = int(rng.integers(0, 10_000_000))
    #     return {
    #         'n_modes': int(rng.integers(40, 81)),
    #         'correlation_length': cl,
    #         'seed': seed,
    #     }

    # if class_name == 'fourier_grf':
    #     cl = float(rng.uniform(0.10, 0.25))
    #     n_terms = int(rng.integers(15, 31))
    #     seed = int(rng.integers(0, 10_000_000))
    #     return {
    #         'correlation_length': cl,
    #         'n_terms': n_terms,
    #         'seed': seed,
    #     }

    raise ValueError(f"Unknown class: {class_name}")


def eval_analytical(class_name: str, params: Dict[str, Any], N: int,
                    solver: AnalyticalPoissonSolver) -> Tuple[np.ndarray, np.ndarray]:
    X, Y, _ = make_grid(N)
    func_map = {
        'single_sine': solver.single_sine,
        'sine_pairs': solver.sine_pairs,
        'sine_superposition': solver.sine_superposition,
        # 'sine_grf': solver.sine_grf,           # Commented out
        # 'fourier_grf': solver.fourier_grf,     # Commented out
    }
    u, f = func_map[class_name](X, Y, params)
    return u, f


def generate_sample(out_root: str, sample_idx: int, class_name: str, params: Dict[str, Any],
                    hr_size: int, scale: int, solver: AnalyticalPoissonSolver,
                    hr_by_fem: bool = False, normalize_m11: bool = True) -> Dict[str, Any]:
    """Generate one paired LR/HR sample and save as .npy (channels-first 1xHxW)."""
    assert hr_size % scale == 0, f"hr_size {hr_size} must be divisible by scale {scale}"
    lr_size = hr_size // scale

    # HR analytical source/solution on HR grid
    u_hr_analytic, f_hr = eval_analytical(class_name, params, hr_size, solver)

    # Optionally solve HR via FEM from the analytical source instead of using the analytical solution
    if hr_by_fem:
        u_hr = solve_poisson_fem(f_hr)
    else:
        u_hr = u_hr_analytic

    # LR FEM solve using the same source on LR grid
    _, _, _ = make_grid(lr_size)
    u_dummy, f_lr = eval_analytical(class_name, params, lr_size, solver)
    _ = u_dummy  # not used
    u_lr = solve_poisson_fem(f_lr)

    if normalize_m11:
        # Use HR min/max to normalize both HR and LR consistently to [-1,1]
        umin = u_hr.min(); umax = u_hr.max()
        if umax - umin < 1e-12:
            u_hr = np.zeros_like(u_hr)
            u_lr = np.zeros_like(u_lr)
        else:
            u_hr = 2.0 * (u_hr - umin) / (umax - umin) - 1.0
            u_lr = 2.0 * (u_lr - umin) / (umax - umin) - 1.0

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
        'hr_method': 'fem' if hr_by_fem else 'analytic',
    }
    return meta


def generate_split(out_root: str, num_samples: int, hr_size: int, scales: list[int], seed: int,
                   hr_by_fem: bool = False, normalize_m11: bool = True,
                   lr_size_fixed: int | None = None) -> None:
    rng = np.random.default_rng(seed)
    solver = AnalyticalPoissonSolver()

    # Balance classes
    class_cycle = (CLASS_NAMES * ((num_samples + len(CLASS_NAMES) - 1) // len(CLASS_NAMES)))[:num_samples]
    rng.shuffle(class_cycle)

    metas = []
    for i, class_name in enumerate(class_cycle):
        params = sample_params(rng, class_name)
        scale = int(rng.choice(scales))
        # If a fixed LR size is requested, derive HR size from LR and scale.
        hr_size_local = hr_size if lr_size_fixed is None else int(lr_size_fixed * scale)
        meta = generate_sample(out_root, i, class_name, params, hr_size_local, scale, solver, hr_by_fem, normalize_m11)
        metas.append(meta)
        print(f"[{i+1}/{num_samples}] class={class_name}, scale={scale}, hr_by_fem={hr_by_fem}, params={json.dumps(params)}")

    with open(os.path.join(out_root, 'meta.json'), 'w') as f:
        json.dump({'samples': metas}, f, indent=2)


def generate_test_split(out_root: str, num_samples: int, lr_size_fixed: int, scales: list[int], seed: int,
                        normalize_m11: bool = True, include_hr_fem: bool = True) -> None:
    """Generate a test split with constant LR (FEM) and multiple HR resolutions.

    Saves:
      - LR (FEM) at lr_size_fixed → out_root/lr48/*.npy
      - For each scale s:
          HR analytic at H = lr_size_fixed * s → out_root/hr{H}_analytic/*.npy
          HR FEM       at H = lr_size_fixed * s → out_root/hr{H}_fem/*.npy (if include_hr_fem)
    All arrays are normalized to [-1, 1] using the analytic HR at the largest resolution
    to keep a consistent scale for comparisons across resolutions.
    """
    rng = np.random.default_rng(seed)
    solver = AnalyticalPoissonSolver()

    os.makedirs(out_root, exist_ok=True)

    # Prepare directories
    lr_dir = os.path.join(out_root, f"lr{lr_size_fixed}")
    os.makedirs(lr_dir, exist_ok=True)
    # Always include scale 1 (H = lr_size_fixed) so losses at S=1 can be computed
    hr_sizes = [int(lr_size_fixed * s) for s in scales]
    if lr_size_fixed not in hr_sizes:
        hr_sizes.append(lr_size_fixed)
    hr_sizes_sorted = sorted(set(hr_sizes))
    hr_dirs_analytic = {H: os.path.join(out_root, f"hr{H}_analytic") for H in hr_sizes_sorted}
    hr_dirs_fem = {H: os.path.join(out_root, f"hr{H}_fem") for H in hr_sizes_sorted}
    for H in hr_sizes_sorted:
        os.makedirs(hr_dirs_analytic[H], exist_ok=True)
        if include_hr_fem:
            os.makedirs(hr_dirs_fem[H], exist_ok=True)

    metas = []
    for i in range(num_samples):
        class_name = (DEFAULT_SCALES and 'single_sine')  # placeholder default; will be resampled below
        # Balance classes similar to train/val
        class_name = (['single_sine', 'sine_pairs', 'sine_superposition'][i % 3])
        params = sample_params(rng, class_name)

        # Compute normalization from analytic HR at the largest resolution
        H_ref = max(hr_sizes_sorted)
        u_hr_ref, f_hr_ref = eval_analytical(class_name, params, H_ref, solver)
        umin = float(u_hr_ref.min()); umax = float(u_hr_ref.max())

        def normalize(arr: np.ndarray) -> np.ndarray:
            if not normalize_m11:
                return arr
            if abs(umax - umin) < 1e-12:
                return np.zeros_like(arr)
            return (2.0 * (arr - umin) / (umax - umin) - 1.0)

        # Save LR FEM once (at fixed 48)
        _, _, _ = make_grid(lr_size_fixed)
        _, f_lr = eval_analytical(class_name, params, lr_size_fixed, solver)
        u_lr_fem = solve_poisson_fem(f_lr)
        u_lr_save = normalize(u_lr_fem)
        np.save(os.path.join(lr_dir, f"{i:06d}.npy"), u_lr_save[None, ...].astype(np.float32))

        # For each HR size, save analytic and FEM
        for H in hr_sizes_sorted:
            # Analytic HR
            u_hr_analytic, f_hr = eval_analytical(class_name, params, H, solver)
            u_hr_an_save = normalize(u_hr_analytic)
            np.save(os.path.join(hr_dirs_analytic[H], f"{i:06d}.npy"), u_hr_an_save[None, ...].astype(np.float32))

            # FEM HR (optional)
            if include_hr_fem:
                u_hr_fem = solve_poisson_fem(f_hr)
                u_hr_fem_save = normalize(u_hr_fem)
                np.save(os.path.join(hr_dirs_fem[H], f"{i:06d}.npy"), u_hr_fem_save[None, ...].astype(np.float32))

        metas.append({
            'id': i,
            'class': class_name,
            'params': params,
            'lr_size': int(lr_size_fixed),
            'hr_sizes': hr_sizes_sorted,
            'normalize_m11': bool(normalize_m11)
        })

        print(f"[test {i+1}/{num_samples}] class={class_name}, params={json.dumps(params)}")

    with open(os.path.join(out_root, 'meta.json'), 'w') as f:
        json.dump({'samples': metas, 'lr_size': int(lr_size_fixed), 'hr_sizes': hr_sizes_sorted}, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description='Generate FEM-analytic SR dataset (paired LR/HR).')
    parser.add_argument('--out-root', type=str, required=False,
                        default='/cluster/home/tawal01/ASR/2025-10-10-ASR/data/fem_sr_analytic_paired',
                        help='Output root with train/ and val/ subfolders.')
    parser.add_argument('--num-train', type=int, default=2500, help='Number of training samples to generate.')
    parser.add_argument('--num-val', type=int, default=500, help='Number of validation samples to generate.')
    parser.add_argument('--hr-size', type=int, default=384, help='HR grid size (used when lr-size-fixed is not set).')
    parser.add_argument('--scales', type=int, nargs='+', default=DEFAULT_SCALES,
                        help='Integer scales dividing HR (e.g., 2 3 4 6 8).')
    parser.add_argument('--seed', type=int, default=1234, help='Random seed base for reproducibility.')
    parser.add_argument('--normalize-m11', action='store_true', help='Normalize HR and LR to [-1,1] per sample.')
    parser.add_argument('--fast-demo', action='store_true', help='Generate a small demo set (e.g., 200/50).')
    parser.add_argument('--hr-by-fem', action='store_true', help='Solve HR with FEM from analytical source instead of using analytical HR solution.')
    parser.add_argument('--lr-size-fixed', type=int, default=None,
                        help='If set, keep LR size fixed (e.g., 48) and set HR size = LR * scale per sample.')
    parser.add_argument('--num-test', type=int, default=0,
                        help='If >0, also generate a test split with the given number of samples and multiple HR resolutions.')

    args = parser.parse_args()

    if args.fast_demo:
        args.num_train = min(args.num_train, 200)
        args.num_val = min(args.num_val, 50)

    # Validate sizes/scales
    if args.lr_size_fixed is None:
        for s in args.scales:
            if args.hr_size % s != 0:
                raise ValueError(f"HR size {args.hr_size} must be divisible by scale {s}")
    else:
        if args.lr_size_fixed <= 0:
            raise ValueError("lr-size-fixed must be a positive integer")

    # Create splits
    train_root = os.path.join(args.out_root, 'train')
    val_root = os.path.join(args.out_root, 'val')
    os.makedirs(train_root, exist_ok=True)
    os.makedirs(val_root, exist_ok=True)

    print(f"Generating train split: {args.num_train} samples → {train_root}")
    generate_split(train_root, args.num_train, args.hr_size, args.scales, args.seed,
                   args.hr_by_fem, args.normalize_m11, lr_size_fixed=args.lr_size_fixed)

    print(f"\nGenerating val split: {args.num_val} samples → {val_root}")
    generate_split(val_root, args.num_val, args.hr_size, args.scales, args.seed + 1,
                   args.hr_by_fem, args.normalize_m11, lr_size_fixed=args.lr_size_fixed)

    # Optional: test split with multi-resolution outputs
    if args.num_test and args.num_test > 0:
        if args.lr_size_fixed is None:
            raise ValueError("num-test requires --lr-size-fixed to be set (e.g., 48)")
        test_root = os.path.join(args.out_root, 'test')
        print(f"\nGenerating test split: {args.num_test} samples → {test_root}")
        generate_test_split(test_root, args.num_test, args.lr_size_fixed, args.scales, args.seed + 2,
                            normalize_m11=args.normalize_m11, include_hr_fem=True)

    print("\nDone.")


if __name__ == '__main__':
    main() 