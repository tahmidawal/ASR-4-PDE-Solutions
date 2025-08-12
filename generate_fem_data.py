#!/usr/bin/env python3
import os
import argparse
import json
import math
import random
import csv
from dataclasses import dataclass, asdict
from typing import Tuple, List, Dict, Optional, Any

import numpy as np

try:
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
except Exception as e:
    sp = None
    spla = None


@dataclass
class SampleMeta:
    sample_id: str
    cls: str
    scale: int
    hr_size: int
    lr_size: int
    params: Dict[str, Any]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def make_grid(N: int) -> Tuple[np.ndarray, np.ndarray, float]:
    # Domain [-1, 1] with N nodes including boundary
    h = 2.0 / (N - 1)
    x = np.linspace(-1.0, 1.0, N)
    y = np.linspace(-1.0, 1.0, N)
    X, Y = np.meshgrid(x, y, indexing='ij')
    return X, Y, h


def generate_forcing(cls: str, N: int, rng: np.random.Generator, params: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Generate f(x,y) for -Δu = f on an N×N grid. If params provided, reproduce exactly."""
    X, Y, _ = make_grid(N)

    def sin_mode(k, Z):
        return np.sin(k * math.pi * (Z + 1.0) / 2.0)

    if cls == 'single_sine':
        if params is None:
            k = int(rng.integers(1, 9))
            params = {"k": int(k)}
        else:
            k = int(params["k"])
        f = sin_mode(k, X) * sin_mode(k, Y)

    elif cls == 'sine_pairs':
        if params is None:
            k1 = int(rng.integers(1, 9))
            k2 = int(rng.integers(1, 9))
            if k2 == k1:
                k2 = (k2 % 8) + 1
            params = {"k1": int(k1), "k2": int(k2)}
        else:
            k1 = int(params["k1"]) ; k2 = int(params["k2"]) ;
            if k1 == k2:
                k2 = (k2 % 8) + 1
                params["k2"] = int(k2)
        f = sin_mode(k1, X) * sin_mode(k2, Y)

    elif cls == 'sine_superposition':
        if params is None:
            n_comp = int(rng.integers(2, 5))
            weights = rng.random(n_comp)
            weights = (weights / (weights.sum() + 1e-12)).tolist()
            kx = [int(v) for v in rng.integers(1, 9, size=n_comp)]
            ky = [int(v) for v in rng.integers(1, 9, size=n_comp)]
            params = {"n_components": int(n_comp), "weights": weights, "kx": kx, "ky": ky}
        else:
            n_comp = int(params["n_components"]) ; weights = list(params["weights"]) ; kx = list(params["kx"]) ; ky = list(params["ky"]) ;
            # normalize just in case
            s = sum(weights) ; weights = [w / (s + 1e-12) for w in weights]
            params["weights"] = weights
        f = np.zeros_like(X)
        for i in range(n_comp):
            f += weights[i] * sin_mode(int(kx[i]), X) * sin_mode(int(ky[i]), Y)

    elif cls == 'sine_grf':
        if params is None:
            n_layers = int(rng.integers(3, 6))
            layer_weights = rng.exponential(scale=0.5, size=n_layers)
            layer_weights = (layer_weights / (layer_weights.sum() + 1e-12)).tolist()
            layers: List[Dict[str, Any]] = []
            for _ in range(n_layers):
                n_sines = int(rng.integers(2, 4))
                sines = []
                for _ in range(n_sines):
                    kx = float(rng.uniform(1.0, 8.0))
                    ky = float(rng.uniform(1.0, 8.0))
                    amp = float(rng.uniform(0.5, 1.5))
                    sines.append({"amp": amp, "kx": kx, "ky": ky})
                mod_scale = float(rng.uniform(0.1, 1.0))
                layers.append({"n_sines": n_sines, "sines": sines, "mod_scale": mod_scale})
            params = {"n_layers": int(n_layers), "layer_weights": layer_weights, "layers": layers}
        # reconstruct
        n_layers = int(params["n_layers"]) ; layer_weights = list(params["layer_weights"]) ; layers = list(params["layers"]) ;
        # normalize weights for safety
        s = sum(layer_weights) ; layer_weights = [w / (s + 1e-12) for w in layer_weights]
        params["layer_weights"] = layer_weights
        f = np.zeros_like(X)
        for w, layer in zip(layer_weights, layers):
            layer_sum = np.zeros_like(X)
            for sdef in layer["sines"]:
                amp = float(sdef["amp"]) ; kx = float(sdef["kx"]) ; ky = float(sdef["ky"]) ;
                layer_sum += amp * np.sin(kx * math.pi * (X + 1.0) / 2.0) * np.sin(ky * math.pi * (Y + 1.0) / 2.0)
            modulation = np.exp(-((X**2 + Y**2) * float(layer["mod_scale"])) )
            f += w * layer_sum * modulation
        # normalize to [-1,1]
        m = np.max(np.abs(f)) + 1e-12
        f = f / m

    else:
        raise ValueError(f"Unknown class: {cls}")

    return f.astype(np.float64), params


def build_poisson_matrix(N: int, h: float) -> sp.csr_matrix:
    """Build sparse matrix for 2D Poisson with Dirichlet BC on interior (N-2)^2 unknowns."""
    assert sp is not None, "SciPy is required to build sparse matrices."
    m = N - 2  # interior points per dimension
    main = np.full(m, 2.0 / (h*h))
    off1 = np.full(m - 1, -1.0 / (h*h))
    T = sp.diags([off1, main, off1], [-1, 0, 1], shape=(m, m), format='csr')
    I = sp.identity(m, format='csr')
    A = sp.kron(I, T) + sp.kron(T, I)
    return A.tocsr()


def solve_poisson_dirichlet(f: np.ndarray) -> np.ndarray:
    if sp is None or spla is None:
        raise RuntimeError("SciPy is required for high-accuracy solve; please install scipy.")

    N = f.shape[0]
    assert f.shape == (N, N)
    _, _, h = make_grid(N)

    b = f[1:-1, 1:-1].reshape(-1)
    A = build_poisson_matrix(N, h)
    u_interior = spla.spsolve(A, b)

    u = np.zeros_like(f)
    u[1:-1, 1:-1] = u_interior.reshape(N - 2, N - 2)
    return u


def normalize_pair(hr: np.ndarray, lr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    vmin = min(hr.min(), lr.min())
    vmax = max(hr.max(), lr.max())
    if abs(vmax - vmin) < 1e-8:
        return hr, lr
    hr_n = 2.0 * (hr - vmin) / (vmax - vmin) - 1.0
    lr_n = 2.0 * (lr - vmin) / (vmax - vmin) - 1.0
    return hr_n, lr_n


def generate_sample(out_hr_dir: str, out_lr_base_dir: str, cls: str, sample_idx: int,
                    hr_size: int, scale: int, rng: np.random.Generator) -> SampleMeta:
    # Sample parameters once and use across grids
    f_hr, params = generate_forcing(cls, hr_size, rng, params=None)
    lr_size = hr_size // scale

    u_hr = solve_poisson_dirichlet(f_hr)

    # Recreate LR forcing from the exact same params
    f_lr, _ = generate_forcing(cls, lr_size, rng, params=params)

    u_lr = solve_poisson_dirichlet(f_lr)

    u_hr, u_lr = normalize_pair(u_hr, u_lr)

    sample_stem = f"{cls}_{sample_idx:05d}_s{scale}"
    hr_path = os.path.join(out_hr_dir, f"{sample_stem}.npy")
    lr_dir = os.path.join(out_lr_base_dir, f"lr_s{scale}")
    ensure_dir(lr_dir)
    lr_path = os.path.join(lr_dir, f"{sample_stem}.npy")

    np.save(hr_path, u_hr.astype(np.float32)[None, ...])
    np.save(lr_path, u_lr.astype(np.float32)[None, ...])

    meta = SampleMeta(
        sample_id=sample_stem,
        cls=cls,
        scale=scale,
        hr_size=hr_size,
        lr_size=lr_size,
        params=params,
    )
    return meta


def main():
    parser = argparse.ArgumentParser(description="Generate FEM SR dataset (HR+FEM-LR pairs)")
    parser.add_argument('--out', type=str, default='data/fem_sr/train', help='Output base directory')
    parser.add_argument('--num-per-class', type=int, default=5, help='Samples per class')
    parser.add_argument('--classes', type=str, nargs='*', default=['single_sine','sine_pairs','sine_superposition','sine_grf'])
    parser.add_argument('--hr-size', type=int, default=384)
    parser.add_argument('--scales', type=int, nargs='*', default=[1,2,3,4,5,6,7,8])
    parser.add_argument('--seed', type=int, default=1234)
    args = parser.parse_args()

    if sp is None or spla is None:
        raise SystemExit("SciPy is required (scipy.sparse, scipy.sparse.linalg). Please install it in your environment.")

    set_seed(args.seed)

    out_root = os.path.abspath(args.out)
    out_hr_dir = os.path.join(out_root, 'hr')
    out_lr_base_dir = os.path.join(out_root, 'lr')
    ensure_dir(out_hr_dir)
    ensure_dir(out_lr_base_dir)

    meta_rows: List[SampleMeta] = []

    rng = np.random.default_rng(args.seed)

    for cls in args.classes:
        for i in range(args.num_per_class):
            # choose integer scale that divides hr_size
            valid_scales = [sv for sv in args.scales if args.hr_size % sv == 0]
            if not valid_scales:
                raise ValueError("No valid integer scales divide hr-size. Adjust --hr-size or --scales.")
            s = int(rng.choice(valid_scales))
            meta = generate_sample(out_hr_dir, out_lr_base_dir, cls, i, args.hr_size, s, rng)
            meta_rows.append(meta)
            print(f"Generated {meta.sample_id}: HR {meta.hr_size}², LR {meta.lr_size}², class={cls}")

    csv_path = os.path.join(out_root, 'meta.csv')
    jsonl_path = os.path.join(out_root, 'meta.jsonl')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['sample_id','class','scale','hr_size','lr_size','params_json'])
        for m in meta_rows:
            writer.writerow([m.sample_id, m.cls, m.scale, m.hr_size, m.lr_size, json.dumps(m.params)])
    with open(jsonl_path, 'w') as f:
        for m in meta_rows:
            f.write(json.dumps(asdict(m)) + "\n")

    print(f"\nWrote {len(meta_rows)} samples to {out_root}")


if __name__ == '__main__':
    main() 