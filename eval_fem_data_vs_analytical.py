#!/usr/bin/env python3
import os
import argparse
from pathlib import Path
import json
import csv
from typing import Optional, Tuple, Dict, List

import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import dstn, idstn


def load_npy(path: Path) -> np.ndarray:
    arr = np.load(str(path))
    return arr.squeeze()  # (1,H,W) -> (H,W) or passthrough


def discrete_laplacian_dirichlet(u: np.ndarray) -> np.ndarray:
    """Compute -Δ_h u with zero Dirichlet boundary, 5-pt stencil, uniform grid on [-1,1].
    Returns an array of the same shape as u (boundary values included)."""
    H, W = u.shape
    assert H == W, "Only square grids supported"
    N = H
    h = 2.0 / (N - 1)
    f = np.zeros_like(u, dtype=np.float64)
    # interior points
    u_c = u[1:-1, 1:-1].astype(np.float64)
    u_up = u[0:-2, 1:-1].astype(np.float64)
    u_dn = u[2:  , 1:-1].astype(np.float64)
    u_lt = u[1:-1, 0:-2].astype(np.float64)
    u_rt = u[1:-1, 2:  ].astype(np.float64)
    lap = (-u_up - u_dn - u_lt - u_rt + 4.0 * u_c) / (h * h)
    f[1:-1, 1:-1] = lap
    return f


def analytical_dirichlet_via_dst(source: np.ndarray) -> np.ndarray:
    """Analytical surrogate using DST-I on interior with zero Dirichlet at boundary."""
    n = source.shape[0]
    if n < 3:
        return np.copy(source)
    f_int = source[1:-1, 1:-1]
    Ni = f_int.shape[0]

    Fhat = dstn(f_int, type=1, norm='ortho')

    m = np.arange(1, Ni + 1)[:, None]
    k = np.arange(1, Ni + 1)[None, :]
    lam = (np.pi ** 2 / 4.0) * (m * m + k * k)

    Uhat = Fhat / lam
    u_int = idstn(Uhat, type=1, norm='ortho')

    u = np.zeros_like(source)
    u[1:-1, 1:-1] = u_int
    return u


def maybe_load_source(sample_id: str, hr_dir: Path) -> Optional[np.ndarray]:
    # If we later save f_hr, look for it here
    f_path = hr_dir / f"{sample_id}_f.npy"
    if f_path.exists():
        return load_npy(f_path)
    return None


def plot_compare_with_lr(u_hr: np.ndarray, u_ana_hr: np.ndarray, err_rel_hr: float,
                         u_lr: Optional[np.ndarray], u_ana_lr: Optional[np.ndarray], err_rel_lr: Optional[float],
                         out_path: Path, title: str):
    # Layout: 2 rows x 4 cols → [FEM, Analytical, Error, Loss bars]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))

    # HR row
    err_hr_img = u_hr - u_ana_hr
    im0 = axes[0, 0].imshow(u_hr, cmap='RdBu_r', aspect='equal')
    axes[0, 0].set_title(f"HR FEM")
    axes[0, 0].axis('off')
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

    im1 = axes[0, 1].imshow(u_ana_hr, cmap='RdBu_r', aspect='equal')
    axes[0, 1].set_title(f"HR Analytical")
    axes[0, 1].axis('off')
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    im2 = axes[0, 2].imshow(err_hr_img, cmap='coolwarm', aspect='equal')
    axes[0, 2].set_title(f"HR Error, relL2={err_rel_hr:.2e}")
    axes[0, 2].axis('off')
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)

    # LR row (if provided)
    if u_lr is not None and u_ana_lr is not None and err_rel_lr is not None:
        err_lr_img = u_lr - u_ana_lr
        im3 = axes[1, 0].imshow(u_lr, cmap='RdBu_r', aspect='equal')
        axes[1, 0].set_title(f"LR FEM")
        axes[1, 0].axis('off')
        plt.colorbar(im3, ax=axes[1, 0], fraction=0.046, pad=0.04)

        im4 = axes[1, 1].imshow(u_ana_lr, cmap='RdBu_r', aspect='equal')
        axes[1, 1].set_title(f"LR Analytical")
        axes[1, 1].axis('off')
        plt.colorbar(im4, ax=axes[1, 1], fraction=0.046, pad=0.04)

        im5 = axes[1, 2].imshow(err_lr_img, cmap='coolwarm', aspect='equal')
        axes[1, 2].set_title(f"LR Error, relL2={err_rel_lr:.2e}")
        axes[1, 2].axis('off')
        plt.colorbar(im5, ax=axes[1, 2], fraction=0.046, pad=0.04)

        # Loss bar chart
        labels = ['HR', 'LR']
        values = [err_rel_hr, err_rel_lr]
        axes[0, 3].bar(labels, values, color=['tab:blue', 'tab:orange'])
        axes[0, 3].set_ylabel('Relative L2 error')
        axes[0, 3].set_ylim(0, max(values) * 1.1 + 1e-12)
        for i, v in enumerate(values):
            axes[0, 3].text(i, v, f"{v:.2e}", ha='center', va='bottom', fontsize=8)
        axes[0, 3].set_title('HR vs LR loss')
        axes[1, 3].axis('off')
    else:
        # Only HR bar
        axes[0, 3].bar(['HR'], [err_rel_hr], color=['tab:blue'])
        axes[0, 3].set_ylabel('Relative L2 error')
        axes[0, 3].set_ylim(0, err_rel_hr * 1.1 + 1e-12)
        axes[0, 3].text(0, err_rel_hr, f"{err_rel_hr:.2e}", ha='center', va='bottom', fontsize=8)
        axes[0, 3].set_title('HR loss')
        axes[1, 3].axis('off')

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    num = np.linalg.norm(a - b)
    den = np.linalg.norm(b) + 1e-12
    return float(num / den)


def main():
    parser = argparse.ArgumentParser(description='Evaluate FEM HR solutions against analytical (DST) surrogate')
    parser.add_argument('--data-root', type=str, default='data/fem_sr/train', help='Path with hr/ and lr/')
    parser.add_argument('--max-samples', type=int, default=30)
    parser.add_argument('--out', type=str, default='data/fem_sr/analysis')
    args = parser.parse_args()

    root = Path(args.data_root)
    hr_dir = root / 'hr'
    lr_dir_base = root / 'lr'
    assert hr_dir.exists(), f"Missing {hr_dir}"

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []

    hr_files = sorted(list(hr_dir.glob('*.npy')))
    if args.max_samples > 0:
        hr_files = hr_files[:args.max_samples]

    for hr_path in hr_files:
        sample_stem = hr_path.stem  # e.g., class_00000_s4
        parts = sample_stem.split('_')
        # class name is everything before the index and scale suffix
        cls = '_'.join(parts[:-2]) if len(parts) >= 3 else parts[0]
        scale_part = parts[-1]
        s = int(scale_part[1:]) if scale_part.startswith('s') else None

        u_hr = load_npy(hr_path).astype(np.float64)

        # Prefer saved source if available; else estimate via discrete Laplacian
        f_hr = maybe_load_source(sample_stem, hr_dir)
        if f_hr is None:
            f_hr = discrete_laplacian_dirichlet(u_hr)

        u_ana_hr = analytical_dirichlet_via_dst(f_hr)
        err_rel_hr = rel_l2(u_hr, u_ana_hr)

        # Try LR error
        err_rel_lr: Optional[float] = None
        u_lr: Optional[np.ndarray] = None
        u_ana_lr: Optional[np.ndarray] = None
        if s is not None:
            lr_dir = lr_dir_base / f"lr_s{s}"
            lr_path = lr_dir / f"{sample_stem}.npy"
            if lr_path.exists():
                u_lr = load_npy(lr_path).astype(np.float64)
                f_lr = discrete_laplacian_dirichlet(u_lr)
                u_ana_lr = analytical_dirichlet_via_dst(f_lr)
                err_rel_lr = rel_l2(u_lr, u_ana_lr)

        rows.append({
            'sample_id': sample_stem,
            'class': cls,
            'scale': s,
            'hr_size': u_hr.shape[0],
            'rel_l2_err_hr': err_rel_hr,
            'rel_l2_err_lr': err_rel_lr if err_rel_lr is not None else ''
        })

        # Combined compare plot including LR visuals and in-figure loss bars
        cmp_path = out_dir / f"{sample_stem}_compare.png"
        plot_compare_with_lr(u_hr, u_ana_hr, err_rel_hr, u_lr, u_ana_lr, err_rel_lr,
                             cmp_path, title=f"{sample_stem}")

        print(f"Evaluated {sample_stem}: HR={err_rel_hr:.3e}" + (f", LR={err_rel_lr:.3e}" if err_rel_lr is not None else ""))

    # Save CSV summary
    csv_path = out_dir / 'analytical_comparison.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['sample_id','class','scale','hr_size','rel_l2_err_hr','rel_l2_err_lr'])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    # Print per-class aggregates
    by_class_hr: Dict[str, List[float]] = {}
    by_class_lr: Dict[str, List[float]] = {}
    for r in rows:
        by_class_hr.setdefault(r['class'], []).append(float(r['rel_l2_err_hr']))
        if r['rel_l2_err_lr'] != '':
            by_class_lr.setdefault(r['class'], []).append(float(r['rel_l2_err_lr']))
    print("\nAggregated relative L2 error (HR) by class:")
    for cls, errs in by_class_hr.items():
        arr = np.array(errs, dtype=np.float64)
        print(f"  {cls}: mean={arr.mean():.3e}, median={np.median(arr):.3e}, n={len(arr)}")
    if by_class_lr:
        print("\nAggregated relative L2 error (LR) by class:")
        for cls, errs in by_class_lr.items():
            arr = np.array(errs, dtype=np.float64)
            print(f"  {cls}: mean={arr.mean():.3e}, median={np.median(arr):.3e}, n={len(arr)}")

    print(f"\nSaved figures and CSV to {out_dir}")


if __name__ == '__main__':
    main() 