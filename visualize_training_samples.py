#!/usr/bin/env python3
import os
import random
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

import datasets


def make_generalized_math_dataset(inp_size=48, scale_max=8, sample_q=2304, augment=True):
    dataset_spec = {
        'dataset': {
            'name': 'generalized-math',
            'args': {
                'resolution': 384,
                'num_functions': 2500,
                'repeat': 1,
                'cache': 'in_memory',
                'function_weights': {
                    'sine_single': 0.20,
                    'sine_pair': 0.20,
                    'sine_superposition': 0.20,
                    'sine_step': 0.20,
                    'sine_grf': 0.20,
                }
            }
        },
        'wrapper': {
            'name': 'math-function-downsampled',
            'args': {
                'inp_size': inp_size,
                'scale_max': scale_max,
                'augment': augment,
                'sample_q': sample_q,
            }
        }
    }
    dataset = datasets.make(dataset_spec['dataset'])
    dataset = datasets.make(dataset_spec['wrapper'], args={'dataset': dataset})
    return dataset


def make_paired_npy_dataset(root, inp_size=48, sample_q=2304, augment=True):
    dataset_spec = {
        'dataset': {
            'name': 'fem-paired-npy',
            'args': {
                'root': root
            }
        },
        'wrapper': {
            'name': 'sr-implicit-paired',
            'args': {
                'inp_size': inp_size,
                'augment': augment,
                'sample_q': sample_q,
            }
        }
    }
    dataset = datasets.make(dataset_spec['dataset'])
    dataset = datasets.make(dataset_spec['wrapper'], args={'dataset': dataset})
    return dataset


def _bilinear_sample_at_coords(lr_img: np.ndarray, coord: np.ndarray) -> np.ndarray:
    """Sample 2D lr_img (H,W) at coords (Q,2) in [-1,1] using bilinear interpolation.
    coord[:,0] is y, coord[:,1] is x.
    Returns shape (Q,) float array.
    """
    H, W = lr_img.shape
    # Map [-1,1] -> [0, W-1] and [0, H-1]
    x = (coord[:, 1] + 1.0) * 0.5 * (W - 1)
    y = (coord[:, 0] + 1.0) * 0.5 * (H - 1)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, W - 1)
    y1 = np.clip(y0 + 1, 0, H - 1)
    x0 = np.clip(x0, 0, W - 1)
    y0 = np.clip(y0, 0, H - 1)

    wx = x - x0
    wy = y - y0

    Ia = lr_img[y0, x0]
    Ib = lr_img[y0, x1]
    Ic = lr_img[y1, x0]
    Id = lr_img[y1, x1]

    wa = (1 - wx) * (1 - wy)
    wb = wx * (1 - wy)
    wc = (1 - wx) * wy
    wd = wx * wy

    return wa * Ia + wb * Ib + wc * Ic + wd * Id


def visualize_sample(sample, save_path, title_prefix):
    """
    Visualize in the same coordinate frame the model uses:
    - LR shown with imshow extent=[-1,1,1,-1] (y-down), origin='upper'
    - HR sampled points plotted in the same frame (coord in [-1,1])
    Additionally computes LR->HR losses by bilinear sampling LR at HR coords.
    """
    inp = sample['inp']  # (1, H_lr, W_lr)
    coord = sample['coord']  # (Q, 2) in [-1,1]
    gt = sample['gt']  # (Q, 1)

    # Determine scale
    scale_tensor = sample.get('scale', None)
    scale_val = None
    if scale_tensor is not None:
        if torch.is_tensor(scale_tensor):
            try:
                scale_val = float(scale_tensor.item())
            except Exception:
                try:
                    scale_val = float(scale_tensor)
                except Exception:
                    scale_val = None
        else:
            try:
                scale_val = float(scale_tensor)
            except Exception:
                scale_val = None
    if scale_val is None and 'cell' in sample:
        cell = sample['cell']  # (Q, 2)
        try:
            h_hr_est = int(round(2.0 / float(cell[0, 0].item())))
            h_lr = int(inp.shape[-2])
            if h_lr > 0:
                scale_val = h_hr_est / h_lr
        except Exception:
            scale_val = None

    inp_np = inp.squeeze(0).cpu().numpy()  # H_lr x W_lr
    coord_np = coord.cpu().numpy()
    gt_np = gt.squeeze(-1).cpu().numpy()

    # Compute LR->HR losses by sampling LR at HR coords
    try:
        lr_at_hr = _bilinear_sample_at_coords(inp_np, coord_np)
        diff = lr_at_hr - gt_np
        mse = float(np.mean(diff * diff))
        l1 = float(np.mean(np.abs(diff)))
        loss_text = f"LR→Analytical\nL1={l1:.4e}\nMSE={mse:.4e}"
    except Exception as e:
        loss_text = f"LR→Analytical\n(error) {e}"

    # Compute HR->HR (self) losses explicitly for display
    try:
        diff_hr = gt_np - gt_np
        hr_mse = float(np.mean(diff_hr * diff_hr))
        hr_l1 = float(np.mean(np.abs(diff_hr)))
        hr_loss_text = f"HR→Analytical\nL1={hr_l1:.4e}\nMSE={hr_mse:.4e}"
    except Exception as e:
        hr_loss_text = f"HR→Analytical\n(error) {e}"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # LR input in LIIF coord frame ([-1,1] x [-1,1], y-down)
    ax = axes[0]
    im = ax.imshow(
        inp_np,
        cmap='RdBu_r',
        origin='upper',
        interpolation='nearest',
        extent=[-1, 1, 1, -1],  # left, right, bottom, top (y-down)
        aspect='equal',
    )
    if scale_val is not None:
        ax.set_title(f'{title_prefix} LR {inp_np.shape}, scale≈{scale_val:.2f}x')
    else:
        ax.set_title(f'{title_prefix} LR {inp_np.shape}')
    ax.set_xlim([-1, 1]); ax.set_ylim([1, -1])
    plt.colorbar(im, ax=ax, fraction=0.046)
    # Overlay LR losses
    ax.text(0.02, 0.98, loss_text, transform=ax.transAxes, va='top', ha='left',
            fontsize=10, bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    # Sampled HR points in the same frame (these are the analytical solution samples)
    ax = axes[1]
    sc = ax.scatter(
        coord_np[:, 1],  # x
        coord_np[:, 0],  # y
        c=gt_np,
        s=6,
        cmap='RdBu_r',
        vmin=gt_np.min(), vmax=gt_np.max(), alpha=0.9
    )
    ax.set_xlim([-1, 1]); ax.set_ylim([1, -1])  # y-down to match LR
    ax.set_aspect('equal', adjustable='box')
    if scale_val is not None:
        ax.set_title(f'Analytical HR samples Q={gt_np.shape[0]}, scale≈{scale_val:.2f}x')
    else:
        ax.set_title(f'Analytical HR samples Q={gt_np.shape[0]}')
    plt.colorbar(sc, ax=ax, fraction=0.046)
    # Overlay HR losses (analytical vs analytical)
    ax.text(0.02, 0.98, hr_loss_text, transform=ax.transAxes, va='top', ha='left',
            fontsize=10, bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Visualize what the model sees during training for two pipelines.')
    parser.add_argument('--num-samples', type=int, default=100)
    parser.add_argument('--out-root', type=str, default='data/visualizations')
    parser.add_argument('--paired-root', type=str, default='/u/tawal/ASR4PDE_0811/data/fem_sr_analytic_paired/train')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Generalized-math pipeline
    gen_dataset = make_generalized_math_dataset()
    num_vis = args.num_samples
    idxs = np.random.choice(len(gen_dataset), min(num_vis, len(gen_dataset)), replace=False)

    for i, idx in enumerate(tqdm(idxs, desc='Visualizing generalized-math', unit='img')):
        sample = gen_dataset[idx]
        for k in sample.keys():
            if torch.is_tensor(sample[k]):
                sample[k] = sample[k].cpu()
        save_path = os.path.join(args.out_root, 'generalized', f'sample_{i:03d}.png')
        visualize_sample(sample, save_path, title_prefix='Generalized')

    # Paired NPY pipeline
    paired_dataset = make_paired_npy_dataset(args.paired_root)
    idxs = np.random.choice(len(paired_dataset), min(num_vis, len(paired_dataset)), replace=False)

    for i, idx in enumerate(tqdm(idxs, desc='Visualizing paired-npy', unit='img')):
        sample = paired_dataset[idx]
        for k in sample.keys():
            if torch.is_tensor(sample[k]):
                sample[k] = sample[k].cpu()
        save_path = os.path.join(args.out_root, 'paired_npy', f'sample_{i:03d}.png')
        visualize_sample(sample, save_path, title_prefix='PairedNPY')

    print(f"Saved visualizations to {args.out_root}/generalized and {args.out_root}/paired_npy")


if __name__ == '__main__':
    main() 