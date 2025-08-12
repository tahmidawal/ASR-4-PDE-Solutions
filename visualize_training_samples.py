#!/usr/bin/env python3
import os
import random
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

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


def visualize_sample(sample, save_path, title_prefix):
    """
    Visualize in the same coordinate frame the model uses:
    - LR shown with imshow extent=[-1,1,1,-1] (y-down), origin='upper'
    - HR sampled points plotted in the same frame (coord in [-1,1])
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

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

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

    # Sampled HR points in the same frame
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
        ax.set_title(f'HR samples Q={gt_np.shape[0]}, scale≈{scale_val:.2f}x')
    else:
        ax.set_title(f'HR samples Q={gt_np.shape[0]}')
    plt.colorbar(sc, ax=ax, fraction=0.046)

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

    for i, idx in enumerate(idxs):
        sample = gen_dataset[idx]
        for k in sample.keys():
            if torch.is_tensor(sample[k]):
                sample[k] = sample[k].cpu()
        save_path = os.path.join(args.out_root, 'generalized', f'sample_{i:03d}.png')
        visualize_sample(sample, save_path, title_prefix='Generalized')

    # Paired NPY pipeline
    paired_dataset = make_paired_npy_dataset(args.paired_root)
    idxs = np.random.choice(len(paired_dataset), min(num_vis, len(paired_dataset)), replace=False)

    for i, idx in enumerate(idxs):
        sample = paired_dataset[idx]
        for k in sample.keys():
            if torch.is_tensor(sample[k]):
                sample[k] = sample[k].cpu()
        save_path = os.path.join(args.out_root, 'paired_npy', f'sample_{i:03d}.png')
        visualize_sample(sample, save_path, title_prefix='PairedNPY')

    print(f"Saved visualizations to {args.out_root}/generalized and {args.out_root}/paired_npy")


if __name__ == '__main__':
    main() 