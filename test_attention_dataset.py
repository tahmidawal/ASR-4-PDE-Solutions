"""Test script for PDE solution attention dataset"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from datasets import make

# Test the attention dataset
print("Testing PDE Solution Attention Dataset...")

# Create dataset
dataset_spec = {
    'name': 'pde-solution-attention',
    'args': {
        'k_values': [1, 2, 3],
        'fem_resolution': 64,
        'target_resolution': 256,
        'source_resolution': 256,
        'num_functions': 9,  # 3x3 combinations
        'cache': 'in_memory'
    }
}

wrapper_spec = {
    'name': 'pde-solution-attention-implicit',
    'args': {
        'scale_min': 2,
        'scale_max': 4,
        'augment': False,
        'sample_q': 1024
    }
}

# Create wrapped dataset
dataset = make(dataset_spec)
wrapped_dataset = make(wrapper_spec, args={'dataset': dataset})

print(f"Dataset size: {len(dataset)}")
print(f"Wrapped dataset size: {len(wrapped_dataset)}")

# Test a sample
print("\nTesting a sample from wrapped dataset...")
sample = wrapped_dataset[0]

print("\nSample keys:", sample.keys())
for key, value in sample.items():
    if isinstance(value, torch.Tensor):
        print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
        if value.numel() < 10:
            print(f"    value={value}")
    else:
        print(f"  {key}: {value}")

# Visualize the data
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# FEM solution (input)
fem = sample['inp'].squeeze().numpy()
im1 = axes[0].imshow(fem, cmap='viridis')
axes[0].set_title(f'FEM Solution (64x64)\nk1={sample["k1"].item()}, k2={sample["k2"].item()}')
axes[0].axis('off')
plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)

# Source term
source = sample['source'].squeeze().numpy()
im2 = axes[1].imshow(source, cmap='viridis')
axes[1].set_title(f'Source Term ({source.shape[0]}x{source.shape[1]})')
axes[1].axis('off')
plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

# Scatter plot of sampled points
coord = sample['coord'].numpy()
gt = sample['gt'].numpy()
scatter = axes[2].scatter(coord[:, 0], coord[:, 1], c=gt.squeeze(), 
                         cmap='viridis', s=1)
axes[2].set_xlim(-1, 1)
axes[2].set_ylim(-1, 1)
axes[2].set_aspect('equal')
axes[2].set_title(f'Sampled Points ({coord.shape[0]} points)\nScale={sample["scale"].item():.1f}x')
axes[2].set_xlabel('x')
axes[2].set_ylabel('y')
plt.colorbar(scatter, ax=axes[2], fraction=0.046, pad=0.04)

plt.suptitle('PDE Solution Attention Dataset Sample')
plt.tight_layout()
plt.savefig('test_attention_dataset.png', dpi=150, bbox_inches='tight')
plt.close()

print("\nTest completed! Check test_attention_dataset.png for visualization.")

# Test multiple scales
print("\nTesting different scales...")
for scale in [1, 2, 4, 8]:
    wrapper_spec['args']['scale_min'] = scale
    wrapper_spec['args']['scale_max'] = scale
    wrapped_dataset = make(wrapper_spec, args={'dataset': dataset})
    sample = wrapped_dataset[0]
    print(f"Scale {scale}x: coord shape={sample['coord'].shape}, "
          f"cell={sample['cell'][0].tolist()}")

print("\nAll tests passed!") 