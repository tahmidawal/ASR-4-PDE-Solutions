import torch
import numpy as np
import matplotlib.pyplot as plt
from datasets import make
import yaml

# Test the PDE solution dataset
print("Testing PDE Solution Dataset...")

# Create the dataset
dataset_config = {
    'name': 'pde-solution',
    'args': {
        'k_values': [1, 2, 3, 4, 5, 6],
        'fem_resolution': 64,
        'target_resolution': 256,
        'num_functions': 10,
        'repeat': 1,
        'cache': 'none'
    }
}

# Create base dataset
dataset = make(dataset_config)
print(f"Dataset length: {len(dataset)}")

# Test a few samples
fig, axes = plt.subplots(4, 3, figsize=(12, 16))
fig.suptitle('PDE Solution Dataset Samples', fontsize=16)

for i in range(4):
    fem_solution, analytical_solution = dataset[i]
    
    # Get k values for this sample
    k1, k2 = dataset.k_combinations[i % len(dataset.k_combinations)]
    
    # Plot FEM solution
    ax = axes[i, 0]
    im = ax.imshow(fem_solution.squeeze().numpy(), cmap='viridis', vmin=-1, vmax=1)
    ax.set_title(f'FEM Solution (64x64)\nk1={k1}, k2={k2}')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)
    
    # Plot analytical solution
    ax = axes[i, 1]
    im = ax.imshow(analytical_solution.squeeze().numpy(), cmap='viridis', vmin=-1, vmax=1)
    ax.set_title(f'Analytical Solution (256x256)\nk1={k1}, k2={k2}')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)
    
    # Plot difference (after upsampling FEM to match resolution)
    fem_upsampled = torch.nn.functional.interpolate(
        fem_solution.unsqueeze(0), 
        size=analytical_solution.shape[-2:], 
        mode='bilinear', 
        align_corners=False
    ).squeeze(0)
    
    diff = analytical_solution - fem_upsampled
    ax = axes[i, 2]
    im = ax.imshow(diff.squeeze().numpy(), cmap='RdBu_r', vmin=-0.5, vmax=0.5)
    ax.set_title('Difference\n(Analytical - FEM upsampled)')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046)

plt.tight_layout()
plt.savefig('test_pde_dataset.png', dpi=150, bbox_inches='tight')
print("Saved visualization to test_pde_dataset.png")

# Test the wrapper
print("\nTesting PDE Solution Implicit Wrapper...")

wrapper_config = {
    'name': 'pde-solution-implicit',
    'args': {
        'dataset': dataset,
        'scale_max': 8,
        'augment': False,
        'sample_q': 100
    }
}

wrapped_dataset = make(wrapper_config)

# Test a batch
batch = wrapped_dataset[0]
print("\nBatch keys:", batch.keys())
print(f"Input shape: {batch['inp'].shape}")
print(f"Coord shape: {batch['coord'].shape}")
print(f"Cell shape: {batch['cell'].shape}")
print(f"GT shape: {batch['gt'].shape}")
print(f"Scale: {batch['scale'].item():.2f}")

# Verify value ranges
print(f"\nInput range: [{batch['inp'].min():.3f}, {batch['inp'].max():.3f}]")
print(f"GT range: [{batch['gt'].min():.3f}, {batch['gt'].max():.3f}]")

print("\nDataset test completed successfully!") 