"""Test script for LIIF-Attention model"""
import torch
import yaml
from datasets import make
import models

print("Testing LIIF-Attention Model...")

# Load the config
with open('configs/train-div2k/train_edsr-baseline-liif-attention_pde.yaml', 'r') as f:
    config = yaml.load(f, Loader=yaml.FullLoader)

print("Config loaded successfully!")

# Create dataset
print("\nCreating dataset...")
dataset = make(config['train_dataset']['dataset'])
wrapped_dataset = make(config['train_dataset']['wrapper'], args={'dataset': dataset})

print(f"Dataset created with {len(wrapped_dataset)} samples")

# Get a sample
sample = wrapped_dataset[0]
print("\nSample shapes:")
for key, value in sample.items():
    if isinstance(value, torch.Tensor):
        print(f"  {key}: {value.shape}")

# Create model
print("\nCreating LIIF-Attention model...")
model = models.make(config['model'])
print(f"Model created successfully!")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# Test forward pass
print("\nTesting forward pass...")
model.eval()

# Prepare inputs
inp = sample['inp'].unsqueeze(0)  # Add batch dimension
source = sample['source'].unsqueeze(0)
coord = sample['coord'].unsqueeze(0)
cell = sample['cell'].unsqueeze(0)
scale = sample['scale'].unsqueeze(0)
# Removed k1, k2 - model learns frequency from data

print(f"Input shapes:")
print(f"  inp: {inp.shape}")
print(f"  source: {source.shape}")
print(f"  coord: {coord.shape}")
print(f"  cell: {cell.shape}")
print(f"  scale: {scale.shape}")

# Forward pass
with torch.no_grad():
    try:
        output = model(inp, source, coord, cell, scale=scale)
        print(f"\nForward pass successful!")
        print(f"Output shape: {output.shape}")
        print(f"Output range: [{output.min():.4f}, {output.max():.4f}]")
        
        # Test with different batch sizes
        print("\nTesting with batch size 2...")
        inp_batch = inp.repeat(2, 1, 1, 1)
        source_batch = source.repeat(2, 1, 1, 1)
        coord_batch = coord.repeat(2, 1, 1)
        cell_batch = cell.repeat(2, 1, 1)
        scale_batch = scale.repeat(2)
        
        output_batch = model(inp_batch, source_batch, coord_batch, cell_batch, 
                           scale=scale_batch)
        print(f"Batch forward pass successful!")
        print(f"Batch output shape: {output_batch.shape}")
        
    except Exception as e:
        print(f"Forward pass failed: {e}")
        import traceback
        traceback.print_exc()

# Test training mode
print("\nTesting training mode...")
model.train()

# Test with gradients
inp.requires_grad_(True)
source.requires_grad_(True)

try:
    output = model(inp, source, coord, cell, scale=scale)
    loss = output.mean()
    loss.backward()
    print("Backward pass successful!")
    print(f"Input gradient shape: {inp.grad.shape}")
    print(f"Source gradient shape: {source.grad.shape}")
    
except Exception as e:
    print(f"Training mode test failed: {e}")
    import traceback
    traceback.print_exc()

print("\nAll tests completed!") 