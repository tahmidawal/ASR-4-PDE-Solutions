"""Simple test for LIIF-Attention model with 1-channel input"""
import torch
import yaml
import models

print("Testing LIIF-Attention Model with 1-channel input...")

# Load the config
with open('configs/train-div2k/train_edsr-baseline-liif-attention_pde.yaml', 'r') as f:
    config = yaml.load(f, Loader=yaml.FullLoader)

print("Config loaded successfully!")

# Create model
print("\nCreating LIIF-Attention model...")
model = models.make(config['model'])
print(f"Model created successfully!")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# Test with dummy inputs
print("\nTesting with dummy inputs...")
batch_size = 2
inp = torch.randn(batch_size, 1, 64, 64)  # 1-channel input
source = torch.randn(batch_size, 1, 256, 256)  # 1-channel source
coord = torch.randn(batch_size, 1024, 2)  # Random coordinates
cell = torch.ones(batch_size, 1024, 2) * 0.01  # Small cell size
scale = torch.tensor([2.0, 3.0])  # Different scales

print(f"Input shapes:")
print(f"  inp: {inp.shape}")
print(f"  source: {source.shape}")
print(f"  coord: {coord.shape}")
print(f"  cell: {cell.shape}")
print(f"  scale: {scale.shape}")

# Forward pass
model.eval()
with torch.no_grad():
    try:
        output = model(inp, source, coord, cell, scale=scale)
        print(f"\nForward pass successful!")
        print(f"Output shape: {output.shape}")
        print(f"Output range: [{output.min():.4f}, {output.max():.4f}]")
        
    except Exception as e:
        print(f"Forward pass failed: {e}")
        import traceback
        traceback.print_exc()

# Test training mode
print("\nTesting training mode...")
model.train()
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