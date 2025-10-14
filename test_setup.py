"""
Quick test to verify the setup works before submitting jobs.
"""

import torch
import yaml
import sys

print("=" * 60)
print("SETUP VERIFICATION")
print("=" * 60)

# Test imports
print("\n1. Testing imports...")
try:
    import datasets
    import models
    import utils
    print("   ✓ All modules imported successfully")
except Exception as e:
    print(f"   ✗ Import error: {e}")
    sys.exit(1)

# Test dataset registration
print("\n2. Testing dataset registration...")
print(f"   Registered datasets: {list(datasets.datasets.keys())}")
assert 'fem-paired-npy' in datasets.datasets
assert 'sr-implicit-paired' in datasets.datasets
print("   ✓ Dataset classes registered")

# Test model registration
print("\n3. Testing model registration...")
print(f"   Registered models: {list(models.models.keys())}")
assert 'conv-global-mlp' in models.models
assert 'conv-global-mlp-fourier' in models.models
assert 'coord-only-mlp' in models.models
print("   ✓ Model classes registered")

# Test model creation
print("\n4. Testing model creation...")
for model_name in ['conv-global-mlp', 'conv-global-mlp-fourier', 'coord-only-mlp']:
    try:
        if model_name == 'conv-global-mlp':
            model = models.models[model_name](hidden_dim=128, use_scale=True)
        elif model_name == 'conv-global-mlp-fourier':
            model = models.models[model_name](hidden_dim=128, num_freqs=10, use_scale=True)
        else:  # coord-only-mlp
            model = models.models[model_name](hidden_dim=256)

        num_params = sum(p.numel() for p in model.parameters())
        print(f"   ✓ {model_name}: {num_params:,} parameters")
    except Exception as e:
        print(f"   ✗ Error creating {model_name}: {e}")
        sys.exit(1)

# Test config loading
print("\n5. Testing config files...")
configs = ['configs/conv_global_mlp.yaml',
           'configs/conv_global_mlp_fourier.yaml',
           'configs/coord_only_mlp.yaml']
for config_path in configs:
    try:
        with open(config_path, 'r') as f:
            config = yaml.load(f, Loader=yaml.FullLoader)
        print(f"   ✓ {config_path}: model={config['model']['name']}")
    except Exception as e:
        print(f"   ✗ Error loading {config_path}: {e}")
        sys.exit(1)

# Test forward pass
print("\n6. Testing forward pass...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"   Using device: {device}")

try:
    model = models.models['conv-global-mlp'](hidden_dim=128, use_scale=True).to(device)

    # Create dummy input
    batch_size = 2
    inp = torch.randn(batch_size, 1, 48, 48).to(device)
    coord = torch.randn(batch_size, 100, 2).to(device)
    scale = torch.tensor([2.0, 4.0]).to(device)

    # Forward pass
    with torch.no_grad():
        output = model(inp, coord, None, scale)

    assert output.shape == (batch_size, 100, 1)
    print(f"   ✓ Forward pass successful: {output.shape}")

    # Test all models
    for model_name in ['conv-global-mlp-fourier', 'coord-only-mlp']:
        if model_name == 'conv-global-mlp-fourier':
            test_model = models.models[model_name](hidden_dim=128, num_freqs=10, use_scale=True).to(device)
        else:
            test_model = models.models[model_name](hidden_dim=256).to(device)

        with torch.no_grad():
            test_output = test_model(inp, coord, None, scale)
        assert test_output.shape == (batch_size, 100, 1)
        print(f"   ✓ {model_name} forward pass successful")

except Exception as e:
    print(f"   ✗ Forward pass error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test data path
print("\n7. Checking data paths...")
data_path = "/cluster/home/tawal01/ASR/2025-10-10-ASR/data/fem_sr_analytic_paired"
import os
if os.path.exists(data_path):
    train_lr = os.path.join(data_path, 'train/lr')
    train_hr = os.path.join(data_path, 'train/hr')
    if os.path.exists(train_lr) and os.path.exists(train_hr):
        num_lr = len([f for f in os.listdir(train_lr) if f.endswith('.npy')])
        num_hr = len([f for f in os.listdir(train_hr) if f.endswith('.npy')])
        print(f"   ✓ Data found: {num_lr} LR samples, {num_hr} HR samples")
    else:
        print(f"   ✗ Data directories not found")
        sys.exit(1)
else:
    print(f"   ✗ Data path does not exist: {data_path}")
    sys.exit(1)

print("\n" + "=" * 60)
print("✓ ALL CHECKS PASSED!")
print("=" * 60)
print("\nYou can now submit training jobs:")
print("  sbatch train_conv_global_mlp.sbatch")
print("  sbatch train_conv_global_mlp_fourier.sbatch")
print("  sbatch train_coord_only_mlp.sbatch")
print("=" * 60)
