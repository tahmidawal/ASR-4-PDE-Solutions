#!/usr/bin/env python3
"""
Test script to verify U-Net model initialization and forward pass.
"""

import torch
import sys
import os
sys.path.append('/cluster/home/tawal01/ASR/2025-10-10-ASR')

import models
from utils import compute_num_params

def test_unet():
    """Test U-Net model initialization and forward pass."""

    print("Testing U-Net SR Model...")
    print("-" * 50)

    # Test 1: Basic U-Net
    print("\n1. Testing basic U-Net:")
    model_spec = {
        'name': 'unet-sr',
        'args': {
            'base_channels': 32,
            'num_levels': 4,
            'kernel_size': 3,
            'use_scale': True,
            'use_fourier': False
        }
    }

    model = models.make(model_spec)
    num_params = compute_num_params(model, text=True)
    print(f"   Model created successfully!")
    print(f"   Number of parameters: {num_params}")

    # Test forward pass
    batch_size = 2
    inp_size = 48
    num_queries = 1024

    # Create dummy inputs
    inp = torch.randn(batch_size, 1, inp_size, inp_size)
    coord = torch.rand(batch_size, num_queries, 2) * 2 - 1  # [-1, 1]
    scale = torch.tensor([2.0, 4.0])  # Different scales
    cell = torch.ones(batch_size, num_queries, 2) * (2.0 / (inp_size * 2))

    print(f"   Input shape: {inp.shape}")
    print(f"   Coord shape: {coord.shape}")
    print(f"   Scale: {scale}")

    # Forward pass
    with torch.no_grad():
        output = model(inp, coord, cell, scale)

    print(f"   Output shape: {output.shape}")
    assert output.shape == (batch_size, num_queries, 1), "Output shape mismatch!"
    print("   ✓ Forward pass successful!")

    # Test 2: U-Net with Fourier features
    print("\n2. Testing U-Net with Fourier features:")
    model_spec_fourier = {
        'name': 'unet-sr-fourier',
        'args': {
            'base_channels': 32,
            'num_levels': 4,
            'kernel_size': 3,
            'use_scale': True,
            'num_fourier_freqs': 10
        }
    }

    model_fourier = models.make(model_spec_fourier)
    num_params_fourier = compute_num_params(model_fourier, text=True)
    print(f"   Model created successfully!")
    print(f"   Number of parameters: {num_params_fourier}")

    # Forward pass
    with torch.no_grad():
        output_fourier = model_fourier(inp, coord, cell, scale)

    print(f"   Output shape: {output_fourier.shape}")
    assert output_fourier.shape == (batch_size, num_queries, 1), "Output shape mismatch!"
    print("   ✓ Forward pass successful!")

    # Test 3: Different input sizes
    print("\n3. Testing with different input sizes:")
    for inp_size in [24, 48, 96]:
        inp_test = torch.randn(1, 1, inp_size, inp_size)
        coord_test = torch.rand(1, 256, 2) * 2 - 1
        scale_test = torch.tensor([2.0])
        cell_test = torch.ones(1, 256, 2) * (2.0 / (inp_size * 2))

        with torch.no_grad():
            output_test = model(inp_test, coord_test, cell_test, scale_test)

        print(f"   Input size {inp_size}x{inp_size} → Output shape: {output_test.shape} ✓")

    # Test 4: GPU compatibility
    if torch.cuda.is_available():
        print("\n4. Testing GPU compatibility:")
        model_gpu = model.cuda()
        inp_gpu = inp.cuda()
        coord_gpu = coord.cuda()
        scale_gpu = scale.cuda()
        cell_gpu = cell.cuda()

        with torch.no_grad():
            output_gpu = model_gpu(inp_gpu, coord_gpu, cell_gpu, scale_gpu)

        print(f"   GPU forward pass successful! Output shape: {output_gpu.shape}")
        print("   ✓ GPU compatible!")
    else:
        print("\n4. GPU not available, skipping GPU test.")

    print("\n" + "=" * 50)
    print("All tests passed successfully! ✓")
    print("=" * 50)

    # Print model summary
    print("\nModel Architecture Summary:")
    print(f"- Base channels: {model.base_channels}")
    print(f"- Number of levels: {model.num_levels}")
    print(f"- Uses Fourier features: {model.use_fourier}")
    print(f"- Uses scale conditioning: {model.use_scale}")
    print(f"- Total parameters: {num_params}")

    return model

if __name__ == "__main__":
    model = test_unet()
    print("\nModel is ready for training!")
    print("\nTo start training, run:")
    print("python train.py --config configs/unet_sr.yaml --name unet_sr_experiment --gpu 0")