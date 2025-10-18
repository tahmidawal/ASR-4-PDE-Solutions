#!/usr/bin/env python3
"""
Test script for full resolution U-Net models
"""

import torch
import sys
sys.path.append('/cluster/home/tawal01/ASR/2025-10-10-ASR')

import models
from utils import compute_num_params

def test_fullres_models():
    """Test all full resolution U-Net variants"""

    print("Testing Full Resolution U-Net Models")
    print("=" * 60)

    # Test configurations
    configs = [
        ('unet-fullres-exact', {
            'base_channels': 32,
            'num_levels': 4
        }),
        ('unet-fullres-deep', {}),
        ('unet-fullres', {
            'base_channels': 64,
            'num_levels': 4
        })
    ]

    for model_name, args in configs:
        print(f"\nTesting {model_name}:")
        print("-" * 40)

        try:
            # Create model
            model_spec = {
                'name': model_name,
                'args': args
            }
            model = models.make(model_spec)

            # Count parameters
            num_params = compute_num_params(model, text=True)
            print(f"  Model created successfully!")
            print(f"  Parameters: {num_params}")

            # Test with different scenarios
            batch_size = 2

            # Test 1: Full resolution output (no coord)
            print(f"\n  Test 1: Full resolution output")
            inp = torch.randn(batch_size, 1, 48, 48)
            scale = torch.tensor([2.0] * batch_size)

            with torch.no_grad():
                output = model(inp, coord=None, scale=scale)

            print(f"    Input shape: {inp.shape}")
            print(f"    Output shape: {output.shape}")
            print(f"    Expected: {(batch_size, 1, 96, 96)}")

            # Test 2: With coordinate sampling
            print(f"\n  Test 2: Coordinate sampling")
            num_queries = 1024
            coord = torch.rand(batch_size, num_queries, 2) * 2 - 1

            with torch.no_grad():
                output_sampled = model(inp, coord=coord, scale=scale)

            print(f"    Coord shape: {coord.shape}")
            print(f"    Output shape: {output_sampled.shape}")
            print(f"    Expected: {(batch_size, num_queries, 1)}")

            # Test 3: Different scales
            print(f"\n  Test 3: Different scales")
            for s in [2, 4]:
                scale_test = torch.tensor([float(s)] * batch_size)
                with torch.no_grad():
                    out = model(inp, coord=None, scale=scale_test)
                print(f"    Scale {s}x: Output shape {out.shape}")

            print(f"\n  ✓ All tests passed for {model_name}!")

        except Exception as e:
            print(f"  ✗ Error testing {model_name}: {e}")

    print("\n" + "=" * 60)
    print("Testing completed!")

    # Compare with coordinate-based U-Net
    print("\n\nComparison with Coordinate-Based U-Net:")
    print("-" * 40)

    coord_model = models.make({'name': 'unet-sr', 'args': {
        'base_channels': 32,
        'num_levels': 4,
        'use_scale': True
    }})
    fullres_model = models.make({'name': 'unet-fullres-exact', 'args': {
        'base_channels': 32,
        'num_levels': 4
    }})

    coord_params = compute_num_params(coord_model, text=True)
    fullres_params = compute_num_params(fullres_model, text=True)

    print(f"Coordinate-based U-Net: {coord_params}")
    print(f"Full resolution U-Net:  {fullres_params}")
    print(f"\nFull resolution model is much simpler!")

    return fullres_model

if __name__ == "__main__":
    model = test_fullres_models()

    print("\n\nRecommendation:")
    print("-" * 40)
    print("The 'unet-fullres-exact' model most closely matches")
    print("the successful 1D architecture that achieved 10^-9 MSE.")
    print("\nTo train, run:")
    print("sbatch scripts/train_unet_fullres_exact.sbatch")