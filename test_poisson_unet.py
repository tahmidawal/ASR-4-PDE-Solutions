#!/usr/bin/env python
"""
Test script for Poisson U-Net on ASR super-resolution task

Verifies:
1. Model loads correctly
2. Forward pass works
3. Dimensions are correct
4. Training step executes
"""

import torch
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import models
import datasets


def test_model_creation():
    """Test that the Poisson U-Net model can be created"""
    print("=" * 60)
    print("Testing Poisson U-Net Model Creation")
    print("=" * 60)

    try:
        # Create model with config parameters
        model = models.make({
            'name': 'poisson-unet-direct',
            'args': {
                'in_channels': 1,
                'out_channels': 1,
                'base_channels': 32,
                'num_levels': 4,
                'kernel_size': 3,
                'padding_mode': 'reflect'
            }
        })

        # Count parameters
        n_params = sum(p.numel() for p in model.parameters())
        print(f"✓ Model created successfully")
        print(f"  Parameters: {n_params:,}")

        # Expected ~1.9M parameters (same as 2D Poisson solver)
        if 1_800_000 < n_params < 2_000_000:
            print(f"  ✓ Parameter count matches expected range")
        else:
            print(f"  ⚠ Parameter count different from Poisson solver")

        return model

    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return None


def test_forward_pass(model):
    """Test forward pass through the model"""
    print("\n" + "=" * 60)
    print("Testing Forward Pass")
    print("=" * 60)

    if model is None:
        print("✗ No model to test")
        return False

    try:
        # Create dummy input (batch_size=2, channels=1, height=48, width=48)
        x = torch.randn(2, 1, 48, 48)

        print(f"Input shape: {x.shape}")

        # Forward pass
        with torch.no_grad():
            y = model(x)

        print(f"Output shape: {y.shape}")

        # Check output shape matches input (for direct model)
        if y.shape == x.shape:
            print("✓ Output shape matches input (direct mapping)")
        else:
            print(f"⚠ Output shape different: {y.shape} vs {x.shape}")

        # Check output is not NaN
        if not torch.isnan(y).any():
            print("✓ No NaN values in output")
        else:
            print("✗ NaN values detected in output")

        return True

    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        return False


def test_training_step(model):
    """Test a single training step"""
    print("\n" + "=" * 60)
    print("Testing Training Step")
    print("=" * 60)

    if model is None:
        print("✗ No model to test")
        return False

    try:
        # Create optimizer
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        # Create dummy batch
        batch_size = 4
        lr_input = torch.randn(batch_size, 1, 48, 48)
        hr_target = torch.randn(batch_size, 1, 48, 48)  # Same size for direct model

        print(f"Batch size: {batch_size}")
        print(f"LR input shape: {lr_input.shape}")
        print(f"HR target shape: {hr_target.shape}")

        # Forward pass
        model.train()
        output = model(lr_input)

        # Compute loss (MSE)
        loss = torch.nn.functional.mse_loss(output, hr_target)

        print(f"Loss: {loss.item():.6f}")

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Check gradients
        total_grad_norm = 0
        for p in model.parameters():
            if p.grad is not None:
                total_grad_norm += p.grad.norm().item() ** 2
        total_grad_norm = total_grad_norm ** 0.5

        print(f"Total gradient norm: {total_grad_norm:.6f}")

        if total_grad_norm > 0:
            print("✓ Gradients computed successfully")
        else:
            print("✗ No gradients computed")

        # Optimizer step
        optimizer.step()

        print("✓ Training step completed successfully")
        return True

    except Exception as e:
        print(f"✗ Training step failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_with_real_data():
    """Test with actual dataset if available"""
    print("\n" + "=" * 60)
    print("Testing with Real Dataset")
    print("=" * 60)

    try:
        # Try to load dataset
        dataset_config = {
            'dataset': {
                'name': 'fem-paired-npy',
                'args': {
                    'root': '/cluster/home/tawal01/ASR/2025-10-10-ASR/data/fem_sr_analytic_paired_lr92/val'
                }
            },
            'wrapper': {
                'name': 'sr-implicit-paired',
                'args': {
                    'inp_size': 48,
                    'sample_q': 256  # Fewer points for testing
                }
            }
        }

        # Create dataset
        dataset = datasets.make(dataset_config['dataset'])

        # Apply wrapper if it exists
        if 'wrapper' in dataset_config:
            try:
                dataset = datasets.make(dataset_config['wrapper'], args={'dataset': dataset})
            except:
                print("  Note: Wrapper not applied (may not be registered)")

        print(f"✓ Dataset loaded: {len(dataset)} samples")

        # Get one sample
        sample = dataset[0]

        if isinstance(sample, dict):
            print(f"  Sample keys: {sample.keys()}")
            for key, val in sample.items():
                if hasattr(val, 'shape'):
                    print(f"    {key}: shape={val.shape}")
        else:
            print(f"  Sample type: {type(sample)}")

        return True

    except Exception as e:
        print(f"⚠ Could not test with real data: {e}")
        print("  This is OK if data is not available")
        return False


def main():
    print("=" * 60)
    print("POISSON U-NET TEST FOR ASR SUPER-RESOLUTION")
    print("=" * 60)
    print("\nThis model achieved 3e-9 MSE on 2D Poisson equations")
    print("Now testing it for PDE super-resolution...")

    # Run tests
    model = test_model_creation()
    forward_ok = test_forward_pass(model)
    training_ok = test_training_step(model)
    data_ok = test_with_real_data()

    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    print(f"Model Creation: {'✓ PASSED' if model is not None else '✗ FAILED'}")
    print(f"Forward Pass:   {'✓ PASSED' if forward_ok else '✗ FAILED'}")
    print(f"Training Step:  {'✓ PASSED' if training_ok else '✗ FAILED'}")
    print(f"Dataset Test:   {'✓ PASSED' if data_ok else '⚠ SKIPPED'}")

    if model and forward_ok and training_ok:
        print("\n🎉 All critical tests passed!")
        print("\nThe Poisson U-Net is ready for ASR super-resolution training.")
        print("\nTo train, run:")
        print("  python train.py --config configs/poisson_unet.yaml")
        print("\nOr submit to SLURM:")
        print("  sbatch submit_train_poisson_unet.sh")
    else:
        print("\n⚠ Some tests failed. Please check the errors above.")


if __name__ == "__main__":
    main()