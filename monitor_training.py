#!/usr/bin/env python3
"""
Monitor training progress of all U-Net experiments
"""

import os
import glob
import re
from datetime import datetime

def parse_log_line(line):
    """Extract epoch and loss values from log line"""
    # Pattern: epoch X/Y, train: loss=Z, val: loss=W
    pattern = r'epoch (\d+)/\d+, train: loss=([\d.e-]+), val: loss=([\d.e-]+)'
    match = re.search(pattern, line)
    if match:
        return {
            'epoch': int(match.group(1)),
            'train_loss': float(match.group(2)),
            'val_loss': float(match.group(3))
        }
    return None

def get_latest_metrics(log_file):
    """Get the latest training metrics from a log file"""
    if not os.path.exists(log_file):
        return None

    last_metrics = None
    best_val_loss = float('inf')
    best_epoch = 0

    try:
        with open(log_file, 'r') as f:
            lines = f.readlines()

        for line in lines:
            metrics = parse_log_line(line)
            if metrics:
                last_metrics = metrics
                if metrics['val_loss'] < best_val_loss:
                    best_val_loss = metrics['val_loss']
                    best_epoch = metrics['epoch']

        if last_metrics:
            last_metrics['best_val_loss'] = best_val_loss
            last_metrics['best_epoch'] = best_epoch

    except:
        pass

    return last_metrics

def format_scientific(value):
    """Format number in scientific notation"""
    if value < 1e-4:
        return f"{value:.2e}"
    else:
        return f"{value:.6f}"

def monitor_experiments():
    """Monitor all running experiments"""

    print("=" * 80)
    print(f"Training Progress Monitor - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    # Define experiments to monitor
    experiments = [
        ('unet_sr', 'Coordinate U-Net (baseline)'),
        ('unet_sr_fourier', 'Coordinate U-Net + Fourier'),
        ('unet_fullres_exact', 'Full Resolution U-Net (exact 1D port)'),
        ('unet_sr_enhanced', 'Enhanced U-Net (64 channels)'),
        ('unet_attention', 'U-Net with Attention'),
    ]

    # Also check for any other running experiments
    log_pattern = 'logs/unet_*.out'
    log_files = glob.glob(log_pattern)

    print(f"\n{'Experiment':<30} {'Epoch':<10} {'Train Loss':<12} {'Val Loss':<12} {'Best Val':<12} {'Status'}")
    print("-" * 90)

    for exp_name, description in experiments:
        # Find the latest log file for this experiment
        exp_logs = sorted([f for f in log_files if exp_name in f])

        if exp_logs:
            latest_log = exp_logs[-1]
            metrics = get_latest_metrics(latest_log)

            if metrics:
                status = "Running" if metrics['epoch'] < 500 else "Completed"

                # Check if improving
                if metrics['val_loss'] == metrics['best_val_loss']:
                    status += " ✓"

                print(f"{exp_name:<30} {metrics['epoch']:<10} "
                      f"{format_scientific(metrics['train_loss']):<12} "
                      f"{format_scientific(metrics['val_loss']):<12} "
                      f"{format_scientific(metrics['best_val_loss']):<12} "
                      f"{status}")
            else:
                print(f"{exp_name:<30} {'N/A':<10} {'N/A':<12} {'N/A':<12} {'N/A':<12} Starting...")
        else:
            print(f"{exp_name:<30} {'N/A':<10} {'N/A':<12} {'N/A':<12} {'N/A':<12} Not started")

    # Analysis
    print("\n" + "=" * 80)
    print("Analysis:")
    print("-" * 40)

    # Find best performing model
    best_model = None
    best_loss = float('inf')

    for exp_name, _ in experiments:
        exp_logs = sorted([f for f in log_files if exp_name in f])
        if exp_logs:
            metrics = get_latest_metrics(exp_logs[-1])
            if metrics and metrics['best_val_loss'] < best_loss:
                best_loss = metrics['best_val_loss']
                best_model = exp_name

    if best_model:
        print(f"Best performing model: {best_model}")
        print(f"Best validation MSE: {format_scientific(best_loss)}")

        # Distance from target
        target = 1e-8
        if best_loss > target:
            factor = best_loss / target
            print(f"Distance from 10^-8 target: {factor:.0f}x")
        else:
            print(f"✓ Achieved target accuracy!")

    # Recommendations
    print("\n" + "=" * 80)
    print("Recommendations:")
    print("-" * 40)

    if best_loss > 1e-6:
        print("• Models are still far from 10^-8 target")
        print("• Full resolution model should perform best")
        print("• Consider:")
        print("  - Training for more epochs (500+)")
        print("  - Monitoring if loss is still decreasing")
        print("  - Adjusting learning rate if plateaued")
    elif best_loss > 1e-7:
        print("• Getting closer to target!")
        print("• Continue training current best model")
        print("• May need 1000+ epochs to reach 10^-8")
    else:
        print("• Excellent progress!")
        print("• Within striking distance of 10^-8")

    print("\nTo check detailed progress:")
    print("tail -f logs/<experiment>_*.out")

if __name__ == "__main__":
    monitor_experiments()