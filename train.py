"""
Simple training script for ultra-simple PDE super-resolution models.
"""

import argparse
import os
import yaml
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import datasets
import models
import utils


def make_data_loader(spec, tag=''):
    if spec is None:
        return None

    dataset = datasets.make(spec['dataset'])
    dataset = datasets.make(spec['wrapper'], args={'dataset': dataset})

    log('{} dataset: size={}'.format(tag, len(dataset)))
    for k, v in dataset[0].items():
        log('  {}: shape={}'.format(k, tuple(v.shape)))

    loader = DataLoader(dataset, batch_size=spec['batch_size'],
        shuffle=(tag == 'train'), num_workers=8, pin_memory=True)
    return loader


def make_data_loaders():
    train_loader = make_data_loader(config.get('train_dataset'), tag='train')
    val_loader = make_data_loader(config.get('val_dataset'), tag='val')
    return train_loader, val_loader


def prepare_training():
    model = models.make(config['model']).cuda()
    optimizer = utils.make_optimizer(model.parameters(), config['optimizer'])
    epoch_start = 1

    # Learning rate scheduler
    lr_scheduler = None
    if config.get('reduce_lr_on_plateau') is not None:
        lr_scheduler = ReduceLROnPlateau(optimizer, **config['reduce_lr_on_plateau'])

    log('model: #params={}'.format(utils.compute_num_params(model, text=True)))
    return model, optimizer, epoch_start, lr_scheduler


def train(train_loader, model, optimizer):
    model.train()
    loss_fn = nn.L1Loss()
    train_loss = utils.Averager()

    for batch in tqdm(train_loader, leave=False, desc='train'):
        for k, v in batch.items():
            batch[k] = v.cuda()

        # Forward pass
        pred = model(batch['inp'], batch['coord'], batch.get('cell'), batch.get('scale'))
        gt = batch['gt']

        # Loss
        loss = loss_fn(pred, gt)
        train_loss.add(loss.item())

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return train_loss.item()


def evaluate(val_loader, model):
    """Evaluate model on validation set"""
    model.eval()
    loss_fn = nn.L1Loss()

    val_loss = utils.Averager()
    val_psnr = utils.Averager()

    with torch.no_grad():
        for batch in tqdm(val_loader, leave=False, desc='val'):
            for k, v in batch.items():
                batch[k] = v.cuda()

            pred = model(batch['inp'], batch['coord'], batch.get('cell'), batch.get('scale'))
            gt = batch['gt']

            # Loss
            loss = loss_fn(pred, gt)
            val_loss.add(loss.item())

            # PSNR
            mse = (pred - gt).pow(2).mean()
            psnr = -10 * torch.log10(mse)
            val_psnr.add(psnr.item(), batch['inp'].shape[0])

    return val_psnr.item(), val_loss.item()


def plot_metrics(metrics_history, save_path):
    """Plot training metrics"""
    epochs = list(range(1, len(metrics_history['train_loss']) + 1))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Training loss
    ax = axes[0, 0]
    ax.plot(epochs, metrics_history['train_loss'], 'b-', linewidth=2, label='Train')
    if metrics_history['val_loss']:
        val_epochs = [e for e in epochs if e <= len(metrics_history['val_loss'])]
        ax.plot(val_epochs, metrics_history['val_loss'][:len(val_epochs)], 'r-', linewidth=2, label='Val')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('L1 Loss')
    ax.set_title('Training & Validation Loss')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    ax.legend()

    # Validation PSNR
    ax = axes[0, 1]
    if metrics_history['val_psnr']:
        val_epochs = [e for e in epochs if e <= len(metrics_history['val_psnr'])]
        ax.plot(val_epochs, metrics_history['val_psnr'][:len(val_epochs)], 'g-', linewidth=2)
        if metrics_history['best_epoch'] > 0:
            ax.plot(metrics_history['best_epoch'], metrics_history['best_psnr'],
                   'r*', markersize=15, label='Best')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('PSNR (dB)')
        ax.set_title('Validation PSNR')
        ax.grid(True, alpha=0.3)
        ax.legend()

    # Learning rate
    ax = axes[1, 0]
    ax.plot(epochs, metrics_history['lr'], 'r-', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Learning Rate Schedule')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    # Summary text
    ax = axes[1, 1]
    ax.axis('off')

    summary_text = f"""Training Summary

Current Epoch: {len(epochs)}
Best PSNR: {metrics_history['best_psnr']:.4f} dB
  @ epoch {metrics_history['best_epoch']}

Current Metrics:
  Train Loss: {metrics_history['train_loss'][-1]:.6f}
  Val Loss: {metrics_history['val_loss'][-1] if metrics_history['val_loss'] else 'N/A':.6f}
  Val PSNR: {metrics_history['val_psnr'][-1] if metrics_history['val_psnr'] else 'N/A':.4f} dB

Early Stopping:
  Patience: {metrics_history['patience_counter']}/{metrics_history['patience']}
"""

    ax.text(0.1, 0.9, summary_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))

    plt.suptitle('Simple SR Training Progress', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'training_metrics.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # Save metrics history
    np.save(os.path.join(save_path, 'metrics_history.npy'), metrics_history)


def main(config_, save_path):
    global config, log, writer
    config = config_
    log, writer = utils.set_save_path(save_path, remove=False)

    with open(os.path.join(save_path, 'config.yaml'), 'w') as f:
        yaml.dump(config, f, sort_keys=False)

    train_loader, val_loader = make_data_loaders()
    model, optimizer, epoch_start, lr_scheduler = prepare_training()

    epoch_max = config['epoch_max']
    epoch_val = config.get('epoch_val', 1)

    # Early stopping
    patience = config.get('early_stopping_patience', 50)
    best_val_psnr = -1e18
    best_epoch = 0
    patience_counter = 0

    # Metrics history
    metrics_history = {
        'train_loss': [],
        'val_loss': [],
        'val_psnr': [],
        'lr': [],
        'best_psnr': best_val_psnr,
        'best_epoch': best_epoch,
        'patience': patience,
        'patience_counter': patience_counter
    }

    timer = utils.Timer()

    for epoch in range(epoch_start, epoch_max + 1):
        t_epoch_start = timer.t()
        log_info = ['epoch {}/{}'.format(epoch, epoch_max)]

        # Current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        metrics_history['lr'].append(current_lr)
        writer.add_scalar('lr', current_lr, epoch)

        # Training
        train_loss = train(train_loader, model, optimizer)
        metrics_history['train_loss'].append(train_loss)

        log_info.append('train: loss={:.6f}'.format(train_loss))
        writer.add_scalars('loss', {'train': train_loss}, epoch)

        # Prepare checkpoint
        model_spec = config['model']
        model_spec['sd'] = model.state_dict()
        optimizer_spec = config['optimizer']
        optimizer_spec['sd'] = optimizer.state_dict()
        sv_file = {
            'model': model_spec,
            'optimizer': optimizer_spec,
            'epoch': epoch
        }

        # Save last checkpoint
        torch.save(sv_file, os.path.join(save_path, 'epoch-last.pth'))

        # Validation
        if (epoch_val is not None) and (epoch % epoch_val == 0):
            val_psnr, val_loss = evaluate(val_loader, model)

            metrics_history['val_psnr'].append(val_psnr)
            metrics_history['val_loss'].append(val_loss)

            log_info.append('val: loss={:.6f}, psnr={:.4f}'.format(val_loss, val_psnr))
            writer.add_scalars('loss', {'train': train_loss, 'val': val_loss}, epoch)
            writer.add_scalars('psnr', {'val': val_psnr}, epoch)

            # Check for improvement
            if val_psnr > best_val_psnr:
                best_val_psnr = val_psnr
                best_epoch = epoch
                patience_counter = 0
                metrics_history['best_psnr'] = best_val_psnr
                metrics_history['best_epoch'] = best_epoch
                torch.save(sv_file, os.path.join(save_path, 'epoch-best.pth'))
                log_info.append('(best)')
            else:
                patience_counter += 1
                metrics_history['patience_counter'] = patience_counter

            # LR scheduler step
            if lr_scheduler is not None:
                old_lr = optimizer.param_groups[0]['lr']
                lr_scheduler.step(val_loss)
                new_lr = optimizer.param_groups[0]['lr']
                if new_lr < old_lr:
                    log('Learning rate reduced from {:.2e} to {:.2e}'.format(old_lr, new_lr))

            # Early stopping
            if patience_counter >= patience:
                log('Early stopping triggered! No improvement for {} epochs.'.format(patience))
                log('Best PSNR: {:.4f} at epoch {}'.format(best_val_psnr, best_epoch))
                break

        t = timer.t()
        prog = (epoch - epoch_start + 1) / (epoch_max - epoch_start + 1)
        t_epoch = utils.time_text(t - t_epoch_start)
        t_elapsed, t_all = utils.time_text(t), utils.time_text(t / prog)
        log_info.append('{} {}/{}'.format(t_epoch, t_elapsed, t_all))

        log(', '.join(log_info))
        writer.flush()

        # Plot metrics
        plot_metrics(metrics_history, save_path)

    # Final plot
    plot_metrics(metrics_history, save_path)
    log('Training completed! Best PSNR: {:.4f} at epoch {}'.format(best_val_psnr, best_epoch))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--name', default=None)
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        print('config loaded.')

    save_name = args.name
    if save_name is None:
        save_name = '_' + args.config.split('/')[-1][:-len('.yaml')]
    save_path = os.path.join('./save', save_name)

    main(config, save_path)
