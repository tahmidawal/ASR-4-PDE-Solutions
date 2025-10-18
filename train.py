"""
Simple training script for ultra-simple PDE super-resolution models.
"""

import argparse
import os
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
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
    # Optionally run the entire forward path in float64 for high-precision training
    if bool(config.get('use_model_double', False)):
        model = model.double()
    optimizer = utils.make_optimizer(model.parameters(), config['optimizer'])
    epoch_start = 1

    # Learning rate scheduler
    lr_scheduler = None
    if config.get('reduce_lr_on_plateau') is not None:
        lr_scheduler = ReduceLROnPlateau(optimizer, **config['reduce_lr_on_plateau'])

    log('model: #params={}'.format(utils.compute_num_params(model, text=True)))
    return model, optimizer, epoch_start, lr_scheduler


def bicubic_query_at_coords(inp, coord, scale):
    """Query bicubic-upsampled LR at HR coordinates.

    Args:
        inp:   (B, 1, H_lr, W_lr)
        coord: (B, Q, 2) in [-1, 1] over HR grid
        scale: (B,) scale factors (int)
    Returns:
        baseline: (B, Q, 1)
    """
    B = inp.shape[0]
    baselines = []
    for i in range(B):
        s_i = int(scale[i].item()) if scale.dim() > 0 else int(scale.item())
        h_lr, w_lr = inp.shape[-2:]
        h_hr, w_hr = h_lr * s_i, w_lr * s_i
        up = F.interpolate(inp[i:i+1], size=(h_hr, w_hr), mode='bicubic', align_corners=False)
        q = F.grid_sample(up, coord[i:i+1].flip(-1).unsqueeze(1), mode='bilinear', align_corners=False)[:, :, 0, :]
        q = q.permute(0, 2, 1)  # (1, Q, 1)
        baselines.append(q)
    return torch.cat(baselines, dim=0)  # (B, Q, 1)


def train(train_loader, model, optimizer):
    model.train()
    use_residual = bool(config.get('use_residual', False))
    loss_type = config.get('loss', 'l1')  # 'l1' or 'mse_double'
    train_loss = utils.Averager()
    model_is_double = next(model.parameters()).dtype == torch.float64

    for batch in tqdm(train_loader, leave=False, desc='train'):
        for k, v in batch.items():
            batch[k] = v.cuda()
            if model_is_double and isinstance(batch[k], torch.Tensor) and batch[k].dtype.is_floating_point:
                batch[k] = batch[k].double()

        pred = model(batch['inp'], batch['coord'], batch.get('cell'), batch.get('scale'))  # (B,Q,1)
        gt = batch['gt']

        if use_residual:
            # Compute bicubic baseline at query coords; train network to predict residual only
            scale = batch.get('scale')
            # Ensure batch vector shape
            if scale is None:
                raise RuntimeError('scale required for residual mode')
            if scale.dim() == 0:
                scale = scale.view(1).repeat(pred.shape[0])
            baseline = bicubic_query_at_coords(batch['inp'], batch['coord'], scale)
            gt = gt - baseline

        # Loss
        if loss_type == 'mse_double':
            # If model runs in double, tensors are already float64
            if model_is_double:
                loss = F.mse_loss(pred, gt)
            else:
                loss = F.mse_loss(pred.double(), gt.double())
        else:
            loss = nn.functional.l1_loss(pred, gt)
        train_loss.add(loss.item())

        # Backward
        optimizer.zero_grad()
        loss.backward()
        # Optional grad clipping
        if config.get('grad_clip') is not None:
            nn.utils.clip_grad_norm_(model.parameters(), float(config['grad_clip']))
        optimizer.step()

    return train_loss.item()


def evaluate(val_loader, model):
    """Evaluate model on validation set"""
    model.eval()
    use_residual = bool(config.get('use_residual', False))
    loss_type = config.get('loss', 'l1')
    model_is_double = next(model.parameters()).dtype == torch.float64

    val_loss = utils.Averager()

    with torch.no_grad():
        for batch in tqdm(val_loader, leave=False, desc='val'):
            for k, v in batch.items():
                batch[k] = v.cuda()
                if model_is_double and isinstance(batch[k], torch.Tensor) and batch[k].dtype.is_floating_point:
                    batch[k] = batch[k].double()

            pred = model(batch['inp'], batch['coord'], batch.get('cell'), batch.get('scale'))
            gt = batch['gt']

            if use_residual:
                scale = batch.get('scale')
                if scale.dim() == 0:
                    scale = scale.view(1).repeat(pred.shape[0])
                baseline = bicubic_query_at_coords(batch['inp'], batch['coord'], scale)
                pred_for_loss = pred
                gt_for_loss = gt - baseline
            else:
                pred_for_loss = pred
                gt_for_loss = gt

            if loss_type == 'mse_double':
                if model_is_double:
                    loss = F.mse_loss(pred_for_loss, gt_for_loss)
                else:
                    loss = F.mse_loss(pred_for_loss.double(), gt_for_loss.double())
            else:
                loss = nn.functional.l1_loss(pred_for_loss, gt_for_loss)
            val_loss.add(loss.item())

    return val_loss.item()


def plot_metrics(metrics_history, save_path):
    """Plot training metrics"""
    epochs = list(range(1, len(metrics_history['train_loss']) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Training loss
    ax = axes[0]
    ax.plot(epochs, metrics_history['train_loss'], 'b-', linewidth=2, label='Train')
    if metrics_history['val_loss']:
        val_epochs = [e for e in epochs if e <= len(metrics_history['val_loss'])]
        ax.plot(val_epochs, metrics_history['val_loss'][:len(val_epochs)], 'r-', linewidth=2, label='Val')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training & Validation Loss (lower is better)')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    ax.legend()

    # (PSNR plot removed)

    # Learning rate
    ax = axes[1]
    ax.plot(epochs, metrics_history['lr'], 'r-', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Learning Rate Schedule')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    plt.suptitle('Simple SR Training Progress (Loss & LR)', fontsize=16)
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
    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0

    # Metrics history
    metrics_history = {
        'train_loss': [],
        'val_loss': [],
        'lr': [],
        'best_val_loss': best_val_loss,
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
            val_loss = evaluate(val_loader, model)
            metrics_history['val_loss'].append(val_loss)

            log_info.append('val: loss={:.6f}'.format(val_loss))
            writer.add_scalars('loss', {'train': train_loss, 'val': val_loss}, epoch)

            # Check for improvement
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                patience_counter = 0
                metrics_history['best_val_loss'] = best_val_loss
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
                log('Best Val Loss: {:.6f} at epoch {}'.format(best_val_loss, best_epoch))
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
    log('Training completed! Best Val Loss: {:.6f} at epoch {}'.format(best_val_loss, best_epoch))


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
