""" Improved training script with early stopping, plotting, and validation loss """

import argparse
import os
import yaml
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR, ReduceLROnPlateau
import matplotlib.pyplot as plt
import numpy as np

import datasets
import models
import utils
from test import eval_psnr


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
    if config.get('resume') is not None:
        sv_file = torch.load(config['resume'])
        model = models.make(sv_file['model'], load_sd=True).cuda()
        optimizer = utils.make_optimizer(
            model.parameters(), sv_file['optimizer'], load_sd=True)
        epoch_start = sv_file['epoch'] + 1
        
        # Create appropriate scheduler
        if config.get('reduce_lr_on_plateau') is not None:
            lr_scheduler = ReduceLROnPlateau(optimizer, **config['reduce_lr_on_plateau'])
        elif config.get('multi_step_lr') is not None:
            lr_scheduler = MultiStepLR(optimizer, **config['multi_step_lr'])
            for _ in range(epoch_start - 1):
                lr_scheduler.step()
        else:
            lr_scheduler = None
    else:
        model = models.make(config['model']).cuda()
        optimizer = utils.make_optimizer(
            model.parameters(), config['optimizer'])
        epoch_start = 1
        
        # Create appropriate scheduler
        if config.get('reduce_lr_on_plateau') is not None:
            lr_scheduler = ReduceLROnPlateau(optimizer, **config['reduce_lr_on_plateau'])
        elif config.get('multi_step_lr') is not None:
            lr_scheduler = MultiStepLR(optimizer, **config['multi_step_lr'])
        else:
            lr_scheduler = None

    log('model: #params={}'.format(utils.compute_num_params(model, text=True)))
    return model, optimizer, epoch_start, lr_scheduler


def train(train_loader, model, optimizer):
    model.train()
    loss_fn = nn.L1Loss()
    train_loss = utils.Averager()

    data_norm = config['data_norm']
    t = data_norm['inp']
    inp_sub = torch.FloatTensor(t['sub']).view(1, -1, 1, 1).cuda()
    inp_div = torch.FloatTensor(t['div']).view(1, -1, 1, 1).cuda()
    t = data_norm['gt']
    gt_sub = torch.FloatTensor(t['sub']).view(1, 1, -1).cuda()
    gt_div = torch.FloatTensor(t['div']).view(1, 1, -1).cuda()

    for batch in tqdm(train_loader, leave=False, desc='train'):
        for k, v in batch.items():
            batch[k] = v.cuda()

        inp = (batch['inp'] - inp_sub) / inp_div
        scale = batch.get('scale', None)
        pred = model(inp, batch['coord'], batch['cell'], scale)
        gt = (batch['gt'] - gt_sub) / gt_div

        # Compute bilinear baseline at per-sample HR size, then sample at coords, and normalize
        bs = batch['inp'].shape[0]
        base_samp_list = []
        for i in range(bs):
            cell_i = batch['cell'][i]
            hr_h = int(round(2.0 / cell_i[0, 0].item()))
            hr_w = int(round(2.0 / cell_i[0, 1].item()))
            base_hr_i = torch.nn.functional.interpolate(
                batch['inp'][i:i+1], size=(hr_h, hr_w), mode='bilinear', align_corners=False
            )
            coord_i = batch['coord'][i:i+1]
            base_samp_i = torch.nn.functional.grid_sample(
                base_hr_i, coord_i.flip(-1).unsqueeze(1), mode='bilinear', align_corners=False
            )[:, :, 0, :].permute(0, 2, 1)
            base_samp_list.append(base_samp_i)
        base_samp = torch.cat(base_samp_list, dim=0)
        baseline_norm = (base_samp - gt_sub) / gt_div

        # Residual supervision
        residual_target = gt - baseline_norm
        loss = loss_fn(pred, residual_target)

        train_loss.add(loss.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        pred = None; loss = None

    return train_loss.item()


def eval_with_loss(loader, model, data_norm=None, eval_type=None, eval_bsize=None):
    """Evaluate model and return both PSNR and loss"""
    model.eval()
    loss_fn = nn.L1Loss()
    
    if data_norm is None:
        data_norm = {
            'inp': {'sub': [0], 'div': [1]},
            'gt': {'sub': [0], 'div': [1]}
        }
    t = data_norm['inp']
    inp_sub = torch.FloatTensor(t['sub']).view(1, -1, 1, 1).cuda()
    inp_div = torch.FloatTensor(t['div']).view(1, -1, 1, 1).cuda()
    t = data_norm['gt']
    gt_sub = torch.FloatTensor(t['sub']).view(1, 1, -1).cuda()
    gt_div = torch.FloatTensor(t['div']).view(1, 1, -1).cuda()

    val_psnr = utils.Averager()
    val_loss = utils.Averager()

    with torch.no_grad():
        for batch in tqdm(loader, leave=False, desc='val'):
            for k, v in batch.items():
                batch[k] = v.cuda()

            inp = (batch['inp'] - inp_sub) / inp_div
            scale = batch.get('scale', None)
            
            pred = model(inp, batch['coord'], batch['cell'], scale)
            
            # Residual loss in normalized space (same as training)
            gt_normalized = (batch['gt'] - gt_sub) / gt_div
            # Bilinear baseline sampled at HR coords, normalized
            bs = batch['inp'].shape[0]
            base_samp_list = []
            for i in range(bs):
                cell_i = batch['cell'][i]
                hr_h = int(round(2.0 / cell_i[0, 0].item()))
                hr_w = int(round(2.0 / cell_i[0, 1].item()))
                base_hr_i = torch.nn.functional.interpolate(
                    batch['inp'][i:i+1], size=(hr_h, hr_w), mode='bilinear', align_corners=False
                )
                coord_i = batch['coord'][i:i+1]
                base_samp_i = torch.nn.functional.grid_sample(
                    base_hr_i, coord_i.flip(-1).unsqueeze(1), mode='bilinear', align_corners=False
                )[:, :, 0, :].permute(0, 2, 1)
                base_samp_list.append(base_samp_i)
            base_samp = torch.cat(base_samp_list, dim=0)
            baseline_norm = (base_samp - gt_sub) / gt_div

            residual_target = gt_normalized - baseline_norm
            loss = loss_fn(pred, residual_target)
            val_loss.add(loss.item())
            
            # Reconstruct full prediction for PSNR in original value range
            pred_full = (pred + baseline_norm) * gt_div + gt_sub
            gt_full = batch['gt']
            gt_min = gt_full.amin(); gt_max = gt_full.amax()
            peak = torch.tensor(2.0, device=pred_full.device) if (gt_min < -0.5 or gt_max > 1.0) else torch.tensor(1.0, device=pred_full.device)
            mse = torch.mean((pred_full - gt_full) ** 2)
            psnr = 20 * torch.log10(peak) - 10 * torch.log10(mse)
            val_psnr.add(psnr.item(), inp.shape[0])

    return val_psnr.item(), val_loss.item()


def plot_metrics(metrics_history, save_path):
    """Plot training metrics including validation loss"""
    epochs = list(range(1, len(metrics_history['train_loss']) + 1))
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Plot 1: Training Loss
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
    
    # Plot 2: Validation PSNR
    ax = axes[0, 1]
    if metrics_history['val_psnr']:
        val_epochs = [e for e in epochs if e <= len(metrics_history['val_psnr'])]
        ax.plot(val_epochs, metrics_history['val_psnr'][:len(val_epochs)], 'g-', linewidth=2)
        ax.plot(metrics_history['best_epoch'], metrics_history['best_psnr'], 'r*', markersize=15, label='Best')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('PSNR (dB)')
        ax.set_title('Validation PSNR')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    # Plot 3: PSNR vs Loss relationship
    ax = axes[0, 2]
    if metrics_history['val_loss'] and metrics_history['val_psnr']:
        ax.scatter(metrics_history['val_loss'], metrics_history['val_psnr'], alpha=0.6)
        ax.set_xlabel('Validation Loss')
        ax.set_ylabel('Validation PSNR (dB)')
        ax.set_title('PSNR vs Loss Correlation')
        ax.grid(True, alpha=0.3)
        # Add theoretical line: PSNR = -10*log10(loss) for L1 loss approximation
        loss_range = np.linspace(min(metrics_history['val_loss']), max(metrics_history['val_loss']), 100)
        theoretical_psnr = -10 * np.log10(loss_range)
        ax.plot(loss_range, theoretical_psnr, 'r--', alpha=0.5, label='Theoretical')
        ax.legend()
    
    # Plot 4: Learning Rate
    ax = axes[1, 0]
    ax.plot(epochs, metrics_history['lr'], 'r-', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Learning Rate Schedule')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    # Plot 5: Loss Ratio (Train/Val)
    ax = axes[1, 1]
    if metrics_history['val_loss']:
        val_epochs = [e for e in epochs if e <= len(metrics_history['val_loss'])]
        train_losses = [metrics_history['train_loss'][e-1] for e in val_epochs]
        val_losses = metrics_history['val_loss'][:len(val_epochs)]
        ratios = [t/v if v > 0 else 1 for t, v in zip(train_losses, val_losses)]
        ax.plot(val_epochs, ratios, 'purple', linewidth=2)
        ax.axhline(y=1, color='k', linestyle='--', alpha=0.5)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Train/Val Loss Ratio')
        ax.set_title('Overfitting Indicator')
        ax.grid(True, alpha=0.3)
    
    # Plot 6: Training Progress Summary
    ax = axes[1, 2]
    ax.axis('off')
    summary_text = f"Current Epoch: {len(epochs)}\n"
    summary_text += f"Best PSNR: {metrics_history['best_psnr']:.4f} @ epoch {metrics_history['best_epoch']}\n"
    summary_text += f"Current PSNR: {metrics_history['val_psnr'][-1] if metrics_history['val_psnr'] else 'N/A':.4f}\n"
    summary_text += f"Current Train Loss: {metrics_history['train_loss'][-1]:.6e}\n"
    summary_text += f"Current Val Loss: {metrics_history['val_loss'][-1] if metrics_history['val_loss'] else 'N/A':.6e}\n"
    summary_text += f"Patience: {metrics_history['patience_counter']}/{metrics_history['patience']}\n"
    
    # Add PSNR calculation note
    summary_text += f"\n--- PSNR Calculation ---\n"
    summary_text += f"PSNR = -10 * log10(MSE)\n"
    summary_text += f"MSE = mean((pred - gt)²)\n"
    summary_text += f"Higher PSNR = Better quality\n"
    
    # Early stopping status
    if metrics_history['patience_counter'] > 0:
        ax.text(0.1, 0.3, f"No improvement for {metrics_history['patience_counter']} epochs", 
                transform=ax.transAxes, fontsize=12, color='orange')
    
    ax.text(0.1, 0.9, summary_text, transform=ax.transAxes, fontsize=10, 
            verticalalignment='top', fontfamily='monospace')
    
    plt.suptitle('Training Progress - EDSR + INR', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'training_metrics.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Also save metrics history
    np.save(os.path.join(save_path, 'metrics_history.npy'), metrics_history)


def main(config_, save_path):
    global config, log, writer
    config = config_
    log, writer = utils.set_save_path(save_path)
    with open(os.path.join(save_path, 'config.yaml'), 'w') as f:
        yaml.dump(config, f, sort_keys=False)

    train_loader, val_loader = make_data_loaders()
    if config.get('data_norm') is None:
        config['data_norm'] = {
            'inp': {'sub': [0], 'div': [1]},
            'gt': {'sub': [0], 'div': [1]}
        }

    model, optimizer, epoch_start, lr_scheduler = prepare_training()

    n_gpus = len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))
    if n_gpus > 1:
        model = nn.parallel.DataParallel(model)

    epoch_max = config['epoch_max']
    epoch_val = config.get('epoch_val')
    
    # Early stopping parameters
    patience = config.get('early_stopping_patience', 50)
    best_val_psnr = -1e18
    best_epoch = 0
    patience_counter = 0
    
    # Metrics history for plotting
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

        # Get current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        metrics_history['lr'].append(current_lr)
        writer.add_scalar('lr', current_lr, epoch)

        # Training
        train_loss = train(train_loader, model, optimizer)
        metrics_history['train_loss'].append(train_loss)
        
        # Step MultiStepLR scheduler after training
        if lr_scheduler is not None and isinstance(lr_scheduler, MultiStepLR):
            lr_scheduler.step()

        log_info.append('train: loss={:.6e}'.format(train_loss))
        writer.add_scalars('loss', {'train': train_loss}, epoch)

        # Prepare model for saving
        if n_gpus > 1:
            model_ = model.module
        else:
            model_ = model
        model_spec = config['model']
        model_spec['sd'] = model_.state_dict()
        optimizer_spec = config['optimizer']
        optimizer_spec['sd'] = optimizer.state_dict()
        sv_file = {
            'model': model_spec,
            'optimizer': optimizer_spec,
            'epoch': epoch
        }

        # Always save last epoch
        torch.save(sv_file, os.path.join(save_path, 'epoch-last.pth'))

        # Validation
        if (epoch_val is not None) and (epoch % epoch_val == 0):
            if n_gpus > 1:
                model_ = model.module
            else:
                model_ = model
            
            # Get both PSNR and loss
            val_psnr, val_loss = eval_with_loss(val_loader, model_,
                data_norm=config['data_norm'],
                eval_type=config.get('eval_type'),
                eval_bsize=config.get('eval_bsize'))

            metrics_history['val_psnr'].append(val_psnr)
            metrics_history['val_loss'].append(val_loss)
            
            log_info.append('val: loss={:.6e}, psnr={:.4f}'.format(val_loss, val_psnr))
            writer.add_scalars('loss', {'train': train_loss, 'val': val_loss}, epoch)
            writer.add_scalars('psnr', {'val': val_psnr}, epoch)
            
            # Check for improvement
            if val_psnr > best_val_psnr:
                best_val_psnr = val_psnr
                best_epoch = epoch
                patience_counter = 0
                metrics_history['best_psnr'] = best_val_psnr
                metrics_history['best_epoch'] = best_epoch
                # Save best model
                torch.save(sv_file, os.path.join(save_path, 'epoch-best.pth'))
                log_info.append('(best)')
            else:
                patience_counter += 1
                metrics_history['patience_counter'] = patience_counter
            
            # Step ReduceLROnPlateau scheduler based on validation loss
            if lr_scheduler is not None and isinstance(lr_scheduler, ReduceLROnPlateau):
                old_lr = optimizer.param_groups[0]['lr']
                lr_scheduler.step(val_loss)
                new_lr = optimizer.param_groups[0]['lr']
                if new_lr < old_lr:
                    log('Learning rate reduced from {:.2e} to {:.2e}'.format(old_lr, new_lr))
                    # Save checkpoint when LR is reduced
                    torch.save(sv_file, os.path.join(save_path, f'epoch-{epoch}-lr-reduced.pth'))
                
            # Early stopping check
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
        
        # Plot metrics after each epoch
        plot_metrics(metrics_history, save_path)
    
    # Final plot
    plot_metrics(metrics_history, save_path)
    log('Training completed! Best PSNR: {:.4f} at epoch {}'.format(best_val_psnr, best_epoch))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config')
    parser.add_argument('--name', default=None)
    parser.add_argument('--tag', default=None)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--resume', default=None)
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        print('config loaded.')

    # Add resume to config if provided
    if args.resume is not None:
        config['resume'] = args.resume

    save_name = args.name
    if save_name is None:
        save_name = '_' + args.config.split('/')[-1][:-len('.yaml')]
    if args.tag is not None:
        save_name += '_' + args.tag
    save_path = os.path.join('./save', save_name)

    main(config, save_path)