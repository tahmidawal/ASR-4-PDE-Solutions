""" Improved training script with early stopping and plotting """

import argparse
import os
import yaml
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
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
        if config.get('multi_step_lr') is None:
            lr_scheduler = None
        else:
            lr_scheduler = MultiStepLR(optimizer, **config['multi_step_lr'])
        for _ in range(epoch_start - 1):
            lr_scheduler.step()
    else:
        model = models.make(config['model']).cuda()
        optimizer = utils.make_optimizer(
            model.parameters(), config['optimizer'])
        epoch_start = 1
        if config.get('multi_step_lr') is None:
            lr_scheduler = None
        else:
            lr_scheduler = MultiStepLR(optimizer, **config['multi_step_lr'])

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
        loss = loss_fn(pred, gt)

        train_loss.add(loss.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        pred = None; loss = None

    return train_loss.item()


def plot_metrics(metrics_history, save_path):
    """Plot training metrics and save to file"""
    epochs = list(range(1, len(metrics_history['train_loss']) + 1))
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: Training Loss
    ax = axes[0, 0]
    ax.plot(epochs, metrics_history['train_loss'], 'b-', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('L1 Loss')
    ax.set_title('Training Loss')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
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
    
    # Plot 3: Learning Rate
    ax = axes[1, 0]
    ax.plot(epochs, metrics_history['lr'], 'r-', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Learning Rate Schedule')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    # Plot 4: Training Progress
    ax = axes[1, 1]
    ax.text(0.1, 0.9, f"Current Epoch: {len(epochs)}", transform=ax.transAxes, fontsize=12)
    ax.text(0.1, 0.8, f"Best PSNR: {metrics_history['best_psnr']:.4f} @ epoch {metrics_history['best_epoch']}", transform=ax.transAxes, fontsize=12)
    ax.text(0.1, 0.7, f"Current PSNR: {metrics_history['val_psnr'][-1] if metrics_history['val_psnr'] else 'N/A':.4f}", transform=ax.transAxes, fontsize=12)
    ax.text(0.1, 0.6, f"Patience: {metrics_history['patience_counter']}/{metrics_history['patience']}", transform=ax.transAxes, fontsize=12)
    
    # Early stopping status
    if metrics_history['patience_counter'] > 0:
        ax.text(0.1, 0.4, f"No improvement for {metrics_history['patience_counter']} epochs", 
                transform=ax.transAxes, fontsize=12, color='orange')
    
    ax.axis('off')
    
    plt.suptitle('Training Progress', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, 'training_metrics.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Also save metrics history as numpy file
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
        
        if lr_scheduler is not None:
            lr_scheduler.step()

        log_info.append('train: loss={:.4f}'.format(train_loss))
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
            if n_gpus > 1 and (config.get('eval_bsize') is not None):
                model_ = model.module
            else:
                model_ = model
            val_res = eval_psnr(val_loader, model_,
                data_norm=config['data_norm'],
                eval_type=config.get('eval_type'),
                eval_bsize=config.get('eval_bsize'))

            metrics_history['val_psnr'].append(val_res)
            log_info.append('val: psnr={:.4f}'.format(val_res))
            writer.add_scalars('psnr', {'val': val_res}, epoch)
            
            # Check for improvement
            if val_res > best_val_psnr:
                best_val_psnr = val_res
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