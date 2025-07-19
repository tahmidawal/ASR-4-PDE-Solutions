import functools
import random
import math
from PIL import Image

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import torch.nn.functional as F

from datasets import register
from utils import to_pixel_samples, make_coord


@register('sr-implicit-paired')
class SRImplicitPaired(Dataset):

    def __init__(self, dataset, inp_size=None, augment=False, sample_q=None):
        self.dataset = dataset
        self.inp_size = inp_size
        self.augment = augment
        self.sample_q = sample_q

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img_lr, img_hr = self.dataset[idx]

        s = img_hr.shape[-2] // img_lr.shape[-2] # assume int scale
        if self.inp_size is None:
            h_lr, w_lr = img_lr.shape[-2:]
            img_hr = img_hr[:, :h_lr * s, :w_lr * s]
            crop_lr, crop_hr = img_lr, img_hr
        else:
            w_lr = self.inp_size
            x0 = random.randint(0, img_lr.shape[-2] - w_lr)
            y0 = random.randint(0, img_lr.shape[-1] - w_lr)
            crop_lr = img_lr[:, x0: x0 + w_lr, y0: y0 + w_lr]
            w_hr = w_lr * s
            x1 = x0 * s
            y1 = y0 * s
            crop_hr = img_hr[:, x1: x1 + w_hr, y1: y1 + w_hr]

        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            dflip = random.random() < 0.5

            def augment(x):
                if hflip:
                    x = x.flip(-2)
                if vflip:
                    x = x.flip(-1)
                if dflip:
                    x = x.transpose(-2, -1)
                return x

            crop_lr = augment(crop_lr)
            crop_hr = augment(crop_hr)

        hr_coord, hr_rgb = to_pixel_samples(crop_hr.contiguous())

        if self.sample_q is not None:
            sample_lst = np.random.choice(
                len(hr_coord), self.sample_q, replace=False)
            hr_coord = hr_coord[sample_lst]
            hr_rgb = hr_rgb[sample_lst]

        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / crop_hr.shape[-2]
        cell[:, 1] *= 2 / crop_hr.shape[-1]

        return {
            'inp': crop_lr,
            'coord': hr_coord,
            'cell': cell,
            'gt': hr_rgb
        }


def resize_fn(img, size):
    return transforms.ToTensor()(
        transforms.Resize(size, Image.BICUBIC)(
            transforms.ToPILImage()(img)))


@register('sr-implicit-downsampled')
class SRImplicitDownsampled(Dataset):

    def __init__(self, dataset, inp_size=None, scale_min=1, scale_max=None,
                 augment=False, sample_q=None):
        self.dataset = dataset
        self.inp_size = inp_size
        self.scale_min = scale_min
        if scale_max is None:
            scale_max = scale_min
        self.scale_max = scale_max
        self.augment = augment
        self.sample_q = sample_q

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img = self.dataset[idx]
        s = random.uniform(self.scale_min, self.scale_max)

        if self.inp_size is None:
            h_lr = math.floor(img.shape[-2] / s + 1e-9)
            w_lr = math.floor(img.shape[-1] / s + 1e-9)
            img = img[:, :round(h_lr * s), :round(w_lr * s)] # assume round int
            img_down = resize_fn(img, (h_lr, w_lr))
            crop_lr, crop_hr = img_down, img
        else:
            w_lr = self.inp_size
            w_hr = round(w_lr * s)
            x0 = random.randint(0, img.shape[-2] - w_hr)
            y0 = random.randint(0, img.shape[-1] - w_hr)
            crop_hr = img[:, x0: x0 + w_hr, y0: y0 + w_hr]
            crop_lr = resize_fn(crop_hr, w_lr)

        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            dflip = random.random() < 0.5

            def augment(x):
                if hflip:
                    x = x.flip(-2)
                if vflip:
                    x = x.flip(-1)
                if dflip:
                    x = x.transpose(-2, -1)
                return x

            crop_lr = augment(crop_lr)
            crop_hr = augment(crop_hr)

        hr_coord, hr_rgb = to_pixel_samples(crop_hr.contiguous())

        if self.sample_q is not None:
            sample_lst = np.random.choice(
                len(hr_coord), self.sample_q, replace=False)
            hr_coord = hr_coord[sample_lst]
            hr_rgb = hr_rgb[sample_lst]

        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / crop_hr.shape[-2]
        cell[:, 1] *= 2 / crop_hr.shape[-1]

        return {
            'inp': crop_lr,
            'coord': hr_coord,
            'cell': cell,
            'gt': hr_rgb
        }


@register('sr-implicit-uniform-varied')
class SRImplicitUniformVaried(Dataset):

    def __init__(self, dataset, size_min, size_max=None,
                 augment=False, gt_resize=None, sample_q=None):
        self.dataset = dataset
        self.size_min = size_min
        if size_max is None:
            size_max = size_min
        self.size_max = size_max
        self.augment = augment
        self.gt_resize = gt_resize
        self.sample_q = sample_q

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img_lr, img_hr = self.dataset[idx]
        p = idx / (len(self.dataset) - 1)
        w_hr = round(self.size_min + (self.size_max - self.size_min) * p)
        img_hr = resize_fn(img_hr, w_hr)

        if self.augment:
            if random.random() < 0.5:
                img_lr = img_lr.flip(-1)
                img_hr = img_hr.flip(-1)

        if self.gt_resize is not None:
            img_hr = resize_fn(img_hr, self.gt_resize)

        hr_coord, hr_rgb = to_pixel_samples(img_hr)

        if self.sample_q is not None:
            sample_lst = np.random.choice(
                len(hr_coord), self.sample_q, replace=False)
            hr_coord = hr_coord[sample_lst]
            hr_rgb = hr_rgb[sample_lst]

        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / img_hr.shape[-2]
        cell[:, 1] *= 2 / img_hr.shape[-1]

        return {
            'inp': img_lr,
            'coord': hr_coord,
            'cell': cell,
            'gt': hr_rgb
        }


def to_function_samples(func):
    """ Convert the function to coord-value pairs.
        func: Tensor, (1, H, W)
    """
    coord = make_coord(func.shape[-2:])
    values = func.view(1, -1).permute(1, 0)  # (H*W, 1)
    return coord, values


def resize_fn_single_channel(func, size):
    """Resize single channel function using bilinear interpolation"""
    # func: (1, H, W)
    func_resized = F.interpolate(func.unsqueeze(0), size=size, mode='bilinear', align_corners=False)
    return func_resized.squeeze(0)


@register('math-function-downsampled')
class MathFunctionDownsampled(Dataset):
    """Wrapper for mathematical function dataset with downsampling for super-resolution training"""

    def __init__(self, dataset, inp_size=None, scale_min=1, scale_max=None,
                 augment=False, sample_q=None):
        self.dataset = dataset
        self.inp_size = inp_size
        self.scale_min = scale_min
        if scale_max is None:
            scale_max = scale_min
        self.scale_max = scale_max
        self.augment = augment
        self.sample_q = sample_q

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        func = self.dataset[idx]  # (1, H, W)
        s = random.uniform(self.scale_min, self.scale_max)

        if self.inp_size is None:
            h_lr = math.floor(func.shape[-2] / s + 1e-9)
            w_lr = math.floor(func.shape[-1] / s + 1e-9)
            func = func[:, :round(h_lr * s), :round(w_lr * s)]
            func_down = resize_fn_single_channel(func, (h_lr, w_lr))
            crop_lr, crop_hr = func_down, func
        else:
            w_lr = self.inp_size
            w_hr = round(w_lr * s)
            x0 = random.randint(0, func.shape[-2] - w_hr)
            y0 = random.randint(0, func.shape[-1] - w_hr)
            crop_hr = func[:, x0: x0 + w_hr, y0: y0 + w_hr]
            crop_lr = resize_fn_single_channel(crop_hr, (w_lr, w_lr))

        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            dflip = random.random() < 0.5

            def augment(x):
                if hflip:
                    x = x.flip(-2)
                if vflip:
                    x = x.flip(-1)
                if dflip:
                    x = x.transpose(-2, -1)
                return x

            crop_lr = augment(crop_lr)
            crop_hr = augment(crop_hr)

        hr_coord, hr_values = to_function_samples(crop_hr.contiguous())

        if self.sample_q is not None:
            sample_lst = np.random.choice(
                len(hr_coord), self.sample_q, replace=False)
            hr_coord = hr_coord[sample_lst]
            hr_values = hr_values[sample_lst]

        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / crop_hr.shape[-2]
        cell[:, 1] *= 2 / crop_hr.shape[-1]

        return {
            'inp': crop_lr,
            'coord': hr_coord,
            'cell': cell,
            'gt': hr_values,
            'scale': torch.tensor(s, dtype=torch.float32)  # Add explicit scale information
        }


@register('pde-solution-implicit')
class PDESolutionImplicit(Dataset):
    """Wrapper for PDE solution dataset with implicit downsampling for super-resolution training"""
    
    def __init__(self, dataset, scale_min=1, scale_max=None, 
                 augment=False, sample_q=None):
        self.dataset = dataset
        self.scale_min = scale_min
        if scale_max is None:
            scale_max = scale_min
        self.scale_max = scale_max
        self.augment = augment
        self.sample_q = sample_q
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        fem_solution, analytical_solution = self.dataset[idx]  # fem: (1, 64, 64), analytical: (1, H, W)
        s = random.uniform(self.scale_min, self.scale_max)
        
        # The FEM solution is always 64x64, treat it as the low-resolution input
        # The analytical solution at high resolution is our target
        crop_lr = fem_solution  # (1, 64, 64)
        crop_hr = analytical_solution  # (1, H, W) where H = target_resolution
        
        # For implicit representation, we need to sample from the high-res analytical solution
        # The scale factor relates the 64x64 FEM to the sampled region
        # Since FEM is fixed at 64x64, we need to crop from analytical solution accordingly
        
        # Calculate the crop size from analytical solution based on scale
        # If s=2, we want a 128x128 region from analytical solution
        # If s=4, we want a 256x256 region from analytical solution
        w_hr = round(64 * s)
        
        # Crop from analytical solution if needed
        if w_hr < crop_hr.shape[-1]:
            # Random crop from the high-resolution analytical solution
            x0 = random.randint(0, crop_hr.shape[-2] - w_hr)
            y0 = random.randint(0, crop_hr.shape[-1] - w_hr)
            crop_hr = crop_hr[:, x0: x0 + w_hr, y0: y0 + w_hr]
            
            # Keep source at full resolution - attention can handle different sizes
            # This avoids tensor size mismatch issues in batching
            
            # Also crop the corresponding region from FEM solution
            fem_x0 = round(x0 * 64 / analytical_solution.shape[-2])
            fem_y0 = round(y0 * 64 / analytical_solution.shape[-1])
            fem_size = round(w_hr * 64 / analytical_solution.shape[-1])
            
            # Ensure we don't go out of bounds
            fem_size = min(fem_size, 64)
            fem_x0 = min(fem_x0, 64 - fem_size)
            fem_y0 = min(fem_y0, 64 - fem_size)
            
            crop_lr = crop_lr[:, fem_x0: fem_x0 + fem_size, fem_y0: fem_y0 + fem_size]
            
            # Resize crop_lr back to 64x64 if needed
            if crop_lr.shape[-1] != 64:
                crop_lr = resize_fn_single_channel(crop_lr, (64, 64))
        
        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            dflip = random.random() < 0.5
            
            def augment(x):
                if hflip:
                    x = x.flip(-2)
                if vflip:
                    x = x.flip(-1)
                if dflip:
                    x = x.transpose(-2, -1)
                return x
            
            crop_lr = augment(crop_lr)
            crop_hr = augment(crop_hr)
        
        hr_coord, hr_values = to_function_samples(crop_hr.contiguous())
        
        if self.sample_q is not None:
            sample_lst = np.random.choice(
                len(hr_coord), self.sample_q, replace=False)
            hr_coord = hr_coord[sample_lst]
            hr_values = hr_values[sample_lst]
        
        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / crop_hr.shape[-2]
        cell[:, 1] *= 2 / crop_hr.shape[-1]
        
        return {
            'inp': crop_lr,
            'coord': hr_coord,
            'cell': cell,
            'gt': hr_values,
            'scale': torch.tensor(s, dtype=torch.float32)
        }


@register('pde-solution-attention-implicit')
class PDESolutionAttentionImplicit(Dataset):
    """Wrapper for attention-based PDE solution dataset"""
    
    def __init__(self, dataset, scale_min=1, scale_max=None, 
                 augment=False, sample_q=None):
        self.dataset = dataset
        self.scale_min = scale_min
        if scale_max is None:
            scale_max = scale_min
        self.scale_max = scale_max
        self.augment = augment
        self.sample_q = sample_q
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        data = self.dataset[idx]
        fem_solution = data['fem_solution']  # (1, 64, 64)
        analytical_solution = data['analytical_solution']  # (1, H, W)
        source_term = data['source_term']  # (1, source_res, source_res)
        k1, k2 = data['k1'], data['k2']
        
        s = random.uniform(self.scale_min, self.scale_max)
        
        # The FEM solution is always 64x64
        crop_lr = fem_solution  # (1, 64, 64)
        crop_hr = analytical_solution  # (1, H, W)
        crop_source = source_term  # (1, source_res, source_res)
        
        # Calculate the crop size from analytical solution based on scale
        w_hr = round(64 * s)
        
        # Crop from analytical solution and source if needed
        if w_hr < crop_hr.shape[-1]:
            # Random crop from the high-resolution analytical solution
            x0 = random.randint(0, crop_hr.shape[-2] - w_hr)
            y0 = random.randint(0, crop_hr.shape[-1] - w_hr)
            crop_hr = crop_hr[:, x0: x0 + w_hr, y0: y0 + w_hr]
            
            # Keep source at full resolution - attention can handle different sizes
            # This avoids tensor size mismatch issues in batching
            
            # Also crop the corresponding region from FEM solution
            fem_x0 = round(x0 * 64 / analytical_solution.shape[-2])
            fem_y0 = round(y0 * 64 / analytical_solution.shape[-1])
            fem_size = round(w_hr * 64 / analytical_solution.shape[-1])
            
            # Ensure we don't go out of bounds
            fem_size = min(fem_size, 64)
            fem_x0 = min(fem_x0, 64 - fem_size)
            fem_y0 = min(fem_y0, 64 - fem_size)
            
            crop_lr = crop_lr[:, fem_x0: fem_x0 + fem_size, fem_y0: fem_y0 + fem_size]
            
            # Resize crop_lr back to 64x64 if needed
            if crop_lr.shape[-1] != 64:
                crop_lr = resize_fn_single_channel(crop_lr, (64, 64))
        
        if self.augment:
            hflip = random.random() < 0.5
            vflip = random.random() < 0.5
            dflip = random.random() < 0.5
            
            def augment(x):
                if hflip:
                    x = x.flip(-2)
                if vflip:
                    x = x.flip(-1)
                if dflip:
                    x = x.transpose(-2, -1)
                return x
            
            crop_lr = augment(crop_lr)
            crop_hr = augment(crop_hr)
            crop_source = augment(crop_source)
        
        hr_coord, hr_values = to_function_samples(crop_hr.contiguous())
        
        if self.sample_q is not None:
            sample_lst = np.random.choice(
                len(hr_coord), self.sample_q, replace=False)
            hr_coord = hr_coord[sample_lst]
            hr_values = hr_values[sample_lst]
        
        cell = torch.ones_like(hr_coord)
        cell[:, 0] *= 2 / crop_hr.shape[-2]
        cell[:, 1] *= 2 / crop_hr.shape[-1]
        
        return {
            'inp': crop_lr,
            'source': crop_source,
            'coord': hr_coord,
            'cell': cell,
            'gt': hr_values,
            'scale': torch.tensor(s, dtype=torch.float32),
            'k1': torch.tensor(k1, dtype=torch.float32),
            'k2': torch.tensor(k2, dtype=torch.float32)
        }
