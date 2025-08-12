import os
import numpy as np
import torch
from torch.utils.data import Dataset

from datasets import register


@register('fem-paired-npy')
class FEMPairedNpy(Dataset):
    """
    Paired LR/HR dataset from pre-generated .npy files.
    Directory layout:
      root/
        lr/ 000000.npy, ... (1 x H_lr x W_lr)
        hr/ 000000.npy, ... (1 x H_hr x W_hr)
        meta.json (optional)
    Returns (img_lr, img_hr), both torch.FloatTensor.
    """

    def __init__(self, root: str):
        self.root = root
        self.lr_dir = os.path.join(root, 'lr')
        self.hr_dir = os.path.join(root, 'hr')
        if not os.path.isdir(self.lr_dir) or not os.path.isdir(self.hr_dir):
            raise FileNotFoundError(f"Expected lr/ and hr/ under {root}")

        self.ids = sorted([f[:-4] for f in os.listdir(self.hr_dir) if f.endswith('.npy')])
        # keep only ids that also exist in lr
        self.ids = [sid for sid in self.ids if os.path.isfile(os.path.join(self.lr_dir, sid + '.npy'))]
        if len(self.ids) == 0:
            raise RuntimeError(f"No paired .npy files found in {self.lr_dir} and {self.hr_dir}")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        sid = self.ids[idx]
        lr = np.load(os.path.join(self.lr_dir, sid + '.npy'))  # (1, H_lr, W_lr)
        hr = np.load(os.path.join(self.hr_dir, sid + '.npy'))  # (1, H_hr, W_hr)
        # Ensure float32 torch tensors
        lr_t = torch.from_numpy(lr.astype(np.float32))
        hr_t = torch.from_numpy(hr.astype(np.float32))
        return lr_t, hr_t 