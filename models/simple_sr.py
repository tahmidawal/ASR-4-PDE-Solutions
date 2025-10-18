"""
Ultra-Simple Super-Resolution Model for PDE Fields

Philosophy: PDEs are smooth, global functions. We don't need complex
architectures designed for natural images with textures and edges.

This model:
1. Simple encoder: Just extract global context from LR
2. Simple INR: Map coordinates to values
3. No local ensemble, no feature unfolding, no bells and whistles
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from utils import make_coord

from models import register


@register('conv-global-mlp')
class ConvGlobalMLP(nn.Module):
    """
    Convolutional encoder with global pooling + MLP decoder.

    Architecture:
    - Encoder: 3 conv layers + global average pooling → global features
    - Decoder: MLP that takes (x, y, global_features, scale) → value

    Total params: ~100K (vs 1.5M for EDSR+complex INR)

    Philosophy: Extract global context from LR, then use coordinates
    to query the continuous function.
    """

    def __init__(self, hidden_dim=128, use_scale=True):
        super().__init__()
        self.use_scale = use_scale

        # Backbone encoder (keep lightweight) – produce spatial feature map
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
        )
        # Global context via average pooling (preserve original philosophy)
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # INR input combines: sampled local feat (hidden_dim) + rel_coord(2)
        # + rel_cell(2) + t(1) [+ global_feat(hidden_dim)]
        inr_input_dim = hidden_dim + 2 + 2
        if use_scale:
            inr_input_dim += 1
        # Always include global context expanded to queries
        inr_input_dim += hidden_dim

        self.inr = nn.Sequential(
            nn.Linear(inr_input_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1)
        )

        # Caches
        self.feat_map = None      # (B, C, H, W)
        self.global_feat = None   # (B, C)

    def gen_feat(self, inp):
        """Generate spatial and global features from LR input"""
        self.feat_map = self.backbone(inp)  # (batch, hidden_dim, H, W)
        self.global_feat = self.global_pool(self.feat_map).squeeze(-1).squeeze(-1)  # (batch, hidden_dim)
        return self.global_feat

    def query(self, coord, scale=None, cell=None):
        """
        Query values at given coordinates.

        Args:
            coord: (batch, num_queries, 2) - query coordinates in [-1, 1]
            scale: (batch,) or (batch, num_queries) - scale factors (S). Internally uses t=S^2.
            cell:  (batch, num_queries, 2) - pixel sizes
        """
        batch_size, num_queries, _ = coord.shape

        # Sample local features at query coordinates
        feat = self.feat_map
        # Precompute coordinate grid of feature map for relative offsets
        feat_coord = make_coord(feat.shape[-2:], flatten=False).to(coord.device)
        feat_coord = feat_coord.permute(2, 0, 1).unsqueeze(0).expand(feat.shape[0], 2, *feat.shape[-2:])

        # Slight epsilon to avoid boundary issues
        eps_shift = 1e-6
        coord_ = coord.clone()
        coord_.clamp_(-1 + 1e-6, 1 - 1e-6)

        q_feat = F.grid_sample(
            feat, coord_.flip(-1).unsqueeze(1), mode='bilinear', align_corners=False
        )[:, :, 0, :].permute(0, 2, 1)  # (B, Q, C)

        q_coord = F.grid_sample(
            feat_coord, coord_.flip(-1).unsqueeze(1), mode='bilinear', align_corners=False
        )[:, :, 0, :].permute(0, 2, 1)  # (B, Q, 2)

        rel_coord = coord - q_coord
        rel_coord[:, :, 0] *= feat.shape[-2]
        rel_coord[:, :, 1] *= feat.shape[-1]

        # Relative cell if provided
        if cell is not None:
            rel_cell = cell.clone()
            rel_cell[:, :, 0] *= feat.shape[-2]
            rel_cell[:, :, 1] *= feat.shape[-1]
        else:
            rel_cell = torch.zeros_like(rel_coord)

        # Scale conditioning as diffusion time t = S^2
        if self.use_scale and scale is not None:
            if scale.dim() == 1:
                t = (scale ** 2).unsqueeze(1).expand(batch_size, num_queries).unsqueeze(-1)
            elif scale.dim() == 2:
                t = (scale ** 2).unsqueeze(-1)
            else:
                t = scale
        else:
            t = None

        # Expand global context to queries
        g = self.global_feat.unsqueeze(1).expand(batch_size, num_queries, -1)

        parts = [q_feat, rel_coord, rel_cell, g]
        if (self.use_scale and t is not None):
            parts.insert(3, t)  # keep order: q_feat, rel_coord, rel_cell, t, g
        inp = torch.cat(parts, dim=-1)

        # Query INR
        pred = self.inr(inp.view(batch_size * num_queries, -1))
        pred = pred.view(batch_size, num_queries, 1)
        return pred

    def forward(self, inp, coord, cell=None, scale=None):
        """
        Full forward pass.

        Args:
            inp: (batch, 1, H, W) - LR input
            coord: (batch, num_queries, 2) - query coordinates
            cell: (batch, num_queries, 2) - pixel sizes
            scale: (batch,) - scale factors
        """
        self.gen_feat(inp)
        return self.query(coord, scale, cell)


@register('conv-global-mlp-fourier')
class ConvGlobalMLPFourier(nn.Module):
    """
    Convolutional encoder with global pooling + MLP decoder using Fourier features.

    Architecture:
    - Encoder: 3 conv layers + global average pooling → global features
    - Fourier features: sin/cos encoding of coordinates at multiple frequencies
    - Decoder: MLP that takes (fourier_features, global_features, scale) → value

    Since PDEs are composed of sinusoidal modes, Fourier features
    should help the network learn the spectral content directly.
    """

    def __init__(self, hidden_dim=128, num_freqs=10, use_scale=True,
                 use_cell=True, use_bicubic_input=True, scale_mapping: str = 's2'):
        super().__init__()
        self.use_scale = use_scale
        self.num_freqs = num_freqs
        self.use_cell = use_cell
        self.use_bicubic_input = use_bicubic_input
        assert scale_mapping in ('s2', 'log2'), 'scale_mapping must be one of {s2, log2}'
        self.scale_mapping = scale_mapping

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )

        # Fourier feature frequencies
        # Use powers of 2: [π, 2π, 4π, 8π, ...]
        freqs = 2 ** torch.arange(num_freqs, dtype=torch.float32) * np.pi
        self.register_buffer('freqs', freqs)

        # INR with Fourier features
        # Fourier features: sin(x*freq), cos(x*freq) for each freq and each coord
        fourier_dim = 2 * 2 * num_freqs  # 2 coords × 2 (sin/cos) × num_freqs
        inr_input_dim = fourier_dim + hidden_dim
        if self.use_cell:
            inr_input_dim += 2  # rel cell (dx, dy) in normalized coords
        if self.use_scale:
            inr_input_dim += 1  # t embedding
        if self.use_bicubic_input:
            inr_input_dim += 1  # bicubic prior at query point

        self.inr = nn.Sequential(
            nn.Linear(inr_input_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1)
        )

        self.feat = None

    def fourier_features(self, coord):
        """
        Generate Fourier features for coordinates.

        Args:
            coord: (batch, num_queries, 2)
        Returns:
            fourier_feat: (batch, num_queries, 2*2*num_freqs)
        """
        x = coord[:, :, 0:1]  # (batch, num_queries, 1)
        y = coord[:, :, 1:2]

        # Compute sin and cos for each frequency
        x_freq = x * self.freqs.view(1, 1, -1)  # (batch, num_queries, num_freqs)
        y_freq = y * self.freqs.view(1, 1, -1)

        fourier_feat = torch.cat([
            torch.sin(x_freq), torch.cos(x_freq),
            torch.sin(y_freq), torch.cos(y_freq)
        ], dim=-1)

        return fourier_feat

    def gen_feat(self, inp):
        self.feat = self.encoder(inp).squeeze(-1).squeeze(-1)
        return self.feat

    def _embed_scale(self, scale, batch_size: int, num_queries: int):
        if scale is None or (not self.use_scale):
            return None
        # scale can be (B,) or (B, Q)
        if scale.dim() == 1:
            s = scale.unsqueeze(1).expand(batch_size, num_queries).unsqueeze(-1)
        elif scale.dim() == 2:
            s = scale.unsqueeze(-1)
        else:
            s = scale
        if self.scale_mapping == 's2':
            t = s ** 2
        else:  # 'log2'
            # clamp to avoid log(0)
            t = torch.log2(torch.clamp(s, min=1e-6))
        return t

    def query(self, coord, scale=None, cell=None, bicubic_q=None):
        batch_size, num_queries, _ = coord.shape

        # Generate Fourier features
        fourier_feat = self.fourier_features(coord)

        # Expand global features
        feat = self.feat.unsqueeze(1).expand(batch_size, num_queries, -1)

        # Concatenate
        parts = [fourier_feat, feat]
        if self.use_cell and (cell is not None):
            parts.append(cell)
        t = self._embed_scale(scale, batch_size, num_queries)
        if t is not None:
            parts.append(t)
        if self.use_bicubic_input and (bicubic_q is not None):
            parts.append(bicubic_q)
        inp = torch.cat(parts, dim=-1)

        # Query INR
        inp_flat = inp.view(batch_size * num_queries, -1)
        pred = self.inr(inp_flat)
        pred = pred.view(batch_size, num_queries, 1)

        return pred

    def forward(self, inp, coord, cell=None, scale=None):
        self.gen_feat(inp)

        bicubic_q = None
        if self.use_bicubic_input and (scale is not None) and (cell is not None):
            # Compute bicubic baseline at target resolution and sample at coord
            # coord is on HR grid; use bilinear sampling on upsampled LR
            B = inp.shape[0]
            baselines = []
            for i in range(B):
                if scale.dim() == 0:
                    s_i = int(scale.item())
                elif scale.dim() == 1:
                    s_i = int(scale[i].item())
                else:  # (B, Q) not expected here; fallback to first query's scale
                    s_i = int(scale[i, 0].item())
                h_lr, w_lr = inp.shape[-2:]
                h_hr, w_hr = h_lr * s_i, w_lr * s_i
                up = F.interpolate(inp[i:i+1], size=(h_hr, w_hr), mode='bicubic', align_corners=False)
                q = F.grid_sample(up, coord[i:i+1].flip(-1).unsqueeze(1), mode='bilinear', align_corners=False)[:, :, 0, :]
                q = q.permute(0, 2, 1)  # (1, Q, 1)
                baselines.append(q)
            bicubic_q = torch.cat(baselines, dim=0)  # (B, Q, 1)

        return self.query(coord, scale, cell, bicubic_q)


@register('coord-only-mlp')
class CoordOnlyMLP(nn.Module):
    """
    Extreme baseline: No encoder, just learn from coordinates.

    This tests: Can the network learn the PDE function space
    purely from (x, y, scale) coordinates?
    """

    def __init__(self, hidden_dim=256):
        super().__init__()

        # MLP: (x, y, scale) → value
        self.mlp = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, inp, coord, cell=None, scale=None):
        """
        Args:
            inp: (batch, 1, H, W) - ignored in this model
            coord: (batch, num_queries, 2)
            scale: (batch,)
        """
        batch_size, num_queries, _ = coord.shape

        # Expand diffusion time t = S^2
        if scale.dim() == 1:
            scale = (scale ** 2).unsqueeze(1).expand(batch_size, num_queries).unsqueeze(-1)
        else:
            scale = scale ** 2

        # Concatenate coordinates and scale
        inp_mlp = torch.cat([coord, scale], dim=-1)

        # Flatten and query
        inp_flat = inp_mlp.view(batch_size * num_queries, -1)
        pred = self.mlp(inp_flat)
        pred = pred.view(batch_size, num_queries, 1)

        return pred
