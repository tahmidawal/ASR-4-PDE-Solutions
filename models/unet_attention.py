"""
Enhanced U-Net with Attention Mechanism for Super-Resolution
Designed to achieve 10^-8 MSE accuracy by better utilizing multi-scale features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from models import register


class SpatialAttention(nn.Module):
    """Spatial attention to focus on important regions"""
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        attention = self.sigmoid(self.conv(x))
        return x * attention


class ChannelAttention(nn.Module):
    """Channel attention to weight feature importance"""
    def __init__(self, in_channels, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class AttentionBlock(nn.Module):
    """Combined channel and spatial attention"""
    def __init__(self, in_channels):
        super().__init__()
        self.channel_att = ChannelAttention(in_channels)
        self.spatial_att = SpatialAttention(in_channels)

    def forward(self, x):
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x


@register('unet-attention')
class UNetWithAttention(nn.Module):
    """
    U-Net with attention mechanisms for high-precision super-resolution

    Key improvements over basic U-Net:
    1. Attention mechanisms at each scale
    2. Deeper INR with residual connections
    3. Learnable scale embedding
    4. Better feature fusion
    """

    def __init__(self,
                 base_channels=64,
                 num_levels=5,
                 use_attention=True):
        super().__init__()

        self.base_channels = base_channels
        self.num_levels = num_levels
        self.use_attention = use_attention

        # Encoder with attention
        self.encoders = nn.ModuleList()
        self.enc_attentions = nn.ModuleList()
        self.pools = nn.ModuleList()

        in_channels = 1
        for i in range(num_levels):
            out_channels = base_channels * (2 ** i)

            # Encoder block
            encoder = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
            self.encoders.append(encoder)

            # Attention block
            if use_attention:
                self.enc_attentions.append(AttentionBlock(out_channels))

            # Pooling
            if i < num_levels - 1:
                self.pools.append(nn.MaxPool2d(2))

            in_channels = out_channels

        # Bottleneck with extra processing
        bottleneck_channels = base_channels * (2 ** (num_levels - 1))
        self.bottleneck = nn.Sequential(
            nn.Conv2d(bottleneck_channels, bottleneck_channels * 2, 3, padding=1),
            nn.BatchNorm2d(bottleneck_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(bottleneck_channels * 2, bottleneck_channels * 2, 3, padding=1),
            nn.BatchNorm2d(bottleneck_channels * 2),
            nn.ReLU(inplace=True)
        )

        if use_attention:
            self.bottleneck_attention = AttentionBlock(bottleneck_channels * 2)

        # Decoder with attention
        self.decoders = nn.ModuleList()
        self.upconvs = nn.ModuleList()
        self.dec_attentions = nn.ModuleList()

        for i in range(num_levels - 1):
            if i == 0:
                in_channels = bottleneck_channels * 2
            else:
                in_channels = base_channels * (2 ** (num_levels - 1 - i))
            out_channels = base_channels * (2 ** (num_levels - 2 - i))

            # Upsampling
            self.upconvs.append(
                nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
            )

            # Decoder block (after concatenation with skip)
            decoder = nn.Sequential(
                nn.Conv2d(out_channels * 2, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
            self.decoders.append(decoder)

            if use_attention:
                self.dec_attentions.append(AttentionBlock(out_channels))

        # Output projection
        self.output_conv = nn.Conv2d(base_channels, base_channels, 1)

        # Enhanced INR decoder with residual connections
        self.build_inr_decoder()

        # Learnable scale embedding
        self.scale_embed = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 64)
        )

        # Cache
        self.encoder_features = None
        self.decoder_features = None
        self.bottleneck_features = None

    def build_inr_decoder(self):
        """Build a more powerful INR decoder"""
        # Calculate input dimension
        inr_input_dim = 0

        # Multi-scale features
        for i in range(self.num_levels):
            inr_input_dim += self.base_channels * (2 ** i)

        # Bottleneck
        inr_input_dim += self.base_channels * (2 ** self.num_levels)

        # Coordinates and cell
        inr_input_dim += 4

        # Scale embedding
        inr_input_dim += 64

        # Fourier features (fixed 16 frequencies)
        inr_input_dim += 4 * 16  # sin/cos for x,y

        # Deep INR with residual connections
        self.inr_layers = nn.ModuleList([
            nn.Linear(inr_input_dim, 1024),
            nn.Linear(1024, 1024),
            nn.Linear(1024, 512),
            nn.Linear(512, 512),
            nn.Linear(512, 256),
            nn.Linear(256, 256),
            nn.Linear(256, 128),
            nn.Linear(128, 64),
            nn.Linear(64, 1)
        ])

        self.inr_norms = nn.ModuleList([
            nn.LayerNorm(1024),
            nn.LayerNorm(1024),
            nn.LayerNorm(512),
            nn.LayerNorm(512),
            nn.LayerNorm(256),
            nn.LayerNorm(256),
            nn.LayerNorm(128),
            nn.LayerNorm(64)
        ])

        # Fourier frequencies
        freqs = 2 ** torch.arange(16, dtype=torch.float32) * np.pi
        self.register_buffer('fourier_freqs', freqs)

    def fourier_encode(self, coords):
        """Fourier positional encoding"""
        x = coords[..., 0:1]
        y = coords[..., 1:2]

        x_freq = x.unsqueeze(-1) * self.fourier_freqs
        y_freq = y.unsqueeze(-1) * self.fourier_freqs

        return torch.cat([
            torch.sin(x_freq).flatten(-2),
            torch.cos(x_freq).flatten(-2),
            torch.sin(y_freq).flatten(-2),
            torch.cos(y_freq).flatten(-2)
        ], dim=-1)

    def gen_feat(self, inp):
        """Generate multi-scale features with attention"""
        encoder_outputs = []
        x = inp

        # Encoder path
        for i, encoder in enumerate(self.encoders):
            x = encoder(x)
            if self.use_attention and i < len(self.enc_attentions):
                x = self.enc_attentions[i](x)
            encoder_outputs.append(x)
            if i < self.num_levels - 1:
                x = self.pools[i](x)

        # Bottleneck
        x = self.bottleneck(x)
        if self.use_attention:
            x = self.bottleneck_attention(x)
        bottleneck_output = x

        # Decoder path
        decoder_outputs = []
        for i, (upconv, decoder) in enumerate(zip(self.upconvs, self.decoders)):
            x = upconv(x)

            # Get skip connection
            skip = encoder_outputs[-(i + 2)]

            # Align sizes if needed
            if x.shape[2:] != skip.shape[2:]:
                diff_h = skip.shape[2] - x.shape[2]
                diff_w = skip.shape[3] - x.shape[3]
                x = F.pad(x, (diff_w // 2, diff_w - diff_w // 2,
                             diff_h // 2, diff_h - diff_h // 2))

            # Concatenate and decode
            x = torch.cat([x, skip], dim=1)
            x = decoder(x)

            if self.use_attention and i < len(self.dec_attentions):
                x = self.dec_attentions[i](x)

            decoder_outputs.append(x)

        # Final output
        final_features = self.output_conv(x)

        # Store for querying
        self.encoder_features = encoder_outputs
        self.bottleneck_features = bottleneck_output
        self.decoder_features = decoder_outputs + [final_features]

        return final_features

    def query(self, coord, scale, cell):
        """Query with enhanced INR decoder"""
        B, Q, _ = coord.shape

        # Clamp coordinates
        coord_clamped = coord.clamp(-1 + 1e-6, 1 - 1e-6)

        # Sample multi-scale features
        sampled_features = []

        for feat in self.encoder_features:
            grid = coord_clamped.flip(-1).unsqueeze(1)
            sampled = F.grid_sample(feat, grid, mode='bilinear', align_corners=False)
            sampled = sampled.squeeze(2).permute(0, 2, 1)
            sampled_features.append(sampled)

        # Sample bottleneck
        grid = coord_clamped.flip(-1).unsqueeze(1)
        sampled = F.grid_sample(self.bottleneck_features, grid, mode='bilinear', align_corners=False)
        sampled = sampled.squeeze(2).permute(0, 2, 1)
        sampled_features.append(sampled)

        # Concatenate all features
        features = torch.cat(sampled_features, dim=-1)

        # Add coordinates and cell
        features = torch.cat([features, coord, cell], dim=-1)

        # Add Fourier encoding
        fourier_feat = self.fourier_encode(coord)
        features = torch.cat([features, fourier_feat], dim=-1)

        # Add scale embedding
        if scale.dim() == 1:
            scale_expanded = scale.unsqueeze(1).expand(B, Q).unsqueeze(-1)
        else:
            scale_expanded = scale.unsqueeze(-1)

        scale_emb = self.scale_embed(scale_expanded)
        features = torch.cat([features, scale_emb], dim=-1)

        # Pass through deep INR with residual connections
        x = features.view(B * Q, -1)

        for i, (layer, norm) in enumerate(zip(self.inr_layers[:-1], self.inr_norms)):
            residual = x if i > 0 and x.shape[-1] == layer.out_features else None
            x = layer(x)
            x = norm(x)
            x = F.relu(x)
            if residual is not None and residual.shape == x.shape:
                x = x + residual * 0.1  # Scaled residual

        # Final layer
        x = self.inr_layers[-1](x)

        return x.view(B, Q, 1)

    def forward(self, inp, coord, cell=None, scale=None):
        """Full forward pass"""
        self.gen_feat(inp)

        if cell is None:
            cell = torch.ones_like(coord) * (2.0 / inp.shape[-1])

        if scale is None:
            scale = torch.ones(inp.shape[0], device=inp.device)

        return self.query(coord, scale, cell)