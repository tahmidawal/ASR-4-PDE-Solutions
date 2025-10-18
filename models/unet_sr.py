"""
2D U-Net for Super-Resolution with Implicit Neural Representation

Based on the successful 1D U-Net that achieved 10^-9 MSE on Poisson problems.
Adapts the multi-scale encoder-decoder architecture to 2D super-resolution.

Key features:
- Multi-scale processing through encoder-decoder with skip connections
- Implicit neural representation decoder for arbitrary resolution
- Support for Fourier positional encoding
- Residual learning over bicubic baseline
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from utils import make_coord
from models import register


class ConvBlock(nn.Module):
    """Basic convolutional block: Conv -> ReLU -> Conv -> ReLU"""
    def __init__(self, in_channels, out_channels, kernel_size=3, padding_mode='reflect'):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size,
                               padding=padding, padding_mode=padding_mode)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size,
                               padding=padding, padding_mode=padding_mode)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        return x


@register('unet-sr')
class UNet2DSR(nn.Module):
    """
    2D U-Net for super-resolution with implicit neural representation.

    Architecture:
    - Encoder: 4 levels with Conv blocks and MaxPool2d
    - Bottleneck: Process at lowest resolution
    - Decoder: 4 levels with ConvTranspose2d and skip connections
    - INR head: Query multi-scale features at arbitrary coordinates

    Args:
        base_channels: Initial number of channels (doubles at each level)
        num_levels: Number of encoder/decoder levels (default: 4)
        kernel_size: Convolution kernel size (default: 3)
        use_scale: Whether to use scale conditioning
        use_fourier: Whether to use Fourier positional encoding
        num_fourier_freqs: Number of Fourier frequencies if enabled
    """

    def __init__(self,
                 base_channels=32,
                 num_levels=4,
                 kernel_size=3,
                 use_scale=True,
                 use_fourier=False,
                 num_fourier_freqs=10,
                 padding_mode='reflect'):
        super().__init__()

        self.base_channels = base_channels
        self.num_levels = num_levels
        self.use_scale = use_scale
        self.use_fourier = use_fourier
        self.num_fourier_freqs = num_fourier_freqs

        # Build encoder
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()

        in_channels = 1
        for i in range(num_levels):
            out_channels = base_channels * (2 ** i)
            self.encoders.append(ConvBlock(in_channels, out_channels, kernel_size, padding_mode))
            if i < num_levels - 1:
                self.pools.append(nn.MaxPool2d(2))
            in_channels = out_channels

        # Bottleneck
        bottleneck_channels = base_channels * (2 ** (num_levels - 1))
        self.bottleneck = ConvBlock(bottleneck_channels, bottleneck_channels * 2,
                                    kernel_size, padding_mode)

        # Build decoder
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()

        for i in range(num_levels - 1):
            # Calculate input channels for upconv
            if i == 0:
                # First upconv: takes bottleneck output (doubled channels)
                in_channels = base_channels * (2 ** num_levels)  # e.g., 512 for base=32, levels=4
            else:
                # Subsequent upconvs: take previous decoder output
                in_channels = base_channels * (2 ** (num_levels - 1 - i))

            # Calculate output channels for upconv
            out_channels = base_channels * (2 ** (num_levels - 2 - i))

            # Upsampling convolution
            self.upconvs.append(nn.ConvTranspose2d(in_channels, out_channels,
                                                   kernel_size=2, stride=2))

            # Decoder block (receives concatenated features from skip connection)
            # Input channels = upconv output + skip connection
            decoder_in_channels = out_channels + out_channels  # Both are out_channels after upconv
            self.decoders.append(ConvBlock(decoder_in_channels, out_channels,
                                          kernel_size, padding_mode))

        # Output projection to get feature map
        self.output_conv = nn.Conv2d(base_channels, base_channels, kernel_size=1)

        # Prepare Fourier frequencies if needed
        if use_fourier:
            freqs = 2 ** torch.arange(num_fourier_freqs, dtype=torch.float32) * np.pi
            self.register_buffer('fourier_freqs', freqs)

        # INR decoder: takes features at query points and outputs values
        # Input: features from multiple scales + coordinates + optional scale/fourier
        inr_input_dim = 0

        # Features from each encoder level (sampled at query coords)
        for i in range(num_levels):
            inr_input_dim += base_channels * (2 ** i)

        # Add bottleneck features
        inr_input_dim += bottleneck_channels * 2

        # Add coordinate dimensions
        inr_input_dim += 2  # (x, y) coordinates
        inr_input_dim += 2  # relative cell size

        if use_fourier:
            inr_input_dim += 4 * num_fourier_freqs  # sin/cos for x and y

        if use_scale:
            inr_input_dim += 1  # scale factor (as t = s^2)

        # INR MLP
        self.inr = nn.Sequential(
            nn.Linear(inr_input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1)
        )

        # Cache for features
        self.encoder_features = None
        self.bottleneck_features = None

    def fourier_features(self, coord):
        """
        Generate Fourier features for coordinates.

        Args:
            coord: (B, Q, 2) coordinates in [-1, 1]
        Returns:
            features: (B, Q, 4*num_freqs)
        """
        x = coord[:, :, 0:1]  # (B, Q, 1)
        y = coord[:, :, 1:2]  # (B, Q, 1)

        # Compute sin/cos for each frequency
        x_freq = x * self.fourier_freqs.view(1, 1, -1)  # (B, Q, num_freqs)
        y_freq = y * self.fourier_freqs.view(1, 1, -1)

        features = torch.cat([
            torch.sin(x_freq), torch.cos(x_freq),
            torch.sin(y_freq), torch.cos(y_freq)
        ], dim=-1)

        return features

    def gen_feat(self, inp):
        """
        Generate multi-scale features through U-Net encoder-decoder.

        Args:
            inp: (B, 1, H, W) input image
        """
        # Encoder path
        encoder_outputs = []
        x = inp

        for i, encoder in enumerate(self.encoders):
            x = encoder(x)
            encoder_outputs.append(x)
            if i < self.num_levels - 1:
                x = self.pools[i](x)

        # Bottleneck
        x = self.bottleneck(x)
        bottleneck_output = x

        # Decoder path with skip connections
        decoder_outputs = []
        for i, (upconv, decoder) in enumerate(zip(self.upconvs, self.decoders)):
            x = upconv(x)

            # Get skip connection from encoder
            skip = encoder_outputs[-(i + 2)]

            # Handle size mismatch due to pooling/upsampling
            if x.shape[2:] != skip.shape[2:]:
                diff_h = skip.shape[2] - x.shape[2]
                diff_w = skip.shape[3] - x.shape[3]
                x = F.pad(x, (diff_w // 2, diff_w - diff_w // 2,
                             diff_h // 2, diff_h - diff_h // 2))

            # Concatenate with skip connection
            x = torch.cat([x, skip], dim=1)

            # Apply decoder block
            x = decoder(x)
            decoder_outputs.append(x)

        # Final output projection
        final_features = self.output_conv(x)

        # Store all feature maps for querying
        self.encoder_features = encoder_outputs
        self.bottleneck_features = bottleneck_output
        self.decoder_features = decoder_outputs + [final_features]

        return final_features

    def query(self, coord, scale=None, cell=None):
        """
        Query features at given coordinates.

        Args:
            coord: (B, Q, 2) query coordinates in [-1, 1]
            scale: (B,) or (B, Q) scale factors
            cell: (B, Q, 2) pixel sizes
        Returns:
            pred: (B, Q, 1) predicted values
        """
        B, Q, _ = coord.shape

        # Ensure coordinates are in valid range
        coord_clamped = coord.clone()
        coord_clamped = coord_clamped.clamp(-1 + 1e-6, 1 - 1e-6)

        # Sample features from all encoder levels
        sampled_features = []

        # Sample from encoder features
        for feat in self.encoder_features:
            # Grid sample expects (B, C, H_out, W_out) and grid (B, H_out, W_out, 2)
            # Our coord is (B, Q, 2), reshape to (B, 1, Q, 2) for grid_sample
            grid = coord_clamped.flip(-1).unsqueeze(1)  # flip xy to yx for grid_sample
            sampled = F.grid_sample(feat, grid, mode='bilinear', align_corners=False)
            sampled = sampled.squeeze(2).permute(0, 2, 1)  # (B, Q, C)
            sampled_features.append(sampled)

        # Sample from bottleneck
        grid = coord_clamped.flip(-1).unsqueeze(1)
        sampled = F.grid_sample(self.bottleneck_features, grid, mode='bilinear', align_corners=False)
        sampled = sampled.squeeze(2).permute(0, 2, 1)
        sampled_features.append(sampled)

        # Concatenate all sampled features
        features = torch.cat(sampled_features, dim=-1)

        # Add coordinates
        features = torch.cat([features, coord], dim=-1)

        # Add cell sizes
        if cell is not None:
            features = torch.cat([features, cell], dim=-1)
        else:
            # Default cell size
            cell = torch.ones_like(coord) * (2.0 / 256)  # Assume 256x256 default
            features = torch.cat([features, cell], dim=-1)

        # Add Fourier features if enabled
        if self.use_fourier:
            fourier_feat = self.fourier_features(coord)
            features = torch.cat([features, fourier_feat], dim=-1)

        # Add scale conditioning
        if self.use_scale and scale is not None:
            if scale.dim() == 1:
                t = (scale ** 2).unsqueeze(1).expand(B, Q).unsqueeze(-1)
            elif scale.dim() == 2:
                t = (scale ** 2).unsqueeze(-1)
            else:
                t = scale ** 2
            features = torch.cat([features, t], dim=-1)

        # Query INR
        features_flat = features.view(B * Q, -1)
        pred = self.inr(features_flat)
        pred = pred.view(B, Q, 1)

        return pred

    def forward(self, inp, coord, cell=None, scale=None):
        """
        Full forward pass.

        Args:
            inp: (B, 1, H, W) low-resolution input
            coord: (B, Q, 2) query coordinates
            cell: (B, Q, 2) pixel sizes
            scale: (B,) scale factors
        Returns:
            pred: (B, Q, 1) predicted values
        """
        self.gen_feat(inp)
        return self.query(coord, scale, cell)


@register('unet-sr-fourier')
class UNet2DSRFourier(UNet2DSR):
    """U-Net with Fourier positional encoding enabled by default."""

    def __init__(self, **kwargs):
        kwargs['use_fourier'] = True
        kwargs.setdefault('num_fourier_freqs', 10)
        super().__init__(**kwargs)