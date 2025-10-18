"""
Full Resolution U-Net for Super-Resolution

This model processes the entire field at once (like the successful 1D model)
rather than using implicit neural representations with coordinate querying.

Key design principles:
1. Direct LR → HR mapping without coordinate interpolation
2. Multi-scale processing through U-Net encoder-decoder
3. Residual learning over bicubic baseline
4. Designed to achieve 10^-8 MSE accuracy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from models import register


class DoubleConv(nn.Module):
    """Double convolution block with BN and ReLU"""
    def __init__(self, in_channels, out_channels, kernel_size=3, padding_mode='reflect'):
        super().__init__()
        padding = kernel_size // 2
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size,
                     padding=padding, padding_mode=padding_mode),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size,
                     padding=padding, padding_mode=padding_mode),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""
    def __init__(self, in_channels, out_channels, bilinear=False):
        super().__init__()

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2,
                                         kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        # Handle size mismatch
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                        diff_y // 2, diff_y - diff_y // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """Final output convolution"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


@register('unet-fullres')
class UNetFullRes(nn.Module):
    """
    Full Resolution U-Net for PDE Super-Resolution

    This model directly maps LR input to HR output without coordinate querying.
    Designed based on the successful 1D U-Net that achieved 10^-9 MSE.

    Args:
        n_channels: Number of input channels (1 for scalar fields)
        n_classes: Number of output channels (1 for scalar fields)
        base_channels: Initial number of channels (doubles at each level)
        num_levels: Number of U-Net levels
        bilinear: Use bilinear upsampling instead of transposed convolutions
        scale_factor: Fixed scale factor (2, 4, or 8) or None for learnable
    """

    def __init__(self, n_channels=1, n_classes=1, base_channels=64,
                 num_levels=4, bilinear=False, scale_factor=None):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.base_channels = base_channels
        self.num_levels = num_levels
        self.bilinear = bilinear
        self.scale_factor = scale_factor

        # Build encoder (downsampling path)
        self.inc = DoubleConv(n_channels, base_channels)

        self.down_blocks = nn.ModuleList()
        in_ch = base_channels
        for i in range(num_levels - 1):
            out_ch = base_channels * (2 ** (i + 1))
            self.down_blocks.append(Down(in_ch, out_ch))
            in_ch = out_ch

        # Bottleneck
        bottleneck_ch = base_channels * (2 ** (num_levels - 1))
        self.bottleneck = DoubleConv(bottleneck_ch, bottleneck_ch * 2)

        # Build decoder (upsampling path)
        self.up_blocks = nn.ModuleList()
        in_ch = bottleneck_ch * 2
        for i in range(num_levels - 1, 0, -1):
            out_ch = base_channels * (2 ** (i - 1))
            self.up_blocks.append(Up(in_ch, out_ch, bilinear))
            in_ch = out_ch

        self.outc = OutConv(base_channels, n_classes)

        # For multi-scale super-resolution, add scale-specific processing
        if scale_factor is None:
            # Learnable scale embedding
            self.scale_embed = nn.Sequential(
                nn.Linear(1, 64),
                nn.ReLU(),
                nn.Linear(64, base_channels)
            )
            # Scale-conditional normalization in bottleneck
            self.scale_norm = nn.InstanceNorm2d(bottleneck_ch * 2, affine=True)

    def forward_unet(self, x):
        """Standard U-Net forward pass"""
        # Encoder
        x1 = self.inc(x)

        down_features = [x1]
        x = x1
        for down in self.down_blocks:
            x = down(x)
            down_features.append(x)

        # Bottleneck
        x = self.bottleneck(down_features[-1])

        # Decoder with skip connections
        for i, up in enumerate(self.up_blocks):
            x = up(x, down_features[-(i + 2)])

        # Output
        return self.outc(x)

    def forward(self, inp, coord=None, cell=None, scale=None):
        """
        Forward pass compatible with the training framework.

        For full resolution mode:
        - inp: (B, 1, H_lr, W_lr) - low resolution input
        - coord: Can be None (we generate HR grid internally)
        - scale: Scale factor (required)

        Returns:
        - If coord is provided: (B, Q, 1) values at query points
        - If coord is None: (B, 1, H_hr, W_hr) full HR output
        """
        B, C, H_lr, W_lr = inp.shape

        # Determine target scale
        if scale is not None:
            if isinstance(scale, torch.Tensor):
                if scale.dim() == 0:
                    s = int(scale.item())
                elif scale.dim() == 1:
                    s = int(scale[0].item())
                else:
                    s = int(scale[0, 0].item())
            else:
                s = int(scale)
        else:
            s = 2  # Default to 2x super-resolution

        H_hr, W_hr = H_lr * s, W_lr * s

        # First upsample input to target resolution
        x_up = F.interpolate(inp, size=(H_hr, W_hr), mode='bicubic', align_corners=False)

        # Process through U-Net
        residual = self.forward_unet(x_up)

        # Add to bicubic baseline (residual learning)
        output = x_up + residual

        # If coord is provided, sample at those coordinates
        if coord is not None:
            # coord is in [-1, 1], need to sample from output
            # Flip coordinates for grid_sample (expects x,y not y,x)
            grid = coord.flip(-1).unsqueeze(1)
            sampled = F.grid_sample(output, grid, mode='bilinear', align_corners=False)
            # Reshape to (B, Q, 1)
            return sampled.squeeze(2).permute(0, 2, 1)
        else:
            # Return full resolution output
            return output


@register('unet-fullres-deep')
class UNetFullResDeep(UNetFullRes):
    """
    Deeper variant of full resolution U-Net with more levels.
    Based on the successful 1D model that used 4 levels for 256 points.

    For 2D with 48x48 input, we use 5 levels:
    48 -> 24 -> 12 -> 6 -> 3 -> bottleneck
    """

    def __init__(self, n_channels=1, n_classes=1):
        super().__init__(
            n_channels=n_channels,
            n_classes=n_classes,
            base_channels=32,  # Start with 32 like successful 1D
            num_levels=5,      # 5 levels for deeper processing
            bilinear=False,    # Use transposed convolutions
            scale_factor=None  # Support multiple scales
        )

        # Add extra processing in bottleneck for better feature extraction
        bottleneck_ch = self.base_channels * (2 ** (self.num_levels - 1))
        self.extra_bottleneck = nn.Sequential(
            DoubleConv(bottleneck_ch * 2, bottleneck_ch * 2),
            DoubleConv(bottleneck_ch * 2, bottleneck_ch * 2)
        )

    def forward_unet(self, x):
        """Enhanced U-Net with extra bottleneck processing"""
        # Encoder
        x1 = self.inc(x)

        down_features = [x1]
        x = x1
        for down in self.down_blocks:
            x = down(x)
            down_features.append(x)

        # Enhanced bottleneck
        x = self.bottleneck(down_features[-1])
        x = self.extra_bottleneck(x)

        # Decoder with skip connections
        for i, up in enumerate(self.up_blocks):
            x = up(x, down_features[-(i + 2)])

        # Output
        return self.outc(x)


@register('unet-fullres-exact')
class UNetFullResExact(nn.Module):
    """
    Most faithful adaptation of the successful 1D U-Net to 2D.
    This version closely mirrors the architecture that achieved 10^-9 MSE.

    Key features:
    - Exact same structure as 1D but in 2D
    - No coordinate querying at all
    - Pure convolutional processing
    - Designed for maximum numerical precision
    """

    def __init__(self, base_channels=32, num_levels=4):
        super().__init__()

        self.base_channels = base_channels
        self.num_levels = num_levels

        # Encoder - exactly like 1D but Conv2d
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()

        in_channels = 1
        for i in range(num_levels):
            out_channels = base_channels * (2 ** i)

            # Simple conv blocks like 1D version
            encoder = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1, padding_mode='reflect'),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, padding_mode='reflect'),
                nn.ReLU(inplace=True)
            )
            self.encoders.append(encoder)

            if i < num_levels - 1:
                self.pools.append(nn.MaxPool2d(2))

            in_channels = out_channels

        # Bottleneck - same structure as 1D
        bottleneck_channels = base_channels * (2 ** (num_levels - 1))
        self.bottleneck = nn.Sequential(
            nn.Conv2d(bottleneck_channels, bottleneck_channels * 2, 3,
                     padding=1, padding_mode='reflect'),
            nn.ReLU(inplace=True),
            nn.Conv2d(bottleneck_channels * 2, bottleneck_channels * 2, 3,
                     padding=1, padding_mode='reflect'),
            nn.ReLU(inplace=True)
        )

        # Decoder - exactly like 1D but ConvTranspose2d
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()

        for i in range(num_levels - 1):
            if i == 0:
                in_channels = bottleneck_channels * 2
            else:
                in_channels = base_channels * (2 ** (num_levels - 1 - i))
            out_channels = base_channels * (2 ** (num_levels - 2 - i))

            self.upconvs.append(nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2))

            # Decoder gets concatenated features
            decoder_in = out_channels * 2
            self.decoders.append(nn.Sequential(
                nn.Conv2d(decoder_in, out_channels, 3, padding=1, padding_mode='reflect'),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, padding_mode='reflect'),
                nn.ReLU(inplace=True)
            ))

        # Output - single channel
        self.output_conv = nn.Conv2d(base_channels, 1, kernel_size=1)

    def forward(self, inp, coord=None, cell=None, scale=None):
        """
        Process entire field at once.
        Expects inp to be upsampled to target resolution externally.
        """
        # Determine scale factor
        if scale is not None:
            if isinstance(scale, torch.Tensor):
                s = int(scale[0].item()) if scale.dim() > 0 else int(scale.item())
            else:
                s = int(scale)
        else:
            s = 2

        B, C, H_lr, W_lr = inp.shape
        H_hr, W_hr = H_lr * s, W_lr * s

        # Upsample to target resolution with bicubic
        x = F.interpolate(inp, size=(H_hr, W_hr), mode='bicubic', align_corners=False)

        # Encoder
        encoder_outputs = []
        for i, encoder in enumerate(self.encoders):
            x = encoder(x)
            encoder_outputs.append(x)
            if i < self.num_levels - 1:
                x = self.pools[i](x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder with skip connections
        for i, (upconv, decoder) in enumerate(zip(self.upconvs, self.decoders)):
            x = upconv(x)

            # Get skip connection
            skip = encoder_outputs[-(i + 2)]

            # Align sizes
            if x.shape[2:] != skip.shape[2:]:
                diff_h = skip.shape[2] - x.shape[2]
                diff_w = skip.shape[3] - x.shape[3]
                x = F.pad(x, (diff_w // 2, diff_w - diff_w // 2,
                             diff_h // 2, diff_h - diff_h // 2))

            # Concatenate and decode
            x = torch.cat([x, skip], dim=1)
            x = decoder(x)

        # Final output
        output = self.output_conv(x)

        # If coordinates provided, sample at those points
        if coord is not None:
            grid = coord.flip(-1).unsqueeze(1)
            sampled = F.grid_sample(output, grid, mode='bilinear', align_corners=False)
            return sampled.squeeze(2).permute(0, 2, 1)
        else:
            return output