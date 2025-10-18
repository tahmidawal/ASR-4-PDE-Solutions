"""
Fixed Full Resolution U-Net that properly handles residual learning

This fixes the residual learning mismatch in the original implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models import register


class ConvBlock2D(nn.Module):
    """Basic conv block matching successful 1D structure"""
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


@register('unet-fullres-fixed')
class UNetFullResFixed(nn.Module):
    """
    Fixed version that matches the successful 1D U-Net exactly.

    Key fix: Does NOT add residual to bicubic internally.
    If residual learning is needed, it should be handled by the training loop.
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
            self.encoders.append(ConvBlock2D(in_channels, out_channels))
            if i < num_levels - 1:
                self.pools.append(nn.MaxPool2d(2))
            in_channels = out_channels

        # Bottleneck
        bottleneck_channels = base_channels * (2 ** (num_levels - 1))
        self.bottleneck = ConvBlock2D(bottleneck_channels, bottleneck_channels * 2)

        # Decoder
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
            self.decoders.append(ConvBlock2D(decoder_in, out_channels))

        # Output - single channel
        self.output_conv = nn.Conv2d(base_channels, 1, kernel_size=1)

    def forward_at_scale(self, x):
        """Forward pass at target resolution - NO residual addition"""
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
        return self.output_conv(x)

    def forward(self, inp, coord=None, cell=None, scale=None):
        """
        Forward pass with NO internal residual addition.

        The key difference: We don't add to bicubic internally.
        If residual learning is desired, set use_residual=true in config,
        and the training loop will handle it.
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

        # Upsample input to target resolution
        x_up = F.interpolate(inp, size=(H_hr, W_hr), mode='bicubic', align_corners=False)

        # Process through U-Net - get the FULL prediction, not residual
        output = self.forward_at_scale(x_up)

        # If coordinates provided, sample at those points
        if coord is not None:
            grid = coord.flip(-1).unsqueeze(1)
            sampled = F.grid_sample(output, grid, mode='bilinear', align_corners=False)
            return sampled.squeeze(2).permute(0, 2, 1)
        else:
            return output


@register('unet-fullres-direct')
class UNetFullResDirect(nn.Module):
    """
    Direct processing version - no upsampling of input.
    The network learns to upsample internally.

    This is closer to how the 1D model worked - it took LR input
    and directly produced HR output.
    """

    def __init__(self, base_channels=32, scale_factor=2):
        super().__init__()

        self.scale_factor = scale_factor
        self.base_channels = base_channels

        # Initial projection that also upsamples
        self.input_conv = nn.Sequential(
            nn.ConvTranspose2d(1, base_channels, kernel_size=scale_factor,
                              stride=scale_factor),
            nn.ReLU(inplace=True)
        )

        # Main U-Net processing at HR resolution
        num_levels = 4

        # Encoder
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()

        in_channels = base_channels
        for i in range(num_levels):
            out_channels = base_channels * (2 ** i)
            self.encoders.append(ConvBlock2D(in_channels, out_channels))
            if i < num_levels - 1:
                self.pools.append(nn.MaxPool2d(2))
            in_channels = out_channels

        # Bottleneck
        bottleneck_channels = base_channels * (2 ** (num_levels - 1))
        self.bottleneck = ConvBlock2D(bottleneck_channels, bottleneck_channels)

        # Decoder
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()

        for i in range(num_levels - 1):
            in_channels = base_channels * (2 ** (num_levels - 1 - i))
            out_channels = base_channels * (2 ** (num_levels - 2 - i))

            self.upconvs.append(nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2))
            self.decoders.append(ConvBlock2D(out_channels * 2, out_channels))

        # Output
        self.output_conv = nn.Conv2d(base_channels, 1, kernel_size=1)

    def forward(self, inp, coord=None, cell=None, scale=None):
        """Direct LR to HR without bicubic upsampling"""

        # Initial upsampling through convolution
        x = self.input_conv(inp)

        # Encoder
        encoder_outputs = []
        for i, encoder in enumerate(self.encoders):
            x = encoder(x)
            encoder_outputs.append(x)
            if i < len(self.pools):
                x = self.pools[i](x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder
        for i, (upconv, decoder) in enumerate(zip(self.upconvs, self.decoders)):
            x = upconv(x)
            skip = encoder_outputs[-(i + 2)]

            # Align sizes if needed
            if x.shape[2:] != skip.shape[2:]:
                diff_h = skip.shape[2] - x.shape[2]
                diff_w = skip.shape[3] - x.shape[3]
                x = F.pad(x, (diff_w // 2, diff_w - diff_w // 2,
                         diff_h // 2, diff_h - diff_h // 2))

            x = torch.cat([x, skip], dim=1)
            x = decoder(x)

        # Output
        output = self.output_conv(x)

        # Sample at coordinates if provided
        if coord is not None:
            grid = coord.flip(-1).unsqueeze(1)
            sampled = F.grid_sample(output, grid, mode='bilinear', align_corners=False)
            return sampled.squeeze(2).permute(0, 2, 1)
        else:
            return output