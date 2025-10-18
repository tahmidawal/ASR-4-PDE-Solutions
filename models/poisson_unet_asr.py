"""
Poisson U-Net adapted for ASR framework

This adapts the successful 2D Poisson U-Net (3e-9 MSE) to work with the
ASR super-resolution framework that uses coordinate-based sampling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models import register


@register('poisson-unet-asr')
class PoissonUNetASR(nn.Module):
    """
    The exact U-Net architecture that achieved 3e-9 MSE on 2D Poisson equations,
    adapted for the ASR super-resolution framework.

    Key adaptations:
    1. Accepts (inp, coord, cell, scale) interface
    2. Upsamples input to target resolution
    3. Samples at query coordinates if provided
    4. Maintains exact same U-Net architecture that was successful
    """

    def __init__(
        self,
        base_channels=32,  # Same as successful Poisson solver
        num_levels=4,      # Same depth
        kernel_size=3,
        padding_mode='reflect'
    ):
        super().__init__()

        self.num_levels = num_levels
        self.base_channels = base_channels
        padding = kernel_size // 2

        # Encoder path (exactly as in successful Poisson solver)
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()

        channels = 1  # Single channel input
        for i in range(num_levels):
            out_ch = base_channels * (2 ** i)

            # Two conv blocks per level with BatchNorm (as in original)
            encoder_block = nn.Sequential(
                nn.Conv2d(channels, out_ch, kernel_size, padding=padding, padding_mode=padding_mode),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size, padding=padding, padding_mode=padding_mode),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )
            self.encoders.append(encoder_block)

            if i < num_levels - 1:
                self.pools.append(nn.MaxPool2d(2))

            channels = out_ch

        # Bottleneck (optional additional processing)
        bottleneck_channels = base_channels * (2 ** (num_levels - 1))
        self.bottleneck = nn.Sequential(
            nn.Conv2d(bottleneck_channels, bottleneck_channels * 2, kernel_size,
                     padding=padding, padding_mode=padding_mode),
            nn.BatchNorm2d(bottleneck_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(bottleneck_channels * 2, bottleneck_channels * 2, kernel_size,
                     padding=padding, padding_mode=padding_mode),
            nn.BatchNorm2d(bottleneck_channels * 2),
            nn.ReLU(inplace=True)
        )

        # Decoder path (exactly as in Poisson solver)
        self.decoders = nn.ModuleList()
        self.upconvs = nn.ModuleList()

        for i in range(num_levels - 1):
            # Calculate channels
            if i == 0:
                # From bottleneck
                in_ch = bottleneck_channels * 2
            else:
                # From previous decoder
                in_ch = base_channels * (2 ** (num_levels - 1 - i))

            out_ch = base_channels * (2 ** (num_levels - 2 - i))

            # Upsampling
            self.upconvs.append(nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2))

            # Decoder conv blocks (input includes skip connection)
            decoder_in_ch = out_ch * 2  # Concatenated with skip
            decoder_block = nn.Sequential(
                nn.Conv2d(decoder_in_ch, out_ch, kernel_size, padding=padding, padding_mode=padding_mode),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size, padding=padding, padding_mode=padding_mode),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )
            self.decoders.append(decoder_block)

        # Final output conv (1x1 to maintain resolution)
        self.output_conv = nn.Conv2d(base_channels, 1, kernel_size=1)

    def forward_unet(self, x):
        """
        Core U-Net forward pass - exactly as in successful Poisson solver

        Args:
            x: (B, 1, H, W) input at target resolution

        Returns:
            output: (B, 1, H, W) at same resolution
        """
        # Encoder path
        encoder_outputs = []

        for i, encoder in enumerate(self.encoders):
            x = encoder(x)
            encoder_outputs.append(x)
            if i < self.num_levels - 1:
                x = self.pools[i](x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder path with skip connections
        for i, (upconv, decoder) in enumerate(zip(self.upconvs, self.decoders)):
            # Upsample
            x = upconv(x)

            # Get skip connection from encoder
            skip = encoder_outputs[-(i + 2)]

            # Handle size mismatch if any
            if x.shape[2:] != skip.shape[2:]:
                diff_h = skip.shape[2] - x.shape[2]
                diff_w = skip.shape[3] - x.shape[3]
                x = F.pad(x, [diff_w // 2, diff_w - diff_w // 2,
                              diff_h // 2, diff_h - diff_h // 2])

            # Concatenate skip connection
            x = torch.cat([x, skip], dim=1)

            # Apply decoder convolutions
            x = decoder(x)

        # Final output
        output = self.output_conv(x)

        return output

    def forward(self, inp, coord=None, cell=None, scale=None):
        """
        Forward pass compatible with ASR framework

        Args:
            inp: (B, 1, H_lr, W_lr) low-resolution input
            coord: (B, Q, 2) query coordinates in [-1, 1]
            cell: (B, Q, 2) cell information (unused)
            scale: int or tensor, upsampling scale factor

        Returns:
            If coord is provided: (B, Q, 1) values at query points
            Otherwise: (B, 1, H_hr, W_hr) full high-resolution output
        """
        # Determine scale factor
        if scale is not None:
            if isinstance(scale, torch.Tensor):
                s = int(scale[0].item()) if scale.dim() > 0 else int(scale.item())
            else:
                s = int(scale)
        else:
            s = 4  # Default scale factor

        B, C, H_lr, W_lr = inp.shape
        H_hr, W_hr = H_lr * s, W_lr * s

        # Upsample input to target resolution using bicubic
        x_upsampled = F.interpolate(inp, size=(H_hr, W_hr), mode='bicubic', align_corners=False)

        # Process through U-Net
        output = self.forward_unet(x_upsampled)

        # If coordinates provided, sample at those points
        if coord is not None:
            # coord is in [-1, 1], flip to match grid_sample convention (x, y)
            grid = coord.flip(-1).unsqueeze(1)  # (B, 1, Q, 2)

            # Sample from output at query coordinates
            sampled = F.grid_sample(output, grid, mode='bilinear', align_corners=False)
            # sampled shape: (B, 1, 1, Q)

            # Reshape to (B, Q, 1)
            sampled = sampled.squeeze(2).permute(0, 2, 1)  # (B, Q, 1)

            return sampled
        else:
            # Return full resolution output
            return output


@register('poisson-unet-asr-residual')
class PoissonUNetASRResidual(PoissonUNetASR):
    """
    Variant that learns residual over bicubic baseline

    This might work better for super-resolution where bicubic provides
    a good initial estimate.
    """

    def forward(self, inp, coord=None, cell=None, scale=None):
        """
        Forward pass with residual learning
        """
        # Determine scale factor
        if scale is not None:
            if isinstance(scale, torch.Tensor):
                s = int(scale[0].item()) if scale.dim() > 0 else int(scale.item())
            else:
                s = int(scale)
        else:
            s = 4

        B, C, H_lr, W_lr = inp.shape
        H_hr, W_hr = H_lr * s, W_lr * s

        # Upsample input to target resolution
        x_upsampled = F.interpolate(inp, size=(H_hr, W_hr), mode='bicubic', align_corners=False)

        # Process through U-Net to get residual
        residual = self.forward_unet(x_upsampled)

        # Add residual to bicubic baseline
        output = x_upsampled + residual

        # Sample at coordinates if provided
        if coord is not None:
            grid = coord.flip(-1).unsqueeze(1)
            sampled = F.grid_sample(output, grid, mode='bilinear', align_corners=False)
            sampled = sampled.squeeze(2).permute(0, 2, 1)
            return sampled
        else:
            return output