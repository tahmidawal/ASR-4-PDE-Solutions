import torch
import torch.nn as nn
import torch.nn.functional as F

import models
from models import register
from utils import make_coord


class CrossAttention(nn.Module):
    """Cross-attention module for attending from solution features to source features"""
    
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        
    def forward(self, x, context):
        """
        Args:
            x: query features from solution encoder (B, H1*W1, C)
            context: key/value features from source encoder (B, H2*W2, C)
        """
        B, N, C = x.shape
        _, M, _ = context.shape
        
        # Generate queries from solution features
        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        # Generate keys and values from source features
        kv = self.kv(context).reshape(B, M, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        
        # Compute attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        # Apply attention to values
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        
        # Final projection
        x = self.proj(x)
        x = self.proj_drop(x)
        
        return x


class SourceEncoder(nn.Module):
    """Lightweight encoder for processing source term at multiple scales"""
    
    def __init__(self, in_channels=1, out_channels=64, num_layers=3):
        super().__init__()
        
        layers = []
        channels = in_channels
        
        for i in range(num_layers):
            layers.append(nn.Conv2d(channels, out_channels, 3, padding=1))
            layers.append(nn.ReLU(inplace=True))
            channels = out_channels
            
        self.layers = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.layers(x)


@register('liif-attention')
class LIIFAttention(nn.Module):
    """LIIF with cross-attention to source term"""
    
    def __init__(self, encoder_spec, imnet_spec=None,
                 local_ensemble=True, feat_unfold=True, cell_decode=True,
                 source_channels=64, num_attention_layers=2):
        super().__init__()
        self.local_ensemble = local_ensemble
        self.feat_unfold = feat_unfold
        self.cell_decode = cell_decode
        
        # Solution encoder (EDSR)
        self.encoder = models.make(encoder_spec)
        
        # Source encoder (lightweight CNN)
        self.source_encoder = SourceEncoder(in_channels=1, out_channels=self.encoder.out_dim)
        
        # Cross-attention layers
        self.attention_layers = nn.ModuleList([
            CrossAttention(self.encoder.out_dim, num_heads=4)
            for _ in range(num_attention_layers)
        ])
        
        # Feature fusion
        self.fusion = nn.Conv2d(self.encoder.out_dim * 2, self.encoder.out_dim, 1)
        
        # Implicit function
        if imnet_spec is not None:
            imnet_in_dim = self.encoder.out_dim
            if self.feat_unfold:
                imnet_in_dim *= 9
            imnet_in_dim += 2  # attach coord
            if self.cell_decode:
                imnet_in_dim += 2
            imnet_in_dim += 1  # scale parameter t = S²
            # Removed k1, k2 parameters - model should learn frequency info from data
            
            self.imnet = models.make(imnet_spec, args={'in_dim': imnet_in_dim})
        else:
            self.imnet = None
    
    def gen_feat(self, inp, source):
        """Generate features with cross-attention between solution and source"""
        
        # Extract features from FEM solution
        feat_solution = self.encoder(inp)  # (B, C, H, W)
        B, C, H, W = feat_solution.shape
        
        # Extract features from source term
        # Downsample source to reduce memory usage in attention
        # Keep it at reasonable resolution (e.g., 64x64) for attention
        source_downsampled = F.interpolate(source, size=(64, 64), mode='bilinear', align_corners=False)
        feat_source = self.source_encoder(source_downsampled)  # (B, C, 64, 64)
        
        # Further resize source features to match solution features spatially
        feat_source_resized = F.interpolate(feat_source, size=(H, W), mode='bilinear', align_corners=False)
        
        # Reshape for attention
        feat_solution_flat = feat_solution.flatten(2).permute(0, 2, 1)  # (B, H*W, C)
        feat_source_flat = feat_source_resized.flatten(2).permute(0, 2, 1)  # (B, H*W, C)
        
        # Apply cross-attention layers
        attended_feat = feat_solution_flat
        for attn_layer in self.attention_layers:
            attended_feat = attended_feat + attn_layer(attended_feat, feat_source_flat)
        
        # Reshape back to spatial
        attended_feat = attended_feat.permute(0, 2, 1).reshape(B, C, H, W)
        
        # Fuse original and attended features
        fused_feat = torch.cat([feat_solution, attended_feat], dim=1)
        self.feat = self.fusion(fused_feat)
        
        return self.feat
    
    def query_rgb(self, coord, cell=None, scale=None):
        """Query without k1, k2 information - model learns frequency from data"""
        feat = self.feat
        
        if self.imnet is None:
            ret = F.grid_sample(feat, coord.flip(-1).unsqueeze(1),
                mode='nearest', align_corners=False)[:, :, 0, :] \
                .permute(0, 2, 1)
            return ret
        
        if self.feat_unfold:
            feat = F.unfold(feat, 3, padding=1).view(
                feat.shape[0], feat.shape[1] * 9, feat.shape[2], feat.shape[3])
        
        if self.local_ensemble:
            vx_lst = [-1, 1]
            vy_lst = [-1, 1]
            eps_shift = 1e-6
        else:
            vx_lst, vy_lst, eps_shift = [0], [0], 0
        
        # field radius (global: [-1, 1])
        rx = 2 / feat.shape[-2] / 2
        ry = 2 / feat.shape[-1] / 2
        
        feat_coord = make_coord(feat.shape[-2:], flatten=False)
        if torch.cuda.is_available():
            feat_coord = feat_coord.cuda()
        feat_coord = feat_coord.permute(2, 0, 1) \
            .unsqueeze(0).expand(feat.shape[0], 2, *feat.shape[-2:])
        
        preds = []
        areas = []
        for vx in vx_lst:
            for vy in vy_lst:
                coord_ = coord.clone()
                coord_[:, :, 0] += vx * rx + eps_shift
                coord_[:, :, 1] += vy * ry + eps_shift
                coord_.clamp_(-1 + 1e-6, 1 - 1e-6)
                q_feat = F.grid_sample(
                    feat, coord_.flip(-1).unsqueeze(1),
                    mode='nearest', align_corners=False)[:, :, 0, :] \
                    .permute(0, 2, 1)
                q_coord = F.grid_sample(
                    feat_coord, coord_.flip(-1).unsqueeze(1),
                    mode='nearest', align_corners=False)[:, :, 0, :] \
                    .permute(0, 2, 1)
                rel_coord = coord - q_coord
                rel_coord[:, :, 0] *= feat.shape[-2]
                rel_coord[:, :, 1] *= feat.shape[-1]
                inp = torch.cat([q_feat, rel_coord], dim=-1)
                
                if self.cell_decode:
                    rel_cell = cell.clone()
                    rel_cell[:, :, 0] *= feat.shape[-2]
                    rel_cell[:, :, 1] *= feat.shape[-1]
                    inp = torch.cat([inp, rel_cell], dim=-1)
                
                # Add scale information
                if scale is not None:
                    bs, q = coord.shape[:2]
                    if scale.dim() == 1:  # (batch_size,)
                        scale_squared = (scale ** 2).unsqueeze(1).expand(bs, q).unsqueeze(-1)
                    else:
                        scale_squared = scale ** 2
                        if scale_squared.dim() == 2:
                            scale_squared = scale_squared.unsqueeze(-1)
                else:
                    cell_area = torch.abs(cell[:, :, 0] * cell[:, :, 1])
                    scale_squared = torch.clamp(4.0 / (cell_area + 1e-8), min=1.0, max=256.0)
                    scale_squared = scale_squared.unsqueeze(-1)
                
                inp = torch.cat([inp, scale_squared], dim=-1)
                
                # Removed k1, k2 inputs - model learns frequency from data
                
                bs, q = coord.shape[:2]
                pred = self.imnet(inp.view(bs * q, -1)).view(bs, q, -1)
                preds.append(pred)
                
                area = torch.abs(rel_coord[:, :, 0] * rel_coord[:, :, 1])
                areas.append(area + 1e-9)
        
        tot_area = torch.stack(areas).sum(dim=0)
        if self.local_ensemble:
            t = areas[0]; areas[0] = areas[3]; areas[3] = t
            t = areas[1]; areas[1] = areas[2]; areas[2] = t
        ret = 0
        for pred, area in zip(preds, areas):
            ret = ret + pred * (area / tot_area).unsqueeze(-1)
        return ret
    
    def forward(self, inp, source, coord, cell, scale=None):
        self.gen_feat(inp, source)
        return self.query_rgb(coord, cell, scale) 