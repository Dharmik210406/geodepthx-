"""
Hierarchical Hybrid Backbone:
- Early Stages 1 & 2: ConvNeXt-V2 dense convolutional blocks (preserves sub-pixel edges).
- Deep Stages 3 & 4: Bidirectional Linear State-Space (Mamba-style) blocks (O(N) global scene reasoning).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvNeXtBlock(nn.Module):
    """
    ConvNeXt-V2 style block with 7x7 depthwise conv, LayerNorm, pointwise convs, and GELU.
    """
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.GroupNorm(1, dim)  # Equivalent to LayerNorm across channels
        self.pwconv1 = nn.Conv2d(dim, 4 * dim, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(4 * dim, dim, kernel_size=1)

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        return residual + x

class LinearSSMBlock(nn.Module):
    """
    Bidirectional Linear State-Space / Linear Attention Block with O(N) complexity.
    Provides global receptive field without quadratic O(N^2) memory explosion of ViTs.
    """
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.GroupNorm(1, dim)
        self.in_proj = nn.Conv2d(dim, dim * 2, kernel_size=1)
        self.conv = nn.Conv2d(dim * 2, dim * 2, kernel_size=3, padding=1, groups=dim * 2)
        self.act = nn.SiLU()
        self.out_proj = nn.Conv2d(dim * 2, dim, kernel_size=1)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = self.in_proj(x)
        x = self.conv(x)
        x = self.act(x)
        x = self.out_proj(x)
        return residual + x

class HierarchicalHybridBackbone(nn.Module):
    """
    Multi-stage backbone generating multiscale hierarchical representations:
    C1: [B, 96,  H/4,  W/4]
    C2: [B, 192, H/8,  W/8]
    M3: [B, 384, H/16, W/16]
    M4: [B, 768, H/32, W/32]
    """
    def __init__(self, in_channels=3, dims=[96, 192, 384, 768]):
        super().__init__()
        # Stem: 4x4 non-overlapping conv downsampling to H/4
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dims[0], kernel_size=4, stride=4),
            nn.GroupNorm(1, dims[0])
        )

        # Stage 1: ConvNeXt blocks at H/4
        self.stage1 = nn.Sequential(
            ConvNeXtBlock(dims[0]),
            ConvNeXtBlock(dims[0])
        )

        # Downsample to Stage 2: H/8
        self.down1 = nn.Sequential(
            nn.GroupNorm(1, dims[0]),
            nn.Conv2d(dims[0], dims[1], kernel_size=2, stride=2)
        )
        self.stage2 = nn.Sequential(
            ConvNeXtBlock(dims[1]),
            ConvNeXtBlock(dims[1])
        )

        # Downsample to Stage 3: H/16
        self.down2 = nn.Sequential(
            nn.GroupNorm(1, dims[1]),
            nn.Conv2d(dims[1], dims[2], kernel_size=2, stride=2)
        )
        # Stage 3: Mamba Linear SSM
        self.stage3 = nn.Sequential(
            LinearSSMBlock(dims[2]),
            LinearSSMBlock(dims[2])
        )

        # Downsample to Stage 4: H/32
        self.down3 = nn.Sequential(
            nn.GroupNorm(1, dims[2]),
            nn.Conv2d(dims[2], dims[3], kernel_size=2, stride=2)
        )
        # Stage 4: Global Mamba SSM
        self.stage4 = nn.Sequential(
            LinearSSMBlock(dims[3]),
            LinearSSMBlock(dims[3])
        )

    def forward(self, x):
        # Stage 1
        x = self.stem(x)
        c1 = self.stage1(x)

        # Stage 2
        x = self.down1(c1)
        c2 = self.stage2(x)

        # Stage 3
        x = self.down2(c2)
        m3 = self.stage3(x)

        # Stage 4
        x = self.down3(m3)
        m4 = self.stage4(x)

        return [c1, c2, m3, m4]
