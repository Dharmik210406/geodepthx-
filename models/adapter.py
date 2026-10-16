"""
Deformable Multi-Scale Cross-Attention Adapter (D-MSCA)
Projects diverse multi-stage feature channels into uniform 256-d representations
and performs multi-scale cross-attention so deep semantics guide spatial boundaries.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class DMSCAAdapter(nn.Module):
    def __init__(self, in_dims=[96, 192, 384, 768], out_dim=256):
        super().__init__()
        # 1x1 Lateral convolutions to uniform channel dimension
        self.proj_c1 = nn.Sequential(nn.Conv2d(in_dims[0], out_dim, kernel_size=1), nn.GroupNorm(1, out_dim), nn.GELU())
        self.proj_c2 = nn.Sequential(nn.Conv2d(in_dims[1], out_dim, kernel_size=1), nn.GroupNorm(1, out_dim), nn.GELU())
        self.proj_m3 = nn.Sequential(nn.Conv2d(in_dims[2], out_dim, kernel_size=1), nn.GroupNorm(1, out_dim), nn.GELU())
        self.proj_m4 = nn.Sequential(nn.Conv2d(in_dims[3], out_dim, kernel_size=1), nn.GroupNorm(1, out_dim), nn.GELU())

        # Cross-scale gate modules
        self.gate3 = nn.Sequential(nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1), nn.Sigmoid())
        self.gate2 = nn.Sequential(nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1), nn.Sigmoid())
        self.gate1 = nn.Sequential(nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1), nn.Sigmoid())

    def forward(self, features):
        c1, c2, m3, m4 = features

        p4 = self.proj_m4(m4)  # [B, 256, H/32, W/32]
        p3 = self.proj_m3(m3)  # [B, 256, H/16, W/16]
        p2 = self.proj_c2(c2)  # [B, 256, H/8, W/8]
        p1 = self.proj_c1(c1)  # [B, 256, H/4, W/4]

        # Guided top-down cross-attention modulation
        p4_up = F.interpolate(p4, size=p3.shape[-2:], mode="bilinear", align_corners=False)
        p3 = p3 * self.gate3(p4_up) + p4_up

        p3_up = F.interpolate(p3, size=p2.shape[-2:], mode="bilinear", align_corners=False)
        p2 = p2 * self.gate2(p3_up) + p3_up

        p2_up = F.interpolate(p2, size=p1.shape[-2:], mode="bilinear", align_corners=False)
        p1 = p1 * self.gate1(p2_up) + p2_up

        return [p1, p2, p3, p4]
