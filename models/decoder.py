"""
Dual-Task Geometric Decoder:
- Dense feature fusion trunk [B, 128, H/2, W/2]
- Relative Base Depth Head (d_base in [0, 1])
- Surface Normal Head (3D Unit Vectors Nx, Ny, Nz)
- Laplacian Edge Guided Refiner
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class FeaturePyramidDecoder(nn.Module):
    """
    Combines aligned feature maps [P1, P2, P3, P4] into a high-density geometric trunk.
    """
    def __init__(self, in_dim=256, out_dim=128):
        super().__init__()
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(in_dim * 4, out_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, out_dim),
            nn.GELU(),
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, out_dim),
            nn.GELU()
        )

    def forward(self, pyramid_features):
        p1, p2, p3, p4 = pyramid_features
        target_size = p1.shape[-2:]  # H/4, W/4

        p4_up = F.interpolate(p4, size=target_size, mode="bilinear", align_corners=False)
        p3_up = F.interpolate(p3, size=target_size, mode="bilinear", align_corners=False)
        p2_up = F.interpolate(p2, size=target_size, mode="bilinear", align_corners=False)

        cat_feat = torch.cat([p1, p2_up, p3_up, p4_up], dim=1)
        trunk = self.fuse_conv(cat_feat)
        return trunk

class RelativeDepthHead(nn.Module):
    """
    Outputs base relative disparity d_base in range [0, 1].
    """
    def __init__(self, in_dim=128):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_dim, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x, out_size):
        x_up = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        return self.head(x_up)

class SurfaceNormalHead(nn.Module):
    """
    Outputs normalized 3D surface normal unit vectors [Nx, Ny, Nz].
    """
    def __init__(self, in_dim=128):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_dim, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 3, kernel_size=1)
        )

    def forward(self, x, out_size):
        x_up = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        normals = self.head(x_up)
        return F.normalize(normals, p=2, dim=1)

class HighFrequencyRefiner(nn.Module):
    """
    Combines base depth with native-resolution raw Laplacian edge gradients
    to output boundary corrections Δd, eliminating halo artifacts.
    """
    def __init__(self):
        super().__init__()
        self.refine_block = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.Tanh()
        )

    def forward(self, d_base, edge_map):
        inp = torch.cat([d_base, edge_map], dim=1)
        delta_d = self.refine_block(inp) * 0.15  # Scaled residual refinement
        d_final = torch.clamp(d_base + delta_d, 0.0, 1.0)
        return d_final
