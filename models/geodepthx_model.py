"""
GeoDepthX: Master Model Assembly
Hierarchical Hybrid Backbone (ConvNeXt-V2 + Mamba SSM)
+ Deformable Multi-Scale Adapter (D-MSCA)
+ Dual Coupled Depth-Normal Geometric Decoder
+ Laplacian Edge-Guided Refiner
"""
import torch
import torch.nn as nn
from models.edge_extractor import LaplacianEdgeExtractor
from models.backbone import HierarchicalHybridBackbone
from models.adapter import DMSCAAdapter
from models.decoder import (
    FeaturePyramidDecoder,
    RelativeDepthHead,
    SurfaceNormalHead,
    HighFrequencyRefiner
)

class GeoDepthX(nn.Module):
    def __init__(self, in_channels=3, stage_dims=[96, 192, 384, 768], adapter_dim=256, decoder_dim=128):
        super().__init__()
        # 1. High-frequency edge extractor bypass
        self.edge_extractor = LaplacianEdgeExtractor()

        # 2. Hierarchical Hybrid Backbone (ConvNeXt-V2 early + Mamba SSM deep)
        self.backbone = HierarchicalHybridBackbone(in_channels=in_channels, dims=stage_dims)

        # 3. Deformable Multi-Scale Adapter
        self.adapter = DMSCAAdapter(in_dims=stage_dims, out_dim=adapter_dim)

        # 4. Dense Geometric Feature Pyramid Trunk
        self.decoder = FeaturePyramidDecoder(in_dim=adapter_dim, out_dim=decoder_dim)

        # 5. Dual Prediction Heads
        self.depth_head = RelativeDepthHead(in_dim=decoder_dim)
        self.normal_head = SurfaceNormalHead(in_dim=decoder_dim)

        # 6. High-Frequency Edge Guided Refiner
        self.refiner = HighFrequencyRefiner()

    def forward(self, x):
        img_size = x.shape[-2:]

        # High-Frequency Laplacian Bypass
        edges = self.edge_extractor(x)  # [B, 1, H, W]

        # Multi-scale backbone extraction
        backbone_feats = self.backbone(x)  # [C1, C2, M3, M4]

        # Cross-scale feature adaptation
        pyramid = self.adapter(backbone_feats)  # [P1, P2, P3, P4]

        # Dense trunk fusion
        trunk = self.decoder(pyramid)  # [B, 128, H/4, W/4]

        # Dual geometric predictions
        d_base = self.depth_head(trunk, out_size=img_size)      # [B, 1, H, W]
        normals = self.normal_head(trunk, out_size=img_size)    # [B, 3, H, W]

        # Sub-pixel boundary refinement
        d_final = self.refiner(d_base, edges)                   # [B, 1, H, W]

        return {
            "depth": d_final,
            "d_base": d_base,
            "normals": normals,
            "edges": edges
        }
