"""
Edge Extractor: Laplacian and Sobel gradient filters for sub-pixel boundary preservation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class LaplacianEdgeExtractor(nn.Module):
    """
    Fixed-kernel differential operator extracting high-frequency spatial gradients
    directly from raw RGB images at native resolution [B, 3, H, W] -> [B, 1, H, W].
    """
    def __init__(self):
        super().__init__()
        # Laplacian kernel
        laplacian = torch.tensor([
            [0.0,  1.0, 0.0],
            [1.0, -4.0, 1.0],
            [0.0,  1.0, 0.0]
        ], dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # [1, 1, 3, 3]

        self.register_buffer("kernel", laplacian)

    def forward(self, x):
        # Convert RGB to Luminance Grayscale [B, 1, H, W]
        # Y = 0.299 R + 0.587 G + 0.114 B
        gray = 0.299 * x[:, 0:1, :, :] + 0.587 * x[:, 1:2, :, :] + 0.114 * x[:, 2:3, :, :]
        # Convolve with fixed Laplacian filter
        edge = F.conv2d(gray, self.kernel, padding=1)
        edge = torch.abs(edge)
        return edge
