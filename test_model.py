"""
Quick Architecture and Forward-Pass Verification Test for GeoDepthX.
Runs a dummy tensor through all modules and validates output shapes.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from models.geodepthx_model import GeoDepthX
from losses.geometric_loss import TotalGeoDepthXLoss

def test_pipeline():
    print("Testing GeoDepthX model pipeline...")
    device = torch.device("cpu")

    # 1. Initialize Model
    model = GeoDepthX().to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Trainable Parameters: {total_params:,} ({total_params / 1e6:.2f} M)")

    # 2. Dummy Forward Pass [B=2, C=3, H=384, W=384]
    dummy_x = torch.randn(2, 3, 384, 384, device=device)
    print(f"Input Shape: {dummy_x.shape}")

    outputs = model(dummy_x)

    depth = outputs["depth"]
    normals = outputs["normals"]
    edges = outputs["edges"]
    d_base = outputs["d_base"]

    print("Output Tensors:")
    print(f" - d_base:  {d_base.shape} (min: {d_base.min().item():.3f}, max: {d_base.max().item():.3f})")
    print(f" - depth:   {depth.shape} (min: {depth.min().item():.3f}, max: {depth.max().item():.3f})")
    print(f" - normals: {normals.shape} (L2 Norm: {torch.norm(normals, p=2, dim=1).mean().item():.3f})")
    print(f" - edges:   {edges.shape}")

    # 3. Test Loss Computation
    dummy_gt_depth = torch.rand(2, 1, 384, 384, device=device) * 5.0
    criterion = TotalGeoDepthXLoss()
    loss_dict = criterion(outputs, dummy_gt_depth)

    print("Loss Outputs:")
    for k, v in loss_dict.items():
        print(f" - {k}: {v.item():.4f}")

    # Assertions
    assert depth.shape == (2, 1, 384, 384), "Depth output shape mismatch!"
    assert normals.shape == (2, 3, 384, 384), "Normals output shape mismatch!"
    assert not torch.isnan(loss_dict["loss"]), "Loss contains NaN values!"

    print("\n[SUCCESS] All GeoDepthX modules, tensor dimensions, and losses passed verification!")

if __name__ == "__main__":
    test_pipeline()
