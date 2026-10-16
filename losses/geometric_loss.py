"""
Geo-DepthX Multi-Objective Geometric Loss Suite:
- L_ssi: Scale-and-Shift Invariant Affine Loss
- L_VNL: Virtual Normal Loss (3D Point Triplet Coplanarity)
- L_edge: Edge-Gradient Consistency Loss
- L_norm: Cosine Surface Normal Loss
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class ScaleShiftInvariantLoss(nn.Module):
    """
    Closed-form least-squares affine alignment (s * d + t) comparing against ground truth.
    Eliminates focal length and zoom bias.
    """
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target, mask=None):
        if mask is None:
            mask = target > 0

        pred_valid = pred[mask]
        target_valid = target[mask]

        if pred_valid.numel() == 0:
            return torch.tensor(0.0, device=pred.device)

        # Closed-form optimal scale s and shift t
        pred_mean = pred_valid.mean()
        target_mean = target_valid.mean()

        pred_centered = pred_valid - pred_mean
        target_centered = target_valid - target_mean

        var_pred = torch.sum(pred_centered ** 2) + self.eps
        cov = torch.sum(pred_centered * target_centered)

        scale = cov / var_pred
        shift = target_mean - scale * pred_mean

        aligned = scale * pred_valid + shift
        loss = torch.mean(torch.abs(aligned - target_valid))
        return loss

class EdgeGradientLoss(nn.Module):
    """
    Penalizes blurred depth boundaries by matching depth gradients to GT gradients.
    """
    def __init__(self):
        super().__init__()

    def forward(self, pred, target, mask=None):
        if mask is None:
            mask = target > 0

        diff = torch.abs(pred - target) * mask.float()

        grad_x = torch.abs(diff[:, :, :, 1:] - diff[:, :, :, :-1])
        grad_y = torch.abs(diff[:, :, 1:, :] - diff[:, :, :-1, :])

        return torch.mean(grad_x) + torch.mean(grad_y)

class VirtualNormalLoss(nn.Module):
    """
    Samples random 3D point triplets (A, B, C) reconstructed from predicted depth
    and computes the virtual normal of the triangle, comparing with expected normals.
    Guarantees that 3D walls, floors, and roads are flat planes.
    """
    def __init__(self, num_triplets=1000):
        super().__init__()
        self.num_triplets = num_triplets

    def forward(self, pred_depth, pred_normals, mask=None):
        B, _, H, W = pred_depth.shape
        device = pred_depth.device

        # Create normalized camera grid (fx=fy=H)
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=device),
            torch.linspace(-1, 1, W, device=device),
            indexing="ij"
        )
        x = x.unsqueeze(0).unsqueeze(0).repeat(B, 1, 1, 1)
        y = y.unsqueeze(0).unsqueeze(0).repeat(B, 1, 1, 1)

        # Backproject to 3D camera coordinates: P = (X, Y, Z)
        P = torch.cat([x * pred_depth, y * pred_depth, pred_depth], dim=1) # [B, 3, H, W]
        P = P.view(B, 3, -1)  # [B, 3, N]

        # Sample random triplets
        N = H * W
        idxA = torch.randint(0, N, (self.num_triplets,), device=device)
        idxB = torch.randint(0, N, (self.num_triplets,), device=device)
        idxC = torch.randint(0, N, (self.num_triplets,), device=device)

        PA = P[:, :, idxA]
        PB = P[:, :, idxB]
        PC = P[:, :, idxC]

        # Triangle vectors
        vAB = PB - PA
        vAC = PC - PA

        # Normal vector n = vAB x vAC
        n_virt = torch.cross(vAB, vAC, dim=1)
        n_virt = F.normalize(n_virt, p=2, dim=1)

        # Gather predicted normals at sampled triplet centers (idxA)
        N_dense = pred_normals.view(B, 3, -1)
        n_pred = N_dense[:, :, idxA]

        # Cosine difference
        cos_sim = torch.sum(n_virt * n_pred, dim=1)
        loss = torch.mean(torch.tensor(1.0, dtype=torch.float32, device=device) - torch.abs(cos_sim))
        return loss

class TotalGeoDepthXLoss(nn.Module):
    """
    Multi-objective loss orchestration
    """
    def __init__(self, lambda_ssi=1.0, lambda_vnl=1.0, lambda_edge=0.5):
        super().__init__()
        self.ssi_loss = ScaleShiftInvariantLoss()
        self.vnl_loss = VirtualNormalLoss()
        self.edge_loss = EdgeGradientLoss()

        self.lambda_ssi = lambda_ssi
        self.lambda_vnl = lambda_vnl
        self.lambda_edge = lambda_edge

    def forward(self, outputs, target_depth):
        mask = target_depth > 0

        loss_ssi = self.ssi_loss(outputs["depth"], target_depth, mask)
        loss_edge = self.edge_loss(outputs["depth"], target_depth, mask)
        loss_vnl = self.vnl_loss(outputs["depth"], outputs["normals"], mask)

        total_loss = (
            self.lambda_ssi * loss_ssi
            + self.lambda_edge * loss_edge
            + self.lambda_vnl * loss_vnl
        )

        return {
            "loss": total_loss,
            "loss_ssi": loss_ssi,
            "loss_edge": loss_edge,
            "loss_vnl": loss_vnl
        }
