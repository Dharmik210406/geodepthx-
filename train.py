"""
Geo-DepthX Training Script with Mixed Precision, Learning Rate Scheduling, and Metrics Logging.
"""
import os
import sys

# Ensure parent directory is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs import config
from models.geodepthx_model import GeoDepthX
from losses.geometric_loss import TotalGeoDepthXLoss
from datasets.nyu_csv_dataset import NYUDepthCSVDataset

def main():
    print("=" * 60)
    print("Geo-DepthX Training Pipeline")
    print(f"Device: {config.DEVICE} ({getattr(config, 'DEVICE_NAME', 'DirectML/CPU')})")
    print(f"Batch Size: {config.BATCH_SIZE} | Resolution: {config.IMG_SIZE}x{config.IMG_SIZE}")
    print("=" * 60)

    # 1. Dataset
    train_dataset = NYUDepthCSVDataset(
        data_root=config.DATASET_ROOT,
        split=config.TRAIN_SPLIT,
        img_size=config.IMG_SIZE
    )

    if len(train_dataset) == 0:
        print(f"[!] Warning: No images found under {config.DATASET_ROOT}/{config.TRAIN_SPLIT}/images.")
        print("Please check your dataset path in configs/config.py.")
        return

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True if torch.cuda.is_available() else False
    )

    # 2. Model & Loss
    model = GeoDepthX(
        in_channels=3,
        stage_dims=config.STAGE_DIMS,
        adapter_dim=config.ADAPTER_OUT_DIM,
        decoder_dim=config.DECODER_OUT_DIM
    ).to(config.DEVICE)

    criterion = TotalGeoDepthXLoss(
        lambda_ssi=config.LAMBDA_SSI,
        lambda_vnl=config.LAMBDA_VNL,
        lambda_edge=config.LAMBDA_EDGE
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.EPOCHS,
        eta_min=config.MIN_LR
    )

    scaler = torch.amp.GradScaler("cuda", enabled=config.USE_AMP)

    best_loss = float("inf")

    # 3. Training Loop
    for epoch in range(config.EPOCHS):
        model.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.EPOCHS}")
        for imgs, depths in pbar:
            imgs = imgs.to(config.DEVICE)
            depths = depths.to(config.DEVICE)

            optimizer.zero_grad()

            with torch.amp.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu", enabled=config.USE_AMP):
                outputs = model(imgs)
                loss_dict = criterion(outputs, depths)
                loss = loss_dict["loss"]

            if config.USE_AMP:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "ssi": f"{loss_dict['loss_ssi'].item():.4f}",
                "vnl": f"{loss_dict['loss_vnl'].item():.4f}"
            })

        scheduler.step()
        epoch_loss = running_loss / max(1, len(train_loader))
        print(f"Epoch {epoch+1} Complete. Avg Loss: {epoch_loss:.4f}")

        # Save checkpoint
        torch.save(model.state_dict(), config.LAST_MODEL_PATH)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), config.BEST_MODEL_PATH)
            print("✓ Saved Best Model Checkpoint.")

if __name__ == "__main__":
    main()
