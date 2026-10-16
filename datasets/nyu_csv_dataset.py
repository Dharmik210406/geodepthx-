"""
NYU-Depth v2 Dataset Loader supporting both CSV splits (nyu2_train.csv / nyu2_test.csv)
and standard image/depth folders.
"""
import os
import csv
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

class NYUDepthCSVDataset(Dataset):
    def __init__(self, data_root, split="train", img_size=384):
        """
        data_root: Root containing nyu_data/data or direct data folder
        split: 'train' or 'test'
        img_size: Resized square resolution
        """
        self.data_root = data_root
        self.split = split
        self.img_size = img_size

        # Identify location of CSV
        csv_candidates = [
            os.path.join(data_root, "nyu_data", "data", f"nyu2_{split}.csv"),
            os.path.join(data_root, "data", f"nyu2_{split}.csv"),
            os.path.join(data_root, f"nyu2_{split}.csv")
        ]
        self.csv_path = None
        for cand in csv_candidates:
            if os.path.exists(cand):
                self.csv_path = cand
                self.base_dir = os.path.dirname(cand)
                break

        self.samples = []
        if self.csv_path and os.path.exists(self.csv_path):
            with open(self.csv_path, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                for row in reader:
                    if len(row) >= 2:
                        img_rel, depth_rel = row[0].strip(), row[1].strip()
                        # Resolve path (handles relative paths from CSV's parent directory)
                        img_full = os.path.normpath(os.path.join(self.base_dir, "..", img_rel))
                        depth_full = os.path.normpath(os.path.join(self.base_dir, "..", depth_rel))
                        # Only include samples that actually exist on disk
                        if os.path.exists(img_full) and os.path.exists(depth_full):
                            self.samples.append((img_full, depth_full))
            print(f"[{split.capitalize()} Dataset] Successfully loaded {len(self.samples)} valid samples from {self.csv_path}.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, depth_path = self.samples[idx]

        # Load RGB
        img = Image.open(img_path).convert("RGB")
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        img_arr = np.array(img, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_arr).permute(2, 0, 1)  # [3, H, W]

        # Load Depth
        if depth_path.endswith(".png"):
            depth_img = Image.open(depth_path)
            # In official NYU v2, 16-bit PNG depth is encoded in millimeters or raw units
            depth_arr = np.array(depth_img, dtype=np.float32) / 1000.0  # mm to meters
        elif depth_path.endswith(".npy"):
            depth_arr = np.load(depth_path).astype(np.float32)
        else:
            depth_arr = np.zeros((self.img_size, self.img_size), dtype=np.float32)

        depth_resized = Image.fromarray(depth_arr).resize((self.img_size, self.img_size), Image.NEAREST)
        depth_tensor = torch.from_numpy(np.array(depth_resized, dtype=np.float32)).unsqueeze(0)  # [1, H, W]

        return img_tensor, depth_tensor
