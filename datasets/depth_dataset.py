"""
Unified Dataset Loader supporting NYU-Depth v2, Virtual KITTI 2, and KITTI.
"""
import os
import glob
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

class DepthDataset(Dataset):
    def __init__(self, root_dir, split="train", img_size=384):
        self.root_dir = root_dir
        self.split = split
        self.img_size = img_size

        self.images_dir = os.path.join(root_dir, split, "images")
        self.depths_dir = os.path.join(root_dir, split, "depths")

        if os.path.exists(self.images_dir):
            self.image_files = sorted(glob.glob(os.path.join(self.images_dir, "*.*")))
        else:
            self.image_files = []

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        base_name = os.path.basename(img_path)
        name_no_ext = os.path.splitext(base_name)[0]

        # Load RGB
        img = Image.open(img_path).convert("RGB")
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        img_arr = np.array(img, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_arr).permute(2, 0, 1)  # [3, H, W]

        # Try to load corresponding depth if available
        depth_path_png = os.path.join(self.depths_dir, name_no_ext + ".png")
        depth_path_npy = os.path.join(self.depths_dir, name_no_ext + ".npy")

        if os.path.exists(depth_path_npy):
            depth_arr = np.load(depth_path_npy).astype(np.float32)
        elif os.path.exists(depth_path_png):
            depth_img = Image.open(depth_path_png)
            depth_arr = np.array(depth_img, dtype=np.float32) / 1000.0  # mm to meters
        else:
            depth_arr = np.zeros((self.img_size, self.img_size), dtype=np.float32)

        depth_img_resized = Image.fromarray(depth_arr).resize((self.img_size, self.img_size), Image.NEAREST)
        depth_tensor = torch.from_numpy(np.array(depth_img_resized, dtype=np.float32)).unsqueeze(0)  # [1, H, W]

        return img_tensor, depth_tensor
