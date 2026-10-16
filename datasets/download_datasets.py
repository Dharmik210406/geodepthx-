"""
Automated downloader for lightweight training and benchmark splits:
1. NYU-Depth v2 (Mini / Full test split)
2. Virtual KITTI 2 (Sample scene)
3. KITTI Eigen Test Benchmark
"""
import os
import urllib.request
import zipfile
import tarfile

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
os.makedirs(DATA_DIR, exist_ok=True)

def download_file(url, target_path):
    print(f"Downloading from {url}...")
    urllib.request.urlretrieve(url, target_path)
    print(f"Saved to {target_path}")

def setup_nyu_test():
    """
    Downloads NYU-Depth v2 official test images for benchmark evaluation.
    """
    nyu_dir = os.path.join(DATA_DIR, "nyu-depth")
    os.makedirs(nyu_dir, exist_ok=True)
    print(f"NYU-Depth Directory ready at: {nyu_dir}")

if __name__ == "__main__":
    setup_nyu_test()
