"""
Geo-DepthX Global Configuration
"""
import os
import torch

# -------------------------------------------------------------------------
# Device Configuration (CUDA / DirectML / CPU)
# -------------------------------------------------------------------------
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    DEVICE_NAME = torch.cuda.get_device_name(0)
else:
    try:
        import torch_directml
        DEVICE = torch_directml.device()
        DEVICE_NAME = torch_directml.device_name(0) if torch_directml.device_count() > 0 else "DirectML Device"
    except Exception:
        DEVICE = torch.device("cpu")
        DEVICE_NAME = "CPU"

# -------------------------------------------------------------------------
# Dataset & Input Dimensions
# -------------------------------------------------------------------------
# Falls back to local directory or environment variable if set
DEFAULT_DATASET_ROOT = "C:/rms/data/nyu-depth/nyu_data" if os.name == "nt" else os.path.expanduser("~/data/nyu_depth/nyu_data")
DATASET_ROOT = os.getenv("GEODEPTH_DATASET_ROOT", DEFAULT_DATASET_ROOT)
TRAIN_SPLIT = "train"
VAL_SPLIT = "test"

IMG_SIZE = 384
INPUT_SHAPE = (3, IMG_SIZE, IMG_SIZE)

# -------------------------------------------------------------------------
# Model Architecture Hyperparameters
# -------------------------------------------------------------------------
# Stem & Backbone channel dimensions across 4 stages
STAGE_DIMS = [96, 192, 384, 768]
ADAPTER_OUT_DIM = 256
DECODER_OUT_DIM = 128

# -------------------------------------------------------------------------
# Training Hyperparameters
# -------------------------------------------------------------------------
BATCH_SIZE = 8
NUM_WORKERS = 0  # 0 recommended on Windows to avoid IPC bottlenecks
EPOCHS = 40
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-2
MIN_LR = 1e-6
USE_AMP = torch.cuda.is_available()

# -------------------------------------------------------------------------
# Loss Weights
# -------------------------------------------------------------------------
LAMBDA_SSI = 1.0     # Scale-and-Shift Invariant Loss
LAMBDA_VNL = 1.0     # Virtual Normal Loss (3D Coplanarity)
LAMBDA_EDGE = 0.5    # Laplacian Gradient Matching
LAMBDA_NORM = 0.5    # Surface Normal Cosine Loss

# -------------------------------------------------------------------------
# Storage Directories
# -------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "geodepthx_best.pth")
LAST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "geodepthx_last.pth")
