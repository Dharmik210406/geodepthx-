# Geo-DepthX

Geo-DepthX is a PyTorch monocular depth-estimation framework that combines a hierarchical convolutional/state-space backbone with multi-scale feature adaptation, dual depth-normal prediction, and edge-guided depth refinement. It is designed for research, reproducible training, benchmarking, and further deployment experiments.

## Key Features

- Hierarchical hybrid visual backbone
- Multi-scale deformable adaptation
- Coupled depth and surface-normal prediction
- Laplacian edge-guided depth refinement
- Scale-and-shift invariant, virtual-normal, and edge-aware losses
- CUDA, DirectML, and CPU device support
- Mixed-precision training on supported CUDA devices
- Automated best and latest checkpoint saving
- ONNX export support for downstream deployment

## Model Overview

The forward pipeline is:

1. Extract high-frequency edges from the input RGB image.
2. Produce multi-stage features with the hierarchical backbone.
3. Adapt features across spatial scales with D-MSCA.
4. Fuse features in the dense geometric decoder.
5. Predict relative depth and surface normals.
6. Refine depth using Laplacian edge guidance.

The model returns `depth`, `d_base`, `normals`, and `edges` tensors.

## Repository Structure

```text
geodepthx/
├── configs/             # Training, dataset, model, and device settings
├── datasets/            # Dataset loaders and download utilities
├── losses/              # Geometric and edge-aware loss functions
├── models/              # Backbone, adapter, decoder, and model assembly
├── checkpoints/         # Saved model weights
├── logs/                # Training logs and experiment output
├── outputs/             # Generated predictions and reports
├── train.py             # Standard NYU training entry point
├── train_2.py           # Direct-MAT or extracted-folder training entry point
├── test_model.py        # Architecture and forward-pass verification
├── requirements.txt     # General workstation dependencies
└── requirements-server.txt
                         # CUDA server-oriented dependencies
```

## Requirements

- Python 3.10 or newer
- PyTorch and torchvision
- NumPy, SciPy, OpenCV, Pillow
- TIMM, tqdm, and TensorBoard
- Optional: CUDA with compatible PyTorch, torch-directml, or ONNX Runtime

A virtual environment is recommended.

### Windows

```powershell
cd path\to\RMS\geodepthx
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Linux

```bash
cd /path/to/geodepthx
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For a CUDA server environment, review `requirements-server.txt` before installation because it specifies a CUDA 11.8 PyTorch build.

## Dataset Setup

The default loader supports NYU-Depth v2 CSV splits or standard RGB/depth folders.

Default Windows dataset root:

```text
C:/rms/data/nyu-depth/nyu_data
```

Expected layout:

```text
nyu_data/
├── train/
│   ├── images/
│   └── depth/
└── test/
    ├── images/
    └── depth/
```

You can also place the following CSV files inside a supported dataset root:

```text
nyu2_train.csv
nyu2_test.csv
```

Set a custom location with an environment variable:

```powershell
$env:GEODEPTH_DATASET_ROOT = "D:\datasets\nyu-depth\nyu_data"
```

```bash
export GEODEPTH_DATASET_ROOT="/data/nyu-depth/nyu_data"
```

The dataset scripts and loaders expect RGB images and depth maps with matching filenames. PNG depth values are converted from millimeters to meters, while `.npy` depth arrays are loaded directly.

## Quick Verification

Before training, run the model pipeline test:

```bash
python test_model.py
```

This initializes Geo-DepthX, executes a dummy forward pass at `384 x 384`, validates output shapes, and checks the combined loss.

A successful run prints `[SUCCESS]` after all assertions pass.

## Training

Update the dataset location and hyperparameters in `configs/config.py`, then run:

```bash
python train.py
```

The standard training script:

- Uses the configured NYU train split
- Selects CUDA, torch-directml, or CPU automatically
- Uses mixed precision when CUDA AMP is available
- Logs epoch losses and component losses
- Saves the latest model to `geodepthx_last.pth`
- Saves the lowest-loss model to `geodepthx_best.pth`

Checkpoints are stored in `configs/checkpoints/` by default.

### Direct NYU MAT Training

`train_2.py` can use extracted folders or a direct NYU `.mat` file:

```bash
python train_2.py
```

Install `h5py` before using direct `.mat` loading if it is not already present in your environment.

## Configuration

Important settings in `configs/config.py`:

| Setting | Default | Purpose |
|---|---:|---|
| `IMG_SIZE` | `384` | Square RGB/depth resolution |
| `BATCH_SIZE` | `8` | Samples per training step |
| `EPOCHS` | `40` | Training epochs |
| `LEARNING_RATE` | `1e-4` | AdamW learning rate |
| `WEIGHT_DECAY` | `1e-2` | AdamW regularization |
| `MIN_LR` | `1e-6` | Cosine scheduler minimum |
| `NUM_WORKERS` | `0` | DataLoader worker count |
| `LAMBDA_SSI` | `1.0` | Scale-and-shift invariant loss |
| `LAMBDA_VNL` | `1.0` | Virtual-normal loss |
| `LAMBDA_EDGE` | `0.5` | Laplacian edge loss |

The default configuration also stores paths for checkpoints, logs, and generated outputs.

## Outputs

- `configs/checkpoints/geodepthx_last.pth`: weights after the latest epoch
- `configs/checkpoints/geodepthx_best.pth`: weights from the lowest recorded training loss
- `configs/logs/`: experiment logging directory
- `configs/outputs/`: generated project outputs

## ONNX Deployment

After obtaining `geodepthx_best.pth`, export the model from PyTorch:

```python
import torch
from models.geodepthx_model import GeoDepthX

model = GeoDepthX()
model.load_state_dict(torch.load("configs/checkpoints/geodepthx_best.pth", map_location="cpu"))
model.eval()

dummy_input = torch.randn(1, 3, 384, 384)
torch.onnx.export(
    model,
    dummy_input,
    "geodepthx.onnx",
    input_names=["rgb"],
    output_names=["depth", "d_base", "normals", "edges"],
    dynamic_axes={"rgb": {0: "batch"}, "depth": {0: "batch"}},
    opset_version=17,
)
```

Run with ONNX Runtime:

```python
import onnxruntime as ort

session = ort.InferenceSession("geodepthx.onnx", providers=["CPUExecutionProvider"])
```

Use a hardware-specific provider, such as a vendor NPU or GPU provider, when it is installed and supported.

## Troubleshooting

### Dataset not detected

Confirm `GEODEPTH_DATASET_ROOT` or `DATASET_ROOT` points to a directory containing valid `train` and `test` folders or CSV files. The loader prints the number of successfully matched samples.

### CUDA or DirectML issues

The configuration selects CUDA first, then tries torch-directml, then falls back to CPU. Install the PyTorch build that matches your GPU or accelerator before training.

### Windows multiprocessing errors

Keep `NUM_WORKERS = 0` for initial runs. It avoids common multiprocessing and IPC issues on Windows.

### Slow training

Use a CUDA-compatible PyTorch installation, a smaller batch size if GPU memory is limited, and an SSD-backed dataset location.

## Contributing

Contributions should keep changes focused and include a short verification step. Useful contributions include new dataset loaders, improved metrics, export support, deployment backends, and test coverage.

Before submitting changes:

```bash
python test_model.py
```

For training changes, include the dataset configuration, command, hardware, epochs, and resulting loss or metrics when reporting results.

## License

Add a license file before distributing or publishing this repository. Until a license is included, the repository's default terms should be treated as unspecified.
