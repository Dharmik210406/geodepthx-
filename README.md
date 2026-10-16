"""
Setup & Environment Guide for Geo-DepthX
"""

# Hardware Detected:
# - CPU: Snapdragon(R) X Elite (Qualcomm Oryon ARM64)
# - NPU: Qualcomm(R) Hexagon(TM) NPU (Up to 45 TOPS)
# - Python: Python 3.13 (ARM64 Windows)

## 1. Quick Requirements Installation
Open your terminal in C:\rms\geodepthx and run:

    pip install -r requirements.txt

## 2. Testing the Model Architecture
To verify that all modules (Stem, Mamba, Adapter, Decoder, Heads, and Losses) execute without error:

    python test_model.py

## 3. Training the Model
To start training on your configured dataset:

    python train.py

## 4. Hardware Acceleration (Snapdragon NPU / Hexagon DSP)
Your Snapdragon X Elite processor features an onboard Qualcomm Hexagon NPU.
For edge deployment and maximum FPS without heating:
- Once weights are saved to checkpoints/geodepthx_best.pth, export the model to ONNX:
    torch.onnx.export(model, dummy_input, "geodepthx.onnx")
- Deploy using the Qualcomm AI Engine Direct SDK (QNN) or ONNX Runtime with QNN Execution Provider:
    import onnxruntime as ort
    session = ort.InferenceSession("geodepthx.onnx", providers=["QNNExecutionProvider"])
