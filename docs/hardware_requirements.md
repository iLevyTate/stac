# Hardware Requirements

## System Requirements

### Minimum Requirements
- **RAM**: 16 GB (32 GB recommended)
- **GPU**: NVIDIA GPU with 8GB+ VRAM (RTX 3080/4080/H100)
- **Storage**: 20 GB free space
- **CPU**: Multi-core processor (Intel i7/AMD Ryzen 7+)

### Recommended Requirements
- **RAM**: 32 GB
- **GPU**: NVIDIA GPU with 20GB+ VRAM (RTX 4090/H100)
- **Storage**: 50 GB free space (SSD recommended)
- **CPU**: High-end multi-core processor

## Model-Specific Requirements

### DistilGPT-2
- **Conversion Time**: 2-5 minutes
- **VRAM**: 4-8 GB
- **Model Size**: ~500 MB

### SmolLM2-1.7B-Instruct  
- **Conversion Time**: 1-3 hours
- **VRAM**: 20 GB
- **Model Size**: ~3.5 GB

## Supported Hardware

### Current Support
- ✅ **Software Simulation**: Full support on CPU/GPU
- ✅ **NVIDIA GPUs**: Use a CUDA build compatible with your driver and PyTorch version.
- ✅ **PyTorch**: >= 2.15, < 3.0 (matches requirements.txt)
- **Python and NumPy**: Linux CPU CI tests Python 3.11 through 3.14. The requirements use NumPy 1.x through Python 3.12 and NumPy 2.x on newer versions. Python 3.15 validation requires a Linux wheel for h5py, a SpikingJelly dependency. Use the recorded environment when reproducing a published run.

### Planned Support (Future Work)
- ⏳ **Intel Loihi-2**: Neuromorphic hardware deployment (future work; no published hardware runs from this repo)
- ⏳ **BrainChip Akida**: Edge neuromorphic processing
- ⏳ **SpiNNaker**: Large-scale spiking neural network platform

## Installation Notes

Python 3.10 has [reached end of life](https://peps.python.org/pep-0619/).
Current releases of Accelerate and PEFT and the patched versions of filelock
and Pillow require Python 3.11 or later. Create a separate environment with
Python 3.11 through 3.14. Keep the original environment, code and inputs
for any historical run you need to reproduce.

### CPU installation

From the repository root, use a supported Python interpreter to create a
virtual environment. Activate it with `source .venv/bin/activate` on Linux
or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m venv .venv
# Activate the environment before running the remaining commands.
python -m pip install --upgrade pip
python -m pip install -c requirements.txt numpy filelock Pillow setuptools
python -m pip install -c requirements.txt torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

### CUDA installation

Choose the matching CUDA wheel index from the [PyTorch installer](https://pytorch.org/get-started/locally/).
Use that index in place of the CPU index in the commands above. Install
torch, torchvision and torchaudio together so their native libraries match.

## Performance Expectations

### Conversion Performance
- **Simplified Mode**: 2-15 minutes
- **Full Pipeline**: 1-3 hours (with quantization and calibration)

### Memory Usage
- **Peak VRAM**: 20GB (SmolLM2-1.7B-Instruct)
- **System RAM**: 16-32GB during conversion

## Troubleshooting

### Common Issues
1. **CUDA Out of Memory**: Reduce batch size or use CPU fallback
2. **SpikingJelly Version**: Ensure version >= 2.1.0
3. **PyTorch Compatibility**: Use PyTorch >= 2.15, < 3.0

### Performance Optimization
1. Use SSD storage for faster I/O
2. Close unnecessary applications during conversion
3. Use simplified mode for initial testing
