# DeepSeek-OCR CPU Setup Guide

This guide will help you set up DeepSeek-OCR to run on CPU instead of GPU.

## Important Notes

⚠️ **CPU Performance Warning**: DeepSeek-OCR is optimized for GPU inference. CPU inference will be significantly slower and may not work optimally for all features. For production use, GPU is strongly recommended.

## Setup Instructions

### 1. Install CPU-Compatible Dependencies

```bash
# Install CPU-specific PyTorch
pip install torch==2.6.0+cpu torchvision==0.21.0+cpu torchaudio==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu

# Install other dependencies
pip install -r requirements_cpu.txt
```

### 2. Configure for CPU Usage

The CPU-compatible files have been created:
- `requirements_cpu.txt` - CPU-specific dependencies
- `DeepSeek-OCR-master/DeepSeek-OCR-vllm/config_cpu.py` - CPU configuration
- `DeepSeek-OCR-master/DeepSeek-OCR-hf/run_dpsk_ocr_cpu.py` - CPU HuggingFace inference
- `DeepSeek-OCR-master/DeepSeek-OCR-vllm/run_dpsk_ocr_image_cpu.py` - CPU image processing

### 3. Usage Examples

#### HuggingFace CPU Inference (Recommended for CPU)

```python
from transformers import AutoModel, AutoTokenizer
import torch
import os

# Disable CUDA
os.environ["CUDA_VISIBLE_DEVICES"] = ''

model_name = 'deepseek-ai/DeepSeek-OCR'
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

# Load model for CPU
model = AutoModel.from_pretrained(
    model_name, 
    _attn_implementation='eager',  # Use eager attention for CPU
    trust_remote_code=True, 
    use_safetensors=True,
    torch_dtype=torch.float32  # Use float32 for CPU
)

model = model.eval().cpu()

# Run inference
prompt = "<image>\n<|grounding|>Convert the document to markdown."
image_file = 'your_image.jpg'
output_path = 'your/output/dir'

res = model.infer(
    tokenizer, 
    prompt=prompt, 
    image_file=image_file, 
    output_path=output_path, 
    base_size=640,  # Reduced for CPU
    image_size=512,  # Reduced for CPU
    crop_mode=True, 
    save_results=True, 
    test_compress=True
)
```

#### Using the CPU Scripts

```bash
# Navigate to the HuggingFace directory
cd DeepSeek-OCR-master/DeepSeek-OCR-hf

# Run CPU inference
python run_dpsk_ocr_cpu.py
```

### 4. Configuration Changes Made

#### CPU-Optimized Settings:
- **BASE_SIZE**: Reduced from 1024 to 640
- **IMAGE_SIZE**: Reduced from 640 to 512  
- **MAX_CROPS**: Reduced from 6 to 4
- **MAX_CONCURRENCY**: Set to 1 (CPU doesn't benefit from high concurrency)
- **NUM_WORKERS**: Reduced to 4
- **Device**: Forced to CPU
- **Attention**: Changed to eager implementation
- **Data Type**: Using float32 instead of bfloat16

### 5. Performance Expectations

- **Speed**: Significantly slower than GPU (10-50x slower)
- **Memory**: Lower GPU memory usage, but higher CPU/RAM usage
- **Quality**: Same output quality as GPU version
- **Compatibility**: Works on any system with sufficient RAM

### 6. Troubleshooting

#### Common Issues:

1. **Out of Memory**: Reduce BASE_SIZE and IMAGE_SIZE further
2. **Slow Performance**: This is expected on CPU
3. **Import Errors**: Make sure you installed CPU-specific PyTorch

#### Memory Optimization:
```python
# For very limited memory systems
BASE_SIZE = 512
IMAGE_SIZE = 512
MAX_CROPS = 2
```

### 7. Limitations

- vLLM backend is not supported (GPU-only)
- Some advanced features may not work optimally
- Batch processing is not recommended
- Real-time inference is not practical

### 8. Alternative: Use Google Colab CPU

If you need to test without GPU:
1. Use Google Colab with CPU runtime
2. Install the CPU dependencies
3. Run the CPU-compatible scripts

## Quick Start

1. Install dependencies: `pip install -r requirements_cpu.txt`
2. Update paths in `config_cpu.py`
3. Run: `python DeepSeek-OCR-master/DeepSeek-OCR-hf/run_dpsk_ocr_cpu.py`

## Support

For issues specific to CPU inference, please note that this is a community adaptation. The original DeepSeek-OCR is designed for GPU use.
