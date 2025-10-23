# 🧪 DeepSeek-OCR CPU Testing Guide

This guide will help you test the CPU-compatible DeepSeek-OCR setup step by step.

## 📋 Prerequisites

Before testing, make sure you have:
- Python 3.8+ installed
- Sufficient RAM (8GB+ recommended)
- Internet connection for model downloading
- Patience (CPU inference is slower than GPU)

## 🚀 Step-by-Step Testing

### Step 1: Install Dependencies

```bash
# Install CPU-specific PyTorch
pip install torch==2.6.0+cpu torchvision==0.21.0+cpu torchaudio==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu

# Install other dependencies
pip install -r requirements_cpu.txt
```

### Step 2: Run Validation Script

```bash
python test_cpu_setup.py
```

This will test:
- ✅ PyTorch CPU setup
- ✅ Dependencies installation
- ✅ Configuration files
- ✅ Image processing capabilities
- ✅ Model loading
- ✅ Basic inference functionality

**Expected output:**
```
🚀 DeepSeek-OCR CPU Setup Validation
==================================================
🔍 Testing PyTorch CPU setup...
   CUDA Available: False
   ✅ CPU tensor creation successful: cpu
🔍 Testing dependencies...
   ✅ transformers: OK
   ✅ tokenizers: OK
   ✅ PIL: OK
   ...
📊 Test Results: 6/6 tests passed
🎉 All tests passed! Your CPU setup is ready.
```

### Step 3: Create Test Images

```bash
python create_test_images.py
```

This creates sample test images in the `test_images/` directory:
- `simple_text.png` - Basic text image
- `document.png` - Document-like structure
- `mixed_content.png` - Text with shapes
- `small_image.png` - Small image for CPU testing

### Step 4: Run Quick Test

```bash
python quick_cpu_test.py
```

This runs a comprehensive but quick test including:
- PyTorch CPU verification
- Dependency checks
- Tokenizer loading
- Test image creation
- Model loading test

### Step 5: Configure Paths

Edit `DeepSeek-OCR-master/DeepSeek-OCR-vllm/config_cpu.py`:

```python
# Update these paths
INPUT_PATH = 'test_images/simple_text.png'  # Path to your test image
OUTPUT_PATH = 'test_output'  # Where to save results
```

### Step 6: Run Full Inference Test

```bash
cd DeepSeek-OCR-master/DeepSeek-OCR-hf
python run_dpsk_ocr_cpu.py
```

**Expected behavior:**
- Model loads (may take 2-5 minutes)
- Image is processed
- OCR results are generated
- Output saved to specified directory

## 🔍 Testing Different Scenarios

### Test 1: Simple Text Recognition

```python
# Use simple_text.png
INPUT_PATH = 'test_images/simple_text.png'
PROMPT = '<image>\nFree OCR.'
```

### Test 2: Document Conversion

```python
# Use document.png
INPUT_PATH = 'test_images/document.png'
PROMPT = '<image>\n<|grounding|>Convert the document to markdown.'
```

### Test 3: Mixed Content

```python
# Use mixed_content.png
INPUT_PATH = 'test_images/mixed_content.png'
PROMPT = '<image>\nDescribe this image in detail.'
```

## 📊 Performance Testing

### Memory Usage Test

```bash
# Monitor memory usage during inference
python -c "
import psutil
import time
import os

def monitor_memory():
    process = psutil.Process(os.getpid())
    while True:
        memory_mb = process.memory_info().rss / 1024 / 1024
        print(f'Memory usage: {memory_mb:.1f} MB')
        time.sleep(5)

monitor_memory()
"
```

### Speed Test

```python
import time

# Time the inference
start_time = time.time()
# ... run inference ...
end_time = time.time()
print(f"Inference time: {end_time - start_time:.2f} seconds")
```

## 🐛 Troubleshooting Common Issues

### Issue 1: CUDA Still Available

**Problem:** PyTorch still shows CUDA available
**Solution:**
```bash
pip uninstall torch torchvision torchaudio
pip install torch==2.6.0+cpu torchvision==0.21.0+cpu torchaudio==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu
```

### Issue 2: Out of Memory

**Problem:** System runs out of memory
**Solution:**
- Reduce image sizes in config_cpu.py:
  ```python
  BASE_SIZE = 512  # Reduce from 640
  IMAGE_SIZE = 384  # Reduce from 512
  MAX_CROPS = 2     # Reduce from 4
  ```

### Issue 3: Model Loading Fails

**Problem:** Model won't download or load
**Solution:**
- Check internet connection
- Try downloading manually:
  ```python
  from transformers import AutoTokenizer, AutoModel
  tokenizer = AutoTokenizer.from_pretrained('deepseek-ai/DeepSeek-OCR', trust_remote_code=True)
  ```

### Issue 4: Very Slow Performance

**Problem:** Inference is extremely slow
**Solution:**
- This is expected on CPU
- Use smaller images for testing
- Consider using Google Colab CPU runtime for testing

## 📈 Expected Performance Metrics

### CPU Performance (Approximate):

| Image Size | Processing Time | Memory Usage |
|------------|----------------|--------------|
| 512x512    | 30-60 seconds  | 4-6 GB RAM   |
| 640x640    | 60-120 seconds | 6-8 GB RAM   |
| 1024x1024  | 120-300 seconds| 8-12 GB RAM  |

### Quality Comparison:

- **CPU vs GPU**: Same output quality
- **Speed**: CPU is 10-50x slower
- **Memory**: CPU uses more RAM, GPU uses VRAM

## ✅ Success Criteria

Your CPU setup is working correctly if:

1. ✅ All validation tests pass
2. ✅ Model loads without errors
3. ✅ Images are processed successfully
4. ✅ OCR output is generated
5. ✅ Results are saved to output directory

## 🎯 Next Steps After Testing

Once testing is successful:

1. **Production Setup**: Configure for your specific use case
2. **Batch Processing**: Set up batch processing for multiple images
3. **API Integration**: Integrate with your application
4. **Performance Optimization**: Fine-tune settings for your hardware

## 📞 Getting Help

If you encounter issues:

1. Check the troubleshooting section above
2. Run the validation script to identify specific problems
3. Check system resources (RAM, disk space)
4. Verify all dependencies are installed correctly

## 🏆 Testing Checklist

- [ ] Dependencies installed
- [ ] Validation script passes
- [ ] Test images created
- [ ] Quick test passes
- [ ] Paths configured
- [ ] Full inference test runs
- [ ] Results generated successfully
- [ ] Performance acceptable for your use case

---

**Note:** CPU inference is significantly slower than GPU. For production use or frequent processing, consider using GPU if available.
