# Low Memory Solutions for DeepSeek-OCR

Based on your system specs (13.7GB total RAM, 5.6GB available), here are the best solutions:

## Your System Analysis
- **Total RAM**: 13.7GB
- **Available RAM**: 5.6GB  
- **Memory Usage**: 58.8%
- **Status**: Low memory system

## Immediate Solutions

### Solution 1: Free Up RAM (Quick Fix)
```bash
# Close unnecessary applications
# Check what's using memory:
tasklist /fi "memusage gt 50000000"  # Processes using >50MB
```

### Solution 2: Increase Virtual Memory (Recommended)
1. **Open System Properties**: `Win + R` → `sysdm.cpl`
2. **Advanced** → **Settings** → **Advanced** → **Virtual Memory** → **Change**
3. **Uncheck** "Automatically manage paging file size"
4. **Set Custom Size**:
   - Initial: `8192` MB (8GB)
   - Maximum: `16384` MB (16GB)
5. **Restart computer**

### Solution 3: Use Simple Test Script
```bash
# Run the fixed simple test
python simple_cpu_test.py
```

## Alternative Approaches

### Option 1: Google Colab (Recommended for Low Memory)
1. Go to [Google Colab](https://colab.research.google.com/)
2. Create new notebook
3. Set runtime to CPU: **Runtime** → **Change runtime type** → **CPU**
4. Install dependencies:
```python
!pip install torch==2.6.0+cpu torchvision==0.21.0+cpu torchaudio==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu
!pip install transformers tokenizers Pillow numpy einops easydict addict
```

### Option 2: Ultra-Low Memory Configuration
Use the ultra-low memory config I created:
```python
# In config_ultra_low_memory.py
BASE_SIZE = 384      # Very small
IMAGE_SIZE = 256     # Very small
MAX_CROPS = 1        # Minimal
NUM_WORKERS = 1      # Single worker
```

## Testing Steps

### Step 1: Run Simple Test
```bash
python simple_cpu_test.py
```

### Step 2: Try Memory-Optimized Test
```bash
python memory_optimized_test_fixed.py
```

### Step 3: Test Basic Functionality
The simple test will verify:
- ✅ PyTorch CPU setup
- ✅ Dependencies installation  
- ✅ Tokenizer loading
- ✅ Image creation
- ✅ Basic functionality

## Expected Results

### Successful Simple Test:
```
Starting simple CPU test...
1. Testing PyTorch CPU...
   PyTorch CPU mode confirmed
2. Testing imports...
   Transformers imported successfully
3. Testing tokenizer loading...
   Tokenizer loaded successfully
   Tokenization test: 6 tokens
4. Testing image creation...
   Test image created: test_output/test_image.png

All basic tests passed!
Basic setup is working!
```

## Memory Requirements

| Available RAM | Recommended Action |
|---------------|-------------------|
| < 6GB | Use Google Colab or increase virtual memory |
| 6-8GB | Increase virtual memory + ultra-low memory mode |
| 8GB+ | Standard CPU mode should work |

## Why Full Model Loading Fails

- **Model Size**: 6.67GB
- **Your Available RAM**: 5.6GB
- **Required**: 8-12GB total memory (RAM + virtual memory)
- **Solution**: Increase virtual memory or use cloud computing

## Quick Fix Commands

```bash
# 1. Free up RAM
taskkill /f /im chrome.exe  # Close Chrome if running
taskkill /f /im firefox.exe  # Close Firefox if running

# 2. Run simple test
python simple_cpu_test.py

# 3. If successful, try memory-optimized test
python memory_optimized_test_fixed.py
```

## Next Steps After Basic Test Passes

1. **Increase virtual memory** (most important)
2. **Restart computer**
3. **Try full model loading**
4. **If still fails, use Google Colab**

The simple test will verify your basic setup works, then you can decide whether to increase virtual memory or use cloud computing for the full model.
