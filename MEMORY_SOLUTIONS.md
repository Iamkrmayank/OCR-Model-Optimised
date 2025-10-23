# 🔧 Memory Issue Solutions for DeepSeek-OCR CPU Setup

Based on your test results, you're encountering a **"paging file is too small"** error. This is a common Windows memory issue when trying to load large models. Here are the solutions:

## 🚨 **Immediate Solutions**

### **Solution 1: Increase Windows Virtual Memory (Recommended)**

1. **Open System Properties:**
   - Press `Win + R`, type `sysdm.cpl`, press Enter
   - Or: Control Panel → System → Advanced System Settings

2. **Access Virtual Memory Settings:**
   - Click "Settings" under Performance
   - Go to "Advanced" tab
   - Click "Change" under Virtual Memory

3. **Increase Paging File:**
   - Uncheck "Automatically manage paging file size"
   - Select your main drive (usually C:)
   - Choose "Custom size"
   - Set Initial size: `16384` MB (16GB)
   - Set Maximum size: `32768` MB (32GB)
   - Click "Set" then "OK"

4. **Restart your computer**

### **Solution 2: Free Up RAM**

```bash
# Close unnecessary applications
# Check what's using memory:
tasklist /fi "memusage gt 100000000"  # Processes using >100MB
```

### **Solution 3: Use Memory-Optimized Script**

```bash
# Run the memory-optimized test
python memory_optimized_test.py
```

## 🔧 **Alternative Approaches**

### **Option 1: Lightweight Inference**

I've created a lightweight script that uses less memory:

```bash
# First create test images
python create_test_images.py

# Then run lightweight inference
python lightweight_inference.py
```

### **Option 2: Google Colab CPU Runtime**

If your system has limited RAM, use Google Colab:

1. Go to [Google Colab](https://colab.research.google.com/)
2. Create a new notebook
3. Set runtime to CPU: Runtime → Change runtime type → CPU
4. Install dependencies:
   ```python
   !pip install torch==2.6.0+cpu torchvision==0.21.0+cpu torchaudio==2.6.0+cpu --index-url https://download.pytorch.org/whl/cpu
   !pip install transformers tokenizers Pillow numpy einops easydict addict
   ```

### **Option 3: Reduce Model Memory Usage**

Edit `config_memory_efficient.py` (created by the memory test):

```python
# Ultra-low memory settings
BASE_SIZE = 384      # Very small
IMAGE_SIZE = 256     # Very small  
MAX_CROPS = 1        # Minimal cropping
NUM_WORKERS = 1      # Single worker
```

## 📊 **Memory Requirements**

| System RAM | Recommended Settings | Expected Performance |
|------------|----------------------|---------------------|
| 8GB        | Ultra-low memory mode | Very slow, may fail |
| 16GB       | Low memory mode | Slow but functional |
| 32GB+      | Standard CPU mode | Good performance |

## 🐛 **Troubleshooting Steps**

### **Step 1: Check Current Memory**
```bash
# Run memory check
python -c "
import psutil
mem = psutil.virtual_memory()
print(f'Total: {mem.total/1024**3:.1f}GB')
print(f'Available: {mem.available/1024**3:.1f}GB')
print(f'Used: {mem.used/1024**3:.1f}GB')
"
```

### **Step 2: Test Memory-Optimized Setup**
```bash
python memory_optimized_test.py
```

### **Step 3: Try Lightweight Inference**
```bash
python lightweight_inference.py
```

## ✅ **Success Indicators**

Your setup is working when you see:
- ✅ Model loads without paging file errors
- ✅ Memory usage stays under 80%
- ✅ Inference completes successfully
- ✅ Results are generated

## 🎯 **Recommended Next Steps**

1. **Increase virtual memory** (most important)
2. **Restart your computer**
3. **Run memory-optimized test**: `python memory_optimized_test.py`
4. **Try lightweight inference**: `python lightweight_inference.py`

## 💡 **Pro Tips**

- **Close browsers** - they use lots of RAM
- **Disable startup programs** - free up memory
- **Use SSD** - faster paging file performance
- **Consider cloud options** - Google Colab, AWS, etc.

The paging file error is fixable! The most effective solution is increasing your Windows virtual memory to 16-32GB.
