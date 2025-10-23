#!/usr/bin/env python3
"""
Memory-Optimized CPU Test Script for DeepSeek-OCR (Fixed Encoding)
This script addresses memory issues and provides optimized testing.
"""

import os
import sys
import torch
import warnings
warnings.filterwarnings("ignore")

def check_system_memory():
    """Check available system memory"""
    print("Checking system memory...")
    
    try:
        import psutil
        
        # Get memory info
        memory = psutil.virtual_memory()
        total_gb = memory.total / (1024**3)
        available_gb = memory.available / (1024**3)
        used_gb = memory.used / (1024**3)
        
        print(f"   Total RAM: {total_gb:.1f} GB")
        print(f"   Available RAM: {available_gb:.1f} GB")
        print(f"   Used RAM: {used_gb:.1f} GB")
        print(f"   Memory usage: {memory.percent:.1f}%")
        
        # Check if we have enough memory
        if available_gb < 6:
            print("   WARNING: Very low RAM available")
            print("   Consider closing other applications")
            return False
        elif available_gb < 8:
            print("   WARNING: Low RAM available")
            print("   Model loading might be slow")
            return True
        else:
            print("   Sufficient RAM available")
            return True
            
    except ImportError:
        print("   psutil not available - cannot check memory")
        return True

def optimize_memory_settings():
    """Set memory-optimized environment variables"""
    print("\nOptimizing memory settings...")
    
    # Disable CUDA
    os.environ["CUDA_VISIBLE_DEVICES"] = ''
    
    # Optimize PyTorch memory usage
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
    
    # Set memory-efficient settings
    os.environ["OMP_NUM_THREADS"] = "2"  # Limit CPU threads
    os.environ["MKL_NUM_THREADS"] = "2"
    
    print("   Memory optimization settings applied")

def create_ultra_low_memory_config():
    """Create ultra-low memory configuration"""
    print("\nCreating ultra-low memory configuration...")
    
    config_content = '''# Ultra-low memory CPU configuration for DeepSeek-OCR
BASE_SIZE = 384  # Very small for low memory
IMAGE_SIZE = 256  # Very small for low memory
CROP_MODE = True
MIN_CROPS = 1
MAX_CROPS = 1  # Minimal cropping
MAX_CONCURRENCY = 1
NUM_WORKERS = 1  # Single worker
PRINT_NUM_VIS_TOKENS = False
SKIP_REPEAT = True
MODEL_PATH = 'deepseek-ai/DeepSeek-OCR'

# Memory optimization
DEVICE = 'cpu'
USE_CPU = True
ULTRA_LOW_MEMORY_MODE = True

INPUT_PATH = 'test_images/simple_text.png'
OUTPUT_PATH = 'test_output'

PROMPT = '<image>\\nFree OCR.'

from transformers import AutoTokenizer
TOKENIZER = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
'''
    
    try:
        with open('DeepSeek-OCR-master/DeepSeek-OCR-vllm/config_ultra_low_memory.py', 'w', encoding='utf-8') as f:
            f.write(config_content)
        print("   Ultra-low memory config created: config_ultra_low_memory.py")
    except Exception as e:
        print(f"   Error creating config: {e}")

def create_simple_test_script():
    """Create a simple test script without Unicode characters"""
    print("\nCreating simple test script...")
    
    script_content = '''#!/usr/bin/env python3
"""
Simple CPU Test Script for Low-Memory Systems
"""

import os
import torch
import gc
from PIL import Image

# Memory optimization
os.environ["CUDA_VISIBLE_DEVICES"] = ''
torch.set_num_threads(2)  # Limit CPU threads

def simple_test():
    """Run a simple test with minimal memory usage"""
    
    print("Starting simple CPU test...")
    
    try:
        # Test 1: Check PyTorch
        print("1. Testing PyTorch CPU...")
        if torch.cuda.is_available():
            print("   WARNING: CUDA available - make sure you are using CPU PyTorch")
        else:
            print("   PyTorch CPU mode confirmed")
        
        # Test 2: Check basic imports
        print("2. Testing imports...")
        from transformers import AutoTokenizer
        print("   Transformers imported successfully")
        
        # Test 3: Load tokenizer only (not the full model)
        print("3. Testing tokenizer loading...")
        tokenizer = AutoTokenizer.from_pretrained('deepseek-ai/DeepSeek-OCR', trust_remote_code=True)
        print("   Tokenizer loaded successfully")
        
        # Test 4: Test tokenization
        test_text = "<image>\\nFree OCR test."
        tokens = tokenizer.encode(test_text)
        print(f"   Tokenization test: {len(tokens)} tokens")
        
        # Test 5: Create test image
        print("4. Testing image creation...")
        img = Image.new('RGB', (256, 256), color='white')
        os.makedirs("test_output", exist_ok=True)
        img.save("test_output/test_image.png")
        print("   Test image created: test_output/test_image.png")
        
        print("\\nAll basic tests passed!")
        print("\\nNote: Full model loading requires more memory.")
        print("Consider using Google Colab or increasing system memory.")
        
        return True
        
    except Exception as e:
        print(f"Test failed: {e}")
        return False

if __name__ == "__main__":
    success = simple_test()
    if success:
        print("\\nBasic setup is working!")
    else:
        print("\\nSome issues detected. Check the errors above.")
'''
    
    try:
        with open('simple_cpu_test.py', 'w', encoding='utf-8') as f:
            f.write(script_content)
        print("   Simple test script created: simple_cpu_test.py")
    except Exception as e:
        print(f"   Error creating script: {e}")

def test_basic_functionality():
    """Test basic functionality without loading the full model"""
    print("\nTesting basic functionality...")
    
    try:
        # Test PyTorch
        test_tensor = torch.randn(2, 3).cpu()
        print("   PyTorch CPU tensor creation: OK")
        
        # Test imports
        from transformers import AutoTokenizer
        print("   Transformers import: OK")
        
        # Test tokenizer loading
        tokenizer = AutoTokenizer.from_pretrained('deepseek-ai/DeepSeek-OCR', trust_remote_code=True)
        print("   Tokenizer loading: OK")
        
        # Test tokenization
        tokens = tokenizer.encode("<image>\\nTest.")
        print(f"   Tokenization test: {len(tokens)} tokens")
        
        return True
        
    except Exception as e:
        print(f"   Basic functionality test failed: {e}")
        return False

def main():
    """Run memory-optimized tests"""
    print("DeepSeek-OCR Memory-Optimized CPU Test")
    print("=" * 50)
    
    # Check system memory
    memory_ok = check_system_memory()
    
    # Optimize memory settings
    optimize_memory_settings()
    
    # Create memory-efficient files
    create_ultra_low_memory_config()
    create_simple_test_script()
    
    # Test basic functionality
    basic_ok = test_basic_functionality()
    
    print("\n" + "=" * 50)
    
    if basic_ok:
        print("Basic setup is working!")
        print("\nNext steps:")
        print("1. Run simple test: python simple_cpu_test.py")
        print("2. For full model testing, consider:")
        print("   - Increasing virtual memory to 16GB+")
        print("   - Using Google Colab CPU runtime")
        print("   - Using a system with more RAM")
    else:
        print("Some issues detected.")
        print("\nSolutions:")
        print("1. Install CPU PyTorch: pip install torch==2.6.0+cpu")
        print("2. Install dependencies: pip install -r requirements_cpu.txt")
        print("3. Check internet connection for model downloading")

if __name__ == "__main__":
    main()
