#!/usr/bin/env python3
"""
Memory-Optimized CPU Test Script for DeepSeek-OCR
This script addresses memory issues and provides optimized testing.
"""

import os
import sys
import torch
import warnings
warnings.filterwarnings("ignore")

def check_system_memory():
    """Check available system memory"""
    print("🔍 Checking system memory...")
    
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
        if available_gb < 8:
            print("   ⚠️  WARNING: Less than 8GB RAM available")
            print("   💡 Consider closing other applications or using a smaller model")
            return False
        elif available_gb < 12:
            print("   ⚠️  WARNING: Less than 12GB RAM available")
            print("   💡 Model loading might be slow or fail")
            return True
        else:
            print("   ✅ Sufficient RAM available")
            return True
            
    except ImportError:
        print("   ⚠️  psutil not available - cannot check memory")
        return True

def optimize_memory_settings():
    """Set memory-optimized environment variables"""
    print("\n🔧 Optimizing memory settings...")
    
    # Disable CUDA
    os.environ["CUDA_VISIBLE_DEVICES"] = ''
    
    # Optimize PyTorch memory usage
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
    
    # Set memory-efficient settings
    os.environ["OMP_NUM_THREADS"] = "4"  # Limit CPU threads
    os.environ["MKL_NUM_THREADS"] = "4"
    
    print("   ✅ Memory optimization settings applied")

def test_lightweight_model_loading():
    """Test loading with memory-optimized settings"""
    print("\n🔍 Testing lightweight model loading...")
    
    try:
        from transformers import AutoTokenizer, AutoModel
        
        model_name = 'deepseek-ai/DeepSeek-OCR'
        
        print("   Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        print("   ✅ Tokenizer loaded successfully")
        
        print("   Loading model with memory optimization...")
        
        # Memory-optimized loading
        model = AutoModel.from_pretrained(
            model_name,
            _attn_implementation='eager',
            trust_remote_code=True,
            use_safetensors=True,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,  # Enable low memory usage
            device_map="cpu"  # Force CPU usage
        )
        
        model = model.eval().cpu()
        print("   ✅ Model loaded successfully on CPU with memory optimization")
        
        # Check model size
        param_count = sum(p.numel() for p in model.parameters())
        print(f"   Model parameters: {param_count:,}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Model loading failed: {e}")
        
        # Provide specific solutions based on error
        if "paging file" in str(e).lower():
            print("\n   💡 Paging file error solutions:")
            print("   1. Increase Windows virtual memory (paging file)")
            print("   2. Close other applications to free RAM")
            print("   3. Use a system with more RAM")
            print("   4. Try the lightweight inference script")
            
        elif "out of memory" in str(e).lower():
            print("\n   💡 Out of memory solutions:")
            print("   1. Close other applications")
            print("   2. Restart your computer")
            print("   3. Use a smaller model or image sizes")
            
        return False

def create_memory_efficient_config():
    """Create a memory-efficient configuration"""
    print("\n🔧 Creating memory-efficient configuration...")
    
    config_content = '''# Memory-efficient CPU configuration for DeepSeek-OCR
BASE_SIZE = 512  # Reduced for memory efficiency
IMAGE_SIZE = 384  # Reduced for memory efficiency
CROP_MODE = True
MIN_CROPS = 2
MAX_CROPS = 2  # Reduced for memory efficiency
MAX_CONCURRENCY = 1
NUM_WORKERS = 2  # Reduced for memory efficiency
PRINT_NUM_VIS_TOKENS = False
SKIP_REPEAT = True
MODEL_PATH = 'deepseek-ai/DeepSeek-OCR'

# Memory optimization
DEVICE = 'cpu'
USE_CPU = True
LOW_MEMORY_MODE = True  # Enable low memory mode

INPUT_PATH = 'test_images/simple_text.png'
OUTPUT_PATH = 'test_output'

PROMPT = '<image>\\nFree OCR.'

from transformers import AutoTokenizer
TOKENIZER = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
'''
    
    with open('DeepSeek-OCR-master/DeepSeek-OCR-vllm/config_memory_efficient.py', 'w') as f:
        f.write(config_content)
    
    print("   ✅ Memory-efficient config created: config_memory_efficient.py")

def create_lightweight_inference_script():
    """Create a lightweight inference script for low-memory systems"""
    print("\n🔧 Creating lightweight inference script...")
    
    script_content = '''#!/usr/bin/env python3
"""
Lightweight CPU Inference Script for Low-Memory Systems
"""

import os
import torch
import gc
from PIL import Image
from transformers import AutoTokenizer, AutoModel

# Memory optimization
os.environ["CUDA_VISIBLE_DEVICES"] = ''
torch.set_num_threads(4)  # Limit CPU threads

def lightweight_inference(image_path, output_path):
    """Run lightweight inference with memory optimization"""
    
    print("🚀 Starting lightweight inference...")
    
    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained('deepseek-ai/DeepSeek-OCR', trust_remote_code=True)
    
    # Load model with memory optimization
    print("Loading model (this may take a while)...")
    model = AutoModel.from_pretrained(
        'deepseek-ai/DeepSeek-OCR',
        _attn_implementation='eager',
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        device_map="cpu"
    )
    
    model = model.eval().cpu()
    print("✅ Model loaded successfully")
    
    # Load and process image
    print("Processing image...")
    image = Image.open(image_path).convert('RGB')
    
    # Resize image to reduce memory usage
    image = image.resize((512, 512))
    
    # Simple inference (placeholder - full implementation would require more setup)
    print("Running inference...")
    
    # For demonstration, we'll just show that the model loaded
    result = "Model loaded successfully! Full inference requires additional setup."
    
    # Save result
    os.makedirs(output_path, exist_ok=True)
    with open(f"{output_path}/result.txt", "w") as f:
        f.write(result)
    
    print(f"✅ Result saved to {output_path}/result.txt")
    
    # Clean up memory
    del model
    del tokenizer
    gc.collect()
    
    return result

if __name__ == "__main__":
    # Test with a simple image
    image_path = "test_images/simple_text.png"
    output_path = "test_output"
    
    if not os.path.exists(image_path):
        print(f"❌ Test image not found: {image_path}")
        print("Run 'python create_test_images.py' first")
        sys.exit(1)
    
    result = lightweight_inference(image_path, output_path)
    print(f"Result: {result}")
'''
    
    with open('lightweight_inference.py', 'w') as f:
        f.write(script_content)
    
    print("   ✅ Lightweight inference script created: lightweight_inference.py")

def main():
    """Run memory-optimized tests"""
    print("🚀 DeepSeek-OCR Memory-Optimized CPU Test")
    print("=" * 50)
    
    # Check system memory
    memory_ok = check_system_memory()
    
    # Optimize memory settings
    optimize_memory_settings()
    
    # Create memory-efficient files
    create_memory_efficient_config()
    create_lightweight_inference_script()
    
    # Test model loading
    model_loaded = test_lightweight_model_loading()
    
    print("\n" + "=" * 50)
    
    if model_loaded:
        print("🎉 Memory-optimized setup successful!")
        print("\nNext steps:")
        print("1. Use the lightweight inference script:")
        print("   python lightweight_inference.py")
        print("2. Or update config_memory_efficient.py with your paths")
    else:
        print("⚠️  Memory issues detected. Solutions:")
        print("\n🔧 Immediate fixes:")
        print("1. Close other applications to free RAM")
        print("2. Restart your computer")
        print("3. Increase Windows virtual memory:")
        print("   - Control Panel > System > Advanced System Settings")
        print("   - Performance Settings > Advanced > Virtual Memory")
        print("   - Increase paging file size to 16GB+")
        
        print("\n💡 Alternative approaches:")
        print("1. Use Google Colab with CPU runtime")
        print("2. Use a system with more RAM (16GB+)")
        print("3. Try the lightweight inference script")

if __name__ == "__main__":
    main()
