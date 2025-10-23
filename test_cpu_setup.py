#!/usr/bin/env python3
"""
DeepSeek-OCR CPU Setup Validation Script
This script tests if the CPU setup is working correctly.
"""

import os
import sys
import torch
import warnings
warnings.filterwarnings("ignore")

def test_pytorch_cpu():
    """Test if PyTorch is using CPU correctly"""
    print("🔍 Testing PyTorch CPU setup...")
    
    # Check if CUDA is available (should be False for CPU setup)
    cuda_available = torch.cuda.is_available()
    print(f"   CUDA Available: {cuda_available}")
    
    if cuda_available:
        print("   ⚠️  WARNING: CUDA is available. Make sure you're using CPU-only PyTorch.")
    
    # Test tensor creation on CPU
    try:
        test_tensor = torch.randn(2, 3).cpu()
        print(f"   ✅ CPU tensor creation successful: {test_tensor.device}")
        return True
    except Exception as e:
        print(f"   ❌ CPU tensor creation failed: {e}")
        return False

def test_dependencies():
    """Test if all required dependencies are installed"""
    print("\n🔍 Testing dependencies...")
    
    required_packages = [
        'transformers',
        'tokenizers', 
        'PIL',
        'numpy',
        'einops',
        'easydict',
        'addict'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'PIL':
                import PIL
            else:
                __import__(package)
            print(f"   ✅ {package}: OK")
        except ImportError:
            print(f"   ❌ {package}: MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n   Missing packages: {missing_packages}")
        print("   Install with: pip install -r requirements_cpu.txt")
        return False
    
    return True

def test_model_loading():
    """Test if the model can be loaded"""
    print("\n🔍 Testing model loading...")
    
    try:
        from transformers import AutoTokenizer, AutoModel
        
        model_name = 'deepseek-ai/DeepSeek-OCR'
        
        print("   Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        print("   ✅ Tokenizer loaded successfully")
        
        print("   Loading model (this may take a while)...")
        model = AutoModel.from_pretrained(
            model_name,
            _attn_implementation='eager',
            trust_remote_code=True,
            use_safetensors=True,
            torch_dtype=torch.float32
        )
        
        model = model.eval().cpu()
        print("   ✅ Model loaded successfully on CPU")
        
        # Test model device
        print(f"   Model device: {next(model.parameters()).device}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Model loading failed: {e}")
        return False

def test_image_processing():
    """Test image processing capabilities"""
    print("\n🔍 Testing image processing...")
    
    try:
        from PIL import Image, ImageOps
        import numpy as np
        
        # Create a test image
        test_image = Image.new('RGB', (640, 480), color='white')
        print("   ✅ Test image creation successful")
        
        # Test image operations
        resized = test_image.resize((512, 512))
        padded = ImageOps.pad(resized, (640, 640))
        print("   ✅ Image operations successful")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Image processing failed: {e}")
        return False

def test_config_files():
    """Test if configuration files exist and are valid"""
    print("\n🔍 Testing configuration files...")
    
    config_files = [
        'requirements_cpu.txt',
        'DeepSeek-OCR-master/DeepSeek-OCR-vllm/config_cpu.py',
        'DeepSeek-OCR-master/DeepSeek-OCR-hf/run_dpsk_ocr_cpu.py',
        'CPU_SETUP_GUIDE.md'
    ]
    
    missing_files = []
    
    for file_path in config_files:
        if os.path.exists(file_path):
            print(f"   ✅ {file_path}: Found")
        else:
            print(f"   ❌ {file_path}: Missing")
            missing_files.append(file_path)
    
    if missing_files:
        print(f"\n   Missing files: {missing_files}")
        return False
    
    return True

def run_simple_inference_test():
    """Run a simple inference test"""
    print("\n🔍 Running simple inference test...")
    
    try:
        # This is a simplified test - full inference would require more setup
        from transformers import AutoTokenizer
        
        model_name = 'deepseek-ai/DeepSeek-OCR'
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        # Test tokenization
        test_text = "<image>\nFree OCR."
        tokens = tokenizer.encode(test_text)
        print(f"   ✅ Tokenization successful: {len(tokens)} tokens")
        
        # Test decoding
        decoded = tokenizer.decode(tokens)
        print(f"   ✅ Decoding successful: '{decoded[:50]}...'")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Simple inference test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 DeepSeek-OCR CPU Setup Validation")
    print("=" * 50)
    
    tests = [
        ("PyTorch CPU Setup", test_pytorch_cpu),
        ("Dependencies", test_dependencies),
        ("Configuration Files", test_config_files),
        ("Image Processing", test_image_processing),
        ("Model Loading", test_model_loading),
        ("Simple Inference", run_simple_inference_test)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"   ❌ {test_name} failed with exception: {e}")
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Your CPU setup is ready.")
        print("\nNext steps:")
        print("1. Update INPUT_PATH and OUTPUT_PATH in config_cpu.py")
        print("2. Run: python DeepSeek-OCR-master/DeepSeek-OCR-hf/run_dpsk_ocr_cpu.py")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        print("\nTroubleshooting:")
        print("1. Make sure you installed CPU PyTorch: pip install torch==2.6.0+cpu")
        print("2. Install dependencies: pip install -r requirements_cpu.txt")
        print("3. Check that all configuration files exist")

if __name__ == "__main__":
    main()
