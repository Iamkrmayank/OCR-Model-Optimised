#!/usr/bin/env python3
"""
Quick CPU Test Script for DeepSeek-OCR
This script runs a quick test to verify CPU setup works.
"""

import os
import sys
import time
from PIL import Image

# Disable CUDA
os.environ["CUDA_VISIBLE_DEVICES"] = ''

def quick_cpu_test():
    """Run a quick CPU test"""
    print("🚀 DeepSeek-OCR CPU Quick Test")
    print("=" * 40)
    
    # Test 1: Check PyTorch
    print("1. Testing PyTorch CPU...")
    try:
        import torch
        if torch.cuda.is_available():
            print("   ⚠️  CUDA available - make sure you're using CPU PyTorch")
        else:
            print("   ✅ PyTorch CPU mode confirmed")
        
        # Test tensor creation
        test_tensor = torch.randn(2, 3).cpu()
        print(f"   ✅ Tensor created on: {test_tensor.device}")
    except Exception as e:
        print(f"   ❌ PyTorch test failed: {e}")
        return False
    
    # Test 2: Check dependencies
    print("\n2. Testing dependencies...")
    try:
        from transformers import AutoTokenizer
        print("   ✅ Transformers imported")
        
        import PIL
        print("   ✅ PIL imported")
        
        import numpy as np
        print("   ✅ NumPy imported")
        
    except ImportError as e:
        print(f"   ❌ Dependency import failed: {e}")
        return False
    
    # Test 3: Load tokenizer
    print("\n3. Testing tokenizer loading...")
    try:
        model_name = 'deepseek-ai/DeepSeek-OCR'
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        print("   ✅ Tokenizer loaded successfully")
        
        # Test tokenization
        test_text = "<image>\nFree OCR test."
        tokens = tokenizer.encode(test_text)
        print(f"   ✅ Tokenization test: {len(tokens)} tokens")
        
    except Exception as e:
        print(f"   ❌ Tokenizer test failed: {e}")
        return False
    
    # Test 4: Create test image
    print("\n4. Testing image creation...")
    try:
        # Create a simple test image
        img = Image.new('RGB', (400, 300), color='white')
        from PIL import ImageDraw, ImageFont
        draw = ImageDraw.Draw(img)
        
        try:
            font = ImageFont.truetype("arial.ttf", 20)
        except:
            font = ImageFont.load_default()
        
        draw.text((50, 50), "Test Image", fill='black', font=font)
        draw.text((50, 80), "CPU OCR Test", fill='black', font=font)
        
        # Save test image
        os.makedirs("test_output", exist_ok=True)
        img.save("test_output/test_image.png")
        print("   ✅ Test image created: test_output/test_image.png")
        
    except Exception as e:
        print(f"   ❌ Image creation failed: {e}")
        return False
    
    # Test 5: Model loading (simplified)
    print("\n5. Testing model loading...")
    try:
        from transformers import AutoModel
        
        print("   Loading model (this may take a few minutes)...")
        start_time = time.time()
        
        model = AutoModel.from_pretrained(
            model_name,
            _attn_implementation='eager',
            trust_remote_code=True,
            use_safetensors=True,
            torch_dtype=torch.float32
        )
        
        model = model.eval().cpu()
        load_time = time.time() - start_time
        
        print(f"   ✅ Model loaded successfully in {load_time:.1f} seconds")
        print(f"   ✅ Model device: {next(model.parameters()).device}")
        
    except Exception as e:
        print(f"   ❌ Model loading failed: {e}")
        print("   💡 This might be due to network issues or insufficient memory")
        return False
    
    print("\n" + "=" * 40)
    print("🎉 All tests passed! CPU setup is working correctly.")
    print("\nNext steps:")
    print("1. Update INPUT_PATH in config_cpu.py to point to your test image")
    print("2. Update OUTPUT_PATH in config_cpu.py for results")
    print("3. Run: python DeepSeek-OCR-master/DeepSeek-OCR-hf/run_dpsk_ocr_cpu.py")
    
    return True

if __name__ == "__main__":
    success = quick_cpu_test()
    if not success:
        print("\n❌ Some tests failed. Please check the errors above.")
        print("\nTroubleshooting tips:")
        print("- Make sure you installed CPU PyTorch: pip install torch==2.6.0+cpu")
        print("- Install dependencies: pip install -r requirements_cpu.txt")
        print("- Check your internet connection for model downloading")
        sys.exit(1)
