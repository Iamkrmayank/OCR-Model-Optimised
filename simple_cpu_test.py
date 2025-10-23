#!/usr/bin/env python3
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
        test_text = "<image>\nFree OCR test."
        tokens = tokenizer.encode(test_text)
        print(f"   Tokenization test: {len(tokens)} tokens")
        
        # Test 5: Create test image
        print("4. Testing image creation...")
        img = Image.new('RGB', (256, 256), color='white')
        os.makedirs("test_output", exist_ok=True)
        img.save("test_output/test_image.png")
        print("   Test image created: test_output/test_image.png")
        
        print("\nAll basic tests passed!")
        print("\nNote: Full model loading requires more memory.")
        print("Consider using Google Colab or increasing system memory.")
        
        return True
        
    except Exception as e:
        print(f"Test failed: {e}")
        return False

if __name__ == "__main__":
    success = simple_test()
    if success:
        print("\nBasic setup is working!")
    else:
        print("\nSome issues detected. Check the errors above.")
