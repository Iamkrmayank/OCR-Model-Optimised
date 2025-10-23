from transformers import AutoModel, AutoTokenizer
import torch
import os

# CPU configuration
os.environ["CUDA_VISIBLE_DEVICES"] = ''  # Disable CUDA
USE_CPU = True

model_name = 'deepseek-ai/DeepSeek-OCR'

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

print("Loading model...")
# Load model for CPU inference
model = AutoModel.from_pretrained(
    model_name, 
    _attn_implementation='eager',  # Use eager attention for CPU
    trust_remote_code=True, 
    use_safetensors=True,
    torch_dtype=torch.float32  # Use float32 for CPU
)

# Move to CPU and set to evaluation mode
model = model.eval().cpu()

print("Model loaded successfully on CPU!")

# prompt = "<image>\nFree OCR. "
prompt = "<image>\n<|grounding|>Convert the document to markdown. "
image_file = 'your_image.jpg'
output_path = 'your/output/dir'

# CPU-optimized inference parameters
# Tiny: base_size = 512, image_size = 512, crop_mode = False
# Small: base_size = 640, image_size = 640, crop_mode = False
# Base: base_size = 1024, image_size = 1024, crop_mode = False
# Large: base_size = 1280, image_size = 1280, crop_mode = False

# Gundam: base_size = 1024, image_size = 640, crop_mode = True

# Use smaller sizes for CPU performance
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
