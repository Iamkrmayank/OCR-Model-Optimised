import asyncio
import re
import os
import torch

# CPU configuration
os.environ["CUDA_VISIBLE_DEVICES"] = ''  # Disable CUDA
USE_CPU = True

# Disable CUDA-specific optimizations
os.environ['VLLM_USE_V1'] = '0'

# Note: vLLM doesn't support CPU, so we'll use a simplified CPU-only approach
from transformers import AutoModel, AutoTokenizer
from PIL import Image, ImageDraw, ImageFont, ImageOps
import numpy as np
from tqdm import tqdm
from process.image_process import DeepseekOCRProcessor
from config_cpu import MODEL_PATH, INPUT_PATH, OUTPUT_PATH, PROMPT, CROP_MODE, DEVICE

print("Loading model for CPU inference...")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

# Load model for CPU
model = AutoModel.from_pretrained(
    MODEL_PATH,
    _attn_implementation='eager',  # Use eager attention for CPU
    trust_remote_code=True,
    use_safetensors=True,
    torch_dtype=torch.float32  # Use float32 for CPU
)

model = model.eval().cpu()
print("Model loaded successfully on CPU!")

def load_image(image_path):
    try:
        image = Image.open(image_path)
        corrected_image = ImageOps.exif_transpose(image)
        return corrected_image
    except Exception as e:
        print(f"error: {e}")
        try:
            return Image.open(image_path)
        except:
            return None

def re_match(text):
    pattern = r'(<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>)'
    matches = re.findall(pattern, text, re.DOTALL)

    mathes_image = []
    mathes_other = []
    for a_match in matches:
        if '<|ref|>image<|/ref|>' in a_match[0]:
            mathes_image.append(a_match[0])
        else:
            mathes_other.append(a_match[0])
    return matches, mathes_image, mathes_other

def extract_coordinates_and_label(ref_text, image_width, image_height):
    try:
        label_type = ref_text[1]
        cor_list = eval(ref_text[2])
    except Exception as e:
        print(e)
        return None
    return (label_type, cor_list)

def draw_bounding_boxes(image, refs):
    image_width, image_height = image.size
    img_draw = image.copy()
    draw = ImageDraw.Draw(img_draw)

    overlay = Image.new('RGBA', img_draw.size, (0, 0, 0, 0))
    draw2 = ImageDraw.Draw(overlay)
    
    font = ImageFont.load_default()
    img_idx = 0
    
    for i, ref in enumerate(refs):
        try:
            result = extract_coordinates_and_label(ref, image_width, image_height)
            if result:
                label_type, points_list = result
                
                color = (np.random.randint(0, 200), np.random.randint(0, 200), np.random.randint(0, 255))
                color_a = color + (20, )
                
                for points in points_list:
                    x1, y1, x2, y2 = points
                    x1 = int(x1 / 999 * image_width)
                    y1 = int(y1 / 999 * image_height)
                    x2 = int(x2 / 999 * image_width)
                    y2 = int(y2 / 999 * image_height)

                    if label_type == 'image':
                        try:
                            cropped = image.crop((x1, y1, x2, y2))
                            cropped.save(f"{OUTPUT_PATH}/images/{img_idx}.jpg")
                        except Exception as e:
                            print(e)
                            pass
                        img_idx += 1
                        
                    try:
                        if label_type == 'title':
                            draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
                            draw2.rectangle([x1, y1, x2, y2], fill=color_a, outline=(0, 0, 0, 0), width=1)
                        else:
                            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                            draw2.rectangle([x1, y1, x2, y2], fill=color_a, outline=(0, 0, 0, 0), width=1)

                        text_x = x1
                        text_y = max(0, y1 - 15)
                            
                        text_bbox = draw.textbbox((0, 0), label_type, font=font)
                        text_width = text_bbox[2] - text_bbox[0]
                        text_height = text_bbox[3] - text_bbox[1]
                        draw.rectangle([text_x, text_y, text_x + text_width, text_y + text_height], 
                                    fill=(255, 255, 255, 30))
                        
                        draw.text((text_x, text_y), label_type, font=font, fill=color)
                    except:
                        pass
        except:
            continue
    img_draw.paste(overlay, (0, 0), overlay)
    return img_draw

def process_image_with_refs(image, ref_texts):
    result_image = draw_bounding_boxes(image, ref_texts)
    return result_image

def cpu_inference(image, prompt):
    """CPU-only inference using transformers"""
    print("Running CPU inference...")
    
    # Process image
    processor = DeepseekOCRProcessor()
    image_features = processor.tokenize_with_images(
        images=[image], 
        bos=True, 
        eos=True, 
        cropping=CROP_MODE
    )
    
    # Generate text (simplified for CPU)
    # Note: This is a simplified version - full implementation would require
    # adapting the model's inference method for CPU
    print("Note: CPU inference is simplified. For full functionality, consider using GPU.")
    
    # For demonstration, return a placeholder
    return "CPU inference placeholder - model loaded successfully!"

if __name__ == "__main__":
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    os.makedirs(f'{OUTPUT_PATH}/images', exist_ok=True)

    image = load_image(INPUT_PATH).convert('RGB')
    
    if '<image>' in PROMPT:
        image_features = DeepseekOCRProcessor().tokenize_with_images(
            images=[image], 
            bos=True, 
            eos=True, 
            cropping=CROP_MODE
        )
    else:
        image_features = ''

    prompt = PROMPT
    result_out = cpu_inference(image_features, prompt)
    
    print("CPU inference completed!")
    print(f"Result: {result_out}")
