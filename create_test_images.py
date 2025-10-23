#!/usr/bin/env python3
"""
Create sample test images for DeepSeek-OCR testing
"""

import os
from PIL import Image, ImageDraw, ImageFont
import numpy as np

def create_test_images():
    """Create various test images for OCR testing"""
    
    # Create test directory
    test_dir = "test_images"
    os.makedirs(test_dir, exist_ok=True)
    
    print("🖼️  Creating test images...")
    
    # 1. Simple text image
    create_text_image(test_dir)
    
    # 2. Document-like image
    create_document_image(test_dir)
    
    # 3. Mixed content image
    create_mixed_content_image(test_dir)
    
    # 4. Small image for CPU testing
    create_small_image(test_dir)
    
    print(f"✅ Test images created in '{test_dir}' directory")

def create_text_image(test_dir):
    """Create a simple text image"""
    img = Image.new('RGB', (800, 400), color='white')
    draw = ImageDraw.Draw(img)
    
    try:
        # Try to use a larger font
        font = ImageFont.truetype("arial.ttf", 24)
    except:
        font = ImageFont.load_default()
    
    text_lines = [
        "DeepSeek-OCR Test Document",
        "This is a test image for OCR testing.",
        "It contains multiple lines of text.",
        "Testing CPU inference capabilities.",
        "1234567890 - Numbers test",
        "Special chars: !@#$%^&*()"
    ]
    
    y_offset = 50
    for line in text_lines:
        draw.text((50, y_offset), line, fill='black', font=font)
        y_offset += 40
    
    img.save(f"{test_dir}/simple_text.png")
    print("   ✅ Created simple_text.png")

def create_document_image(test_dir):
    """Create a document-like image with structure"""
    img = Image.new('RGB', (1000, 1200), color='white')
    draw = ImageDraw.Draw(img)
    
    try:
        title_font = ImageFont.truetype("arial.ttf", 32)
        body_font = ImageFont.truetype("arial.ttf", 18)
    except:
        title_font = ImageFont.load_default()
        body_font = ImageFont.load_default()
    
    # Title
    draw.text((50, 50), "Sample Document", fill='black', font=title_font)
    
    # Subtitle
    draw.text((50, 100), "Testing DeepSeek-OCR CPU Implementation", fill='gray', font=body_font)
    
    # Content
    content = [
        "This is a sample document created for testing purposes.",
        "It simulates a real document with multiple paragraphs.",
        "",
        "Features being tested:",
        "• Text recognition",
        "• Layout understanding", 
        "• CPU performance",
        "• Output quality",
        "",
        "The model should be able to extract this text",
        "and convert it to markdown format.",
        "",
        "Contact: test@example.com",
        "Date: 2024-01-01"
    ]
    
    y_offset = 150
    for line in content:
        draw.text((50, y_offset), line, fill='black', font=body_font)
        y_offset += 25
    
    # Add some lines/boxes
    draw.rectangle([40, 40, 960, 1160], outline='black', width=2)
    draw.line([(50, 130), (950, 130)], fill='gray', width=1)
    
    img.save(f"{test_dir}/document.png")
    print("   ✅ Created document.png")

def create_mixed_content_image(test_dir):
    """Create an image with mixed content (text, shapes, etc.)"""
    img = Image.new('RGB', (800, 600), color='white')
    draw = ImageDraw.Draw(img)
    
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()
    
    # Text content
    draw.text((50, 50), "Mixed Content Test", fill='black', font=font)
    draw.text((50, 80), "This image contains text and shapes", fill='black', font=font)
    
    # Draw some shapes
    draw.rectangle([100, 150, 200, 250], outline='blue', width=3)
    draw.ellipse([300, 150, 400, 250], outline='red', width=3)
    draw.polygon([(500, 150), (550, 200), (500, 250), (450, 200)], outline='green', width=3)
    
    # More text
    draw.text((50, 300), "Shapes above should be recognized", fill='black', font=font)
    draw.text((50, 330), "as geometric elements in the image", fill='black', font=font)
    
    # Table-like structure
    draw.text((50, 400), "Table Test:", fill='black', font=font)
    draw.line([(50, 430), (750, 430)], fill='black', width=1)
    draw.line([(50, 460), (750, 460)], fill='black', width=1)
    draw.line([(50, 490), (750, 490)], fill='black', width=1)
    
    draw.text((60, 435), "Item 1", fill='black', font=font)
    draw.text((200, 435), "Value 1", fill='black', font=font)
    draw.text((60, 465), "Item 2", fill='black', font=font)
    draw.text((200, 465), "Value 2", fill='black', font=font)
    
    img.save(f"{test_dir}/mixed_content.png")
    print("   ✅ Created mixed_content.png")

def create_small_image(test_dir):
    """Create a small image for CPU performance testing"""
    img = Image.new('RGB', (400, 300), color='white')
    draw = ImageDraw.Draw(img)
    
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except:
        font = ImageFont.load_default()
    
    draw.text((20, 20), "Small Image Test", fill='black', font=font)
    draw.text((20, 50), "Optimized for CPU", fill='black', font=font)
    draw.text((20, 80), "Fast processing", fill='black', font=font)
    
    img.save(f"{test_dir}/small_image.png")
    print("   ✅ Created small_image.png")

if __name__ == "__main__":
    create_test_images()
