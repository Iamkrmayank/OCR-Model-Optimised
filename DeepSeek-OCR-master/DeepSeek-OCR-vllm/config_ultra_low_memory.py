# Ultra-low memory CPU configuration for DeepSeek-OCR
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

PROMPT = '<image>\nFree OCR.'

from transformers import AutoTokenizer
TOKENIZER = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
