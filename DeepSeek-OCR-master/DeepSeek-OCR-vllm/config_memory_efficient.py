# Memory-efficient CPU configuration for DeepSeek-OCR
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

PROMPT = '<image>\nFree OCR.'

from transformers import AutoTokenizer
TOKENIZER = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
