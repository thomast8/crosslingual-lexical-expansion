from pathlib import Path

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parent.parent

# Input and output directories
INPUT_DIRECTORY = BASE_DIR / "results" / "expansion"
OUTPUT_DIRECTORY = BASE_DIR / "results" / "evaluation"

# Supported languages
SUPPORTED_LANGUAGES = ["en", "fr", "de", "it"]

# GPT Model Configuration
GPT_MODEL = "gpt-4o-mini"

# Batch size for GPT requests (optional, adjust based on API limits)
BATCH_SIZE = 10

# Environment Variables File
ENV_FILE = BASE_DIR / ".env"
