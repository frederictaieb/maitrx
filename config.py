import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

AI_MODELS_DIR = DATA_DIR / "ai_models"


# ==================================================
# OLLAMA
# ==================================================

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://127.0.0.1:11434",
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen3:8b",
)


# ==================================================
# QWEN TTS
# ==================================================

QWEN_MODEL_PATH = Path(
    os.getenv(
        "QWEN_MODEL_PATH",
        str(AI_MODELS_DIR / "Qwen3-TTS-12Hz-1.7B-Base"),
    )
)

# ==================================================
# WHISPER STT
# ==================================================

WHISPER_MODEL_NAME = os.getenv(
    "WHISPER_MODEL_NAME",
    "small",
)

WHISPER_MODELS_DIR = AI_MODELS_DIR / "whisper"

# ==================================================
# INSIGHTFACE
# ==================================================

INSIGHTFACE_MODELS_DIR = AI_MODELS_DIR / "insightface"

INSIGHTFACE_SWAPPER_MODEL_PATH = (
    INSIGHTFACE_MODELS_DIR / "inswapper_128.onnx"
)

# ==================================================
# MODEL MEMORY MANAGEMENT
# ==================================================

MODEL_IDLE_TIMEOUTS = {
    "llm": 300,
    "tts": 300,
    "stt": 300,
    "faceswap": 300,
}

MODEL_MONITOR_INTERVAL = 10

# ==================================================
# DYNAMIC MEMORY MANAGEMENT
# ==================================================

MEMORY_MANAGEMENT_ENABLED = True

MEMORY_STRICT_MODE = False

MIN_FREE_RAM_MB = 1024

MIN_FREE_VRAM_MB = 1024

MODEL_MEMORY_REQUIREMENTS_MB = {
    "llm": 5120,
    "tts": 5120,
    "stt": 1024,
    "faceswap": 2048,
}

MODEL_WORKING_MEMORY_MB = {
    "llm": 512,
    "tts": 1024,
    "stt": 256,
    "faceswap": 512,
}