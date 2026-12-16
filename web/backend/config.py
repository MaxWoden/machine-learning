"""Local configuration shared by the gateway, workers and launchers."""
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]


def read_dotenv():
    file = ROOT / ".env"
    if not file.is_file():
        return {}
    values = {}
    for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not key.isascii() or not key.isidentifier():
            raise ValueError(f"Некорректная запись в .env, строка {number}.")
        value = value.strip()
        if len(value) >= 2 and value[0] in ('"', "'") and value[-1] == value[0]:
            value = value[1:-1]
        values[key] = value
    return values


DOTENV = read_dotenv()


def setting(name, default):
    return os.getenv(name, DOTENV.get(name, default))


def path(name, default):
    return ROOT / setting(name, str(default))


def url(name, port):
    return setting(name, f"http://127.0.0.1:{port}").rstrip("/")


DB = setting("DATABASE_URL", "dbname=kontur_rag")
OLLAMA = url("OLLAMA_URL", 11434)
WHISPER = url("WHISPER_URL", 9001)
TTS = url("TTS_URL", 9002)
GATEWAY = url("GATEWAY_URL", 8080)
FRONTEND = url("FRONTEND_URL", 5173)

GATEWAY_PYTHON = path("KONTUR_GATEWAY_PYTHON", ".venv/bin/python")
WHISPER_PYTHON = path("WHISPER_PYTHON", ".local/whisper-env/bin/python")
TTS_PYTHON = path("TTS_PYTHON", ".local/speech-env/bin/python")
WAV2LIP_PYTHON = path("WAV2LIP_PYTHON", ".local/wav2lip-env/bin/python")
OLLAMA_BUNDLED = ROOT / ".local/ollama/ollama"
OLLAMA_MODELS = setting("OLLAMA_MODELS", ".local/models" if OLLAMA_BUNDLED.is_file() else "")

PROFILE = setting("KONTUR_PROFILE", "local")
PROFILES = {
    "local": ("qwen2.5:3b", "bge-m3", "8"),
    "cpu": ("qwen2.5:1.5b", "nomic-embed-text", "8"),
    "quality": ("qwen2.5:7b", "bge-m3", "32"),
}
if PROFILE not in PROFILES:
    raise ValueError("KONTUR_PROFILE должен быть local, cpu или quality.")
DEFAULT_CHAT, DEFAULT_EMBED, DEFAULT_TTS_STEPS = PROFILES[PROFILE]

CHAT_MODEL = setting("CHAT_MODEL", DEFAULT_CHAT)
EMBED_MODEL = setting("EMBED_MODEL", DEFAULT_EMBED)
CORPUS = path("RAG_CORPUS", "knowledge/articles.json")
RAG_MODE = setting("RAG_MODE", "chunks")
RAG_CHUNK_WORDS = int(setting("RAG_CHUNK_WORDS", "70"))
RAG_CHUNK_OVERLAP = int(setting("RAG_CHUNK_OVERLAP", "18"))
OLLAMA_KEEP_ALIVE = setting("OLLAMA_KEEP_ALIVE", "30m")
OLLAMA_RETRY_DELAYS = (5, 10)
RAG_CHUNK_LIMIT = int(setting("RAG_CHUNK_LIMIT", "5"))
RAG_CONTEXT_SIZE = int(setting("RAG_CONTEXT_SIZE", "8192"))
RAG_TEMPERATURE = float(setting("RAG_TEMPERATURE", "0.3"))
RAG_CHUNK_MAX_PREDICTIONS = int(setting("RAG_CHUNK_MAX_PREDICTIONS", "128"))
RAG_ARTICLE_MAX_PREDICTIONS = int(setting("RAG_ARTICLE_MAX_PREDICTIONS", "320"))

YOLO_MODEL_PATH = path("YOLO_MODEL_PATH", ".local/vision/yolo11n.onnx")
YOLO_CONFIDENCE = float(setting("YOLO_CONFIDENCE", "0.30"))
YOLO_IOU = float(setting("YOLO_IOU", "0.50"))
YOLO_MAX_DETECTIONS = int(setting("YOLO_MAX_DETECTIONS", "30"))
YOLO_THREADS = int(setting("YOLO_THREADS", "2"))
VISION_CHAT_TEMPERATURE = float(setting("VISION_CHAT_TEMPERATURE", "0"))
VISION_CHAT_MAX_PREDICTIONS = int(setting("VISION_CHAT_MAX_PREDICTIONS", "64"))

ALLOW_MODEL_DOWNLOADS = setting("KONTUR_ALLOW_MODEL_DOWNLOADS", "0") == "1"
SPEECH_MODELS = path("SPEECH_MODEL_DIR", ".local/speech")
WHISPER_MODEL_ID = "whisper-local"
WHISPER_MODEL_PATH = path("WHISPER_MODEL_PATH", SPEECH_MODELS / "whisper")
WHISPER_LANGUAGE = setting("WHISPER_LANGUAGE", "ru")
WHISPER_DEVICE = setting("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = setting("WHISPER_COMPUTE_TYPE", "int8")
WHISPER_THREADS = int(setting("WHISPER_THREADS", "4"))
WHISPER_BEAM_SIZE = int(setting("WHISPER_BEAM_SIZE", "1"))

TTS_MODEL_ID = "f5-tts"
TTS_DEVICE = setting("TTS_DEVICE", "cpu")
TTS_THREADS = int(setting("TTS_THREADS", "4"))
TTS_VOICES_DIR = path("TTS_VOICES_DIR", SPEECH_MODELS / "voices")
TTS_REFERENCE = path("TTS_REFERENCE_PATH", "web/frontend/public/demo-voice.wav")
TTS_CKPT_FILE = path("TTS_CKPT_FILE", SPEECH_MODELS / "f5/model_240000_inference.safetensors")
TTS_VOCAB_FILE = path("TTS_VOCAB_FILE", SPEECH_MODELS / "f5/vocab.txt")
TTS_VOCODER_PATH = path("TTS_VOCODER_PATH", SPEECH_MODELS / "vocos")
TTS_REF_SECONDS = float(setting("TTS_REF_SECONDS", "6"))
if TTS_REF_SECONDS <= 0:
    raise ValueError("TTS_REF_SECONDS должен быть положительным.")
TTS_CHUNK_CHARS = int(setting("TTS_CHUNK_CHARS", "180"))
TTS_NFE_STEP = int(setting("TTS_NFE_STEP", DEFAULT_TTS_STEPS))
TTS_CFG_STRENGTH = float(setting("TTS_CFG_STRENGTH", "2"))
TTS_SPEED = float(setting("TTS_SPEED", "1"))

DATA = path("KONTUR_DATA_DIR", ".local/data")
TEMP = path("KONTUR_TMP_DIR", DATA / "tmp")
AVATAR_DIR = path("AVATAR_DIR", ".local/avatar")
AVATAR_PORTRAIT = AVATAR_DIR / "portrait.jpg"
AVATAR_CLIPS = AVATAR_DIR / "clips"
AVATAR_WORK = TEMP / "avatar"
AVATAR_LEGACY_WORK = AVATAR_DIR / "pending"
WAV2LIP_MODEL_PATH = path("WAV2LIP_MODEL_PATH", AVATAR_DIR / "wav2lip.onnx")
WAV2LIP_THREADS = int(setting("WAV2LIP_THREADS", "3"))
AVATAR_MAX_SECONDS = float(setting("AVATAR_MAX_SECONDS", "6" if PROFILE != "quality" else "15"))
if AVATAR_MAX_SECONDS <= 0:
    raise ValueError("AVATAR_MAX_SECONDS должен быть положительным.")
AVATAR_SYNC_TIMEOUT = float(setting("AVATAR_SYNC_TIMEOUT", "3600"))
TEMP_RETENTION_SECONDS = int(setting("TEMP_RETENTION_SECONDS", "86400"))
TEMP_CLEANUP_INTERVAL_SECONDS = int(setting("TEMP_CLEANUP_INTERVAL_SECONDS", "3600"))

if min(TEMP_RETENTION_SECONDS, TEMP_CLEANUP_INTERVAL_SECONDS) <= 0:
    raise ValueError("Интервал и срок очистки временных файлов должны быть положительными.")


def local_port(address):
    parsed = urlsplit(address)
    if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost")
            or not parsed.port or parsed.path or parsed.query or parsed.fragment or parsed.username is not None):
        raise ValueError("Для локального запуска укажите http://127.0.0.1 и явный порт.")
    return parsed.port


def print_values(values):
    for key, value in values.items():
        if "\n" in str(value) or "\r" in str(value):
            raise ValueError(f"Настройка {key} должна занимать одну строку.")
        print(f"{key}={value}")


if __name__ == "__main__":
    command = sys.argv[1:]
    if command == ["--gateway-url"]:
        print(GATEWAY)
    elif command == ["--speech-files"]:
        print_values({"WHISPER_MODEL_PATH": WHISPER_MODEL_PATH, "TTS_VOCODER_PATH": TTS_VOCODER_PATH,
                      "TTS_CKPT_FILE": TTS_CKPT_FILE, "TTS_VOCAB_FILE": TTS_VOCAB_FILE})
    elif command == ["--launch"]:
        services = {"OLLAMA": OLLAMA, "WHISPER": WHISPER, "TTS": TTS, "GATEWAY": GATEWAY, "FRONTEND": FRONTEND}
        print_values({**{f"{name}_URL": value for name, value in services.items()},
                      **{f"{name}_PORT": local_port(value) for name, value in services.items()},
                      "DATABASE_URL": DB, "GATEWAY_PYTHON": GATEWAY_PYTHON, "WHISPER_PYTHON": WHISPER_PYTHON,
                      "TTS_PYTHON": TTS_PYTHON, "OLLAMA_BUNDLED": OLLAMA_BUNDLED,
                      "ALLOW_MODEL_DOWNLOADS": int(ALLOW_MODEL_DOWNLOADS),
                      "OLLAMA_MODEL_DIR": ROOT / OLLAMA_MODELS if OLLAMA_MODELS else ""})
    else:
        sys.exit("Используйте --launch, --gateway-url или --speech-files.")
