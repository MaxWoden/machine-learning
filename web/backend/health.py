"""Bounded probes for the services used by the local gateway."""
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

import psycopg

from . import config, rag


def fetch(url, timeout=1):
    with build_opener(ProxyHandler({})).open(url, timeout=timeout) as response:
        return json.load(response)


def offline_on_error(probe):
    try:
        return probe()
    except (OSError, ValueError, KeyError, IndexError):
        return False


def ollama_ready():
    models = fetch(config.OLLAMA + "/api/tags")["models"]
    names = {model["name"] for model in models}
    return all(name in names or name + ":latest" in names for name in (config.CHAT_MODEL, config.EMBED_MODEL))


def tts_ready():
    try:
        return fetch(config.TTS + "/health", timeout=1.5)["status"] == "ok"
    except (URLError, TimeoutError) as exc:
        # A local worker which accepts the connection may be busy synthesizing audio.
        return isinstance(getattr(exc, "reason", exc), TimeoutError)


def database():
    try:
        with psycopg.connect(config.DB, connect_timeout=2) as db:
            db.execute("SET LOCAL statement_timeout = '1s'")
            return True, rag.count_index(db)
    except psycopg.Error:
        return False, 0


def status(mushrooms_ready):
    with ThreadPoolExecutor(max_workers=4) as probes:
        ollama = probes.submit(offline_on_error, ollama_ready)
        whisper = probes.submit(offline_on_error,
                                lambda: fetch(config.WHISPER + "/v1/models")["data"][0]["id"] == config.WHISPER_MODEL_ID)
        tts = probes.submit(offline_on_error, tts_ready)
        pg = probes.submit(database)
        db, chunks = pg.result()
    result = {"ollama": ollama.result(), "whisper": whisper.result(),
              "tts": tts.result(), "db": db, "yolo": config.YOLO_MODEL_PATH.is_file(),
              "mushrooms": mushrooms_ready}
    return {**result, "ok": all(result.values()) and chunks > 0, "chunks": chunks,
            "model": config.CHAT_MODEL, "embeddingModel": config.EMBED_MODEL}
