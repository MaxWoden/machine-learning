"""Local speech recognition on port 9001."""
import os
from contextlib import asynccontextmanager
import logging
from threading import Lock

import av
import numpy as np
from fastapi import FastAPI, Form, HTTPException, Response, UploadFile
from faster_whisper import WhisperModel

from web.backend import config

from .settings import model_list

MODEL = config.WHISPER_MODEL_ID
DEFAULT_LANGUAGE = config.WHISPER_LANGUAGE
DECODE_LIMIT = 120 * 16000
inference = Lock()
logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app):
    path = config.WHISPER_MODEL_PATH
    if not (path / "model.bin").is_file():
        if not config.ALLOW_MODEL_DOWNLOADS:
            raise FileNotFoundError(f"Веса Whisper не найдены в {path}. Выполните bash web/speech/download.sh.")
        from huggingface_hub import snapshot_download
        logger.info("Загружаю веса Whisper в %s", path)
        snapshot_download("Systran/faster-whisper-base", local_dir=path)
    app.state.model = WhisperModel(
        str(path),
        device=config.WHISPER_DEVICE,
        compute_type=config.WHISPER_COMPUTE_TYPE,
        cpu_threads=config.WHISPER_THREADS,
        local_files_only=True,
    )
    yield


app = FastAPI(title="Контур · Whisper", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL}


@app.get("/models")
@app.get("/v1/models")
def models():
    return model_list(MODEL)


def decode(file):
    frames, samples = [], 0
    try:
        with av.open(file, mode="r") as container:
            resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
            for frame in container.decode(audio=0):
                for out in resampler.resample(frame):
                    samples += out.samples
                    if samples > DECODE_LIMIT:
                        raise HTTPException(413, "Аудиофайл должен быть короче двух минут.")
                    frames.append(out.to_ndarray().ravel())
            frames.extend(f.to_ndarray().ravel() for f in resampler.resample(None))
    except (av.error.FFmpegError, IndexError, ValueError) as exc:
        raise HTTPException(400, "Не удалось прочитать аудиозапись.") from exc
    if not frames:
        raise HTTPException(400, "Запись пуста.")
    return np.concatenate(frames)


@app.post("/audio/transcriptions")
@app.post("/v1/audio/transcriptions")
def transcribe(file: UploadFile, model: str = Form(MODEL), language: str = Form(DEFAULT_LANGUAGE),
               response_format: str = Form("json")):
    if model != MODEL:
        raise HTTPException(404, "Модель распознавания не найдена.")
    if response_format not in {"json", "verbose_json", "text"}:
        raise HTTPException(422, "Доступны форматы json, verbose_json и text.")
    size = file.file.seek(0, os.SEEK_END)
    file.file.seek(0)
    if size > 20 * 1024 * 1024:
        raise HTTPException(413, "Выберите аудиофайл до 20 МБ.")
    if not size:
        raise HTTPException(400, "Запись пуста.")
    samples = decode(file.file)
    with inference:
        try:
            segments, info = app.state.model.transcribe(
                samples, language=language, beam_size=config.WHISPER_BEAM_SIZE,
                vad_filter=True, condition_on_previous_text=False,
            )
            text = " ".join(segment.text.strip() for segment in segments).strip()
        except ValueError as exc:
            raise HTTPException(422, "Whisper не поддерживает указанный язык.") from exc
    if response_format == "text":
        return Response(text, media_type="text/plain")
    return {"text": text, "language": info.language, "duration": info.duration}
