"""Local F5-TTS service on port 9002."""
import logging
import os
import re
import textwrap
from contextlib import asynccontextmanager
from io import BytesIO
from functools import lru_cache
from threading import Lock

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Response
from num2words import num2words
from pydantic import BaseModel, Field

from web.backend import config, speech as gateway_speech

from .settings import model_list

MODEL = config.TTS_MODEL_ID
DEVICE = config.TTS_DEVICE
THREADS = config.TTS_THREADS
VOICES = config.TTS_VOICES_DIR
REFERENCE = config.TTS_REFERENCE
REFERENCE_TEXT = "Привет! Это пример голосового ответа в студии Контур."
inference = Lock()
logger = logging.getLogger("uvicorn.error")


def load_model():
    os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
    os.environ.setdefault("MKL_NUM_THREADS", str(THREADS))
    import torch
    import torchaudio

    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("medium")

    def load_wav(path, frame_offset=0, num_frames=-1, normalize=True, channels_first=True, **_):
        with sf.SoundFile(path) as file:
            file.seek(frame_offset)
            audio = file.read(num_frames, dtype="float32", always_2d=True)
            rate = file.samplerate
        return torch.from_numpy(audio.T.copy() if channels_first else audio), rate

    torchaudio.load = load_wav
    from f5_tts.api import F5TTS

    checkpoint = config.TTS_CKPT_FILE
    if not checkpoint.is_file():
        if not config.ALLOW_MODEL_DOWNLOADS:
            raise FileNotFoundError(f"Веса F5-TTS не найдены в {checkpoint}. Выполните bash web/speech/download.sh.")
        logger.warning("Русский чекпоинт отсутствует. Загружаю базовый F5TTS_v1_Base.")
        return F5TTS(model="F5TTS_v1_Base", device=DEVICE,
                     vocoder_local_path=str(config.TTS_VOCODER_PATH) if config.TTS_VOCODER_PATH.is_dir() else None)
    return F5TTS(model="F5TTS_v1_Base", device=DEVICE, ckpt_file=str(checkpoint),
                 vocab_file=str(config.TTS_VOCAB_FILE), vocoder_local_path=str(config.TTS_VOCODER_PATH))


@asynccontextmanager
async def lifespan(app):
    app.state.model = load_model()
    logger.info("Модель F5-TTS загружена на %s", DEVICE)
    yield


app = FastAPI(title="Контур · F5-TTS", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL, "device": DEVICE}


@app.get("/models")
@app.get("/v1/models")
def models():
    return model_list(MODEL)


def voice_catalog():
    voices = {}
    for audio in sorted(VOICES.glob("*.wav")):
        script = audio.with_suffix(".txt")
        if script.is_file():
            text = script.read_text(encoding="utf-8").strip()
            voices[audio.stem] = (audio, text)
    if not voices:
        voices["ru"] = (REFERENCE, REFERENCE_TEXT)
    return voices


@app.get("/v1/audio/voices")
def voices():
    return {"voices": [{"id": name} for name in voice_catalog()]}


class Speech(BaseModel):
    model: str = MODEL
    input: str = Field(min_length=1, max_length=4000)
    voice: str = "ru"
    speed: float | None = Field(default=None, ge=0.25, le=4)
    response_format: str = "wav"


def say_duration(match):
    number = num2words(int(match[1]), lang="ru")
    unit = match[2]
    if unit.lower().startswith(("секунд", "минут")):
        number = re.sub(r"\bодин$", "одну" if unit.lower().endswith("у") else "одна", number)
        number = re.sub(r"\bдва$", "две", number)
    return f"{number} {unit}"


@lru_cache(maxsize=16)
def reference_transcript(reference):
    data = gateway_speech.transcribe_audio(reference)
    transcript = data["text"].strip()
    if not transcript:
        raise HTTPException(422, "Whisper не разобрал образец голоса. Добавьте расшифровку.")
    return transcript


def reference_sample(path, text):
    import torch

    with sf.SoundFile(path) as source:
        rate = source.samplerate
        audio = source.read(round(rate * config.TTS_REF_SECONDS), dtype="float32", always_2d=True)
    if not audio.size or not np.any(audio):
        raise HTTPException(422, "В образце голоса нет звука.")
    if not text:
        wav = BytesIO()
        sf.write(wav, audio, rate, format="WAV", subtype="PCM_16")
        text = reference_transcript(wav.getvalue())
    return (torch.from_numpy(audio.T.copy()), rate), text.rstrip(". ") + ". "


@app.post("/v1/audio/speech")
def speech(request: Speech):
    if request.model != MODEL:
        raise HTTPException(404, "Модель озвучки не найдена.")
    if request.response_format not in {"wav", "flac", "pcm", "mp3"}:
        raise HTTPException(422, "Доступны форматы wav, flac, pcm и mp3.")
    text = re.sub(r"[#*`_]", "", request.input).strip()
    if not text:
        raise HTTPException(400, "Введите текст для озвучки.")
    text = re.sub(r"(?<![\w.,+−-])([0-9]{1,6})\s+(секунд[уы]?|минут[уы]?|час(?:а|ов)?)\b",
                  say_duration, text, flags=re.IGNORECASE)
    limit = config.TTS_CHUNK_CHARS
    chunks = [chunk for sentence in re.split(r"(?<=[.!?])\s+", text)
              for chunk in textwrap.wrap(sentence, width=limit)]
    catalog = voice_catalog()
    reference, reference_text = next(catalog[name] for name in (request.voice, "ru", "en", *catalog)
                                     if name in catalog)
    from f5_tts.infer.utils_infer import infer_batch_process

    model = app.state.model
    pieces = []
    with inference:
        sample, reference_text = reference_sample(reference, reference_text)
        for chunk in chunks:
            audio = list(infer_batch_process(
                sample, reference_text, [chunk], model.ema_model, model.vocoder,
                mel_spec_type=model.mel_spec_type, device=DEVICE, streaming=True,
                nfe_step=config.TTS_NFE_STEP, cfg_strength=config.TTS_CFG_STRENGTH,
                speed=request.speed or config.TTS_SPEED, progress=None,
            ))
            if not audio:
                raise HTTPException(503, "Модель не вернула звук.")
            rate = audio[0][1]
            if pieces:
                pieces.append(np.zeros(int(rate * .12), dtype=np.float32))
            pieces.extend(wav for wav, _ in audio)
    stream = BytesIO()
    sf.write(stream, np.concatenate(pieces), rate, format="WAV", subtype="PCM_16")
    return Response(stream.getvalue(), media_type="audio/wav")
