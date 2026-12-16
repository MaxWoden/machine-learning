"""Forward speech operations to the corresponding local workers."""
import json
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Response, UploadFile
from pydantic import BaseModel, Field

from . import config

router = APIRouter(prefix="/api")


def forward(url, body, content_type, service, timeout):
    request = Request(url, data=body, headers={"Content-Type": content_type})
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
            return response.read()
    except HTTPError as exc:
        if exc.code in (400, 413, 422):
            try:
                detail = json.loads(exc.read())["detail"]
            except (ValueError, KeyError):
                detail = "Проверьте параметры речевого запроса."
            raise HTTPException(exc.code, detail) from exc
        raise HTTPException(503, f"Ошибка сервиса {service}. Проверьте журнал запуска.") from exc
    except (URLError, TimeoutError) as exc:
        raise HTTPException(503, f"Сервис {service} недоступен. Проверьте запуск web/start.sh.") from exc


def transcribe_audio(audio):
    boundary = uuid4().hex
    header = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="recording"\r\n'
              'Content-Type: application/octet-stream\r\n\r\n').encode()
    body = header + audio + f"\r\n--{boundary}--\r\n".encode()
    data = forward(config.WHISPER + "/v1/audio/transcriptions", body,
                   "multipart/form-data; boundary=" + boundary, "Whisper", 180)
    return json.loads(data)


def synthesize(text):
    body = json.dumps({"model": config.TTS_MODEL_ID, "input": text, "voice": "ru", "response_format": "wav"}).encode()
    return forward(config.TTS + "/v1/audio/speech", body, "application/json", "F5-TTS", 600)


@router.post("/transcribe")
def transcribe(file: UploadFile):
    limit = 20 * 1024 * 1024
    audio = file.file.read(limit + 1)
    if len(audio) < 200:
        raise HTTPException(400, "Запись слишком короткая.")
    if len(audio) > limit:
        raise HTTPException(413, "Выберите аудиофайл до 20 МБ.")
    return transcribe_audio(audio)


class Speech(BaseModel):
    text: str = Field(max_length=4000)


@router.post("/tts")
def speak(request: Speech):
    if not request.text.strip():
        raise HTTPException(400, "Введите текст для озвучки.")
    return Response(synthesize(request.text), media_type="audio/wav")
