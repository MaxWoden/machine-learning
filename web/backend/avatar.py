"""Talking portrait routes and compatibility for previously rendered videos."""
import json
import subprocess
from io import BytesIO
from uuid import UUID, uuid4

import cv2
import numpy as np
from fastapi import APIRouter, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

from . import avatar_clips, avatar_jobs, chats
from .avatar_clips import CLIPS, FILENAMES, PORTRAIT, Clip
from .avatar_face import face_box

router = APIRouter(prefix="/api/avatar")
folder = avatar_clips.FOLDER
portrait = PORTRAIT


@router.post("/portrait")
def upload(file: UploadFile):
    data = file.file.read(15*1024*1024+1)
    if len(data) > 15*1024*1024:
        raise HTTPException(413, "Фото должно быть до 15 МБ.")
    try:
        with Image.open(BytesIO(data)) as original:
            if original.width * original.height > 32_000_000:
                raise ValueError("Фото превышает 32 мегапикселя.")
            photo = ImageOps.exif_transpose(original).convert("RGB")
            photo.thumbnail((720, 720))
            face_box(cv2.cvtColor(np.array(photo), cv2.COLOR_RGB2BGR))
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, str(exc) if isinstance(exc, ValueError) else "Выберите фото JPG или PNG.") from exc
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f".portrait-upload-{uuid4()}.jpg"
    try:
        with avatar_clips.lock:
            photo.save(tmp, quality=94)
            avatar_clips.prepare(tmp)
            tmp.replace(portrait)
    except (OSError, subprocess.SubprocessError) as exc:
        raise HTTPException(503, "Не удалось подготовить портрет и видеозаготовки.") from exc
    finally:
        tmp.unlink(missing_ok=True)
    return profile()


@router.get("/portrait")
def get_portrait():
    if not portrait.exists():
        raise HTTPException(404, "Сначала выберите фото.")
    return FileResponse(portrait, headers={"Cache-Control": "no-store"})


@router.get("/profile")
def profile():
    with avatar_clips.lock:
        revision = CLIPS / "revision"
        suffix = "?v=" + revision.read_text() if revision.is_file() else ""
        return {"url": "/api/avatar/portrait" + suffix if portrait.is_file() else None,
                "clips": {name: "/api/avatar/clip/" + name + suffix for name, file in FILENAMES.items()
                          if (CLIPS / file).is_file()}}


@router.get("/clip/{name}")
def clip(name: Clip):
    with avatar_clips.lock:
        path = CLIPS / FILENAMES[name]
        if name == "photo" and not path.is_file():
            return get_portrait()
        if not path.is_file():
            raise HTTPException(404, "Заготовка аватара пока недоступна.")
        return FileResponse(path, headers={"Cache-Control": "no-store"})


@router.post("/start")
def start(audio: UploadFile, voice: Clip = Form("photo")):
    avatar_jobs.renderer_python()
    with avatar_clips.lock:
        source = portrait if voice == "photo" else CLIPS / FILENAMES[voice]
        if not source.is_file():
            raise HTTPException(400, "Загрузите портрет перед записью.")
        return {"jobId": avatar_jobs.enqueue(audio, source)}


@router.get("/jobs")
def active_jobs():
    return avatar_jobs.active()


@router.get("/job/{job_id}")
def job(job_id: UUID):
    identifier = str(job_id)
    current = avatar_jobs.find(identifier)
    if current:
        return current
    path = folder / identifier / "state.json"
    if not path.is_file():
        raise HTTPException(404, "Задача не найдена.")
    result = json.loads(path.read_text())
    if result["state"] not in ("done", "error"):
        return {"state": "error", "error": avatar_jobs.INTERRUPTED}
    return result


@router.get("/video/{job_id}")
def video(job_id: UUID):
    result = job(job_id)
    if result["state"] != "done":
        raise HTTPException(404, "Видео ещё не готово.")
    if result.get("jobId"):
        answer_id = UUID(result["videoUrl"].split("/")[-2])
        return chats.media("avatar", answer_id, "video")
    return FileResponse(folder / str(job_id) / "video.mp4", media_type="video/mp4")
