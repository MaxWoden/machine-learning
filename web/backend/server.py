import logging
from contextlib import asynccontextmanager
from threading import Lock

import psycopg
from fastapi import FastAPI, HTTPException, UploadFile, Form
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from . import rag, vision, speech, avatar, avatar_clips, avatar_jobs, chats, cleanup, health, mushroom_model, mushrooms

generation = Lock()
logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app):
    app.state.chunks = rag.initialize()
    logger.info("Векторный индекс готов: %d фрагментов", app.state.chunks)
    chats.initialize()
    avatar_jobs.initialize()
    avatar_clips.initialize()
    app.state.mushroom_predictor = None
    try:
        app.state.mushroom_predictor = await run_in_threadpool(mushroom_model.load_predictor)
    except (ImportError, OSError, ValueError, RuntimeError):
        logger.exception("Не удалось загрузить классификатор грибов")
    stop = avatar_jobs.start_worker()
    try:
        cleanup.start_worker(stop)
        yield
    finally:
        stop.set()


app = FastAPI(title="Контур", lifespan=lifespan)
app.include_router(speech.router)
app.include_router(avatar.router)
app.include_router(chats.router)
app.include_router(mushrooms.router)


class Question(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


@app.get("/api/health")
def health_status():
    return health.status(app.state.mushroom_predictor is not None)


@app.post("/api/chat")
def chat(body: Question):
    question = body.message.strip()
    if not question:
        raise HTTPException(422, "Введите вопрос.")
    try:
        with generation:
            return rag.answer_question(question)
    except rag.ModelUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except psycopg.Error as exc:
        logger.exception("Векторная база недоступна")
        raise HTTPException(503, "Не удалось выполнить поиск в PostgreSQL.") from exc
    except (ValidationError, KeyError) as exc:
        logger.exception("Некорректный ответ Ollama")
        raise HTTPException(502, "Не удалось прочитать ответ модели. Повторите вопрос.") from exc


@app.post("/api/vision")
def photo(file: UploadFile, question: str = Form("")):
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(415, "Выберите файл изображения.")
    limit = 15 * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, "Выберите изображение до 15 МБ.")
    if not data:
        raise HTTPException(400, "Изображение пустое.")
    question = question.strip()[:500] or "Что на снимке? Если есть животные, скажи сколько."
    detections = vision.detect(data)
    with generation:
        answer, counts = vision.describe(detections, question)
    return {"answer": answer, "detections": detections, "counts": counts}
