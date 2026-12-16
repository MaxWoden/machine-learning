"""PostgreSQL chat history and local, private attachment storage."""
import json
import logging
import shutil
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

import psycopg
from fastapi import APIRouter, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel

from . import config

router = APIRouter(prefix="/api")
DATA = config.DATA
logger = logging.getLogger(__name__)
Kind = Literal["text", "voice", "photo", "avatar", "mushrooms"]
Role = Literal["user", "assistant"]
MediaKind = Literal["audio", "image", "video"]
MIME = {
    "wav": "audio/wav", "webm": "audio/webm", "mp3": "audio/mpeg",
    "mp4": "video/mp4", "m4a": "audio/mp4", "ogg": "audio/ogg",
    "aac": "audio/aac", "flac": "audio/flac", "aiff": "audio/aiff",
    "mka": "audio/x-matroska", "wma": "audio/x-ms-wma", "caf": "audio/x-caf",
    "jpg": "image/jpeg", "png": "image/png", "webp": "image/webp",
    "gif": "image/gif", "avif": "image/avif", "bmp": "image/bmp",
    "tiff": "image/tiff",
}
EXTENSIONS = {mime: ext for ext, mime in MIME.items()}
EXTENSIONS.update({"audio/x-wav": "wav", "audio/wave": "wav", "audio/x-m4a": "m4a",
                   "audio/x-aiff": "aiff", "audio/x-flac": "flac", "video/webm": "webm",
                   "image/jpg": "jpg", "image/x-ms-bmp": "bmp"})
METADATA = {"sources", "counts", "demo", "face", "note", "error", "mushroom"}


def connect():
    return psycopg.connect(config.DB, connect_timeout=5, row_factory=dict_row)


def initialize():
    DATA.mkdir(mode=0o700, parents=True, exist_ok=True)
    with connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS chats (
                id text PRIMARY KEY, kind text NOT NULL, title text NOT NULL DEFAULT '',
                created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
                updated_at timestamptz NOT NULL DEFAULT clock_timestamp()
            );
            CREATE UNIQUE INDEX IF NOT EXISTS chats_one_avatar ON chats(kind) WHERE kind = 'avatar';
            CREATE TABLE IF NOT EXISTS messages (
                id text PRIMARY KEY, chat_id text NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                role text NOT NULL, text text NOT NULL DEFAULT '', audio_name text, image_name text,
                meta jsonb NOT NULL DEFAULT '{}', created_at timestamptz NOT NULL DEFAULT clock_timestamp()
            );
            CREATE INDEX IF NOT EXISTS messages_chat ON messages(chat_id, created_at, id);
            CREATE TABLE IF NOT EXISTS deleted_chat_ids (id text PRIMARY KEY);
            INSERT INTO chats(id, kind, title) VALUES ('avatar', 'avatar', 'Аватар') ON CONFLICT DO NOTHING
        """)


def chat_id(value):
    if value == "avatar":
        return value
    try:
        return str(UUID(value))
    except ValueError as exc:
        raise HTTPException(404, "Чат не найден.") from exc


def file_path(identifier, name):
    root = DATA.resolve()
    path = (root / identifier / name).resolve()
    if path.parent != root / identifier or Path(name).name != name:
        raise HTTPException(404, "Файл не найден.")
    return path


def serialize_chat(row):
    return {"id": row["id"], "kind": row["kind"], "title": row["title"],
            "updated": int(row["updated_at"].timestamp() * 1000)}


def serialize_message(row):
    meta = row["meta"]
    url = f"/api/media/{row['chat_id']}/{row['id']}"
    return {
        **{key: meta[key] for key in METADATA if key in meta},
        "id": row["id"], "role": row["role"], "text": row["text"],
        "audio": url + "/audio" if row["audio_name"] else None,
        "image": url + "/image" if row["image_name"] else None,
        "video": url + "/video" if meta.get("video") else None,
    }


class ChatInput(BaseModel):
    id: UUID | None = None
    kind: Kind
    title: str = ""
    imported_at: int | None = None


@router.get("/chats")
def list_chats(kind: Literal["text", "voice", "photo", "mushrooms"] | None = None):
    with connect() as db:
        rows = db.execute(
            "SELECT * FROM chats WHERE kind <> 'avatar' AND (%s::text IS NULL OR kind = %s) "
            "ORDER BY updated_at DESC, id", (kind, kind)
        ).fetchall()
    return [serialize_chat(row) for row in rows]


@router.post("/chats", status_code=201)
def create_chat(payload: ChatInput):
    if payload.kind == "avatar":
        return get_chat("avatar")
    identifier = str(payload.id or uuid4())
    with connect() as db:
        lock_chat(db, identifier)
        if db.execute("SELECT 1 FROM deleted_chat_ids WHERE id = %s", (identifier,)).fetchone():
            raise HTTPException(410, "Чат удалён.")
        imported_at = timestamp(payload.imported_at)
        db.execute(
            "INSERT INTO chats(id, kind, title, created_at, updated_at) VALUES "
            "(%s, %s, %s, COALESCE(%s, clock_timestamp()), COALESCE(%s, clock_timestamp())) "
            "ON CONFLICT DO NOTHING",
            (identifier, payload.kind, payload.title.strip()[:72], imported_at, imported_at),
        )
        row = db.execute("SELECT * FROM chats WHERE id = %s", (identifier,)).fetchone()
        if row["kind"] != payload.kind:
            raise HTTPException(409, "Идентификатор уже принадлежит другому чату.")
    return serialize_chat(row)


@router.get("/chats/{identifier}")
def get_chat(identifier: str):
    identifier = chat_id(identifier)
    with connect() as db:
        row = db.execute("SELECT * FROM chats WHERE id = %s", (identifier,)).fetchone()
        if row is None:
            raise HTTPException(404, "Чат не найден.")
        messages = db.execute(
            "SELECT * FROM messages WHERE chat_id = %s ORDER BY created_at, id", (identifier,)
        ).fetchall()
    return {**serialize_chat(row), "messages": [serialize_message(msg) for msg in messages]}


def lock_chat(db, identifier):
    db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (identifier,))


def remove_file(path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.exception("Не удалось удалить вложение %s", path)


@router.delete("/chats/{identifier}", status_code=204)
def delete_chat(identifier: str):
    identifier = chat_id(identifier)
    if identifier == "avatar":
        raise HTTPException(409, "Чат аватара нельзя удалить.")
    media = file_path(identifier, ".media").parent
    trash = DATA / f".deleted-{uuid4()}"
    moved = False
    try:
        with connect() as db:
            lock_chat(db, identifier)
            db.execute("INSERT INTO deleted_chat_ids(id) VALUES (%s) ON CONFLICT DO NOTHING", (identifier,))
            db.execute("DELETE FROM chats WHERE id = %s", (identifier,))
            if media.exists():
                media.rename(trash)
                moved = True
    except Exception:
        if moved:
            trash.rename(media)
        raise
    if moved:
        shutil.rmtree(trash)
    return Response(status_code=204)


@contextmanager
def attachments():
    """Remove uncommitted uploads on failure, and old versions only after commit."""
    created, replaced = [], []
    try:
        yield created, replaced
    except Exception:
        for path in created:
            remove_file(path)
        raise
    else:
        for path in replaced:
            remove_file(path)


def store_stream(identifier, mid, ext, stream, limit, created):
    name = f"{mid}-{uuid4().hex}.{ext}"
    target = file_path(identifier, name)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    created.append(target)
    size = 0
    with target.open("xb") as file:
        while chunk := stream.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, "Вложение превышает допустимый размер.")
            file.write(chunk)
    if not size:
        raise HTTPException(400, "Вложение пустое.")
    return name


def store_upload(identifier, mid, upload, kind, created):
    mime = (upload.content_type or "").lower().split(";", 1)[0].strip()
    ext = EXTENSIONS.get(mime)
    if not ext and mime in ("", "application/octet-stream"):
        ext = Path(upload.filename or "").suffix.lower().removeprefix(".")
        ext = {"jpeg": "jpg", "opus": "ogg", "oga": "ogg"}.get(ext, ext)
    allowed = MIME.get(ext, "").startswith(kind + "/") or (kind == "audio" and ext in {"m4a", "webm"})
    if not allowed:
        raise HTTPException(415, "Этот формат вложения не поддерживается.")
    return store_stream(identifier, mid, ext, upload.file, (20 if kind == "audio" else 15)*1024*1024, created)


def timestamp(milliseconds):
    if milliseconds is not None and 0 <= milliseconds <= 253402300799000:
        return datetime.fromtimestamp(milliseconds / 1000, tz=timezone.utc)
    return None


def first_title(text, kind):
    fallback = {"text": "Новый чат", "voice": "Голосовое", "photo": "Фото", "avatar": "Аватар"}
    value = " ".join(text.split())
    if not value or value == "Голосовой вопрос":
        return fallback[kind]
    return value if len(value) <= 72 else value[:71] + "…"


@router.post("/chats/{identifier}/messages")
def save_message(identifier: str, role: Role = Form(), text: str = Form(""),
                 meta: str = Form("{}"), message_id: UUID | None = Form(None),
                 imported: bool = Form(False), created_ms: int | None = Form(None),
                 video_job: UUID | None = Form(None), audio: UploadFile | None = None,
                 image: UploadFile | None = None):
    identifier, mid = chat_id(identifier), str(message_id or uuid4())
    try:
        extra = json.loads(meta)
        if not isinstance(extra, dict):
            raise ValueError()
    except ValueError as exc:
        raise HTTPException(422, "Метаданные сообщения должны быть объектом JSON.") from exc
    extra = {key: value for key, value in extra.items() if key in METADATA}
    created_at = timestamp(created_ms) if imported else None

    with attachments() as (created, replaced), connect() as db:
        lock_chat(db, identifier)
        chat = db.execute("SELECT * FROM chats WHERE id = %s", (identifier,)).fetchone()
        if chat is None:
            raise HTTPException(404, "Чат не найден.")
        old = db.execute("SELECT * FROM messages WHERE id = %s", (mid,)).fetchone()
        if old is not None and (old["chat_id"] != identifier or old["role"] != role):
            raise HTTPException(409, "Идентификатор уже принадлежит другому сообщению.")
        if old is not None and imported:
            return serialize_message(old)
        audio_name, image_name = (old["audio_name"], old["image_name"]) if old else (None, None)
        if old:
            extra = {**old["meta"], **extra}
        if audio:
            if audio_name:
                replaced.append(file_path(identifier, audio_name))
            audio_name = store_upload(identifier, mid, audio, "audio", created)
        if image:
            if image_name:
                replaced.append(file_path(identifier, image_name))
            image_name = store_upload(identifier, mid, image, "image", created)
        if video_job and not extra.get("video"):
            video = config.AVATAR_DIR / str(video_job) / "video.mp4"
            if video.is_file():
                with video.open("rb") as stream:
                    extra["video"] = store_stream(identifier, mid, "mp4", stream, 150*1024*1024, created)
            elif not imported:
                raise HTTPException(404, "Ролик аватара не найден.")
        row = db.execute("""
            INSERT INTO messages(id, chat_id, role, text, audio_name, image_name, meta, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, COALESCE(%s, clock_timestamp()))
            ON CONFLICT(id) DO UPDATE SET text=EXCLUDED.text, audio_name=EXCLUDED.audio_name,
                image_name=EXCLUDED.image_name, meta=EXCLUDED.meta
            WHERE messages.chat_id = EXCLUDED.chat_id AND messages.role = EXCLUDED.role
            RETURNING *
        """, (mid, identifier, role, text, audio_name, image_name, Jsonb(extra), created_at)).fetchone()
        if row is None:
            raise HTTPException(409, "Идентификатор уже принадлежит другому сообщению.")
        first = db.execute(
            "SELECT id, text FROM messages WHERE chat_id = %s AND role = 'user' ORDER BY created_at, id LIMIT 1",
            (identifier,),
        ).fetchone()
        title = first_title(first["text"], chat["kind"]) if first and first["id"] == mid and identifier != "avatar" else chat["title"]
        db.execute(
            "UPDATE chats SET title = %s, updated_at = GREATEST(updated_at, COALESCE(%s, clock_timestamp())) WHERE id = %s",
            (title, created_at, identifier),
        )
    return serialize_message(row)


@router.post("/chats/{identifier}/messages/{mid}/audio")
def attach_audio(identifier: str, mid: UUID, audio: UploadFile):
    identifier, mid = chat_id(identifier), str(mid)
    with attachments() as (created, replaced), connect() as db:
        lock_chat(db, identifier)
        row = db.execute("SELECT * FROM messages WHERE id = %s AND chat_id = %s", (mid, identifier)).fetchone()
        if row is None:
            raise HTTPException(404, "Сообщение не найдено.")
        if row["audio_name"]:
            replaced.append(file_path(identifier, row["audio_name"]))
        name = store_upload(identifier, mid, audio, "audio", created)
        updated = db.execute("UPDATE messages SET audio_name = %s WHERE id = %s RETURNING *",
                             (name, mid)).fetchone()
        db.execute("UPDATE chats SET updated_at = clock_timestamp() WHERE id = %s", (identifier,))
    return serialize_message(updated)


@router.get("/media/{identifier}/{mid}/{kind}")
def media(identifier: str, mid: UUID, kind: MediaKind):
    identifier = chat_id(identifier)
    with connect() as db:
        row = db.execute("SELECT * FROM messages WHERE id = %s AND chat_id = %s",
                         (str(mid), identifier)).fetchone()
    name = (row["meta"].get("video") if kind == "video" else row[kind + "_name"]) if row else None
    if not name:
        raise HTTPException(404, "Файл не найден.")
    path = file_path(identifier, name)
    if not path.is_file():
        raise HTTPException(404, "Файл не найден.")
    return FileResponse(path, media_type=MIME.get(path.suffix[1:], "application/octet-stream"),
                        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
