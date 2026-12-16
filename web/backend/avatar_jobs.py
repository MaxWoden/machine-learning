"""Persistent FIFO queue for the talking portrait in the single local gateway."""
import logging
import os
import selectors
import shutil
import signal
import subprocess
import time
from threading import Event, Thread
from uuid import uuid4

from fastapi import HTTPException
from psycopg.types.json import Jsonb

from . import chats, config, rag, speech

WORK = config.AVATAR_WORK
CHAT_ID = "avatar"
ACTIVE = ("queued", "listening", "thinking", "speaking", "syncing")
INTERRUPTED = "Генерация прервана перезапуском. Запишите вопрос ещё раз."
logger = logging.getLogger(__name__)


def update(db, job_id, **fields):
    # All field names are supplied by the worker, never by HTTP clients.
    assignments = ", ".join(f"{key} = %s" for key in fields)
    db.execute(f"UPDATE jobs SET {assignments}, updated_at=clock_timestamp() WHERE id=%s",
               (*fields.values(), job_id))


def fail(db, job_id, reason):
    update(db, job_id, state="error", error=reason)
    db.execute("""
        UPDATE messages SET meta=meta || %s WHERE id = COALESCE(
            (SELECT id FROM messages WHERE id=(SELECT answer_id FROM jobs WHERE id=%s)),
            %s
        )
    """, (Jsonb({"error": reason}), job_id, job_id))
    db.execute("UPDATE chats SET updated_at=clock_timestamp() WHERE id=%s", (CHAT_ID,))


def is_work_root(root):
    protected = (chats.DATA.resolve(), config.AVATAR_DIR.resolve(), config.AVATAR_CLIPS.resolve())
    directory = root.resolve()
    return not root.is_symlink() and all(directory != path and directory not in path.parents for path in protected)


def initialize():
    if not is_work_root(WORK):
        raise ValueError("Рабочий каталог аватара пересекается с каталогом постоянных данных.")
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    with chats.connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                id text PRIMARY KEY, answer_id text NOT NULL,
                state text NOT NULL CHECK(state IN ('queued','listening','thinking','speaking','syncing','done','error')),
                transcript text, answer text, error text, video_name text,
                progress_done integer NOT NULL DEFAULT 0, progress_total integer NOT NULL DEFAULT 0,
                created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
                updated_at timestamptz NOT NULL DEFAULT clock_timestamp()
            );
            CREATE INDEX IF NOT EXISTS jobs_queued ON jobs(created_at,id) WHERE state='queued';
        """)
        interrupted = db.execute("SELECT id FROM jobs WHERE state=ANY(%s)", (list(ACTIVE),)).fetchall()
        for row in interrupted:
            fail(db, row["id"], INTERRUPTED)
    for location in {WORK, config.AVATAR_LEGACY_WORK}:
        if is_work_root(location):
            for row in interrupted:
                shutil.rmtree(location / row["id"], ignore_errors=True)


def renderer_python():
    executable = config.WAV2LIP_PYTHON
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise HTTPException(503, "Окружение Wav2Lip недоступно. Установите его по README.")
    return executable


def enqueue(upload, source):
    identifier, answer_id = str(uuid4()), str(uuid4())
    work = WORK / identifier
    work.mkdir(mode=0o700)
    try:
        shutil.copyfile(source, work / ("source" + source.suffix))
        with chats.attachments() as (created, _), chats.connect() as db:
            chats.lock_chat(db, CHAT_ID)
            audio = chats.store_upload(CHAT_ID, identifier, upload, "audio", created)
            db.execute("""
                INSERT INTO messages(id, chat_id, role, text, audio_name)
                VALUES (%s, %s, 'user', 'Голосовой вопрос', %s)
            """, (identifier, CHAT_ID, audio))
            db.execute("INSERT INTO jobs(id, answer_id, state) VALUES (%s, %s, 'queued')",
                       (identifier, answer_id))
            db.execute("UPDATE chats SET updated_at=clock_timestamp() WHERE id=%s", (CHAT_ID,))
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return identifier


def serialize(row):
    return {"jobId": row["id"], "state": row["state"], "transcript": row["transcript"],
            "answer": row["answer"], "error": row["error"],
            "progress": {"done": row["progress_done"], "total": row["progress_total"]},
            "videoUrl": f"/api/media/{CHAT_ID}/{row['answer_id']}/video" if row["video_name"] else None}


def find(identifier):
    with chats.connect() as db:
        row = db.execute("SELECT * FROM jobs WHERE id=%s", (identifier,)).fetchone()
    return serialize(row) if row else None


def active():
    with chats.connect() as db:
        rows = db.execute("SELECT * FROM jobs WHERE state=ANY(%s) ORDER BY created_at,id",
                          (list(ACTIVE),)).fetchall()
        revision = db.execute("SELECT updated_at FROM chats WHERE id=%s", (CHAT_ID,)).fetchone()
    return {"jobs": [serialize(row) for row in rows], "revision": revision["updated_at"].isoformat()}


def claim():
    with chats.connect() as db:
        return db.execute("""
            UPDATE jobs SET state='listening', updated_at=clock_timestamp()
            WHERE id=(SELECT id FROM jobs WHERE state='queued' ORDER BY created_at,id
                      LIMIT 1 FOR UPDATE SKIP LOCKED)
            RETURNING id, answer_id, (SELECT audio_name FROM messages WHERE messages.id=jobs.id) AS audio_name
        """).fetchone()


def sync(work, identifier, stop):
    """Run ONNX separately and consume progress without blocking shutdown or the deadline."""
    source = next(work.glob("source.*"))
    cmd = [str(renderer_python()), "-m", "web.backend.avatar_video", str(source),
           str(work / "answer.wav"), str(work / "video.mp4")]
    deadline = time.monotonic() + config.AVATAR_SYNC_TIMEOUT
    with subprocess.Popen(cmd, cwd=config.ROOT, stdout=subprocess.PIPE, start_new_session=True) as process:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            pending = b""
            try:
                while True:
                    if stop.is_set():
                        raise InterruptedError(INTERRUPTED)
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Не удалось завершить синхронизацию за отведённое время.")
                    if not selector.select(timeout=0.25):
                        continue
                    chunk = os.read(process.stdout.fileno(), 4096)
                    if not chunk:
                        break
                    lines = (pending + chunk).split(b"\n")
                    pending = lines.pop()
                    for line in lines:
                        done, total = map(int, line.split())
                        with chats.connect() as db:
                            update(db, identifier, progress_done=done, progress_total=total)
                if process.wait(timeout=2):
                    raise RuntimeError("Не удалось сгенерировать видео аватара.")
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def run(job, stop):
    identifier, answer_id = job["id"], job["answer_id"]
    work = WORK / identifier
    try:
        audio = chats.file_path(CHAT_ID, job["audio_name"]).read_bytes()
        transcript = speech.transcribe_audio(audio)["text"].strip()
        if not transcript:
            raise ValueError("Не удалось разобрать голосовой вопрос.")
        with chats.connect() as db:
            update(db, identifier, state="thinking", transcript=transcript)
            db.execute("UPDATE messages SET text=%s WHERE id=%s", (transcript, identifier))
            db.execute("UPDATE chats SET updated_at=clock_timestamp() WHERE id=%s", (CHAT_ID,))
        result = rag.answer_question(transcript)
        answer = result["answer"]
        with chats.connect() as db:
            update(db, identifier, state="speaking", answer=answer)
            db.execute("""
                INSERT INTO messages(id, chat_id, role, text, meta)
                VALUES (%s, %s, 'assistant', %s, %s)
            """, (answer_id, CHAT_ID, answer, Jsonb({"sources": result["sources"]})))
            db.execute("UPDATE chats SET updated_at=clock_timestamp() WHERE id=%s", (CHAT_ID,))
        wav = speech.synthesize(answer)
        (work / "answer.wav").write_bytes(wav)
        with chats.connect() as db:
            update(db, identifier, state="syncing")
        sync(work, identifier, stop)
        with chats.attachments() as (created, _), chats.connect() as db:
            chats.lock_chat(db, CHAT_ID)
            with (work / "video.mp4").open("rb") as stream:
                name = chats.store_stream(CHAT_ID, answer_id, "mp4", stream, 150*1024*1024, created)
            db.execute("UPDATE messages SET meta=meta || %s WHERE id=%s",
                       (Jsonb({"video": name}), answer_id))
            update(db, identifier, state="done", video_name=name)
            db.execute("UPDATE chats SET updated_at=clock_timestamp() WHERE id=%s", (CHAT_ID,))
    except Exception as exc:
        if isinstance(exc, HTTPException):
            reason = exc.detail
        elif isinstance(exc, (ValueError, InterruptedError, TimeoutError)):
            reason = str(exc)
        else:
            logger.exception("Задача аватара %s завершилась ошибкой", identifier)
            reason = "Не удалось создать видео аватара."
        with chats.connect() as db:
            fail(db, identifier, reason)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def start_worker():
    stop = Event()

    def loop():
        while not stop.is_set():
            try:
                job = claim()
                if job:
                    run(job, stop)
                    continue
            except Exception:
                logger.exception("Ошибка очереди аватара")
            stop.wait(0.5)

    Thread(target=loop, name="avatar-jobs", daemon=True).start()
    return stop
