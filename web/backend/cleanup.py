"""Periodic removal of temporary files left by interrupted work."""
import logging
import shutil
import stat
import time
from threading import Thread
from uuid import UUID

from . import avatar_clips, avatar_jobs, chats, config

logger = logging.getLogger(__name__)


def is_job_id(name):
    try:
        return name == str(UUID(name))
    except ValueError:
        return False


def sweep(root, cutoff, eligible):
    if not root.is_dir() or root.is_symlink():
        return 0
    removed = 0
    for entry in root.iterdir():
        try:
            info = entry.stat(follow_symlinks=False)
            if info.st_mtime >= cutoff or not eligible(entry.name, info.st_mode):
                continue
            if stat.S_ISDIR(info.st_mode):
                shutil.rmtree(entry)
            elif stat.S_ISREG(info.st_mode):
                entry.unlink()
            else:
                continue
            removed += 1
        except FileNotFoundError:
            continue
        except OSError:
            logger.warning("Не удалось удалить временный файл %s", entry, exc_info=True)
    return removed


def run_once():
    cutoff = time.time() - config.TEMP_RETENTION_SECONDS
    removed = 0
    # The avatar routes use the same lock while saving a portrait or enqueuing a job.
    with avatar_clips.lock:
        with chats.connect() as db:
            active = {row["id"] for row in db.execute(
                "SELECT id FROM jobs WHERE state=ANY(%s)", (list(avatar_jobs.ACTIVE),)
            ).fetchall()}
        for root in {avatar_jobs.WORK, config.AVATAR_LEGACY_WORK}:
            if not avatar_jobs.is_work_root(root):
                logger.warning("Пропускаю очистку каталога %s", root)
                continue
            removed += sweep(root, cutoff, lambda name, mode:
                             stat.S_ISDIR(mode) and is_job_id(name) and name not in active)
        removed += sweep(avatar_clips.CLIPS, cutoff, lambda name, mode:
                         stat.S_ISDIR(mode) and name.startswith(".staging-"))
        removed += sweep(avatar_clips.FOLDER, cutoff, lambda name, mode:
                         stat.S_ISREG(mode) and name.startswith(".portrait-upload-") and name.endswith(".jpg")
                         and is_job_id(name.removeprefix(".portrait-upload-").removesuffix(".jpg")))
    if removed:
        logger.info("Удалено временных файлов и каталогов: %d", removed)
    return removed


def safe_cleanup():
    try:
        run_once()
    except Exception:
        logger.exception("Не удалось очистить временные файлы")


def start_worker(stop):
    safe_cleanup()

    def loop():
        while not stop.wait(config.TEMP_CLEANUP_INTERVAL_SECONDS):
            safe_cleanup()

    Thread(target=loop, name="temp-cleanup", daemon=True).start()
