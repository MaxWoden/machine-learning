"""Silent portrait loops for the avatar's idle and processing states."""
import hashlib
import logging
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from typing import Literal

import imageio_ffmpeg
from PIL import Image

from . import config

FOLDER = config.AVATAR_DIR
PORTRAIT = config.AVATAR_PORTRAIT
CLIPS = config.AVATAR_CLIPS
Clip = Literal["neutral", "thinking", "photo"]
FILENAMES = {"neutral": "neutral.mp4", "thinking": "thinking.mp4", "photo": "avatar.png"}
lock = RLock()
logger = logging.getLogger(__name__)


def encode_loop(portrait, output, size, zoom, drift):
    phase = "2*PI*on/60"
    filter_ = (
        "scale=1440:-1,"
        f"zoompan=z='{zoom}':"
        f"x='(iw-iw/zoom)*(.5+{drift}*sin({phase}))':"
        "y='(ih-ih/zoom)/2':"
        f"d=60:s={size}:fps=25"
    )
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(portrait), "-vf", filter_, "-an", "-frames:v", "60",
        "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output),
    ]
    subprocess.run(command, check=True, timeout=30, stdin=subprocess.DEVNULL)


def prepare(portrait):
    revision = hashlib.sha256(b"portrait-loops-v1\0" + portrait.read_bytes()).hexdigest()
    marker = CLIPS / "revision"
    if marker.is_file() and marker.read_text() == revision and all(
        (CLIPS / name).is_file() for name in FILENAMES.values()
    ):
        return
    CLIPS.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=CLIPS, prefix=".staging-") as scratch:
        work = Path(scratch)
        with Image.open(portrait) as image:
            image.save(work / FILENAMES["photo"])
            scale = min(480 / image.height, 720 / image.width)
            width, height = (max(2, round(edge * scale / 2) * 2) for edge in image.size)
        size = f"{width}x{height}"
        encode_loop(portrait, work / FILENAMES["neutral"], size, "1.012+.006*(1-cos(2*PI*on/60))", 0.06)
        encode_loop(portrait, work / FILENAMES["thinking"], size, "1.034+.014*(1-cos(2*PI*on/60))", 0.24)
        for name in FILENAMES.values():
            (work / name).replace(CLIPS / name)
        (work / "revision").write_text(revision)
        (work / "revision").replace(marker)


def initialize():
    if PORTRAIT.is_file():
        with lock:
            try:
                prepare(PORTRAIT)
            except (OSError, subprocess.SubprocessError):
                logger.exception("Не удалось подготовить заготовки аватара")
