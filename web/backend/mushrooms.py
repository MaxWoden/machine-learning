"""FastAPI routes for the local photo classifier."""

from io import BytesIO
import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .mushroom_model import Predictor, Species

router = APIRouter(prefix="/api")
logger = logging.getLogger(__name__)
MAX_FILE_SIZE = 15 * 1024 * 1024
MAX_PIXELS = 32_000_000
IMAGE_FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
NOTICE = "Сведения относятся к предполагаемому виду. Результат по фото не подтверждает безопасность для употребления."


class Alternative(BaseModel):
    name: str
    scientificName: str


class Identified(BaseModel):
    status: Literal["identified"] = "identified"
    species: Species
    alternatives: list[Alternative]
    summary: str = NOTICE


class Uncertain(BaseModel):
    status: Literal["uncertain"] = "uncertain"
    summary: str = ("Модель не смогла надёжно определить вид по этому снимку. "
                    "По фото нельзя подтверждать безопасность для употребления.")


def decode_image(data: bytes, expected_format: str) -> Image.Image:
    try:
        with Image.open(BytesIO(data), formats=list(IMAGE_FORMATS.values())) as image:
            if image.format != expected_format:
                raise HTTPException(415, "Содержимое фото не совпадает с заявленным форматом.")
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "Разрешение фото превышает 32 мегапикселя.")
            if getattr(image, "n_frames", 1) != 1:
                raise HTTPException(422, "Выберите неподвижное фото.")
            image.load()
            return ImageOps.exif_transpose(image).convert("RGB")
    except Image.DecompressionBombError as error:
        raise HTTPException(413, "Разрешение фото превышает 32 мегапикселя.") from error
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
        raise HTTPException(422, "Не удалось открыть фото. Проверьте, что файл не повреждён.") from error


def recognize(predictor: Predictor, data: bytes, expected_format: str) -> Identified | Uncertain:
    image = decode_image(data, expected_format)
    try:
        candidates = predictor.rank(image)
    except (RuntimeError, ValueError, OSError) as error:
        logger.exception("Ошибка модели распознавания")
        raise HTTPException(503, "Модель не смогла обработать фото.") from error
    best, *other = candidates
    if best.score < predictor.metadata.threshold:
        return Uncertain()
    alternatives = [
        Alternative(name=predictor.catalog[candidate.taxon].name, scientificName=candidate.taxon)
        for candidate in other
        if candidate.score >= .15 and candidate.score >= best.score * .4
    ]
    return Identified(species=predictor.catalog[best.taxon], alternatives=alternatives)


@router.post("/mushrooms", response_model=Identified | Uncertain)
async def predict(request: Request, file: UploadFile):
    predictor = request.app.state.mushroom_predictor
    try:
        if predictor is None:
            raise HTTPException(503, "Классификатор грибов недоступен. Проверьте запуск Контура.")
        expected_format = IMAGE_FORMATS.get(file.content_type or "")
        if expected_format is None:
            raise HTTPException(415, "Поддерживаются только файлы JPG, PNG и WebP.")
        data = await file.read(MAX_FILE_SIZE + 1)
    finally:
        await file.close()

    if not data:
        raise HTTPException(422, "Файл с фотографией пуст.")
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(413, "Размер фото превышает 15 МБ.")
    return await run_in_threadpool(recognize, predictor, data, expected_format)
