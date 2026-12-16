"""Load the evaluated classifier and its species catalog."""

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Annotated

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field, HttpUrl, StringConstraints

BUNDLE = Path(__file__).resolve().parents[1] / "mushrooms"
NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class Source(BaseModel):
    title: NonEmptyText
    url: HttpUrl


class Species(BaseModel):
    name: NonEmptyText
    scientificName: NonEmptyText
    reference: NonEmptyText
    source: Source


class ModelMetadata(BaseModel):
    classes: Annotated[list[NonEmptyText], Field(min_length=2)]
    input_size: Annotated[int, Field(gt=0)]
    resize_size: Annotated[int, Field(gt=0)]
    mean: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    std: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    temperature: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 1.0
    threshold: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


@dataclass(frozen=True)
class RankedSpecies:
    taxon: str
    score: float


@dataclass(frozen=True)
class Predictor:
    metadata: ModelMetadata
    catalog: dict[str, Species]
    rank: Callable[[Image.Image], list[RankedSpecies]]


def load_predictor(bundle: Path = BUNDLE) -> Predictor:
    import torch

    metadata = ModelMetadata.model_validate_json((bundle / "model.json").read_text(encoding="utf-8"))
    if len(set(metadata.classes)) != len(metadata.classes):
        raise ValueError("В метаданных модели есть повторяющиеся классы.")
    if not metadata.input_size <= metadata.resize_size or any(value <= 0 for value in metadata.std):
        raise ValueError("Метаданные модели содержат некорректные параметры изображения.")

    catalog_data = json.loads((bundle / "species.json").read_text(encoding="utf-8"))
    if not isinstance(catalog_data, dict):
        raise ValueError("Справочник должен содержать записи по научным названиям.")
    catalog = {}
    for taxon in metadata.classes:
        if taxon not in catalog_data:
            raise ValueError(f"В справочнике отсутствует вид {taxon}.")
        record = Species.model_validate(catalog_data[taxon])
        if record.scientificName != taxon:
            raise ValueError(f"Научное название в справочнике не совпадает с ключом {taxon}.")
        catalog[taxon] = record

    torch.set_num_threads(2)
    model = torch.jit.load(str(bundle / "model.pt"), map_location="cpu").eval()
    mean = torch.tensor(metadata.mean, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(metadata.std, dtype=torch.float32).view(3, 1, 1)

    @torch.inference_mode()
    def rank(image: Image.Image) -> list[RankedSpecies]:
        # Match the Torchvision pipeline used to evaluate the exported weights.
        width, height = image.size
        short = metadata.resize_size
        shape = (short, int(short * height / width)) if width <= height else (int(short * width / height), short)
        resized = image.resize(shape, resample=Image.Resampling.BILINEAR)
        size = metadata.input_size
        left, top = (round((side - size) / 2) for side in shape)
        crop = resized.crop((left, top, left + size, top + size))
        pixels = torch.from_numpy(np.array(crop)).permute(2, 0, 1).to(torch.float32).div(255)
        logits = model(pixels.sub(mean).div(std).unsqueeze(0))
        if tuple(logits.shape) != (1, len(metadata.classes)) or not torch.isfinite(logits).all():
            raise ValueError("Размер выходного вектора модели или значения в нём некорректны.")
        scores = torch.softmax(logits[0] / metadata.temperature, dim=0)
        values, indices = scores.topk(min(3, len(metadata.classes)))
        return [RankedSpecies(metadata.classes[index], score)
                for score, index in zip(values.tolist(), indices.tolist())]

    rank(Image.new("RGB", (metadata.input_size, metadata.input_size)))
    return Predictor(metadata, catalog, rank)
