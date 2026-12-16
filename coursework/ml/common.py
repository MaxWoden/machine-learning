"""Data loading, shared preprocessing and classification scores."""

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SPLITS = ("train", "val", "test", "ood_val", "ood_test")


@dataclass(frozen=True)
class Record:
    path: str
    taxon: str
    observation_id: str
    kind: str


def load_manifest(path, root):
    records = defaultdict(list)
    groups = {}
    paths = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"path", "split", "taxon", "observation_id"}.issubset(reader.fieldnames or ()):
            raise ValueError("CSV должен содержать path, split, taxon и observation_id.")
        for line, row in enumerate(reader, 2):
            relative = Path((row["path"] or "").strip())
            split = (row["split"] or "").strip()
            taxon = (row["taxon"] or "").strip()
            group = (row["observation_id"] or "").strip()
            file = relative.as_posix()
            if relative.is_absolute() or ".." in relative.parts or relative == Path("."):
                raise ValueError(f"Манифест, строка {line}: нужен относительный путь к фото.")
            if split not in SPLITS or not taxon or not group:
                raise ValueError(f"Манифест, строка {line}: некорректная запись.")
            if file in paths:
                raise ValueError(f"Фото встречается дважды: {file}")
            earlier = groups.setdefault(group, split)
            if earlier != split:
                raise ValueError(f"Наблюдение {group} одновременно в {earlier} и {split}.")
            if not (root / relative).is_file():
                raise FileNotFoundError(root / relative)
            kind = (row.get("kind") or "").strip() or ("unknown" if split.startswith("ood_") else "known")
            paths.add(file)
            records[split].append(Record(file, taxon, group, kind))

    for split in SPLITS:
        if not records[split]:
            raise ValueError(f"Выборка {split} пуста.")
        records[split].sort(key=lambda row: row.path)
    classes = sorted({row.taxon for row in records["train"]})
    if len(classes) < 2:
        raise ValueError("Для обучения нужны как минимум два вида.")
    known = set(classes)
    for split in ("val", "test"):
        if {row.taxon for row in records[split]} != known:
            raise ValueError(f"В {split} должны быть представлены все классы из train.")
    for split in ("ood_val", "ood_test"):
        if any(row.taxon in known and row.kind != "degraded" for row in records[split]):
            raise ValueError(f"В {split} известный вид допустим только среди деградированных снимков.")
    return records, classes


def preprocessing(input_size):
    return {
        "input_size": input_size,
        "resize_size": round(input_size * 256 / 224),
        "mean": list(MEAN),
        "std": list(STD),
    }


def inference_transform(metadata):
    return transforms.Compose([
        transforms.Resize(metadata["resize_size"], interpolation=InterpolationMode.BILINEAR),
        transforms.CenterCrop(metadata["input_size"]),
        transforms.ToTensor(),
        transforms.Normalize(metadata["mean"], metadata["std"]),
    ])


def training_transform(metadata):
    return transforms.Compose([
        transforms.RandomResizedCrop(metadata["input_size"], scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(metadata["mean"], metadata["std"]),
    ])


class Photos(Dataset):
    def __init__(self, dataset_root, records, classes, transform):
        self.root = dataset_root
        self.records = records
        self.labels = {name: index for index, name in enumerate(classes)}
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.root / record.path) as photo:
            tensor = self.transform(ImageOps.exif_transpose(photo).convert("RGB"))
        return tensor, self.labels.get(record.taxon, -1)


def classification_scores(logits, labels, class_count):
    top = logits.topk(min(3, class_count), dim=1).indices
    predicted = top[:, 0]
    matrix = torch.bincount(labels * class_count + predicted, minlength=class_count**2)
    matrix = matrix.reshape(class_count, class_count)
    correct = matrix.diagonal()
    denominator = matrix.sum(0) + matrix.sum(1)
    f1 = (2 * correct / denominator.clamp(min=1)).mean().item()
    return {
        "top1": (predicted == labels).float().mean().item(),
        "top3": (top == labels[:, None]).any(dim=1).float().mean().item(),
        "macro_f1": f1,
    }, matrix


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
