import json
import re
from collections import Counter
from functools import lru_cache
from io import BytesIO

import numpy as np
import onnxruntime as ort
from fastapi import HTTPException
from PIL import Image, ImageOps

from . import config, rag

LABELS = (
    "человек|велосипед|автомобиль|мотоцикл|самолёт|автобус|поезд|грузовик|лодка|светофор|"
    "пожарный гидрант|знак стоп|паркомат|скамейка|птица|кошка|собака|лошадь|овца|корова|"
    "слон|медведь|зебра|жираф|рюкзак|зонт|сумка|галстук|чемодан|фрисби|лыжи|сноуборд|мяч|"
    "воздушный змей|бейсбольная бита|бейсбольная перчатка|скейтборд|доска для сёрфинга|"
    "теннисная ракетка|бутылка|бокал|чашка|вилка|нож|ложка|миска|банан|яблоко|бутерброд|"
    "апельсин|брокколи|морковь|хот-дог|пицца|пончик|торт|стул|диван|растение в горшке|"
    "кровать|обеденный стол|унитаз|телевизор|ноутбук|мышь|пульт|клавиатура|телефон|"
    "микроволновка|духовка|тостер|раковина|холодильник|книга|часы|ваза|ножницы|"
    "плюшевый медведь|фен|зубная щётка"
).split("|")


LABELS_EN = (
    "person|bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|"
    "fire hydrant|stop sign|parking meter|bench|bird|cat|dog|horse|sheep|cow|"
    "elephant|bear|zebra|giraffe|backpack|umbrella|handbag|tie|suitcase|frisbee|skis|snowboard|"
    "sports ball|kite|baseball bat|baseball glove|skateboard|surfboard|tennis racket|bottle|"
    "wine glass|cup|fork|knife|spoon|bowl|banana|apple|sandwich|orange|broccoli|carrot|"
    "hot dog|pizza|donut|cake|chair|couch|potted plant|bed|dining table|toilet|tv|"
    "laptop|mouse|remote|keyboard|cell phone|microwave|oven|toaster|sink|refrigerator|"
    "book|clock|vase|scissors|teddy bear|hair drier|toothbrush"
).split("|")


assert len(LABELS) == len(LABELS_EN) == 80


@lru_cache(maxsize=1)
def detector():
    options = ort.SessionOptions()
    options.intra_op_num_threads = config.YOLO_THREADS
    try:
        return ort.InferenceSession(config.YOLO_MODEL_PATH, options, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise HTTPException(503, "Не удалось открыть веса YOLO11n.") from exc


def detect(data):
    try:
        with Image.open(BytesIO(data)) as original:
            if original.width * original.height > 32_000_000:
                raise HTTPException(413, "Изображение превышает 32 мегапикселя.")
            photo = ImageOps.exif_transpose(original).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Не удалось прочитать изображение.") from exc

    photo.thumbnail((1600, 1600), Image.Resampling.BILINEAR)
    ratio = 640 / max(photo.size)
    size = tuple(max(1, round(n * ratio)) for n in photo.size)
    canvas = Image.new("RGB", (640, 640), (114, 114, 114))
    canvas.paste(photo.resize(size, Image.Resampling.BILINEAR), tuple((640-n)//2 for n in size))
    tensor = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    model = detector()
    rows = model.run(None, {model.get_inputs()[0].name: tensor})[0][0]
    if rows.shape[0] == 84:
        rows = rows.T
    coordinates = rows[:, :4]
    if coordinates.size and np.max(np.abs(coordinates)) <= 1:
        coordinates = coordinates * 640
    labels = rows[:, 4:].argmax(axis=1)
    scores = rows[np.arange(len(rows)), 4 + labels]
    order = np.flatnonzero(scores >= config.YOLO_CONFIDENCE)
    order = order[np.argsort(-scores[order])]
    pad = np.array([(640 - edge) // 2 for edge in size])
    low = np.clip((coordinates[:, :2] - coordinates[:, 2:4] / 2 - pad) / ratio, 0, photo.size)
    high = np.clip((coordinates[:, :2] + coordinates[:, 2:4] / 2 - pad) / ratio, 0, photo.size)
    areas = (high - low).prod(axis=1)
    detections = []
    while order.size and len(detections) < config.YOLO_MAX_DETECTIONS:
        i, remaining = order[0], order[1:]
        label = labels[i]
        detections.append({"label": LABELS[label], "label_en": LABELS_EN[label],
                           "confidence": round(float(scores[i]), 4)})
        overlap = np.maximum(0, np.minimum(high[i], high[remaining]) - np.maximum(low[i], low[remaining]))
        intersection = overlap.prod(axis=1)
        iou = intersection / np.maximum(areas[i] + areas[remaining] - intersection, 1e-8)
        order = remaining[(labels[remaining] != labels[i]) | (iou <= config.YOLO_IOU)]
    return detections


def describe(detections, question):
    counts = dict(Counter(d["label"] for d in detections))
    if not counts:
        return "YOLO не обнаружила знакомых объектов.", counts
    summary = "На фото обнаружены " + ", ".join(f"{n} × {label}" for label, n in counts.items()) + "."
    options = ["все", "недостаточно данных", *LABELS]
    schema = {"type": "object", "properties": {"выбор": {"type": "string", "enum": options}},
              "required": ["выбор"]}
    try:
        result = rag.ollama("/api/chat", {
            "model": config.CHAT_MODEL, "stream": False, "format": schema,
            "options": {"temperature": config.VISION_CHAT_TEMPERATURE,
                        "num_predict": config.VISION_CHAT_MAX_PREDICTIONS},
            "messages": [
                {"role":"system","content":"Выбери класс объекта, о количестве или наличии которого спрашивают. Котята относятся к классу кошка. Для общего описания выбери все. Для вопроса про цвет, возраст, действие или другой неизвестный признак выбери недостаточно данных."},
                {"role":"user","content":json.dumps({"вопрос": question, "обнаружено": counts}, ensure_ascii=False)},
            ]})
        target = json.loads(result["message"]["content"])["выбор"]
    except (rag.ModelUnavailable, KeyError, ValueError):
        target = "все"
    words = re.findall(r"[а-яё]+", question.lower())
    aliases = {"кошка": ("кош", "кот"), "собака": ("собак", "собач", "щен", "пёс", "псов"),
               "человек": ("люд", "человек"), "автомобиль": ("машин", "автомобил")}
    mentioned = [label for label in LABELS if any(
        word.startswith(aliases.get(label, (label[:5],))) for word in words)]
    if len(mentioned) == 1 and any(w in words for w in ("сколько", "есть", "количество")):
        target = mentioned[0]
    elif target in LABELS and target not in mentioned:
        target = "все"
    if target == "кошка" and any(word.startswith("котят") or word.startswith("котён") for word in words):
        count = counts.get(target, 0)
        if count % 10 == 1 and count % 100 != 11:
            noun = "котёнок"
        elif 2 <= count % 10 <= 4 and not 12 <= count % 100 <= 14:
            noun = "котёнка"
        else:
            noun = "котят"
        return f"{count} {noun}.", counts
    if target in LABELS:
        return f"Обнаружено объектов класса «{target}» — {counts.get(target, 0)}.", counts
    if target == "недостаточно данных":
        return "По списку обнаруженных объектов это определить нельзя. " + summary, counts
    return summary, counts
