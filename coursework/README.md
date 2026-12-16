# Курсовая часть «Контура»

Вкладка «Грибы» использует обученную ResNet-18 на 12 видов. В [общем пакете модели](../web/mushrooms/) лежат готовый TorchScript, параметры предобработки и порог отказа, а также справочник видов. Для запуска вкладки достаточно [обычного запуска «Контура»](../README.md#первая-установка).

## Код и результаты

| Файл | Назначение |
|---|---|
| [ml/train.py](ml/train.py) | Обучение классификационной головы и дообучение последнего остаточного блока |
| [ml/evaluate.py](ml/evaluate.py) | Выбор модели и порога по валидации, оценка на тесте, экспорт TorchScript |
| [training.json](artifacts/runs/training.json) | Параметры и результаты обучения по эпохам |
| [evaluation.json](artifacts/deployment/evaluation.json) | Метрики по двум режимам и параметры выбранной модели |
| [confusion.png](artifacts/deployment/confusion.png) | Матрица ошибок выбранной модели |
| [predictions-finetuned.csv](artifacts/deployment/predictions-finetuned.csv) | Ответы модели по каждому тестовому снимку |
| [REPORT.md](REPORT.md) | Сводка эксперимента, ограничения и примеры для демонстрации |

## Данные

[Манифест эксперимента](data/manifest.csv) фиксирует 1 726 фотографий, метки, разбиение по наблюдениям, ссылки на исходники, авторов и сведения о лицензиях из источников. Идентификаторы грибных наблюдений взяты из DF24-Mini, фотографии получены из Датского грибного атласа через GBIF. Снимки растений и птиц получены из iNaturalist. Размеры выборок и проверка дубликатов сохранены в [checks.json](data/checks.json).

В пакет входят манифест, контрольные суммы и код подготовки данных. Файлы фотографий для повторения эксперимента кладутся в `coursework/data/images/` по относительным путям из манифеста. Если сохранена исходная выборка, скопируйте из неё папку `images`. Для проверки точного совпадения файлов и проверки разбиения выполните из папки `coursework`:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
(cd data && shasum -a 256 -c images.sha256)
.venv/bin/python scripts/prepare_dataset.py check --output data
.venv/bin/python scripts/validate_catalog.py \
  --manifest data/manifest.csv --catalog ../web/mushrooms/species.json
```

Для нового сбора используйте [метаданные DF24-Mini](https://ptak.felk.cvut.cz/plants/DanishFungiDataset/DanishFungi2024-Mini.zip) и скрипты ниже. Скрипты пишут новый манифест в отдельный каталог. Часть исходных ссылок со временем может измениться, поэтому метрики нового сбора нужно привязывать к его манифесту. Условия и атрибуцию проверяйте у [Danish Fungi Dataset](https://github.com/BohemianVRA/DanishFungiDataset#license), [Датского атласа в GBIF](https://doi.org/10.15468/zn159h) и по записям [iNaturalist](data/ood-other.csv).

```bash
mkdir -p artifacts/reproduced/data/raw
curl -fL 'https://ptak.felk.cvut.cz/plants/DanishFungiDataset/DanishFungi2024-Mini.zip' \
  -o artifacts/reproduced/data/raw/df24-mini.zip
.venv/bin/python scripts/fetch_ood_other.py --data-root artifacts/reproduced/data
.venv/bin/python scripts/fetch_df_observations.py \
  --metadata artifacts/reproduced/data/raw/df24-mini.zip \
  --ood-csv artifacts/reproduced/data/ood-other.csv \
  --output artifacts/reproduced/data
```

## Повторное обучение

Используйте окружение `.venv` в папке `coursework`. В примере используется сохранённая выборка `data`. Для нового сбора поменяйте `dataset` на `artifacts/reproduced/data`.

```bash
dataset=data
.venv/bin/python -m ml.train --manifest "$dataset/manifest.csv" --data-root "$dataset" \
  --runs artifacts/reproduced/runs --device auto --seed 42 \
  --image-size 160 --head-epochs 16 --finetune-epochs 8
MPLBACKEND=Agg .venv/bin/python -m ml.evaluate \
  --manifest "$dataset/manifest.csv" --data-root "$dataset" \
  --runs artifacts/reproduced/runs --output artifacts/reproduced/deployment \
  --catalog ../web/mushrooms/species.json --device cpu --plot
```

При первом обучении PyTorch скачает начальные веса ImageNet. Для запуска с уже скачанными весами укажите `--imagenet-weights ПУТЬ`. Исходный прогон обучения выполнен на Apple Silicon с MPS. Результаты нового прогона и экспорт сохраняются в `artifacts/reproduced/`.
