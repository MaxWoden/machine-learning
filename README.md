# Контур

Локальное веб-приложение для работы с текстом, фото, голосом и ИИ-аватаром. Отдельная вкладка «Грибы» использует обученную ResNet-18 на 12 видов. Веса этой модели входят в репозиторий.

## Быстрый запуск

На компьютере с установленными зависимостями и запущенным PostgreSQL выполните команду из папки проекта.

```bash
bash web/start.sh
```

Откройте [Контур](http://127.0.0.1:5173). Команда запускает интерфейс и шлюз. `Ctrl+C` останавливает запущенные скриптом процессы.

## Первая установка

**1. Подготовьте окружение.** Понадобятся Python 3.11, Node.js 22.12+, PostgreSQL с расширением pgvector и Ollama. Перед выполнением команд запустите PostgreSQL. [Установка pgvector](https://github.com/pgvector/pgvector#installation) · [Ollama для macOS](https://docs.ollama.com/macos)

```bash
git clone https://github.com/MaxWoden/machine-learning.git
cd machine-learning

python3.11 -m venv .venv
.venv/bin/python -m pip install -r web/backend/requirements.txt
npm ci --prefix web/frontend

createdb kontur_rag
psql -d kontur_rag -c 'CREATE EXTENSION IF NOT EXISTS vector'
```

Если база `kontur_rag` уже создана, переходите сразу к команде `psql`.

**2. Загрузите модели для текста.** Откройте приложение Ollama или запустите `ollama serve` в отдельном терминале. Команды загрузки выполните из папки проекта.

```bash
ollama pull qwen2.5:3b
ollama pull bge-m3
```

**3. Подключите анализ фото, голос и аватар.** Эти команды подготовят остальные модели и окружения для всех пяти вкладок.

```bash
mkdir -p .local/vision .local/avatar
curl -fL 'https://huggingface.co/deepghs/yolos/resolve/b615b80/yolo11n/model.onnx' \
  -o .local/vision/yolo11n.onnx
curl -fL 'https://huggingface.co/bluefoxcreation/Wav2lip-Onnx/resolve/main/wav2lip_gan.onnx' \
  -o .local/avatar/wav2lip.onnx

python3.11 -m venv .local/whisper-env
.local/whisper-env/bin/python -m pip install -r web/speech/requirements-whisper.txt
python3.11 -m venv .local/speech-env
.local/speech-env/bin/python -m pip install -r web/speech/requirements.txt
python3.11 -m venv .local/wav2lip-env
.local/wav2lip-env/bin/python -m pip install -r web/wav2lip/requirements.txt
bash web/speech/download.sh
```

**4. Запустите проект** командой `bash web/start.sh`. Для аватара загрузите портрет в одноимённой вкладке. Готовность сервисов можно проверить через [локальный /api/health](http://127.0.0.1:5173/api/health).

## Где смотреть код

| Путь | Что внутри |
|---|---|
| [web/frontend/](web/frontend/) | Интерфейс React |
| [web/backend/](web/backend/) | Шлюз FastAPI, RAG, обработка фото и история |
| [web/mushrooms/](web/mushrooms/) | Веса ResNet-18, порог отказа и справочник видов |
| [coursework/](coursework/README.md) | Код обучения, манифест данных и метрики |
| [evaluation/](evaluation/) | Проверка RAG и результаты |
