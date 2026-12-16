#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
settings="$(python3 -m web.backend.config --launch)"
while IFS='=' read -r name value; do
  printf -v "$name" '%s' "$value"
done <<< "$settings"

pids=()
stop() {
  for pid in "${pids[@]:-}"; do
    if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi
  done
  for pid in "${pids[@]:-}"; do
    if [[ -n "$pid" ]]; then wait "$pid" 2>/dev/null || true; fi
  done
}
trap stop EXIT
trap 'exit 130' INT TERM HUP

up() { curl --noproxy '*' -fsS --max-time 2 "$1" >/dev/null 2>&1; }
wait_for() {
  local url="$1" pid="$2" i
  for ((i=0;i<180;i++)); do
    up "$url" && return 0
    kill -0 "$pid" 2>/dev/null || { echo "Сервис завершился при запуске. Проверьте сообщение выше." >&2; return 1; }
    sleep 1
  done
  echo "Истекло время запуска $url" >&2
  return 1
}

if ! pg_isready -q -t 2 -d "$DATABASE_URL"; then
  echo "PostgreSQL недоступен. Запустите локальный сервер базы и повторите запуск." >&2
  exit 1
fi

start_speech() {
  local python="$1" module="$2" port="$3" check="$4" name="$5" pid
  if up "$check"; then return; fi
  if [[ ! -x "$python" ]]; then
    echo "$name недоступен. Создайте окружение по инструкции в README." >&2
    return
  fi
  if [[ "$ALLOW_MODEL_DOWNLOADS" == 0 ]]; then
    local -x HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  fi
  "$python" -m uvicorn "$module:app" --host 127.0.0.1 --port "$port" &
  pid=$!
  pids+=("$pid")
  if ! wait_for "$check" "$pid"; then
    echo "$name недоступен. Контур запустится с остальными сервисами." >&2
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    unset "pids[$((${#pids[@]}-1))]"
  fi
}

if ! up "$OLLAMA_URL/api/tags"; then
  if [[ -x "$OLLAMA_BUNDLED" ]]; then
    runner="$OLLAMA_BUNDLED"
  else
    runner="$(command -v ollama)" || { echo "Установите Ollama по инструкции в README." >&2; exit 1; }
  fi
  if [[ -n "$OLLAMA_MODEL_DIR" ]]; then export OLLAMA_MODELS="$OLLAMA_MODEL_DIR"; fi
  OLLAMA_HOST="127.0.0.1:$OLLAMA_PORT" OLLAMA_NO_CLOUD=1 OLLAMA_NUM_PARALLEL=1 "$runner" serve &
  pid=$!; pids+=("$pid")
  wait_for "$OLLAMA_URL/api/tags" "$pid"
fi

start_speech "$WHISPER_PYTHON" web.speech.whisper_service "$WHISPER_PORT" "$WHISPER_URL/v1/models" Whisper
start_speech "$TTS_PYTHON" web.speech.tts_service "$TTS_PORT" "$TTS_URL/health" F5-TTS

if ! up "$GATEWAY_URL/openapi.json"; then
  "$GATEWAY_PYTHON" -m uvicorn web.backend.server:app --host 127.0.0.1 --port "$GATEWAY_PORT" &
  pid=$!; pids+=("$pid")
  wait_for "$GATEWAY_URL/openapi.json" "$pid"
fi

if ! up "$FRONTEND_URL"; then
  if [[ ! -x web/frontend/node_modules/.bin/vite ]]; then
    npm --prefix web/frontend ci
  fi
  (cd web/frontend && export KONTUR_GATEWAY_URL="$GATEWAY_URL" && exec ./node_modules/.bin/vite --host 127.0.0.1 --port "$FRONTEND_PORT" --strictPort) &
  pid=$!; pids+=("$pid")
  wait_for "$FRONTEND_URL" "$pid"
fi
if (( ${#pids[@]} == 0 )); then
  echo "Сервисы Контура уже запущены."
  exit 0
fi
echo "Контур открыт по адресу $FRONTEND_URL/"
echo "Ctrl+C остановит только процессы, созданные этим запуском."
wait
