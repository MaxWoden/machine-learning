#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
settings="$(python3 -m web.backend.config --speech-files)"
while IFS='=' read -r name value; do
  printf -v "$name" '%s' "$value"
done <<< "$settings"
download() {
  local url="$1" path="$2"
  mkdir -p "$(dirname "$path")"
  [[ -s "$path" ]] && return 0
  curl -fL --retry 3 "$url" -o "$path.part"
  mv "$path.part" "$path"
}
for file in config.json vocabulary.txt tokenizer.json model.bin; do
  download "https://huggingface.co/Systran/faster-whisper-base/resolve/main/$file" "$WHISPER_MODEL_PATH/$file"
done
for file in config.yaml pytorch_model.bin; do
  download "https://huggingface.co/charactr/vocos-mel-24khz/resolve/main/$file" "$TTS_VOCODER_PATH/$file"
done
f5_base=https://huggingface.co/Misha24-10/F5-TTS_RUSSIAN/resolve/main/F5TTS_v1_Base
download "$f5_base/vocab.txt" "$TTS_VOCAB_FILE"
download "$f5_base/model_240000_inference.safetensors" "$TTS_CKPT_FILE"
