#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PROFILE="${PROFILE:-debug}"
LISTEN_HOST="${LISTEN_HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
BACKEND="${BACKEND:-mock}"
MODEL="${MODEL:-~/MLXModels/mlx-community/gemma-3n-E4B-it-lm-4bit}"

swift_build() {
  if [[ "$PROFILE" == "release" ]]; then
    swift build -c release
  else
    swift build
  fi
}

if [[ "${NO_BUILD:-0}" != "1" ]]; then
  echo "[dev] building ane-llm ($PROFILE) ..."
  swift_build
fi

BIN_PATH="$ROOT_DIR/.build/$PROFILE/ane-llm"
if [[ ! -x "$BIN_PATH" ]]; then
  echo "[dev] binary missing, building now ..."
  swift_build
fi

CMD=(
  "$BIN_PATH"
  "--host" "$LISTEN_HOST"
  "--port" "$PORT"
  "--backend" "$BACKEND"
)

case "$BACKEND" in
  coreml-gemma|coreml-gemma-kv)
    if [[ "$MODEL" == hf://* ]]; then
      echo "[dev] using Hugging Face model spec: $MODEL"
      echo "[dev] note: repository must contain .mlmodelc/.mlpackage/.mlmodel for CoreML backends."
    else
      if [[ ! -e "$MODEL" ]]; then
        echo "[dev] model path not found: $MODEL" >&2
        exit 1
      fi
      # Fast preflight: CoreML backends need compiled model artifacts.
      if [[ -d "$MODEL" ]]; then
        if ! find "$MODEL" -maxdepth 4 -type d \( -name '*.mlmodelc' -o -name '*.mlpackage' \) | head -n 1 | grep -q .; then
          echo "[dev] no .mlmodelc/.mlpackage found under: $MODEL" >&2
          echo "[dev] tip: use BACKEND=mock for local API smoke test, or point MODEL to a compiled CoreML artifact." >&2
          exit 1
        fi
      elif [[ "$MODEL" != *.mlmodelc && "$MODEL" != *.mlpackage && "$MODEL" != *.mlmodel ]]; then
        echo "[dev] unsupported model file: $MODEL" >&2
        echo "[dev] expected .mlmodelc/.mlpackage/.mlmodel for CoreML backends." >&2
        exit 1
      fi
    fi
    CMD+=("--model" "$MODEL")
    ;;
esac

CMD+=("$@")

echo "[dev] starting: ${CMD[*]}"
exec "${CMD[@]}"
