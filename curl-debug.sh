#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

HOST="${LISTEN_HOST:-127.0.0.1}"
PORT="${PORT:-8081}"
BASE_URL="${BASE_URL:-http://${HOST}:${PORT}}"
MODEL_ID="${MODEL_ID:-gemma-local}"
PROMPT="${PROMPT:-hello from curl debug}"
MAX_TOKENS="${MAX_TOKENS:-8}"
TIMEOUT_SECS="${TIMEOUT_SECS:-20}"
START_SERVER="${START_SERVER:-0}"
STREAM_SECONDS="${STREAM_SECONDS:-12}"
STREAM_PROBE_SECONDS="${STREAM_PROBE_SECONDS:-60}"
LOG_FILE="${LOG_FILE:-/tmp/ane-llm-debug.log}"
CURL_CONNECT_TIMEOUT="${CURL_CONNECT_TIMEOUT:-2}"
CURL_MAX_TIME="${CURL_MAX_TIME:-120}"
SERVER_TIMEOUT_MS="${SERVER_TIMEOUT_MS:-120000}"

BACKEND="${BACKEND:-mock}"
MODEL="${MODEL:-~/MLXModels/mlx-community/gemma-3n-E4B-it-lm-4bit}"
NO_BUILD="${NO_BUILD:-0}"
ANE_DEBUG="${ANE_DEBUG:-0}"
ANE_TOKENIZER_BACKEND="${ANE_TOKENIZER_BACKEND:-tokenizers}"
ANE_PYTHON="${ANE_PYTHON:-$(command -v python3 || echo python3)}"

SERVER_PID=""

cleanup() {
  if [[ -n "$SERVER_PID" ]]; then
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[debug] stopping server pid=$SERVER_PID"
      kill "$SERVER_PID" || true
      wait "$SERVER_PID" 2>/dev/null || true
    fi
  fi
}
trap cleanup EXIT

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "[debug] missing required command: $1" >&2
    exit 1
  fi
}

require_cmd curl

check_python_deps() {
  if ! command -v python3 >/dev/null 2>&1; then
    echo "[debug] python3 not found (tokenizer backend may fail for ANEMLL split models)"
    return
  fi

  echo "[debug] python3=$(command -v python3)"
  python3 - <<'PY' || true
import importlib.util
mods = ["transformers", "tokenizers", "sentencepiece"]
for m in mods:
    ok = importlib.util.find_spec(m) is not None
    print(f"[debug] python module {m}: {'ok' if ok else 'missing'}")
PY
}

start_server_if_needed() {
  if [[ "$START_SERVER" != "1" ]]; then
    return
  fi

  echo "[debug] starting server via ./dev.sh ..."
  PORT="$PORT" LISTEN_HOST="$HOST" BACKEND="$BACKEND" MODEL="$MODEL" NO_BUILD="$NO_BUILD" ANE_DEBUG="$ANE_DEBUG" ANE_TOKENIZER_BACKEND="$ANE_TOKENIZER_BACKEND" ANE_PYTHON="$ANE_PYTHON" \
    ./dev.sh --timeout-ms "$SERVER_TIMEOUT_MS" >"$LOG_FILE" 2>&1 &
  SERVER_PID="$!"
  echo "[debug] server pid=$SERVER_PID log=$LOG_FILE"
}

wait_for_health() {
  local deadline=$((SECONDS + TIMEOUT_SECS))
  while (( SECONDS < deadline )); do
    if curl -sS "${BASE_URL}/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.25
  done
  return 1
}

curl_call() {
  local method="$1"
  local path="$2"
  local data="${3:-}"
  local out_file
  out_file="$(mktemp)"

  local code
  local curl_rc=0
  if [[ -n "$data" ]]; then
    code="$(curl -sS -o "$out_file" -w "%{http_code}" \
      -X "$method" "${BASE_URL}${path}" \
      --connect-timeout "$CURL_CONNECT_TIMEOUT" \
      --max-time "$CURL_MAX_TIME" \
      -H "Content-Type: application/json" \
      --data "$data")" || curl_rc=$?
  else
    code="$(curl -sS -o "$out_file" -w "%{http_code}" \
      -X "$method" "${BASE_URL}${path}" \
      --connect-timeout "$CURL_CONNECT_TIMEOUT" \
      --max-time "$CURL_MAX_TIME")" || curl_rc=$?
  fi

  echo
  echo "=== ${method} ${path} (HTTP ${code:-n/a}, curl_rc=${curl_rc}) ==="
  cat "$out_file"
  echo
  rm -f "$out_file"

  if [[ "$curl_rc" -ne 0 ]]; then
    echo "[debug] curl failed for ${method} ${path} (rc=${curl_rc})" >&2
    if [[ -f "$LOG_FILE" ]]; then
      echo "[debug] tail log: $LOG_FILE" >&2
      tail -n 120 "$LOG_FILE" >&2 || true
    fi
    return "$curl_rc"
  fi
}

infer_model_id() {
  local tmp
  tmp="$(mktemp)"
  if curl -sS "${BASE_URL}/v1/models" >"$tmp" 2>/dev/null; then
    if command -v jq >/dev/null 2>&1; then
      local parsed
      parsed="$(jq -r '.data[0].id // empty' "$tmp" 2>/dev/null || true)"
      if [[ -n "$parsed" ]]; then
        MODEL_ID="$parsed"
      fi
    else
      local parsed
      parsed="$(grep -Eo '"id"[[:space:]]*:[[:space:]]*"[^"]+"' "$tmp" | head -n 1 | sed -E 's/.*"id"[[:space:]]*:[[:space:]]*"([^"]+)".*/\1/' || true)"
      if [[ -n "$parsed" ]]; then
        MODEL_ID="$parsed"
      fi
    fi
  fi
  rm -f "$tmp"
}

run_non_stream_chat() {
  local tiny_payload
  tiny_payload="$(cat <<JSON
{"model":"${MODEL_ID}","messages":[{"role":"user","content":"ping"}],"max_tokens":1,"temperature":0.0,"stream":false}
JSON
)"
  curl_call "POST" "/v1/chat/completions" "$tiny_payload"

  local payload
  payload="$(cat <<JSON
{"model":"${MODEL_ID}","messages":[{"role":"system","content":"You are a local debugging assistant."},{"role":"user","content":"${PROMPT}"}],"max_tokens":${MAX_TOKENS},"temperature":0.0,"stream":false}
JSON
)"
  curl_call "POST" "/v1/chat/completions" "$payload"
}

run_stream_probe() {
  local payload
  payload="$(cat <<JSON
{"model":"${MODEL_ID}","messages":[{"role":"user","content":"ping"}],"max_tokens":1,"temperature":0.0,"stream":true}
JSON
)"

  echo
  echo "=== POST /v1/chat/completions (stream probe, max_tokens=1) ==="
  local rc=0
  curl -N -sS \
    --connect-timeout "$CURL_CONNECT_TIMEOUT" \
    --max-time "$STREAM_PROBE_SECONDS" \
    -X POST "${BASE_URL}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    --data "$payload" || rc=$?
  echo
  if [[ "$rc" -ne 0 ]]; then
    echo "[debug] stream probe failed (rc=${rc})" >&2
    if [[ -f "$LOG_FILE" ]]; then
      echo "[debug] tail log: $LOG_FILE" >&2
      tail -n 200 "$LOG_FILE" >&2 || true
    fi
    return "$rc"
  fi
}

run_stream_chat() {
  local payload
  payload="$(cat <<JSON
{"model":"${MODEL_ID}","messages":[{"role":"user","content":"reply with one short sentence"}],"max_tokens":${MAX_TOKENS},"temperature":0.0,"stream":true}
JSON
)"

  echo
  echo "=== POST /v1/chat/completions (stream=true) ==="
  curl -N -sS \
    --connect-timeout "$CURL_CONNECT_TIMEOUT" \
    --max-time "$STREAM_SECONDS" \
    -X POST "${BASE_URL}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    --data "$payload" || true
  echo
}

main() {
  echo "[debug] base_url=${BASE_URL}"
  check_python_deps
  start_server_if_needed

  if ! wait_for_health; then
    echo "[debug] service is not reachable at ${BASE_URL}" >&2
    if [[ -f "$LOG_FILE" ]]; then
      echo "[debug] tail log: $LOG_FILE" >&2
      tail -n 80 "$LOG_FILE" >&2 || true
    fi
    exit 1
  fi

  curl_call "GET" "/health"
  curl_call "GET" "/v1/models"
  infer_model_id
  echo "[debug] using model_id=${MODEL_ID}"
  run_stream_probe
  run_non_stream_chat
  run_stream_chat

  echo
  echo "[debug] done"
}

main "$@"
