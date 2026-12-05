#!/bin/bash
# house_sidecar.sh — start/stop/status control for the local mlx_lm.server sidecar.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="$HERE/logs/house_sidecar.pid"
SRV_LOG="$HERE/logs/house_sidecar.log"
EVENT_LOG="$HERE/logs/house_local.jsonl"
PORT="${HOUSE_SIDECAR_PORT:-8765}"
MODEL_BIN="$HERE/.venv-mlx/bin/mlx_lm.server"
MODEL_DIR="$HERE/models/qwen3-1.7b-4bit"
ADAPTER_DIR="$HERE/models/qwen-adapter-house/best"
READY_TIMEOUT=90

mkdir -p "$HERE/logs"

http_code() {
  curl -s -m 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/v1/models" 2>/dev/null
}

is_ready() {
  [ "$(http_code)" = "200" ]
}

read_pid() {
  if [ -f "$PID_FILE" ]; then
    cat "$PID_FILE" 2>/dev/null
  fi
}

pid_alive() {
  [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null
}

append_event() {
  local state="$1"
  local ts
  ts="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf '{"ev":"sidecar","ts":"%s","state":"%s"}\n' "$ts" "$state" >> "$EVENT_LOG"
}

tail_srv_log() {
  if [ -f "$SRV_LOG" ]; then
    tail -n 20 "$SRV_LOG" >&2
  else
    printf 'no server log at %s\n' "$SRV_LOG" >&2
  fi
}

cmd_status() {
  if is_ready; then
    printf 'ready\n'
    exit 0
  fi
  local pid
  pid="$(read_pid)"
  if pid_alive "$pid"; then
    printf 'starting\n'
    exit 2
  fi
  printf 'down\n'
  exit 1
}

cmd_start() {
  if is_ready; then
    printf 'ready\n'
    exit 0
  fi

  if [ ! -x "$MODEL_BIN" ]; then
    printf 'house_sidecar: missing server binary: %s\n' "$MODEL_BIN" >&2
    exit 1
  fi
  if [ ! -d "$MODEL_DIR" ]; then
    printf 'house_sidecar: missing model dir: %s\n' "$MODEL_DIR" >&2
    exit 1
  fi
  if [ ! -d "$ADAPTER_DIR" ]; then
    printf 'house_sidecar: missing adapter dir: %s\n' "$ADAPTER_DIR" >&2
    exit 1
  fi

  local avail_kb
  avail_kb="$(df -k / | awk 'NR==2 {print $4}')"
  if [ "${avail_kb:-0}" -lt 3145728 ] 2>/dev/null; then
    printf 'house_sidecar: low free disk on / (%s KiB available, need >= 3145728)\n' "${avail_kb:-unknown}" >&2
    exit 1
  fi

  # A server that is still loading must not get a second ~1.8 GB twin: wait for it instead.
  local pid
  pid="$(read_pid)"
  if ! { pid_alive "$pid" && ps -p "$pid" -o command= 2>/dev/null | grep -q 'mlx_lm.server'; }; then
    nohup "$MODEL_BIN" \
      --model "$MODEL_DIR" \
      --adapter-path "$ADAPTER_DIR" \
      --port "$PORT" \
      --chat-template-args '{"enable_thinking":false}' \
      >> "$SRV_LOG" 2>&1 &
    pid=$!
    printf '%s\n' "$pid" > "$PID_FILE"
    append_event start
  fi

  local waited=0
  while [ "$waited" -lt "$READY_TIMEOUT" ]; do
    if is_ready; then
      printf 'ready\n'
      exit 0
    fi
    if ! pid_alive "$pid"; then
      tail_srv_log
      exit 1
    fi
    sleep 1
    waited=$((waited + 1))
  done

  tail_srv_log
  exit 1
}

cmd_stop() {
  local pid
  pid="$(read_pid)"
  if pid_alive "$pid"; then
    local cmd
    cmd="$(ps -p "$pid" -o command= 2>/dev/null || true)"
    case "$cmd" in
      *mlx_lm.server*)
        kill "$pid" 2>/dev/null || true
        local waited=0
        while [ "$waited" -lt 10 ] && pid_alive "$pid"; do
          sleep 1
          waited=$((waited + 1))
        done
        if pid_alive "$pid"; then
          kill -9 "$pid" 2>/dev/null || true
        fi
        ;;
    esac
  fi
  rm -f "$PID_FILE"
  append_event stop
  printf 'down\n'
  exit 0
}

usage() {
  printf 'usage: %s start|stop|status\n' "$(basename "$0")" >&2
  exit 1
}

case "${1:-}" in
  start)  cmd_start ;;
  stop)   cmd_stop ;;
  status) cmd_status ;;
  *)      usage ;;
esac
