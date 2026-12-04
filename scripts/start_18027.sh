#!/usr/bin/env bash
set -euo pipefail

ROOT="/data0/rundong/voice-lab/smart_duplex_embodied_v7"
PY="/data0/rundong/voice-lab/envs/smart-duplex/bin/python"
CLOUD_CFG="/data0/rundong/voice-lab/configs/cloud-providers.json"
PID_FILE="$ROOT/run/server_18027.pid"
LOG_FILE="$ROOT/logs/server_18027.log"
mkdir -p "$ROOT/run" "$ROOT/logs"

cmd="${1:-start}"

stop_srv() {
  local pid=""
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  fi
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
    pid="$(pgrep -f '/smart_duplex_embodied_v7/server/smart_duplex_embodied_server\.py' | head -n 1 || true)"
  fi
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 30); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.2
    done
    if kill -0 "$pid" 2>/dev/null; then
      kill -9 "$pid" 2>/dev/null || true
    fi
  fi
  rm -f "$PID_FILE"
}

load_maas_env() {
  export VOICE_LAB_SMART_DUPLEX=1
  export SMART_DUPLEX_EMBODIED_HOST="127.0.0.1"
  export SMART_DUPLEX_EMBODIED_PORT="18027"
  if [[ -f "$CLOUD_CFG" ]]; then
    if [[ -z "${DASHSCOPE_API_KEY:-}" ]]; then
      DASHSCOPE_API_KEY="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["qwen"]["api_key"])' "$CLOUD_CFG")"
      export DASHSCOPE_API_KEY
    fi
    if [[ -z "${CLOUD_OMNI_API_KEY:-}" ]]; then
      export CLOUD_OMNI_API_KEY="$DASHSCOPE_API_KEY"
    fi
    if [[ -z "${QWEN_REALTIME_URL:-}" ]]; then
      QWEN_REALTIME_URL="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["qwen"]["url"])' "$CLOUD_CFG")"
      export QWEN_REALTIME_URL
    fi
    if [[ -z "${EMBODIED_PLANNER_BASE_URL:-}" ]]; then
      export EMBODIED_PLANNER_BASE_URL="https://maas.qianwenaiapi.com/compatible-mode/v1"
    fi
    if [[ -z "${EMBODIED_PLANNER_BACKUP_URL:-}" ]]; then
      export EMBODIED_PLANNER_BACKUP_URL="https://maas.qianwenaiapi.com/compatible-mode/v1"
    fi
  fi
}

case "$cmd" in
  stop)
    stop_srv
    echo "stopped"
    ;;
  restart|start)
    stop_srv
    load_maas_env
    nohup "$PY" -u "$ROOT/server/smart_duplex_embodied_server.py" >>"$LOG_FILE" 2>&1 </dev/null &
    pid=$!
    echo "$pid" >"$PID_FILE"
    echo "started pid=$pid log=$LOG_FILE"
    ;;
  status)
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "running pid=$(cat "$PID_FILE")"
      curl -s http://127.0.0.1:18027/health || true
      echo ""
    else
      echo "not running"
      exit 1
    fi
    ;;
  *)
    echo "Usage: $0 {start|stop|restart|status}"
    exit 2
    ;;
esac
