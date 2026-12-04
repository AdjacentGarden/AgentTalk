#!/usr/bin/env bash
set -euo pipefail

ROOT="/data0/rundong/voice-lab/smart_duplex_embodied_v7"
PY="/data0/rundong/voice-lab/envs/bootstrap/bin/python"
PID_FILE="$ROOT/run/https_proxy_18427.pid"
LOG_FILE="$ROOT/logs/https_proxy_18427.log"
mkdir -p "$ROOT/run" "$ROOT/logs"

cmd="${1:-start}"

stop_proxy() {
  local pid=""
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  fi
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
    pid="$(pgrep -f '/smart_duplex_embodied_v7/scripts/https_proxy_18427\.py' | head -n 1 || true)"
  fi
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 20); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.1
    done
    kill -9 "$pid" 2>/dev/null || true
  fi
  rm -f "$PID_FILE"
}

case "$cmd" in
  stop)
    stop_proxy
    echo "stopped"
    ;;
  start|restart)
    stop_proxy
    nohup "$PY" -u "$ROOT/scripts/https_proxy_18427.py" >>"$LOG_FILE" 2>&1 </dev/null &
    pid=$!
    echo "$pid" >"$PID_FILE"
    echo "started pid=$pid log=$LOG_FILE"
    ;;
  status)
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "running pid=$(cat "$PID_FILE")"
      curl -sk https://127.0.0.1:18427/health || true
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
