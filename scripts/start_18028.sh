#!/usr/bin/env bash
set -euo pipefail
ROOT="/data/zhenghang/smart_duplex_embodied_v10_semantic"
PY="$ROOT/venv/bin/python"
CLOUD_CFG="$ROOT/assets/configs/cloud-providers.json"
PID_FILE="$ROOT/run/server_18028.pid"
LOG_FILE="$ROOT/logs/server_18028.log"
mkdir -p "$ROOT/run" "$ROOT/logs"

cmd="${1:-start}"

stop_srv() {
  local pid=""
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  fi
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
    pid="$(pgrep -f '/smart_duplex_embodied_v(10_semantic|9_v3)/server/smart_duplex_embodied_server\.py' | head -n 1 || true)"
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

load_env() {
  export VOICE_LAB_SMART_DUPLEX=1
  export CUDA_DEVICE_ORDER="PCI_BUS_ID"
  export CUDA_VISIBLE_DEVICES="${EMBODIED_GPU_ID:-0}"
  export EMBODIED_GPU_MEM_FRACTION="${EMBODIED_GPU_MEM_FRACTION:-0.75}"
  export SMART_DUPLEX_EMBODIED_HOST="127.0.0.1"
  export SMART_DUPLEX_EMBODIED_PORT="${SMART_DUPLEX_EMBODIED_PORT:-18028}"
  export VOICE_LAB_ROOT="$ROOT/assets"
  export SMART_DUPLEX_MODEL_ROOT="$ROOT/assets/models"
  export SMART_DUPLEX_VISION_ONNX_DIR="$ROOT/assets/models/vision_onnx"
  export EMBODIED_5STATE_GATE_DIR="${EMBODIED_5STATE_GATE_DIR:-$ROOT/assets/models/Qwen2.5-1.5B-Embodied-5State-Lixiang-v4.3-Semantic}"
  export EMBODIED_VISION_GATE_VETO="${EMBODIED_VISION_GATE_VETO:-0}"
  export EMBODIED_KEYFRAME_MAX_WIDTH="${EMBODIED_KEYFRAME_MAX_WIDTH:-512}"
  export EMBODIED_KEYFRAME_JPEG_QUALITY="${EMBODIED_KEYFRAME_JPEG_QUALITY:-62}"
  export QWEN_REALTIME_CONFIG="$ROOT/assets/configs/qwen-robot-realtime.json"
  export CAMPPLUS_ONNX_PATH="$ROOT/assets/models/campplus.onnx"
  export EMBODIED_VOICEPRINT_ONNX="$ROOT/assets/models/campplus.onnx"
  export EMBODIED_VISION_CUDA="${EMBODIED_VISION_CUDA:-0}"
  export HF_HUB_OFFLINE="1"
  export TRANSFORMERS_OFFLINE="1"
  export TOKENIZERS_PARALLELISM="false"
  export DEEPSEEK_API_KEY_FILE="$ROOT/assets/configs/deepseek-api-key"
  export DEEPSEEK_FLASH_MODEL="deepseek-flash"
  export DEEPSEEK_REASONING_EFFORT="low"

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
    export EMBODIED_PLANNER_BASE_URL="${EMBODIED_PLANNER_BASE_URL:-https://maas.qianwenaiapi.com/compatible-mode/v1}"
    export EMBODIED_PLANNER_BACKUP_URL="${EMBODIED_PLANNER_BACKUP_URL:-https://maas.qianwenaiapi.com/compatible-mode/v1}"
  fi
}

case "$cmd" in
  stop)
    stop_srv
    echo "stopped"
    ;;
  start|restart)
    stop_srv
    load_env
    nohup "$PY" -u "$ROOT/server/smart_duplex_embodied_server.py" >>"$LOG_FILE" 2>&1 </dev/null &
    pid=$!
    echo "$pid" >"$PID_FILE"
    echo "started backend pid=$pid log=$LOG_FILE"
    ;;
  status)
    if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "running pid=$(cat "$PID_FILE")"
      curl -s http://127.0.0.1:18028/health || true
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
