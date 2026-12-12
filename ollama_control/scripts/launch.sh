#!/bin/bash
# Start standalone Ollama Control (if not already running) and open it in the browser.
# "restart" argument: stop the running server first (to pick up Python edits).
# (Inside AI Agent Loader the same pages are at http://127.0.0.1:7860/ollama/.)
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
URL=http://127.0.0.1:${OLLAMA_GUI_PORT:-8790}
if [ "${1:-}" = restart ]; then
  curl -s -X POST -H 'X-Ollama-GUI: 1' "$URL/api/quit" >/dev/null 2>&1; sleep 0.5
fi
if ! curl -s -o /dev/null "$URL/api/status"; then
  PY=python3   # use the voice venv from setup-voice.sh if there is one
  VENV="${OLLAMA_VOICE_DIR:-$HOME/.local/share/ollama-control}/venv/bin/python"
  [ -x "$VENV" ] && PY="$VENV"
  cd "$REPO" && nohup "$PY" -m ollama_control.standalone >/tmp/ollama-control.log 2>&1 &
  for i in $(seq 1 30); do curl -s -o /dev/null "$URL/api/status" && break; sleep 0.2; done
fi
xdg-open "$URL" >/dev/null 2>&1 &
