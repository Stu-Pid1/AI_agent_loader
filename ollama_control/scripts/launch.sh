#!/bin/bash
# Start standalone Ollama Control: closes any older copy that is still running,
# then opens the page in your browser. (Inside AI Agent Loader: http://127.0.0.1:7860/ollama/)
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY=python3   # use the voice venv from setup-voice.sh if there is one
VENV="${OLLAMA_VOICE_DIR:-$HOME/.local/share/ollama-control}/venv/bin/python"
[ -x "$VENV" ] && PY="$VENV"
cd "$REPO" && nohup "$PY" -m ollama_control.standalone >/tmp/ollama-control.log 2>&1 &
