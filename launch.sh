#!/usr/bin/env bash
# Start AI Agent Loader (the full app: all tabs incl. Ollama) with the project's venv.
# Closes an older copy still running, then opens http://127.0.0.1:7860 in your browser.
# Output goes to ~/.cache/ai-agent-loader.log.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
PY=venv/bin/python
[ -x "$PY" ] || PY=.venv/bin/python
if [ ! -x "$PY" ]; then
    notify-send "AI Agent Loader" "No venv found in $(pwd). See README (Linux setup)." 2>/dev/null
    echo "No venv in $(pwd)/venv" >&2; exit 1
fi
mkdir -p ~/.cache
exec "$PY" app.py "$@" >> ~/.cache/ai-agent-loader.log 2>&1
