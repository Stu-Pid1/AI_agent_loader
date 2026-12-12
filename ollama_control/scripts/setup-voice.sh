#!/bin/bash
# Installs local voice support for Ollama Control (no root needed):
#   faster-whisper (speech-to-text) + Piper (text-to-speech), a Whisper model and two voices.
# Downloads roughly: packages ~250 MB, Whisper "small" ~460 MB, voices ~60 MB each.
#
#   bash setup-voice.sh                 own venv at ~/.local/share/ollama-control/venv
#                                       (used by the standalone server / desktop launcher)
#   bash setup-voice.sh /path/to/python install into another Python, e.g. AI Agent Loader's venv
#
# More voices: https://huggingface.co/rhasspy/piper-voices  (ids like en_GB-alba-medium), then
#   <python> -c "from ollama_control import voice; voice.download_voice('en_GB-alba-medium')"
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DATA="${OLLAMA_VOICE_DIR:-$HOME/.local/share/ollama-control}"
PY="${1:-}"
if [ -z "$PY" ]; then
  python3 -m venv "$DATA/venv"
  PY="$DATA/venv/bin/python"
fi
"$PY" -m pip install -q -U pip
"$PY" -m pip install -q faster-whisper piper-tts
cd "$REPO"
"$PY" - <<'PYEOF'
from ollama_control import voice
for v in ("en_GB-alan-medium", "en_US-lessac-medium"):
    print("voice:", v); voice.download_voice(v)
print("Whisper model:", voice.STT_MODEL, "(first download can take a minute)")
voice._load_stt()
print("Ready:", voice.status())
PYEOF
echo "Done. Restart Ollama Control (or AI Agent Loader) to use voice."
