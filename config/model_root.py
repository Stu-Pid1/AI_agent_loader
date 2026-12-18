"""The one place that decides where ALL AI models live.

    <root>/                  Hugging Face downloads (models--org--name/ ...)
    <root>/ollama/models/    Ollama's models (OLLAMA_MODELS points here)

Default root: /run/media/stu/fast_1T_a/AI on Linux, G:\\AI on Windows. Changing the folder in
the web interface saves it to user_settings.json under a per-OS key (so one settings file can
be shared between Linux and Windows) and points Ollama at <root>/ollama/models as well.
The AI_MODELS_DIR environment variable overrides both.

Standard library only: the standalone Ollama Control server imports this too.
"""
import json
import os
from pathlib import Path

IS_WINDOWS = os.name == "nt"
DEFAULT_ROOT = r"G:\AI" if IS_WINDOWS else "/run/media/stu/fast_1T_a/AI"
SETTINGS_FILE = Path(__file__).resolve().parent.parent / "user_settings.json"
KEY = "models_root_windows" if IS_WINDOWS else "models_root_linux"
LEGACY_KEY = "download_dir"   # old single key; it mixed up OSes and drives, so it is no longer read


def load_settings(path: Path = SETTINGS_FILE) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def configured_root(settings_file: Path = SETTINGS_FILE) -> Path:
    return Path(os.environ.get("AI_MODELS_DIR") or load_settings(settings_file).get(KEY) or DEFAULT_ROOT)


def save_root(root, settings_file: Path = SETTINGS_FILE) -> None:
    data = load_settings(settings_file)
    data[KEY] = str(root)
    data.pop(LEGACY_KEY, None)
    Path(settings_file).write_text(json.dumps(data, indent=2), encoding="utf-8")


def ollama_dir(root=None) -> Path:
    """Where Ollama should keep its models for this root."""
    return Path(root or configured_root()) / "ollama" / "models"
