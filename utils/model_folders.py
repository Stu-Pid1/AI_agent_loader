"""Model-folder helpers: sensible suggestions for this machine and a sanity check, so a
path like G:\\AI (from a Windows copy of user_settings.json) isn't used on Linux."""
import os
import re
import shutil
import sys
from pathlib import Path
from typing import List, Tuple

_WINDOWS_PATH = re.compile(r"^[A-Za-z]:[\\/]|\\")


def looks_like_windows_path(path: str) -> bool:
    return sys.platform != "win32" and bool(_WINDOWS_PATH.search(path or ""))


def check_folder(path: str) -> Path:
    """Expand ~ and $VARS and check the folder is usable. Raises ValueError with a plain reason."""
    path = (path or "").strip().strip('"').strip("'")
    if not path:
        raise ValueError("Please enter a folder.")
    if looks_like_windows_path(path):
        raise ValueError(f"'{path}' is a Windows path. On Linux use a path like "
                         "/run/media/<you>/<drive>/AI or ~/models (pick one from the list).")
    p = Path(os.path.expandvars(path)).expanduser()
    if not p.is_absolute():
        raise ValueError(f"'{path}' is not a full path; start it with / or ~/")
    p = p.resolve()
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise ValueError(f"Can't create {p}: {e.strerror or e}")
    if not os.access(p, os.W_OK):
        raise ValueError(f"{p} is not writable for your user.")
    return p


def _free(p: Path) -> str:
    probe = p
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return f"{shutil.disk_usage(probe).free / 1e9:,.0f} GB free"
    except OSError:
        return "free space unknown"


def suggested_folders(current: str) -> List[Tuple[str, str]]:
    """(label, path) choices: the current folder, the Hugging Face default, and an AI folder on each mounted drive."""
    seen, out = set(), []

    def add(path, why):
        p = Path(path).expanduser()
        if str(p) in seen:
            return
        seen.add(str(p))
        exists = "" if p.exists() else ", will be created"
        out.append((f"{p}   ({why}, {_free(p)}{exists})", str(p)))

    from config.model_root import DEFAULT_ROOT
    if current and not looks_like_windows_path(current):
        add(current, "current" + (", standard" if Path(current) == Path(DEFAULT_ROOT) else ""))
    add(DEFAULT_ROOT, "standard: all models + Ollama")
    if sys.platform != "win32":
        user = os.environ.get("USER", "")
        for root in (f"/run/media/{user}", f"/media/{user}", "/mnt"):
            try:
                drives = sorted(d for d in Path(root).iterdir() if d.is_dir() and os.access(d, os.W_OK))
            except OSError:
                continue
            for d in drives:
                for name in ("AI", "ai", "models", "Models"):
                    if (d / name).is_dir():
                        add(d / name, f"drive {d.name}")
                        break
                else:
                    add(d / "AI", f"drive {d.name}")
    add(Path.home() / ".cache" / "huggingface" / "hub", "Hugging Face default")
    add(Path.home() / "models", "home folder")
    return out
