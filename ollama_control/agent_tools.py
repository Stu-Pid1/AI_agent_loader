"""Tools the agent may ask for. NOTHING here runs on its own: the browser shows every
call to you first, you approve (optionally after editing it), and only then does the
page POST it to /api/tool/run.

To add a tool: add an entry to TOOLS (the schema the model sees) and a function in RUNNERS.
Then list its name in an agent's "tools" in agents/*.json and click ↻ GUI.
"""
import difflib, os, subprocess

HOME = os.path.expanduser("~")
MAX_OUT = 20000  # characters of output handed back to the model

TOOLS = {
    "run_command": {
        "description": "Run a bash command on the user's Linux PC (Ubuntu) and get stdout/stderr. "
                       "The user reviews and may edit or refuse every command before it runs. "
                       "No interactive input is possible; sudo needs a password and will fail.",
        "parameters": {"type": "object", "required": ["command"], "properties": {
            "command": {"type": "string", "description": "The bash command line"},
            "cwd": {"type": "string", "description": "Working directory (default: home)"}}},
    },
    "read_file": {
        "description": "Read a text file from the user's PC.",
        "parameters": {"type": "object", "required": ["path"], "properties": {
            "path": {"type": "string", "description": "Absolute path or ~/..."}}},
    },
    "write_file": {
        "description": "Create or overwrite a text file on the user's PC with the given content.",
        "parameters": {"type": "object", "required": ["path", "content"], "properties": {
            "path": {"type": "string", "description": "Absolute path or ~/..."},
            "content": {"type": "string", "description": "The full new file content"}}},
    },
}


def schema(names):
    return [{"type": "function", "function": {"name": n, **TOOLS[n]}} for n in names if n in TOOLS]


def _path(p):
    return os.path.abspath(os.path.expanduser(p or ""))


def _clip(s):
    return s if len(s) <= MAX_OUT else s[:MAX_OUT] + f"\n…[truncated, {len(s) - MAX_OUT} more chars]"


def run_command(args, timeout=120):
    cwd = _path(args.get("cwd") or HOME)
    try:
        p = subprocess.run(["bash", "-c", args["command"]], cwd=cwd, capture_output=True, text=True,
                           timeout=timeout, stdin=subprocess.DEVNULL)
        out = (p.stdout or "") + (("\n[stderr]\n" + p.stderr) if p.stderr else "")
        return {"ok": p.returncode == 0, "output": _clip(out.strip() or "(no output)") + f"\n[exit code {p.returncode}]"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "output": f"[timed out after {timeout}s]"}
    except Exception as e:
        return {"ok": False, "output": f"[error: {e}]"}


def read_file(args, **_):
    try:
        with open(_path(args["path"]), errors="replace") as f:
            return {"ok": True, "output": _clip(f.read())}
    except Exception as e:
        return {"ok": False, "output": f"[error: {e}]"}


def write_file(args, **_):
    p = _path(args["path"])
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(args.get("content", ""))
        return {"ok": True, "output": f"wrote {len(args.get('content', ''))} chars to {p}"}
    except Exception as e:
        return {"ok": False, "output": f"[error: {e}]"}


RUNNERS = {"run_command": run_command, "read_file": read_file, "write_file": write_file}


def run(name, args, timeout=120):
    if name not in RUNNERS:
        return {"ok": False, "output": f"[unknown tool {name}]"}
    return RUNNERS[name](args, timeout=timeout)


def preview(name, args):
    """Extra context shown on the approval card (never executes anything)."""
    if name == "write_file":
        p = _path(args.get("path"))
        old = ""
        if os.path.exists(p):
            try:
                old = open(p, errors="replace").read()
            except Exception as e:
                return {"text": f"(cannot read existing file: {e})"}
        diff = "".join(difflib.unified_diff(old.splitlines(True), args.get("content", "").splitlines(True),
                                            fromfile=p if old else "/dev/null", tofile=p))
        return {"text": diff or "(no change)", "exists": bool(old)}
    if name in ("read_file",):
        p = _path(args.get("path"))
        return {"text": f"{p}  ({os.path.getsize(p)} bytes)" if os.path.exists(p) else f"{p}  (does not exist)"}
    if name == "run_command":
        return {"text": "in " + _path(args.get("cwd") or HOME)}
    return {"text": ""}
