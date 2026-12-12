"""Tools the agent may ask for. NOTHING here runs on its own: the browser shows every
call to you first, you approve (optionally after editing it), and only then does the
page POST it to /api/tool/run.

On top of that, each tool belongs to a CAPABILITY ("terminal", "web", ...) that you can
switch off in the agent page's Permissions panel. A switched-off tool is not offered to
the model at all, and run() refuses it even if something calls the API directly.

To add a tool: add an entry to TOOLS (the schema the model sees), a function in RUNNERS,
and put its name in a CAPABILITIES group (or a new group: it gets its own tick box).
Then list it in an agent's "tools" in agents/*.json and restart.
"""
import difflib
import html
import json
import os
import re
import subprocess
import threading
import urllib.error
import urllib.request
from html.parser import HTMLParser

HOME = os.path.expanduser("~")
MAX_OUT = 20000  # characters of output handed back to the model
DATA = os.path.expanduser(os.environ.get("OLLAMA_VOICE_DIR", "~/.local/share/ollama-control"))
PERMISSIONS_FILE = os.path.join(DATA, "permissions.json")

# Each group gets one Allow tick box in the Permissions panel.
CAPABILITIES = {
    "terminal":    {"label": "Terminal", "help": "Run shell commands as you (never root)",
                    "tools": ["run_command"], "default": True},
    "read_files":  {"label": "Read files", "help": "Read files and list folders",
                    "tools": ["read_file", "list_dir"], "default": True},
    "write_files": {"label": "Write files", "help": "Create or overwrite files (shows a diff first)",
                    "tools": ["write_file"], "default": True},
    "web":         {"label": "Web", "help": "Fetch a web page and read its text",
                    "tools": ["fetch_url"], "default": True},
}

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
    "list_dir": {
        "description": "List the files and folders in a directory on the user's PC (names, sizes, folders marked with /).",
        "parameters": {"type": "object", "required": ["path"], "properties": {
            "path": {"type": "string", "description": "Absolute path or ~/..."}}},
    },
    "write_file": {
        "description": "Create or overwrite a text file on the user's PC with the given content.",
        "parameters": {"type": "object", "required": ["path", "content"], "properties": {
            "path": {"type": "string", "description": "Absolute path or ~/..."},
            "content": {"type": "string", "description": "The full new file content"}}},
    },
    "fetch_url": {
        "description": "Download a web page (http/https) and return its readable text (HTML tags removed). "
                       "Use it to read documentation, articles or APIs. No JavaScript is run.",
        "parameters": {"type": "object", "required": ["url"], "properties": {
            "url": {"type": "string", "description": "Full URL starting with http:// or https://"}}},
    },
}


# ---------- permissions ----------
_lock = threading.Lock()


def tool_capability(name):
    return next((c for c, v in CAPABILITIES.items() if name in v["tools"]), None)


def permissions():
    """{capability: allowed} — missing entries use the capability's default."""
    saved = {}
    try:
        with open(PERMISSIONS_FILE) as f:
            saved = json.load(f)
    except (OSError, ValueError):
        pass
    return {c: bool(saved.get(c, v["default"])) for c, v in CAPABILITIES.items()}


def set_permissions(changes):
    with _lock:
        p = permissions()
        p.update({c: bool(v) for c, v in changes.items() if c in CAPABILITIES})
        os.makedirs(DATA, exist_ok=True)
        tmp = PERMISSIONS_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(p, f, indent=2)
        os.replace(tmp, PERMISSIONS_FILE)
    return p


def allowed(name):
    cap = tool_capability(name)
    return cap is not None and permissions().get(cap, False)


def capabilities_info():
    perms = permissions()
    return [{"id": c, "label": v["label"], "help": v["help"], "tools": v["tools"], "allowed": perms[c]}
            for c, v in CAPABILITIES.items()]


def schema(names):
    return [{"type": "function", "function": {"name": n, **TOOLS[n]}} for n in names if n in TOOLS]


# ---------- runners ----------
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


def list_dir(args, **_):
    p = _path(args.get("path") or HOME)
    try:
        rows = []
        for e in sorted(os.scandir(p), key=lambda e: (not e.is_dir(follow_symlinks=False), e.name.lower())):
            if e.is_dir(follow_symlinks=False):
                rows.append(e.name + "/")
            else:
                try:
                    rows.append(f"{e.name}  ({e.stat(follow_symlinks=False).st_size} bytes)")
                except OSError:
                    rows.append(e.name)
        return {"ok": True, "output": _clip(f"{p}:\n" + ("\n".join(rows) or "(empty)"))}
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


class _Text(HTMLParser):
    """Readable text from HTML: drops scripts/styles, keeps line breaks for block elements."""
    SKIP = {"script", "style", "noscript", "svg", "head"}
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "pre", "table"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip, self.title, self._in_title = [], 0, "", False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        if tag == "title":
            self._in_title = True
        if tag in self.BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self.skip:
            self.out.append(data)


def fetch_url(args, timeout=30):
    url = (args.get("url") or "").strip()
    if not re.match(r"^https?://", url, re.I):
        return {"ok": False, "output": "[error: only http:// and https:// URLs]"}
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) OllamaControl/1.0",
                                               "Accept": "text/html,text/plain,application/json;q=0.9,*/*;q=0.5"})
    try:
        with urllib.request.urlopen(req, timeout=min(timeout, 60)) as r:
            ctype = r.headers.get("Content-Type", "")
            raw = r.read(3_000_000)
            final = r.geturl()
    except urllib.error.HTTPError as e:
        return {"ok": False, "output": f"[HTTP {e.code} {e.reason}] {url}"}
    except Exception as e:
        return {"ok": False, "output": f"[error: {e}]"}
    charset = re.search(r"charset=([\w-]+)", ctype)
    text = raw.decode(charset.group(1) if charset else "utf-8", errors="replace")
    if "html" in ctype or text.lstrip()[:15].lower().startswith(("<!doctype", "<html")):
        p = _Text()
        p.feed(text)
        body = re.sub(r"[ \t\r\f\v]+", " ", "".join(p.out))
        body = re.sub(r"\n\s*\n+", "\n\n", body).strip()
        text = (f"Title: {html.unescape(p.title.strip())}\n" if p.title.strip() else "") + body
    return {"ok": True, "output": _clip(f"URL: {final}\nType: {ctype}\n\n{text}")}


RUNNERS = {"run_command": run_command, "read_file": read_file, "list_dir": list_dir,
           "write_file": write_file, "fetch_url": fetch_url}


def run(name, args, timeout=120):
    if name not in RUNNERS:
        return {"ok": False, "output": f"[unknown tool {name}]"}
    if not allowed(name):
        cap = CAPABILITIES.get(tool_capability(name) or "", {}).get("label", name)
        return {"ok": False, "denied": True,
                "output": f"[blocked: the user has switched off '{cap}' access in Permissions]"}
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
    if name in ("read_file", "list_dir"):
        p = _path(args.get("path"))
        if not os.path.exists(p):
            return {"text": f"{p}  (does not exist)"}
        return {"text": f"{p}  ({'folder' if os.path.isdir(p) else str(os.path.getsize(p)) + ' bytes'})"}
    if name == "run_command":
        return {"text": "in " + _path(args.get("cwd") or HOME)}
    if name == "fetch_url":
        m = re.match(r"^(https?)://([^/?#]+)", (args.get("url") or "").strip(), re.I)
        if not m:
            return {"text": "not an http(s) URL — it will be refused"}
        host = m.group(2).split("@")[-1].split(":")[0]
        local = re.match(r"^(localhost|127\.|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|\[?::1)", host)
        return {"text": f"GET {host}" + ("  ⚠ this is a local/private address on your network" if local else "")}
    return {"text": ""}
