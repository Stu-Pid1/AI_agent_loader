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

from . import desktop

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
    "web":         {"label": "Read web pages", "help": "Download a page in the background and read its text",
                    "tools": ["fetch_url"], "default": True},
    "browser":     {"label": "Web browser", "help": "Open pages in your normal browser, on screen",
                    "tools": ["open_url"], "default": True},
    "apps":        {"label": "Apps & files", "help": "List and start apps, open files/folders in their app",
                    "tools": ["list_apps", "launch_app", "open_path"], "default": True},
    "screen":      {"label": "See the screen", "help": "Take screenshots (a vision model can look at them)",
                    "tools": ["screenshot"], "default": True},
    "input":       {"label": "Keyboard & mouse", "help": "Type, press shortcuts, move, click and scroll",
                    "tools": ["type_text", "press_keys", "mouse_move", "mouse_click", "scroll"], "default": True},
}

_DELAY = {"delay_seconds": {"type": "number", "description": "Seconds to wait after the user approves, so they can "
                            "focus the right window first (default 3)"}}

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
    "open_url": {
        "description": "Open a web page in the user's normal web browser, on screen, for the user to see "
                       "(use fetch_url instead if you only need to read it).",
        "parameters": {"type": "object", "required": ["url"], "properties": {
            "url": {"type": "string", "description": "Full URL starting with http:// or https://"}}},
    },
    "list_apps": {
        "description": "List the desktop apps installed on the user's PC (id and name).",
        "parameters": {"type": "object", "properties": {
            "filter": {"type": "string", "description": "Optional word to filter by, e.g. 'text' or 'firefox'"}}},
    },
    "launch_app": {
        "description": "Start a desktop app on the user's screen (or bring it up if already open).",
        "parameters": {"type": "object", "required": ["app"], "properties": {
            "app": {"type": "string", "description": "App id or name from list_apps, e.g. 'firefox' or 'Text Editor'"},
            "file": {"type": "string", "description": "Optional file or URL to open with it"}}},
    },
    "open_path": {
        "description": "Open a file or folder on the user's PC in its default app (folders open in the file manager).",
        "parameters": {"type": "object", "required": ["path"], "properties": {
            "path": {"type": "string", "description": "Absolute path or ~/..."}}},
    },
    "screenshot": {
        "description": "Take a screenshot of the whole desktop (all monitors). Vision models receive the image.",
        "parameters": {"type": "object", "properties": {}},
    },
    "type_text": {
        "description": "Type text with a virtual keyboard into whatever window has focus "
                       "(launch/click the target first). Use press_keys for Enter, shortcuts etc.",
        "parameters": {"type": "object", "required": ["text"], "properties": {
            "text": {"type": "string", "description": "The text to type"}, **_DELAY}},
    },
    "press_keys": {
        "description": "Press keys or shortcuts, e.g. 'enter', 'ctrl+l', 'ctrl+shift+t', 'alt+tab', 'super', "
                       "'ctrl+a delete' (space-separated = one after another).",
        "parameters": {"type": "object", "required": ["keys"], "properties": {
            "keys": {"type": "string", "description": "Key combos, '+' joins keys pressed together"}, **_DELAY}},
    },
    "mouse_move": {
        "description": "Move the mouse pointer to desktop coordinates (logical pixels; see screenshot for the layout).",
        "parameters": {"type": "object", "required": ["x", "y"], "properties": {
            "x": {"type": "integer"}, "y": {"type": "integer"}, **_DELAY}},
    },
    "mouse_click": {
        "description": "Move the pointer to desktop coordinates and click.",
        "parameters": {"type": "object", "required": ["x", "y"], "properties": {
            "x": {"type": "integer"}, "y": {"type": "integer"},
            "button": {"type": "string", "enum": ["left", "right", "middle"], "description": "default left"},
            "double": {"type": "boolean", "description": "double-click"}, **_DELAY}},
    },
    "scroll": {
        "description": "Scroll the mouse wheel, optionally after moving to x,y. Negative = down.",
        "parameters": {"type": "object", "properties": {
            "amount": {"type": "integer", "description": "Notches; negative scrolls down (default -3)"},
            "x": {"type": "integer"}, "y": {"type": "integer"},
            "horizontal": {"type": "boolean"}, **_DELAY}},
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
    out = [{"id": c, "label": v["label"], "help": v["help"], "tools": v["tools"], "allowed": perms[c]}
           for c, v in CAPABILITIES.items()]
    for c in out:
        if c["id"] == "screen" and not desktop.screenshot_allowed():
            c["setup"] = {"action": "grant_screenshot", "label": "Allow in GNOME",
                          "help": "GNOME hasn't allowed background screenshots yet. Click to allow them "
                                  "(stored in GNOME's portal permissions; untick here to stop the agent using it)."}
        if c["id"] == "input" and not desktop.uinput_ok():
            c["warning"] = "/dev/uinput is not writable for your user, so keyboard & mouse won't work"
    return out


def setup_action(action):
    if action == "grant_screenshot":
        return desktop.set_screenshot_allowed(True)
    return False, "unknown action"


def schema(names):
    out = []
    for n in names:
        if n in TOOLS:
            t = dict(TOOLS[n])
            if n in ("screenshot", "mouse_move", "mouse_click", "scroll"):
                t["description"] += " " + desktop.layout_text() + "."
            out.append({"type": "function", "function": {"name": n, **t}})
    return out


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
           "write_file": write_file, "fetch_url": fetch_url,
           **{n: getattr(desktop, n) for n in ("open_url", "list_apps", "launch_app", "open_path", "screenshot",
                                               "type_text", "press_keys", "mouse_move", "mouse_click", "scroll")}}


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
    if name in ("type_text", "press_keys", "mouse_move", "mouse_click", "scroll"):
        d = args.get("delay_seconds", 3)
        warn = "" if desktop.uinput_ok() else "  ⚠ /dev/uinput is not writable for this user, so this will fail"
        where = ""
        if name in ("mouse_move", "mouse_click") and "x" in args and "y" in args:
            try:
                x, y = int(float(args["x"])), int(float(args["y"]))
                mon = next((m["name"] for m in desktop.layout()["monitors"]
                            if m["x"] <= x < m["x"] + m["width"] and m["y"] <= y < m["y"] + m["height"]), "off screen!")
                where = f"\n({x}, {y}) is on {mon}. {desktop.layout_text()}"
            except ValueError:
                pass
        return {"text": f"After you click Run you have {d} s to click into the window that should receive this."
                        + where + warn}
    if name == "launch_app":
        a = desktop.find_app(args.get("app"))
        return {"text": f"{a['name']}  ({a['path']})" if a else f"no installed app matches '{args.get('app')}'"}
    if name == "open_path":
        p = _path(args.get("path"))
        return {"text": f"{p}  " + ("(folder → file manager)" if os.path.isdir(p) else "(default app)" if os.path.exists(p) else "(does not exist)")}
    if name == "screenshot":
        return {"text": "Captures all monitors. GNOME may ask you once to allow screenshots. Saved in " + desktop.SHOTS}
    if name in ("fetch_url", "open_url"):
        m = re.match(r"^(https?)://([^/?#]+)", (args.get("url") or "").strip(), re.I)
        if not m:
            return {"text": "not an http(s) URL — it will be refused"}
        host = m.group(2).split("@")[-1].split(":")[0]
        local = re.match(r"^(localhost|127\.|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.|\[?::1)", host)
        verb = "open in your browser:" if name == "open_url" else "GET"
        return {"text": f"{verb} {host}" + ("  ⚠ this is a local/private address on your network" if local else "")}
    return {"text": ""}
