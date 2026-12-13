"""Desktop abilities for the agent: open apps/files/web pages, screenshots, keyboard and mouse.

Works on GNOME Wayland (where xdotool can't):
  * keyboard/mouse: a virtual keyboard and an absolute-position mouse created through
    /dev/uinput (pure Python, no extra packages). Needs write access to /dev/uinput;
    GNOME normally grants the logged-in user that (check: getfacl /dev/uinput).
  * screenshots: the desktop's Screenshot portal, called by desktop_portal.py with the
    system python3 (which has PyGObject). GNOME may ask you once to allow screenshots.
  * apps: .desktop files launched with `gio launch`; URLs/files with xdg-open.

Nothing here runs unless you approved the call in the agent page (see agent_tools.py).
"""
import base64
import fcntl
import glob
import json
import os
import re
import struct
import subprocess
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.expanduser(os.environ.get("OLLAMA_VOICE_DIR", "~/.local/share/ollama-control"))
SHOTS = os.path.join(DATA, "screens")
SYS_PY = "/usr/bin/python3"   # has PyGObject (gi); the voice venv does not


def _detached(cmd):
    subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True, close_fds=True)


# ---------------- screen layout ----------------
_layout = None


def layout():
    """{'width','height','monitors':[{name,x,y,width,height}]} in logical (scaled) pixels."""
    global _layout
    if _layout is None:
        try:
            out = subprocess.run([SYS_PY, os.path.join(HERE, "desktop_portal.py"), "layout"],
                                 capture_output=True, text=True, timeout=10).stdout
            _layout = json.loads(out)
        except Exception:
            _layout = {"width": 1920, "height": 1080, "monitors": [], "guess": True}
    return _layout


def layout_text():
    L = layout()
    mons = "; ".join(f"{m['name']} x {m['x']}..{m['x'] + m['width'] - 1}, y {m['y']}..{m['y'] + m['height'] - 1}"
                     for m in L["monitors"])
    return f"Desktop is {L['width']}x{L['height']} (logical pixels)" + (f": {mons}" if mons else "")


# ---------------- apps / files / web ----------------
APP_DIRS = ["/usr/share/applications", "/usr/local/share/applications", "~/.local/share/applications",
            "/var/lib/snapd/desktop/applications", "/var/lib/flatpak/exports/share/applications",
            "~/.local/share/flatpak/exports/share/applications"]


def _apps():
    found = {}
    for d in APP_DIRS:
        for f in glob.glob(os.path.join(os.path.expanduser(d), "*.desktop")):
            info, section = {}, None
            try:
                for line in open(f, errors="replace"):
                    line = line.strip()
                    if line.startswith("["):
                        section = line
                    elif section == "[Desktop Entry]" and "=" in line:
                        k, v = line.split("=", 1)
                        info.setdefault(k, v)
            except OSError:
                continue
            if info.get("Type") != "Application" or info.get("NoDisplay") == "true" or info.get("Hidden") == "true":
                continue
            aid = os.path.basename(f)[:-8]
            found.setdefault(aid, {"id": aid, "name": info.get("Name", aid), "path": f,
                                   "comment": info.get("Comment", "")})
    return sorted(found.values(), key=lambda a: a["name"].lower())


def find_app(q):
    q = (q or "").strip().lower().removesuffix(".desktop")
    apps = _apps()
    for test in (lambda a: a["id"].lower() == q, lambda a: a["name"].lower() == q,
                 lambda a: a["id"].lower().endswith("." + q) or a["id"].lower().endswith("_" + q),
                 lambda a: q in a["name"].lower()):
        hit = [a for a in apps if test(a)]
        if hit:
            return hit[0]
    return None


def list_apps(args, **_):
    f = (args.get("filter") or "").lower()
    apps = [a for a in _apps() if not f or f in a["name"].lower() or f in a["id"].lower() or f in a["comment"].lower()]
    rows = [f"{a['id']}  —  {a['name']}" + (f"  ({a['comment']})" if a["comment"] else "") for a in apps]
    return {"ok": True, "output": f"{len(rows)} apps" + (f" matching '{f}'" if f else "") + ":\n" + "\n".join(rows[:300])}


def launch_app(args, **_):
    a = find_app(args.get("app"))
    if not a:
        return {"ok": False, "output": f"[no installed app matches '{args.get('app')}'. Use list_apps to see the ids.]"}
    try:
        _detached(["gio", "launch", a["path"]] + ([args["file"]] if args.get("file") else []))
        return {"ok": True, "output": f"started {a['name']} ({a['id']})"}
    except Exception as e:
        return {"ok": False, "output": f"[error: {e}]"}


def open_path(args, **_):
    p = os.path.abspath(os.path.expanduser(args.get("path") or ""))
    if not os.path.exists(p):
        return {"ok": False, "output": f"[does not exist: {p}]"}
    _detached(["xdg-open", p])
    return {"ok": True, "output": f"opened {p} with its default app"}


def open_url(args, **_):
    url = (args.get("url") or "").strip()
    if not re.match(r"^https?://", url, re.I):
        return {"ok": False, "output": "[error: only http:// and https:// URLs]"}
    _detached(["xdg-open", url])
    return {"ok": True, "output": f"opened {url} in your default web browser"}


# ---------------- screenshot ----------------
def screenshot(args, **_):
    os.makedirs(SHOTS, exist_ok=True)
    p = None
    try:
        p = subprocess.run([SYS_PY, os.path.join(HERE, "desktop_portal.py"), "screenshot", SHOTS],
                           capture_output=True, text=True, timeout=120)
        j = json.loads(p.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return {"ok": False, "output": "[screenshot timed out — was there a permission dialog?]"}
    except Exception as e:
        return {"ok": False, "output": f"[screenshot failed: {e}] {p.stderr[-300:] if p else ''}"}
    if not j.get("ok"):
        hint = " — the user must click 'Allow in GNOME' next to 'See the screen' in Permissions" if "answered 2" in str(j.get("error")) else ""
        return {"ok": False, "output": f"[screenshot failed: {j.get('error')}{hint}]"}
    for old in sorted(glob.glob(os.path.join(SHOTS, "shot-*")))[:-20]:   # keep the last 10 (png+jpg)
        try:
            os.remove(old)
        except OSError:
            pass
    L = layout()
    k = L["width"] / j["small_width"]
    return {"ok": True, "image": os.path.basename(j["small"]),
            "output": f"Screenshot taken ({j['width']}x{j['height']} pixels, full size saved at {j['full']}). "
                      f"{layout_text()}. The attached image is {j['small_width']}x{j['small_height']}: "
                      f"multiply image coordinates by {k:.2f} to get desktop coordinates for mouse_click."}


def shot_bytes(name):
    if not re.fullmatch(r"shot-[\w.-]+\.jpg", name or ""):
        return None
    try:
        with open(os.path.join(SHOTS, name), "rb") as f:
            return f.read()
    except OSError:
        return None


def shot_b64(name):
    b = shot_bytes(name)
    return base64.b64encode(b).decode() if b else None


# ---------------- uinput keyboard + mouse ----------------
EV_SYN, EV_KEY, EV_REL, EV_ABS = 0, 1, 2, 3
UI_SET_EVBIT, UI_SET_KEYBIT, UI_SET_RELBIT, UI_SET_ABSBIT = 0x40045564, 0x40045565, 0x40045566, 0x40045567
UI_DEV_SETUP, UI_ABS_SETUP, UI_DEV_CREATE = 0x405C5503, 0x401C5504, 0x5501
BTN = {"left": 0x110, "right": 0x111, "middle": 0x112}

KEYS = {"esc": 1, "escape": 1, "minus": 12, "equal": 13, "backspace": 14, "tab": 15, "enter": 28, "return": 28,
        "ctrl": 29, "control": 29, "leftctrl": 29, "shift": 42, "leftshift": 42, "rightshift": 54, "alt": 56,
        "space": 57, "capslock": 58, "rightctrl": 97, "altgr": 100, "rightalt": 100, "home": 102, "up": 103,
        "pageup": 104, "pgup": 104, "left": 105, "right": 106, "end": 107, "down": 108, "pagedown": 109,
        "pgdn": 109, "insert": 110, "delete": 111, "del": 111, "super": 125, "meta": 125, "win": 125,
        "windows": 125, "print": 99, "printscreen": 99, "menu": 127}
KEYS.update({f"f{i}": 58 + i for i in range(1, 11)}); KEYS.update({"f11": 87, "f12": 88})
for i, ch in enumerate("1234567890"):
    KEYS[ch] = 2 + i
for row, start in (("qwertyuiop", 16), ("asdfghjkl", 30), ("zxcvbnm", 44)):
    for i, ch in enumerate(row):
        KEYS[ch] = start + i

# character -> (keycode, shift) for the GB and US layouts
_COMMON = {"-": (12, 0), "_": (12, 1), "=": (13, 0), "+": (13, 1), "[": (26, 0), "{": (26, 1), "]": (27, 0),
           "}": (27, 1), ";": (39, 0), ":": (39, 1), "'": (40, 0), "`": (41, 0), ",": (51, 0), "<": (51, 1),
           ".": (52, 0), ">": (52, 1), "/": (53, 0), "?": (53, 1), " ": (57, 0), "\n": (28, 0), "\t": (15, 0),
           "!": (2, 1), "$": (5, 1), "%": (6, 1), "^": (7, 1), "&": (8, 1), "*": (9, 1), "(": (10, 1), ")": (11, 1)}
CHARS = {
    "gb": {**_COMMON, '"': (3, 1), "£": (4, 1), "@": (40, 1), "#": (43, 0), "~": (43, 1), "\\": (86, 0),
           "|": (86, 1), "¬": (41, 1)},
    "us": {**_COMMON, "@": (3, 1), "#": (4, 1), '"': (40, 1), "~": (41, 1), "\\": (43, 0), "|": (43, 1)},
}


def _kb_layout():
    try:
        out = subprocess.run(["gsettings", "get", "org.gnome.desktop.input-sources", "sources"],
                             capture_output=True, text=True, timeout=5).stdout
        m = re.search(r"'xkb', '([a-z]+)", out)
        return "gb" if m and m.group(1) in ("gb", "uk") else "us"
    except Exception:
        return "us"


class _Dev:
    def __init__(self, name, setup):
        self.fd = os.open("/dev/uinput", os.O_WRONLY | os.O_NONBLOCK)
        setup(self.fd)
        fcntl.ioctl(self.fd, UI_DEV_SETUP, struct.pack("4H80sI", 0x03, 0x4F4C, 0x0001, 1, name.encode(), 0))
        fcntl.ioctl(self.fd, UI_DEV_CREATE)
        time.sleep(1.0)   # let the compositor pick up the new device

    def emit(self, *events):
        data = b"".join(struct.pack("llHHi", 0, 0, t, c, v) for t, c, v in events)
        os.write(self.fd, data + struct.pack("llHHi", 0, 0, EV_SYN, 0, 0))


_kbd = _mouse = None
_ilock = threading.Lock()


def _keyboard():
    global _kbd
    if _kbd is None:
        def setup(fd):
            fcntl.ioctl(fd, UI_SET_EVBIT, EV_KEY)
            for code in range(1, 128):
                fcntl.ioctl(fd, UI_SET_KEYBIT, code)
        _kbd = _Dev("Ollama Control virtual keyboard", setup)
    return _kbd


def _pointer():
    global _mouse
    if _mouse is None:
        L = layout()

        def setup(fd):
            for ev in (EV_KEY, EV_ABS, EV_REL):
                fcntl.ioctl(fd, UI_SET_EVBIT, ev)
            for b in BTN.values():
                fcntl.ioctl(fd, UI_SET_KEYBIT, b)
            fcntl.ioctl(fd, UI_SET_RELBIT, 8)   # REL_WHEEL
            fcntl.ioctl(fd, UI_SET_RELBIT, 6)   # REL_HWHEEL
            for code, size in ((0, L["width"]), (1, L["height"])):
                fcntl.ioctl(fd, UI_SET_ABSBIT, code)
                fcntl.ioctl(fd, UI_ABS_SETUP, struct.pack("H2x6i", code, 0, 0, size - 1, 0, 0, 0))
        _mouse = _Dev("Ollama Control virtual mouse", setup)
    return _mouse


def _wait(args):
    try:
        d = float(args.get("delay_seconds", 3))
    except (TypeError, ValueError):
        d = 3
    time.sleep(max(0.0, min(d, 30.0)))


def _tap(kbd, code, shift=False):
    if shift:
        kbd.emit((EV_KEY, 42, 1))
    kbd.emit((EV_KEY, code, 1))
    kbd.emit((EV_KEY, code, 0))
    if shift:
        kbd.emit((EV_KEY, 42, 0))
    time.sleep(0.012)


def type_text(args, **_):
    text = args.get("text") or ""
    if len(text) > 5000:
        return {"ok": False, "output": "[too long: max 5000 characters per call]"}
    chars = CHARS[_kb_layout()]
    try:
        with _ilock:
            kbd = _keyboard()
            _wait(args)
            for ch in text:
                if ch.isascii() and ch.isalpha():
                    _tap(kbd, KEYS[ch.lower()], ch.isupper())
                elif ch.isdigit() and ch.isascii():
                    _tap(kbd, KEYS[ch])
                elif ch in chars:
                    _tap(kbd, *chars[ch])
                else:   # anything else: GNOME/GTK unicode entry (Ctrl+Shift+U, hex, space)
                    kbd.emit((EV_KEY, 29, 1), (EV_KEY, 42, 1)); _tap(kbd, KEYS["u"]); kbd.emit((EV_KEY, 42, 0), (EV_KEY, 29, 0))
                    for h in f"{ord(ch):x}":
                        _tap(kbd, KEYS[h])
                    _tap(kbd, 57)
        return {"ok": True, "output": f"typed {len(text)} characters"}
    except OSError as e:
        return {"ok": False, "output": f"[cannot use /dev/uinput: {e}]"}


def press_keys(args, **_):
    combos = [c for c in re.split(r"[\s,]+", (args.get("keys") or "").strip()) if c]
    try:
        parsed = [[KEYS[k.strip().lower()] for k in combo.split("+")] for combo in combos]
    except KeyError as e:
        return {"ok": False, "output": f"[unknown key {e}. Known: {', '.join(sorted(KEYS))}]"}
    if not parsed:
        return {"ok": False, "output": "[no keys given]"}
    try:
        with _ilock:
            kbd = _keyboard()
            _wait(args)
            for codes in parsed:
                for c in codes:
                    kbd.emit((EV_KEY, c, 1)); time.sleep(0.02)
                for c in reversed(codes):
                    kbd.emit((EV_KEY, c, 0)); time.sleep(0.02)
                time.sleep(0.08)
        return {"ok": True, "output": f"pressed {' '.join(combos)}"}
    except OSError as e:
        return {"ok": False, "output": f"[cannot use /dev/uinput: {e}]"}


def _xy(args):
    L = layout()
    x, y = int(float(args["x"])), int(float(args["y"]))
    if not (0 <= x < L["width"] and 0 <= y < L["height"]):
        raise ValueError(f"({x}, {y}) is off screen. {layout_text()}")
    return x, y


def mouse_move(args, **_):
    try:
        x, y = _xy(args)
        with _ilock:
            m = _pointer(); _wait(args)
            m.emit((EV_ABS, 0, x), (EV_ABS, 1, y))
        return {"ok": True, "output": f"pointer moved to ({x}, {y})"}
    except (OSError, ValueError, KeyError) as e:
        return {"ok": False, "output": f"[error: {e}]"}


def mouse_click(args, **_):
    btn = BTN.get((args.get("button") or "left").lower())
    if not btn:
        return {"ok": False, "output": "[button must be left, right or middle]"}
    try:
        x, y = _xy(args)
        n = 2 if str(args.get("double", "")).lower() in ("true", "1", "yes") else 1
        with _ilock:
            m = _pointer(); _wait(args)
            m.emit((EV_ABS, 0, x), (EV_ABS, 1, y)); time.sleep(0.05)
            for _ in range(n):
                m.emit((EV_KEY, btn, 1)); time.sleep(0.04); m.emit((EV_KEY, btn, 0)); time.sleep(0.08)
        return {"ok": True, "output": f"{'double-' if n == 2 else ''}clicked {args.get('button') or 'left'} at ({x}, {y})"}
    except (OSError, ValueError, KeyError) as e:
        return {"ok": False, "output": f"[error: {e}]"}


def scroll(args, **_):
    try:
        amount = max(-50, min(50, int(float(args.get("amount", -3)))))
        with _ilock:
            m = _pointer(); _wait(args)
            if args.get("x") is not None and args.get("y") is not None:
                x, y = _xy(args); m.emit((EV_ABS, 0, x), (EV_ABS, 1, y)); time.sleep(0.05)
            code = 6 if str(args.get("horizontal", "")).lower() in ("true", "1", "yes") else 8
            for _ in range(abs(amount)):
                m.emit((EV_REL, code, 1 if amount > 0 else -1)); time.sleep(0.03)
        return {"ok": True, "output": f"scrolled {amount} {'right/left' if code == 6 else 'up(+)/down(-)'} notches"}
    except (OSError, ValueError) as e:
        return {"ok": False, "output": f"[error: {e}]"}


def uinput_ok():
    return os.access("/dev/uinput", os.W_OK)


# ---------------- GNOME screenshot permission ----------------
# GNOME only shows its "allow screenshots?" dialog to the focused app, which a background
# server never is, so the answer is stored directly in the portal permission store when YOU
# click "Allow in GNOME" in the Permissions panel. App id "" = programs not run in a sandbox.
_PSTORE = ["gdbus", "call", "--session", "--dest", "org.freedesktop.impl.portal.PermissionStore",
           "--object-path", "/org/freedesktop/impl/portal/PermissionStore", "--method"]


def screenshot_allowed():
    try:
        out = subprocess.run(_PSTORE + ["org.freedesktop.impl.portal.PermissionStore.Lookup", "screenshot", "screenshot"],
                             capture_output=True, text=True, timeout=5).stdout
        return bool(re.search(r"'': \['yes'\]", out))
    except Exception:
        return False


def set_screenshot_allowed(on):
    p = subprocess.run(_PSTORE + ["org.freedesktop.impl.portal.PermissionStore.SetPermission", "screenshot", "true",
                                  "screenshot", "", "['yes']" if on else "['no']"],
                       capture_output=True, text=True, timeout=5)
    return p.returncode == 0, (p.stderr or p.stdout).strip()
