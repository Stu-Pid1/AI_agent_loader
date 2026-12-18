"""Shared logic for Ollama Control: talks to the Ollama service, reads GPU state,
manages agent profiles and calls the root helper. Used by both the FastAPI router
(mounted in the main app at /ollama) and the stdlib standalone server.

Linux + systemd only (ollama.service); on other systems the status calls just
report the service as unknown.
"""
import glob
import json
import os
import re
import subprocess
import urllib.error
import urllib.request

from . import agent_tools

PKG = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(PKG, "static")
AGENTS = os.path.join(PKG, "agents")
LOCAL_HELPER = os.path.join(PKG, "scripts", "ollama-mode")

DROPIN = "/etc/systemd/system/ollama.service.d"
HELPER = "/usr/local/sbin/ollama-mode"     # installed by scripts/setup-once.sh
HOSTS = {"sandbox": "10.77.0.1:11434", "local": "127.0.0.1:11434"}
SERVICE_ACTIONS = ("sandbox", "local", "start", "stop", "restart", "enable", "disable", "gpu")


class Upstream(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code, self.msg = code, msg


def run(cmd, timeout=15):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)


# ---------- Ollama ----------
def mode():
    return "sandbox" if os.path.exists(f"{DROPIN}/sandbox.conf") else "local"


def base():
    return "http://" + HOSTS[mode()]


def ollama(path, body=None, timeout=10, method=None):
    """Open a request to the Ollama API; raises Upstream on failure."""
    req = urllib.request.Request(
        base() + path, method=method or ("POST" if body is not None else "GET"),
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        raise Upstream(e.code, e.read().decode(errors="replace"))
    except Exception as e:
        raise Upstream(502, str(e))


def ollama_json(path, body=None, timeout=30, method=None):
    with ollama(path, body, timeout, method) as r:
        raw = r.read()
    return json.loads(raw) if raw.strip() else {}


def chat_payload(b):
    req = {"model": b["model"], "messages": b["messages"], "stream": True}
    for k in ("tools", "options", "think", "keep_alive"):
        if b.get(k) not in (None, [], {}):
            req[k] = b[k]
    return req


# ---------- status ----------
def gpus():
    code, out = run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                     "--format=csv,noheader,nounits"])
    if code:
        return []
    rows = [line.split(", ") for line in out.splitlines() if line.strip()]
    return [{"index": int(r[0]), "name": r[1].replace("NVIDIA GeForce ", ""), "used": int(r[2]),
             "total": int(r[3]), "util": int(r[4])} for r in rows]


def gpu_settings():
    s = {"spread": False, "ratio": "auto", "only": None}
    try:
        with open(f"{DROPIN}/gpu.conf") as f:
            for line in f:
                if "OLLAMA_SCHED_SPREAD=1" in line:
                    s["spread"] = True
                m = re.search(r"LLAMA_ARG_TENSOR_SPLIT=([0-9,]+)", line)
                if m:
                    s["ratio"] = m.group(1)
                m = re.match(r"# only=(\d+)", line)
                if m:
                    s["only"] = int(m.group(1))
    except FileNotFoundError:
        pass
    return s


def status(standalone):
    m = mode()
    s = {"mode": m, "host": HOSTS[m], "helper": os.path.exists(HELPER), "gpus": gpus(),
         "gpu": gpu_settings(), "standalone": standalone}
    s["active"] = run(["systemctl", "is-active", "ollama"])[1]
    s["enabled"] = run(["systemctl", "is-enabled", "ollama"])[1]
    try:
        s["version"] = ollama_json("/api/version", timeout=2).get("version")
        s["reachable"] = True
    except Upstream:
        s["version"], s["reachable"] = None, False
    return s


def logs():
    return run(["journalctl", "-u", "ollama", "-n", "150", "--no-pager", "-o", "short-iso"])[1]


# ---------- service control (root helper) ----------
def service(action, args=()):
    """Returns (http_code, message)."""
    if action not in SERVICE_ACTIONS:
        return 400, "bad action"
    args = [str(a) for a in args]
    if action == "gpu":
        if not (len(args) in (2, 3) and re.fullmatch(r"[01]", args[0]) and re.fullmatch(r"auto|\d{1,3},\d{1,3}", args[1])
                and (len(args) == 2 or re.fullmatch(r"all|\d", args[2]))):
            return 400, "bad gpu args"
    elif args:
        return 400, "unexpected args"
    if os.path.exists(HELPER):
        code, out = run(["sudo", "-n", HELPER, action, *args], timeout=60)
        if code == 0:
            return 200, out or "ok"
    # fallback: graphical password prompt (works when the app was started from the desktop)
    code, out = run(["pkexec", "bash", LOCAL_HELPER, action, *args], timeout=120)
    return (200 if code == 0 else 500), out or ("ok" if code == 0 else f"failed ({code})")


def shutdown_ollama(stop_ollama=True):
    """First half of "Shut down everything": stop the Ollama service (frees all GPU memory).
    The caller then exits its own web server."""
    if not stop_ollama:
        return 200, "Ollama left running"
    return service("stop")


# ---------- context window sizing ----------
_KV_BYTES = {"f16": 2.0, "q8_0": 1.0625, "q4_0": 0.5625}   # bytes per cached K/V element
_info_cache = {}


def _service_env():
    """Environment variables of ollama.service (KV cache type, parallel slots...)."""
    code, out = run(["systemctl", "show", "ollama", "-p", "Environment", "--value"], timeout=5)
    env = {}
    for part in (out.split() if code == 0 else []):
        k, _, v = part.strip('"').partition("=")
        env[k] = v
    return env


def _kv_bytes_per_token(mi, env):
    """Bytes of KV cache one token of context costs, from the model's GGUF metadata.
    Handles grouped-query attention, per-layer head counts and hybrid models where only
    every Nth layer is attention (the rest keep a fixed-size state)."""
    arch = mi.get("general.architecture", "")
    g = lambda k, d=None: mi.get(f"{arch}.{k}", d)
    layers = int(g("block_count") or 0)
    heads = g("attention.head_count") or 1
    heads = max(heads) if isinstance(heads, list) else heads
    kv = g("attention.head_count_kv", heads)
    emb = int(g("embedding_length") or 0)
    klen = int(g("attention.key_length") or (emb // heads if heads else 0))
    vlen = int(g("attention.value_length") or klen)
    if isinstance(kv, list):              # per-layer list; 0 = not an attention layer
        kv_heads_total = sum(int(x) for x in kv)
    else:
        interval = int(g("full_attention_interval") or 1)
        kv_heads_total = int(kv) * (layers // max(1, interval))
    el = _KV_BYTES.get(env.get("OLLAMA_KV_CACHE_TYPE", "f16"), 2.0)
    parallel = int(env.get("OLLAMA_NUM_PARALLEL") or 1)
    return int(kv_heads_total * (klen + vlen) * el * parallel)


def ctx_info(model, gpu="auto"):
    """What the page needs to size num_ctx: the model's max context, KV bytes per token,
    weights size, and how much GPU memory Ollama can use (GPU memory used by Ollama's own
    loaded models counts as free, since Ollama reloads/evicts them as needed)."""
    if model not in _info_cache:
        show = ollama_json("/api/show", {"model": model}, timeout=15)
        mi = show.get("model_info", {}) or {}
        arch = mi.get("general.architecture", "")
        m = re.search(r"^num_ctx\s+(\d+)", show.get("parameters", "") or "", re.M)
        size = next((x.get("size", 0) for x in ollama_json("/api/tags").get("models", [])
                     if x.get("name") == model or x.get("model") == model), 0)
        env = _service_env()
        _info_cache[model] = {
            "model": model,
            "max_ctx": int(mi.get(f"{arch}.context_length") or 0),
            "default_ctx": int(m.group(1)) if m else 8192,
            "kv_per_token": _kv_bytes_per_token(mi, env),
            "kv_type": env.get("OLLAMA_KV_CACHE_TYPE", "f16"),
            "weights": size,
        }
    info = dict(_info_cache[model])

    gs = gpus()
    only = gpu_settings()["only"]
    pick = only if only is not None else (None if str(gpu) == "auto" else int(gpu))
    use = [x for x in gs if pick is None or x["index"] == pick] or gs
    try:
        ollama_vram = sum(x.get("size_vram", 0) for x in ollama_json("/api/ps", timeout=5).get("models", []))
    except Upstream:
        ollama_vram = 0
    MiB = 1024 * 1024
    total = sum(x["total"] for x in use) * MiB
    used_by_others = max(0, sum(x["used"] for x in use) * MiB - ollama_vram)
    overhead = 600 * MiB * len(use)                 # CUDA context etc. per card
    info.update(vram_total=total, vram_budget=max(0, total - used_by_others - overhead),
                gpus=[x["name"] for x in use])
    return info


# ---------- agent profiles ----------
_vision_cache = {}


def _has_vision(model):
    """True if the Ollama model can look at images (so screenshots are sent to it)."""
    if not model:
        return False
    if model not in _vision_cache:
        try:
            _vision_cache[model] = "vision" in ollama_json("/api/show", {"model": model}, timeout=5).get("capabilities", [])
        except Exception:
            return False
    return _vision_cache[model]


def agents():
    out = []
    for f in sorted(glob.glob(os.path.join(AGENTS, "*.json"))):
        try:
            with open(f) as fh:
                a = json.load(fh)
        except Exception as e:
            a = {"name": os.path.basename(f), "error": str(e)}
        a["id"] = os.path.basename(f)[:-5]
        a["tool_schema"] = agent_tools.schema(a.get("tools", []))
        a["vision"] = _has_vision(a.get("model"))
        out.append(a)
    return {"agents": out, "tools": list(agent_tools.TOOLS), "capabilities": agent_tools.capabilities_info()}


def save_agent(a):
    aid = re.sub(r"[^a-zA-Z0-9_-]", "-", a.pop("id", "") or a.get("name", "agent")).strip("-").lower() or "agent"
    for k in ("tool_schema", "error"):
        a.pop(k, None)
    with open(os.path.join(AGENTS, aid + ".json"), "w") as f:
        json.dump(a, f, indent=2)
    return aid


def page(name):
    with open(os.path.join(STATIC, name), "rb") as f:
        return f.read()
