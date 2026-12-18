"""Ollama Control as its own tiny server (no Gradio/torch needed, Python stdlib only).

Run from the repo root:  python3 -m ollama_control.standalone   -> http://127.0.0.1:8790
Inside AI Agent Loader the same pages are at http://127.0.0.1:7860/ollama/ instead.
Only listens on 127.0.0.1. Pages are re-read on every load, so HTML edits show up with
a browser refresh; Python edits need the ↻ GUI button (re-executes this server).
"""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import agent_tools, core, voice

try:  # repo-level helper (same as app.py uses)
    from utils.server_instance import open_browser_when_ready, replace_previous
except ImportError:
    open_browser_when_ready = replace_previous = None

PORT = int(os.environ.get("OLLAMA_GUI_PORT", "8790"))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, obj, ctype="application/json"):
        data = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def guard(self):
        # block DNS-rebinding and cross-site requests
        if self.headers.get("Host", "") not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
            self.send(403, {"error": "bad host"})
            return False
        if self.command == "POST" and self.headers.get("X-Ollama-GUI") != "1":
            self.send(403, {"error": "missing header"})
            return False
        return True

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def proxy(self, path, payload=None, method=None):
        try:
            return self.send(200, core.ollama_json(path, payload, method=method))
        except core.Upstream as e:
            return self.send(e.code, {"error": e.msg})

    def stream(self, path, payload):
        try:
            up = core.ollama(path, payload, timeout=3600)
        except core.Upstream as e:
            return self.send(e.code, {"error": e.msg})
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            for line in up:
                self.wfile.write(line)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # browser pressed Stop
        finally:
            up.close()
        self.close_connection = True

    def do_GET(self):
        if not self.guard():
            return
        p = self.path.split("?")[0]
        if p == "/voice.js":
            return self.send(200, core.page("voice.js"), "text/javascript; charset=utf-8")
        if p == "/ctx.js":
            return self.send(200, core.page("ctx.js"), "text/javascript; charset=utf-8")
        if p == "/api/ctxinfo":
            q = parse_qs(urlparse(self.path).query)
            try:
                return self.send(200, core.ctx_info(q.get("model", [""])[0], q.get("gpu", ["auto"])[0]))
            except core.Upstream as e:
                return self.send(e.code, {"error": e.msg})
        if p in ("/", "/agent"):
            return self.send(200, core.page("index.html" if p == "/" else "agent.html"), "text/html; charset=utf-8")
        if p == "/api/status":
            return self.send(200, core.status(standalone=True))
        if p == "/api/models":
            return self.proxy("/api/tags")
        if p == "/api/ps":
            return self.proxy("/api/ps")
        if p == "/api/logs":
            return self.send(200, {"text": core.logs()})
        if p == "/api/agents":
            return self.send(200, core.agents())
        if p == "/api/voice/status":
            return self.send(200, voice.status())
        if p == "/api/permissions":
            return self.send(200, {"capabilities": agent_tools.capabilities_info()})
        if p.startswith("/api/screen/"):
            data = agent_tools.desktop.shot_bytes(p.rsplit("/", 1)[1])
            return self.send(200, data, "image/jpeg") if data else self.send(404, {"error": "no such screenshot"})
        self.send(404, {"error": "not found"})

    def do_POST(self):
        if not self.guard():
            return
        p = self.path.split("?")[0]
        if p == "/api/voice/stt":  # raw audio body, not JSON
            n = int(self.headers.get("Content-Length") or 0)
            lang = parse_qs(urlparse(self.path).query).get("language", [""])[0]
            try:
                return self.send(200, voice.transcribe(self.rfile.read(n), lang))
            except Exception as e:
                return self.send(500, {"error": f"speech-to-text failed: {e}"})
        b = self.body()
        if p == "/api/voice/tts":
            try:
                return self.send(200, voice.speak(b.get("text", ""), b.get("voice"), b.get("speed") or 1.0), "audio/wav")
            except Exception as e:
                return self.send(500, {"error": f"text-to-speech failed: {e}"})
        if p == "/api/voice/download":
            try:
                return self.send(200, {"voices": voice.download_voice(b.get("voice", ""))})
            except Exception as e:
                return self.send(400, {"error": str(e)})
        if p == "/api/service":
            code, out = core.service(b.get("action", ""), b.get("args") or ())
            return self.send(code, {"output": out})
        if p == "/api/models_dir":
            code, out = core.set_models_dir(b.get("root"))
            return self.send(code, {"output": out, "models_dir": core.models_dir_info()})
        if p == "/api/pull":
            return self.stream("/api/pull", {"model": b["model"], "stream": True})
        if p == "/api/chat":
            return self.stream("/api/chat", core.chat_payload(b))
        if p == "/api/delete":
            return self.proxy("/api/delete", {"model": b["model"]}, method="DELETE")
        if p == "/api/unload":
            return self.proxy("/api/generate", {"model": b["model"], "keep_alive": 0})
        if p == "/api/agents/save":
            return self.send(200, {"id": core.save_agent(b)})
        if p == "/api/permissions":
            if b.get("setup"):
                agent_tools.setup_action(b["setup"])
            agent_tools.set_permissions(b)
            return self.send(200, {"capabilities": agent_tools.capabilities_info()})
        if p == "/api/tool/preview":
            return self.send(200, agent_tools.preview(b["name"], b.get("arguments") or {}))
        if p == "/api/tool/run":  # only ever called by the page after you click Run
            return self.send(200, agent_tools.run(b["name"], b.get("arguments") or {}, timeout=int(b.get("timeout") or 120)))
        if p == "/api/shutdown":  # stop Ollama, then this server
            code, out = core.shutdown_ollama(b.get("stop_ollama", True))
            self.send(200, {"ollama": out, "ollama_ok": code == 200})
            self.wfile.flush()
            os._exit(0)
        if p == "/api/quit":
            self.send(200, {"ok": True})
            os._exit(0)
        if p == "/api/reload":  # re-exec so Python edits take effect
            self.send(200, {"ok": True})
            self.wfile.flush()
            os.environ["OLLAMA_GUI_RELOADING"] = "1"  # same process: don't open another browser tab
            os.execv(sys.executable, [sys.executable, "-m", "ollama_control.standalone", "--no-browser"])
        self.send(404, {"error": "not found"})


def _is_ollama_control(cmdline, cwd):
    """True for an older Ollama Control server (this one, or the old ollama-gui.py copy)."""
    joined = " ".join(cmdline)
    return "ollama_control.standalone" in joined or os.path.basename(cmdline[1] if len(cmdline) > 1 else "") == "ollama-gui.py"


def main():
    os.chdir(os.path.dirname(core.PKG))  # repo root, so `-m ollama_control.standalone` works on reload
    reloading = os.environ.pop("OLLAMA_GUI_RELOADING", None)
    if replace_previous and not reloading:
        problem = replace_previous(PORT, _is_ollama_control, name="Ollama Control")
        if problem:
            sys.exit(f"Cannot start: {problem}.")
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError as e:
        sys.exit(f"Port {PORT} busy ({e}); is Ollama Control already running?")
    print(f"Ollama Control on http://127.0.0.1:{PORT}", flush=True)
    if open_browser_when_ready and not reloading and "--no-browser" not in sys.argv and not os.environ.get("NO_BROWSER"):
        open_browser_when_ready(f"http://127.0.0.1:{PORT}/", PORT)
    srv.serve_forever()


if __name__ == "__main__":
    main()
