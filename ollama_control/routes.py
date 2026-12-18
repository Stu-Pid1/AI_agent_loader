"""FastAPI router that serves Ollama Control inside the main app at /ollama.

The main app listens on all interfaces (0.0.0.0), but these routes can run
commands and write files on this PC, so every route here only answers requests
that come from this machine (loopback) with a localhost Host header. POSTs also
need the X-Ollama-GUI header, which other websites cannot send cross-origin.
"""
import os
import signal
import threading

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, RedirectResponse, Response, StreamingResponse

from . import agent_tools, core, voice

_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def _local_only(request: Request):
    client = request.client.host if request.client else ""
    host = (request.headers.get("host") or "").rsplit(":", 1)[0].strip("[]")
    if client not in _LOOPBACK or host not in _LOOPBACK:
        raise HTTPException(403, "Ollama Control is only available from this PC (http://127.0.0.1:<port>/ollama/)")
    if request.method == "POST" and request.headers.get("x-ollama-gui") != "1":
        raise HTTPException(403, "missing X-Ollama-GUI header")


def _proxy(path, body=None, method=None):
    try:
        return core.ollama_json(path, body, method=method)
    except core.Upstream as e:
        raise HTTPException(e.code, e.msg)


def _stream(path, payload):
    try:
        up = core.ollama(path, payload, timeout=3600)
    except core.Upstream as e:
        return JSONResponse({"error": e.msg}, status_code=e.code)

    def lines():
        try:
            for line in up:
                yield line
        finally:
            up.close()
    return StreamingResponse(lines(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})


def create_router() -> APIRouter:
    r = APIRouter(prefix="/ollama", dependencies=[Depends(_local_only)], include_in_schema=False)

    @r.get("")
    def root_redirect():
        return RedirectResponse("/ollama/")

    @r.get("/")
    def control_page():
        return Response(core.page("index.html"), media_type="text/html", headers={"Cache-Control": "no-store"})

    @r.get("/agent")
    def agent_page():
        return Response(core.page("agent.html"), media_type="text/html", headers={"Cache-Control": "no-store"})

    @r.get("/voice.js")
    def voice_js():
        return Response(core.page("voice.js"), media_type="text/javascript", headers={"Cache-Control": "no-store"})

    @r.get("/api/status")
    def status():
        return core.status(standalone=False)

    @r.get("/api/models")
    def models():
        return _proxy("/api/tags")

    @r.get("/api/ps")
    def ps():
        return _proxy("/api/ps")

    @r.get("/api/ctxinfo")
    def ctxinfo(model: str, gpu: str = "auto"):
        try:
            return core.ctx_info(model, gpu)
        except core.Upstream as e:
            raise HTTPException(e.code, e.msg)

    @r.get("/ctx.js")
    def ctx_js():
        return Response(core.page("ctx.js"), media_type="text/javascript", headers={"Cache-Control": "no-store"})

    @r.get("/api/logs")
    def logs():
        return {"text": core.logs()}

    @r.get("/api/agents")
    def agents():
        return core.agents()

    @r.post("/api/agents/save")
    async def save_agent(request: Request):
        return {"id": core.save_agent(await request.json())}

    @r.post("/api/service")
    async def service(request: Request):
        b = await request.json()
        code, out = core.service(b.get("action", ""), b.get("args") or ())
        return JSONResponse({"output": out}, status_code=code)

    @r.post("/api/models_dir")
    def models_dir(b: dict):
        """Point Ollama at the app's models folder (<root>/ollama/models)."""
        code, out = core.set_models_dir(b.get("root"))
        return JSONResponse({"output": out, "models_dir": core.models_dir_info()}, status_code=code)

    @r.post("/api/pull")
    async def pull(request: Request):
        b = await request.json()
        return _stream("/api/pull", {"model": b["model"], "stream": True})

    @r.post("/api/chat")
    async def chat(request: Request):
        return _stream("/api/chat", core.chat_payload(await request.json()))

    @r.post("/api/delete")
    async def delete(request: Request):
        b = await request.json()
        _proxy("/api/delete", {"model": b["model"]}, method="DELETE")
        return {"ok": True}

    @r.post("/api/unload")
    async def unload(request: Request):
        b = await request.json()
        return _proxy("/api/generate", {"model": b["model"], "keep_alive": 0})

    @r.get("/api/permissions")
    def get_permissions():
        return {"capabilities": agent_tools.capabilities_info()}

    @r.post("/api/permissions")
    def set_permissions(b: dict):
        if b.get("setup"):
            agent_tools.setup_action(b["setup"])
        agent_tools.set_permissions(b)
        return {"capabilities": agent_tools.capabilities_info()}

    @r.get("/api/screen/{name}")
    def screen_image(name: str):
        data = agent_tools.desktop.shot_bytes(name)
        if data is None:
            raise HTTPException(404, "no such screenshot")
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @r.post("/api/tool/preview")
    async def tool_preview(request: Request):
        b = await request.json()
        return agent_tools.preview(b["name"], b.get("arguments") or {})

    @r.post("/api/tool/run")  # only ever called by the page after you click Run
    def tool_run(b: dict):
        return agent_tools.run(b["name"], b.get("arguments") or {}, timeout=int(b.get("timeout") or 120))

    # ---------- voice (local Whisper + Piper; see voice.py) ----------
    @r.get("/api/voice/status")
    def voice_status():
        return voice.status()

    @r.post("/api/voice/stt")
    async def voice_stt(request: Request, language: str = ""):
        data = await request.body()
        try:
            return await run_in_threadpool(voice.transcribe, data, language)
        except Exception as e:
            raise HTTPException(500, f"speech-to-text failed: {e}")

    @r.post("/api/voice/tts")
    def voice_tts(b: dict):
        try:
            wav = voice.speak(b.get("text", ""), b.get("voice"), b.get("speed") or 1.0)
        except Exception as e:
            raise HTTPException(500, f"text-to-speech failed: {e}")
        return Response(wav, media_type="audio/wav", headers={"Cache-Control": "no-store"})

    @r.post("/api/voice/download")
    def voice_download(b: dict):
        try:
            return {"voices": voice.download_voice(b.get("voice", ""))}
        except Exception as e:
            raise HTTPException(400, str(e))

    @r.post("/api/shutdown")
    def shutdown(b: dict):
        """Stop Ollama, then shut down the whole app (same as Ctrl+C in its terminal)."""
        code, out = core.shutdown_ollama(b.get("stop_ollama", True))
        threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
        return {"ollama": out, "ollama_ok": code == 200}

    @r.post("/api/reload")
    def reload():
        raise HTTPException(400, "Running inside AI Agent Loader: restart the app to load Python changes.")

    return r
