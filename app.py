import os
import sys
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="starlette")
warnings.filterwarnings("ignore", category=FutureWarning, message=".*pynvml.*")

from utils.logging_config import setup_logging

setup_logging()

import gradio as gr
import uvicorn
from fastapi import FastAPI

from ui.app_builder import build_app
from core.api_routes import create_api_router
from ollama_control.routes import create_router as create_ollama_router
from config.settings import Settings
from utils.server_instance import open_browser_when_ready, replace_previous

_APP_PY = os.path.abspath(__file__)


def _is_this_app(cmdline, cwd):
    """True for an older `python app.py` of this same checkout."""
    for arg in cmdline[1:]:
        if os.path.basename(arg) == "app.py" and os.path.abspath(os.path.join(cwd or "", arg)) == _APP_PY:
            return True
    return False

if __name__ == "__main__":
    # Starting the app replaces an older copy still running on the same port,
    # then opens the page in your browser (skip that with --no-browser).
    problem = replace_previous(Settings.SERVER_PORT, _is_this_app, name=Settings.APP_TITLE)
    if problem:
        sys.exit(f"Cannot start: {problem}.")

    blocks, model_manager, cache_manager = build_app()
    blocks.queue(default_concurrency_limit=8)

    # Mount the LLM REST API (Ollama-style + OpenAI-compatible) alongside the
    # Gradio UI on the same port, rather than launching Gradio's own server
    # directly — this is the supported way to add custom routes to a Gradio app.
    fastapi_app = FastAPI(title=f"{Settings.APP_TITLE} API")
    fastapi_app.include_router(create_api_router(model_manager, cache_manager))
    # Ollama Control + Ollama Agent pages at /ollama/ (loopback-only, see ollama_control/routes.py)
    fastapi_app.include_router(create_ollama_router())
    app = gr.mount_gradio_app(fastapi_app, blocks, path="/", theme=gr.themes.Soft())

    if "--no-browser" not in sys.argv and not os.environ.get("NO_BROWSER"):
        open_browser_when_ready(f"http://127.0.0.1:{Settings.SERVER_PORT}/", Settings.SERVER_PORT)
    uvicorn.run(app, host="0.0.0.0", port=Settings.SERVER_PORT)
