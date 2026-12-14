"""The "Shut down" button of the whole AI Agent Loader: unload every model, stop Ollama,
then exit the web server (the same as Ctrl+C in its terminal)."""
import logging
import os
import signal
import threading

logger = logging.getLogger(__name__)

_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def from_this_pc(request) -> bool:
    """The app listens on the network, so only a browser on this PC may shut it down."""
    client = getattr(getattr(request, "client", None), "host", "") or ""
    return client in _LOOPBACK


def unload_ollama_models():
    """Ask Ollama to drop every loaded model from GPU memory (works without root)."""
    from ollama_control import core
    names = []
    try:
        for m in core.ollama_json("/api/ps", timeout=5).get("models", []):
            name = m.get("name") or m.get("model")
            core.ollama_json("/api/generate", {"model": name, "keep_alive": 0}, timeout=30)
            names.append(name)
    except Exception as e:  # Ollama not running is fine
        logger.info(f"Ollama unload skipped: {e}")
    return names


def exit_soon(delay=0.5, force_after=8.0):
    """Stop uvicorn gracefully; if something (a download thread, say) keeps the
    process alive, force it closed a few seconds later."""
    threading.Timer(delay, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
    t = threading.Timer(force_after, lambda: os._exit(0))
    t.daemon = True
    t.start()


def shutdown_all(model_manager, stop_ollama=True) -> list:
    """Unload the app's own model and Ollama's models, stop the Ollama service,
    then exit. Returns lines describing what happened."""
    lines = []
    try:
        lines.append(model_manager.unload_current())
    except Exception as e:
        lines.append(f"Could not unload the app's model: {e}")
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    names = unload_ollama_models()
    lines.append("Ollama models unloaded: " + (", ".join(names) if names else "none were loaded"))
    if stop_ollama:
        from ollama_control import core
        code, out = core.shutdown_ollama(True)
        lines.append("Ollama service stopped" if code == 200 else f"Ollama service not stopped: {out}")
    lines.append("AI Agent Loader web server closed")
    logger.info("Shut down requested: " + "; ".join(lines))
    exit_soon()
    return lines
