"""Ollama tabs: embed the Ollama Control and Ollama Agent pages (ollama_control/),
which are served by the same app at /ollama/ and /ollama/agent.

Those pages can run commands on this PC (each one approved by you first), so they
only answer requests from this machine. Opened from another device, the frames show
a 403 error.
"""
import gradio as gr

_NOTE = (
    "Served by this app at [/ollama/](/ollama/) and [/ollama/agent](/ollama/agent). "
    "Open them in their own browser tab for more room. They only work from this PC "
    "(http://127.0.0.1:7860), not from other devices on the network."
)


def _frame(src: str) -> str:
    return (f'<iframe src="{src}" allow="microphone; autoplay" style="width:100%;height:82vh;border:1px solid #2e333d;'
            f'border-radius:8px;background:#16181d"></iframe>')


def create_ollama_tabs():
    with gr.Tab("Ollama", id="ollama_control"):
        gr.Markdown("Manage the local **Ollama** service: sandboxed/local mode, start/stop, "
                    "GPU placement, models, and quick chat. " + _NOTE)
        gr.HTML(_frame("/ollama/"))
    with gr.Tab("Ollama Agent", id="ollama_agent"):
        gr.Markdown("Chat with Ollama models using agent profiles. Agents can request shell "
                    "commands and file reads/writes; **every call is shown to you first** and only "
                    "runs when you click Run. " + _NOTE)
        gr.HTML(_frame("/ollama/agent"))
