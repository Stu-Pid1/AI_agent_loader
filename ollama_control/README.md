# Ollama Control + Ollama Agent

Control panel and approval-gated agent chat for a local [Ollama](https://ollama.com) service
(Linux, systemd `ollama.service`).

**Two ways to open it**
- Inside AI Agent Loader: `python app.py`, then the **Ollama** / **Ollama Agent** tabs,
  or directly http://127.0.0.1:7860/ollama/ and http://127.0.0.1:7860/ollama/agent
- Standalone (no Gradio/torch, Python stdlib only): `python3 -m ollama_control.standalone`
  from the repo root, then http://127.0.0.1:8790. `bash ollama_control/scripts/install-desktop-icon.sh`
  makes a desktop launcher for it.

**Control page** (`/ollama/`): start/stop/restart, start at boot, **Sandboxed** (listen only on the
AI-sandbox bridge 10.77.0.1) vs **Local** (127.0.0.1), GPU memory, multi-GPU spread + split ratio,
models (pull / unload / delete), quick chat with a GPU picker, service log.

**Agent page** (`/ollama/agent`): pick an agent profile and chat. Agents with tools can ask to run
shell commands or read/write files. **Every call is shown to you first**: edit it, **Run**, **Refuse**
(with a note to the agent), or **Refuse & stop**. File writes show a diff. Chats are kept in the browser.

## One-time setup for one-click switching
Mode switching, start/stop and GPU settings need root. Without setup each click asks for your password
(pkexec). With setup they are one click:

    sudo bash ollama_control/scripts/setup-once.sh

It installs `scripts/ollama-mode` as root-owned `/usr/local/sbin/ollama-mode` and adds a sudoers rule
letting **only that script** run without a password. Re-run after editing `ollama-mode`.
Undo: `sudo rm /usr/local/sbin/ollama-mode /etc/sudoers.d/ollama-mode`

## Files
| file | what | after editing |
|---|---|---|
| static/index.html, static/agent.html | the two pages | refresh browser |
| agents/*.json | agent profiles: model, system prompt, tools, thinking, gpu, options | refresh (or Edit agent in the UI) |
| agent_tools.py | tools agents can request (add new ones here) | restart app / ↻ GUI (standalone) |
| core.py, routes.py, standalone.py | shared logic, FastAPI router (/ollama), stdlib server | restart app / ↻ GUI |
| scripts/ollama-mode | root helper: sandbox/local, start/stop, enable/disable, gpu | re-run setup-once.sh |

## GPU placement
- Per chat / per agent (no restart): GPU auto / one specific card. Uses Ollama's `main_gpu`
  option; the model reloads on that card (spills to CPU if it doesn't fit).
- Service-wide (restarts Ollama): spread every model across all GPUs (`OLLAMA_SCHED_SPREAD`) and a
  split ratio between GPU 0 and GPU 1 (`LLAMA_ARG_TENSOR_SPLIT`, read by Ollama's llama.cpp engine;
  checked with Ollama 0.40.17), written to `/etc/systemd/system/ollama.service.d/gpu.conf`.

## Safety
- The main app listens on all interfaces, but every `/ollama` route refuses requests that do not come
  from this PC (loopback client and localhost Host header). POSTs also need an `X-Ollama-GUI` header,
  which other websites cannot send. The standalone server listens on 127.0.0.1 only.
- Approval happens in the page: the server runs a tool call when the page posts it, which it only does
  after you click Run. Commands run as your user (never root), without stdin, so `sudo` fails.
