# Ollama Control + Ollama Agent

Control panel and approval-gated agent chat for a local [Ollama](https://ollama.com) service
(Linux, systemd `ollama.service`).

**Two ways to open it**
- Inside AI Agent Loader: `python app.py`, then the **Ollama** / **Ollama Agent** tabs,
  or directly http://127.0.0.1:7860/ollama/ and http://127.0.0.1:7860/ollama/agent
- Standalone (no Gradio/torch, Python stdlib only): `python3 -m ollama_control.standalone`
  from the repo root; opens http://127.0.0.1:8790 by itself (`--no-browser` to skip). Starting either one
  again closes the copy already running, so it always runs your latest code. `bash ollama_control/scripts/install-desktop-icon.sh`
  makes a desktop launcher for it.

**Control page** (`/ollama/`): start/stop/restart, start at boot, **Sandboxed** (listen only on the
AI-sandbox bridge 10.77.0.1) vs **Local** (127.0.0.1), GPU memory, multi-GPU spread + split ratio,
models (pull / unload / delete), quick chat with a GPU picker, service log.

**Agent page** (`/ollama/agent`): pick an agent profile and chat. Agents with tools can ask to run
shell commands or read/write files. **Every call is shown to you first**: edit it, **Run**, **Refuse**
(with a note to the agent), or **Refuse & stop**. File writes show a diff. Chats are kept in the browser.

## Permissions (what agents may do)
The agent page's **Permissions** panel has one tick box per ability, for all agents:

| ability | tools | |
|---|---|---|
| Terminal | run_command | shell commands as you (never root) |
| Read files | read_file, list_dir | |
| Write files | write_file | shows a diff before writing |
| Read web pages | fetch_url | downloads a page and reads its text (no JavaScript, no search engine) |
| Web browser | open_url | opens a page in your normal browser, on screen |
| Apps & files | list_apps, launch_app, open_path | starts installed apps (.desktop files), opens files/folders |
| See the screen | screenshot | all monitors via the GNOME screenshot portal; needs one click on **Allow in GNOME** |
| Keyboard & mouse | type_text, press_keys, mouse_move, mouse_click, scroll | virtual devices via /dev/uinput (works on Wayland) |

Keyboard and mouse actions wait 3 s after you click Run (`delay_seconds`) so you can click into the
target window first. Screenshots are shown on the card; only models with vision (e.g. `qwen2.5vl`,
`gemma3`) are sent the picture. The **Desktop helper** agent is set up for this kind of work.

Ticked = the agent may *ask*; every call still needs your Run click. Unticked = the tools are not
offered to the model at all, it is told the ability is off, and the server refuses them even if called
directly. Saved in `~/.local/share/ollama-control/permissions.json`. New abilities: add a group to
`CAPABILITIES` in `agent_tools.py`.

## Voice (talk to it, hear it answer)
Fully local: your speech is transcribed by **Whisper** (faster-whisper) and replies are spoken by
**Piper**, both running on this PC. No audio goes to any online service.

- **🎤 Talk** (or Ctrl+Space): speak; it stops by itself after a short pause, transcribes, and sends
  (untick *auto-send* to edit the text first).
- **🔊 speak replies**: replies are read aloud sentence by sentence while they stream in.
  Code blocks are skipped. Talking or pressing Stop cuts it off.
- **hands-free**: after a reply has been spoken it starts listening again; 8 s of silence ends it.
- In the agent, tool calls are never approved by voice: it says it needs your approval, and you click.

Install once (no root; about 800 MB of packages and models):

    bash ollama_control/scripts/setup-voice.sh                             # for the standalone server
    bash ollama_control/scripts/setup-voice.sh /path/to/venv/bin/python    # for AI Agent Loader's venv

Without Piper, replies use the browser's built-in voice. Without faster-whisper, the mic button is off.
Settings: `OLLAMA_VOICE_STT_MODEL` (default `small`), `OLLAMA_VOICE_STT_DEVICE` (`auto`/`cuda`/`cpu`),
`OLLAMA_VOICE_DIR` (default `~/.local/share/ollama-control`). Whisper uses the GPU only if CUDA 12
cuBLAS/cuDNN libraries are installed, otherwise the CPU (about 1.5 s for a 6 s sentence on this PC).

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
| static/index.html, static/agent.html, static/voice.js, static/ctx.js | the two pages, shared voice code, auto-growing context | refresh browser |
| agents/*.json | agent profiles: model, system prompt, tools, thinking, gpu, options | refresh (or Edit agent in the UI) |
| agent_tools.py | tools agents can request (add new ones here) | restart app / ↻ GUI (standalone) |
| core.py, routes.py, standalone.py, voice.py | shared logic, FastAPI router (/ollama), stdlib server, Whisper/Piper | restart app / ↻ GUI |
| scripts/ollama-mode | root helper: sandbox/local, start/stop, enable/disable, gpu, models | re-run setup-once.sh |

## Context window (grows automatically)
Both chats size `num_ctx` for you. A chat starts at the agent's "Starting context" (quick chat: the
model's own default) and, before each message, grows when the conversation needs more: in big steps
(≥1.5×, multiples of 8k, so Ollama doesn't reload the model every message), never shrinking within a
chat, up to the model's trained maximum (e.g. 256k for qwen27b). Untick "Grow context automatically"
in Edit agent to keep a fixed size.

The meter next to Send shows conversation tokens / num_ctx (max) and estimated GPU memory: model
weights + KV cache (bytes per token from the model's metadata, `api/ctxinfo`) against what is free for
Ollama. Warnings appear in the chat at ~85% (amber) and when it won't fit (red: Ollama will put part of
the model in system RAM, much slower). After each reply `api/ps` shows what Ollama really allocated,
which corrects the estimate and catches a real spill. Past the model's maximum Ollama drops the oldest
messages; you get a warning to start a new chat. To fit roughly twice the context, set
`OLLAMA_KV_CACHE_TYPE=q8_0` and `OLLAMA_FLASH_ATTENTION=1` on the Ollama service (the estimate reads it).

## Models folder
Ollama's models live in `<app models folder>/ollama/models` (default
`/run/media/stu/fast_1T_a/AI/ollama/models`, Windows `G:\AI\ollama\models`; see the main README).
Changing the folder in the app writes `OLLAMA_MODELS` to
`/etc/systemd/system/ollama.service.d/zz-models.conf` via `ollama-mode models <folder>` and restarts
Ollama. If the service uses a different folder, the control page shows a warning with a button to fix it.

## GPU placement
- Per chat / per agent (no restart): GPU auto / one specific card. Uses Ollama's `main_gpu`
  option; the model reloads on that card (spills to CPU if it doesn't fit).
- Service-wide, one GPU only (restarts Ollama): "RTX 5090 only" / "RTX 3090 only" hides the other card
  (`CUDA_VISIBLE_DEVICES=<GPU UUID>`), so models are never split; one too big for the card runs partly
  from normal RAM. Per-chat GPU pickers then only offer that card.
- Service-wide (restarts Ollama): spread every model across all GPUs (`OLLAMA_SCHED_SPREAD`) and a
  split ratio between GPU 0 and GPU 1 (`LLAMA_ARG_TENSOR_SPLIT`, read by Ollama's llama.cpp engine;
  checked with Ollama 0.40.17), written to `/etc/systemd/system/ollama.service.d/gpu.conf`.

## Safety
- The main app listens on all interfaces, but every `/ollama` route refuses requests that do not come
  from this PC (loopback client and localhost Host header). POSTs also need an `X-Ollama-GUI` header,
  which other websites cannot send. The standalone server listens on 127.0.0.1 only.
- Approval happens in the page: the server runs a tool call when the page posts it, which it only does
  after you click Run. Commands run as your user (never root), without stdin, so `sudo` fails.
