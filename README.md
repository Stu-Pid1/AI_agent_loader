# AI Agent Loader

A local AI model runner with a browser-based GUI. Browse, download, and run Hugging Face models on your own hardware.

## Features

- **Hub Browser** — Search and explore Hugging Face models with filters for task type, library, and popularity. View model cards, file sizes, and download with one click.
- **Text Generation** — Run LLMs (Llama, Mistral, Phi, etc.) with chat and completion modes. Supports both transformers and quantized GGUF models.
- **Image Generation** — Generate images with Stable Diffusion, SDXL, Flux, and other diffusion models.
- **Classification** — Text classification, sentiment analysis, image classification, and named entity recognition.
- **Speech** — Speech-to-text (Whisper) and text-to-speech.
- **Object Detection** — Detect objects in images with bounding boxes.
- **Summarization & Translation** — Summarize long texts and translate between languages.
- **Ollama Control & Ollama Agent** (Linux) — Manage a local Ollama service (sandboxed/local mode, start/stop, GPU placement, models) and chat with Ollama agents (by text or fully local voice) whose shell/file tool calls each need your approval before running. See [ollama_control/README.md](ollama_control/README.md).

## Linux quick start (tested: Ubuntu 26.04, Python 3.14, RTX 5090 + RTX 3090)

```bash
python3 -m venv venv
venv/bin/pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
venv/bin/pip install -r requirements.txt   # skip the torch/llama-cpp/openvoice lines if you like, see below
CUDACXX=/usr/local/cuda/bin/nvcc CMAKE_ARGS="-DGGML_CUDA=on" venv/bin/pip install llama-cpp-python
venv/bin/pip install --no-deps openvoice-cli
./launch.sh        # closes an older copy, opens http://127.0.0.1:7860, logs to ~/.cache/ai-agent-loader.log
```
RTX 50-series cards need a CUDA 12.8+ PyTorch build (cu128/cu130); the cu121 one below does not support them.

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA support (recommended)
- ~2GB disk space for the app + space for downloaded models

## Setup

1. **Clone the repository:**
   ```bash
   git clone <repo-url>
   cd AI_agent_loader
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   # source venv/bin/activate  # Linux/Mac
   ```

3. **Install PyTorch with CUDA:**
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   ```

4. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

5. **(Optional) GGUF support with GPU acceleration:**
   ```bash
   set CMAKE_ARGS=-DGGML_CUDA=on
   pip install llama-cpp-python --force-reinstall --no-cache-dir
   ```

6. **(Optional) Set up Hugging Face token for gated models:**
   ```bash
   copy .env.example .env
   # Edit .env and add your HF token
   ```

## Where models are stored
One folder holds every model:

| | Linux | Windows |
|---|---|---|
| models folder (Hugging Face downloads) | `/run/media/stu/fast_1T_a/AI` | `G:\AI` |
| Ollama's models (`OLLAMA_MODELS`) | `/run/media/stu/fast_1T_a/AI/ollama/models` | `G:\AI\ollama\models` |

Change it under Settings (or the folder picker in Hub Browser / Download Queue; they are the same
setting). Saving also points Ollama at `<folder>/ollama/models` and restarts it. Existing models are
not moved: move them yourself. The choice is saved per OS in `user_settings.json`
(`models_root_linux` / `models_root_windows`); the environment variable `AI_MODELS_DIR` overrides it.
The defaults live in `config/model_root.py`. On Linux, Ollama's folder is set via the root helper
(re-run `sudo bash ollama_control/scripts/setup-once.sh` once so this needs no password); on Windows
via the user variable `OLLAMA_MODELS`. Ollama Control shows a warning with a fix button if Ollama
uses a different folder.

## Usage

```bash
python app.py
```

It opens `http://127.0.0.1:7860` in your browser by itself (add `--no-browser` to skip that). Starting it again closes the copy that is already running, so it always runs your latest code.

### Quick Start

1. Go to the **Hub Browser** tab
2. Search for a model (e.g., "TinyLlama" for text generation)
3. Click a result to see details, then click **Download Model**
4. Switch to the appropriate tab (e.g., **Text Generation**)
5. Click **Refresh**, select the model, click **Load**
6. Enter a prompt and click **Generate**

## Architecture

The app uses a modular runner system. Each AI task type has its own runner that implements a common interface (`load`, `run`, `unload`). Adding support for a new model type requires:

1. Create a new runner in `runners/`
2. Create a UI tab in `ui/`
3. Register the pipeline tag in `config/task_registry.py`
4. Add the tab to `ui/app_builder.py`
