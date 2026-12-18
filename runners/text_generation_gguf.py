import os
import sys
import time
import logging
import glob
from typing import Any, Dict, List, Optional
from pathlib import Path

from runners.base import BaseRunner, RunnerInfo, RunnerStatus, RunResult
from utils.errors import ModelLoadError, VRAMError, ModelNotLoadedError

logger = logging.getLogger("ai_agent_loader.runners.text_generation_gguf")


def _ensure_cuda_dll_path() -> None:
    """Make sure llama-cpp-python's CUDA backend can actually find the CUDA runtime DLLs.

    llama-cpp-python loads its native libraries with ctypes winmode=RTLD_GLOBAL
    (which is 0 on Windows), which disables the "safe" os.add_dll_directory()
    search path and falls back to the classic search order — PATH included,
    os.add_dll_directory() additions ignored. CUDA 13+ also moved its runtime
    DLLs (cudart64_*.dll, cublas64_*.dll, ...) from <toolkit>/bin into
    <toolkit>/bin/x64, which a typical CUDA install does not add to PATH.
    Without this, ggml-cuda.dll fails to load and everything silently falls
    back to CPU.
    """
    if sys.platform != "win32":
        return
    cuda_path = os.environ.get("CUDA_PATH")
    if not cuda_path:
        return
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    for sub in (os.path.join("bin", "x64"), "bin"):
        candidate = os.path.join(cuda_path, sub)
        if os.path.isdir(candidate) and candidate not in path_entries:
            os.environ["PATH"] = candidate + os.pathsep + os.environ.get("PATH", "")
            path_entries.insert(0, candidate)


CTX_STEP = 4096


def _gpu_memory() -> "tuple[int, int]":
    """(total, free) bytes across all NVIDIA GPUs — llama.cpp spreads layers over all of
    them. Counts memory used by every process, unlike torch's own allocator stats."""
    import subprocess
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout
        rows = [[int(x) for x in line.split(",")] for line in out.splitlines() if line.strip()]
        mib = 1024 * 1024
        return sum(r[0] for r in rows) * mib, sum(r[1] for r in rows) * mib
    except Exception:
        try:
            import torch
            pairs = [torch.cuda.mem_get_info(i) for i in range(torch.cuda.device_count())]
            return sum(t for _, t in pairs), sum(f for f, _ in pairs)
        except Exception:
            return 0, 0


def _gb(b: float) -> str:
    return f"{b / 2**30:.1f} GB"


class GGUFTextGenerationRunner(BaseRunner):
    """The context window starts at the n_ctx chosen when loading and grows automatically:
    when a conversation no longer fits, the model is reloaded with a bigger one (up to the
    model's trained maximum). Notices about that, and warnings when the context gets big
    for the GPUs' memory, are collected for the UI via pop_notices()."""

    def __init__(self, device: str = "cuda"):
        super().__init__(device)
        self._llm = None
        self._n_ctx = None
        self._model_path = None
        self._n_gpu_layers = 0
        self._flash_attn = False
        self._auto_ctx = True
        self._notices: List["tuple[str, str]"] = []

    @staticmethod
    def get_info() -> RunnerInfo:
        return RunnerInfo(
            name="Text Generation (GGUF)",
            supported_pipeline_tags=["text-generation"],
            supported_libraries=["llama-cpp-python"],
            description="Run quantized GGUF models efficiently using llama-cpp-python. "
            "Great for running large models on limited VRAM.",
            input_description="Text prompt or chat messages",
            output_description="Generated text",
        )

    @staticmethod
    def _local_gguf_files(model_id: str) -> List[str]:
        """GGUF filenames already present in the local cache — never the Hub."""
        from config.settings import Settings
        from core.cache_manager import CacheManager

        cache_manager = CacheManager(cache_dir=str(Settings.DEFAULT_CACHE_DIR))
        return [f for f in cache_manager.list_local_files(model_id) if f.endswith(".gguf")]

    @classmethod
    def find_gguf_file(cls, model_id: str) -> Optional[str]:
        gguf_files = cls._local_gguf_files(model_id)
        if not gguf_files:
            return None

        # Prefer Q4_K_M quantization, then Q5, then the smallest file
        for preferred in ["Q4_K_M", "Q4_K_S", "Q5_K_M", "q4_k_m", "q5_k_m"]:
            for f in gguf_files:
                if preferred in f:
                    return f
        return gguf_files[0]

    @classmethod
    def has_gguf_files(cls, model_id: str) -> bool:
        return bool(cls._local_gguf_files(model_id))

    def load(self, model_id: str, **kwargs) -> None:
        self._status = RunnerStatus.LOADING
        try:
            _ensure_cuda_dll_path()
            from llama_cpp import Llama
            from config.settings import Settings
            from core.cache_manager import CacheManager

            cache_manager = CacheManager(cache_dir=str(Settings.DEFAULT_CACHE_DIR))
            local_dir = cache_manager.resolve_local_model_path(model_id)
            if not local_dir:
                raise ModelLoadError(
                    f"'{model_id}' is not present in the local cache at "
                    f"{Settings.DEFAULT_CACHE_DIR}. Download it from the Hub Browser tab first."
                )

            gguf_file = kwargs.get("gguf_file") or self.find_gguf_file(model_id)
            if not gguf_file:
                raise ModelLoadError(
                    f"No GGUF file found in the local cache for {model_id}. "
                    f"This model may not have quantized versions, or the download is incomplete."
                )

            model_path = str(Path(local_dir) / gguf_file)
            if not Path(model_path).exists():
                raise ModelLoadError(
                    f"'{gguf_file}' was not found in the local cache for {model_id}."
                )

            logger.info(f"Loading local GGUF file: {model_path}")

            self._model_path = model_path
            self._n_gpu_layers = -1 if self._device == "cuda" else 0
            # Flash attention keeps the per-context compute buffers small, which is what
            # makes long contexts fit on the GPU. Falls back if the model/GPU can't use it.
            self._flash_attn = self._device == "cuda"
            self._auto_ctx = bool(kwargs.get("auto_ctx", True))
            n_ctx = int(kwargs.get("n_ctx") or 4096)

            self._create_llm(n_ctx)
            self._model_id = model_id
            self._status = RunnerStatus.READY
            logger.info(f"Loaded GGUF model: {model_id} ({gguf_file}), n_ctx={n_ctx}, "
                        f"max {self._max_ctx()}, flash_attn={self._flash_attn}")
            self._check_vram(n_ctx)

        except Exception as e:
            self._status = RunnerStatus.ERROR
            self._llm = None
            if "CUDA" in str(e) or "memory" in str(e).lower():
                raise VRAMError(f"Insufficient VRAM to load {model_id}: {e}")
            raise ModelLoadError(f"Failed to load GGUF model {model_id}: {e}")

    def _create_llm(self, n_ctx: int) -> None:
        from llama_cpp import Llama

        def make(flash):
            return Llama(model_path=self._model_path, n_gpu_layers=self._n_gpu_layers,
                         n_ctx=n_ctx, flash_attn=flash, verbose=False)
        try:
            self._llm = make(self._flash_attn)
        except Exception:
            if not self._flash_attn:
                raise
            logger.info("Loading with flash attention failed; retrying without it")
            self._flash_attn = False
            self._llm = make(False)
        self._n_ctx = n_ctx

    def _free_llm(self) -> None:
        if self._llm is not None:
            try:
                self._llm.close()
            except Exception:
                pass
            self._llm = None
        import gc
        gc.collect()

    def _meta(self, key: str, default=None):
        md = getattr(self._llm, "metadata", None) or {}
        arch = md.get("general.architecture", "")
        return md.get(f"{arch}.{key}", default)

    def _max_ctx(self) -> int:
        """The context length the model was trained for (0 if unknown)."""
        try:
            return int(self._llm.n_ctx_train()) if hasattr(self._llm, "n_ctx_train") else int(self._meta("context_length", 0))
        except Exception:
            try:
                return int(self._meta("context_length", 0))
            except Exception:
                return 0

    def kv_bytes_per_token(self) -> int:
        """KV-cache bytes one token of context costs (f16 cache), from GGUF metadata."""
        try:
            layers = int(self._meta("block_count", 0))
            heads = int(self._meta("attention.head_count", 1)) or 1
            kv_heads = int(self._meta("attention.head_count_kv", heads))
            emb = int(self._meta("embedding_length", 0))
            klen = int(self._meta("attention.key_length", emb // heads))
            vlen = int(self._meta("attention.value_length", klen))
            interval = int(self._meta("full_attention_interval", 1)) or 1   # hybrid models
            return (layers // interval) * kv_heads * (klen + vlen) * 2
        except Exception:
            return 0

    def pop_notices(self) -> List["tuple[str, str]"]:
        """[(level, text)] since the last call; level is "info" or "warning"."""
        out, self._notices = self._notices, []
        return out

    def _notice(self, level: str, text: str) -> None:
        (logger.warning if level == "warning" else logger.info)(text)
        self._notices.append((level, text))

    def _check_vram(self, n_ctx: int) -> None:
        """Warn when the loaded context leaves the GPUs nearly full (after loading)."""
        if self._n_gpu_layers == 0:
            return
        total, free = _gpu_memory()
        if not total:
            return
        kv = self.kv_bytes_per_token() * n_ctx
        if free < 0.08 * total or free < 1.5 * 2**30:
            self._notice("warning",
                f"⚠ GPU memory is nearly full: {_gb(total - free)} of {_gb(total)} used with a "
                f"{n_ctx:,}-token context (≈ {_gb(kv)} of that is the context). Growing it much more "
                f"will fail to load or run out of memory — start a new conversation to free it.")

    def _grow_context(self, need: int) -> None:
        """Reload the model with a context big enough for `need` tokens."""
        old = self._n_ctx or 4096
        max_ctx = self._max_ctx()
        per_tok = self.kv_bytes_per_token()
        round_up = lambda t: -(-t // CTX_STEP) * CTX_STEP
        want = round_up(max(need, int(old * 1.5)))     # grow in big steps: fewer reloads

        total, free = _gpu_memory() if self._n_gpu_layers else (0, 0)
        if total and per_tok:
            # the old KV cache is freed by the reload; ~5% headroom for compute buffers
            room = free + per_tok * old - 0.05 * total
            if per_tok * want > room and per_tok * round_up(need) <= room:
                want = round_up(need)
        if max_ctx:
            if need > max_ctx:
                self._notice("warning",
                    f"⛔ This conversation (≈ {need:,} tokens incl. the reply) is longer than the model's "
                    f"maximum context of {max_ctx:,} tokens. Start a new conversation (paste in a summary), "
                    f"or shorten the history/system prompt — the reply will be cut short.")
            want = min(want, max_ctx)
        if want <= old:
            return

        if total and per_tok:
            after = (total - free) + per_tok * (want - old)
            if after > total:
                self._notice("warning",
                    f"⛔ A {want:,}-token context needs ≈ {_gb(per_tok * want)} for the context alone and "
                    f"probably won't fit in GPU memory ({_gb(free + per_tok * old)} available). Trying anyway; "
                    f"if it fails the old {old:,}-token context is kept.")
            elif after > 0.9 * total:
                self._notice("warning",
                    f"⚠ Context is getting big for your GPUs: ≈ {_gb(after)} of {_gb(total)} will be in use "
                    f"with a {want:,}-token context ({_gb(per_tok * want)} of that is the context). "
                    f"A bit more and it won't fit.")

        logger.info(f"Growing context {old} -> {want} tokens (need {need})")
        t0 = time.time()
        self._free_llm()
        try:
            self._create_llm(want)
        except Exception as e:
            logger.warning(f"Reloading with n_ctx={want} failed: {e}; going back to {old}")
            self._free_llm()
            self._create_llm(old)
            self._notice("warning",
                f"⛔ Couldn't grow the context to {want:,} tokens (not enough memory: {e}). Kept "
                f"{old:,} tokens — start a new conversation or load a smaller model/quantization.")
            return
        self._notice("info",
            f"Context window grown {old:,} → {want:,} tokens (model max {max_ctx:,}); reloaded in "
            f"{time.time() - t0:.0f}s.")
        self._check_vram(want)

    def run(self, inputs: Any, **kwargs) -> RunResult:
        if not self.is_loaded() or self._llm is None:
            raise ModelNotLoadedError("No GGUF model loaded.")

        self._status = RunnerStatus.RUNNING
        try:
            params = {**self.get_default_parameters(), **kwargs}
            start_time = time.time()

            is_chat = isinstance(inputs, list) and all(
                isinstance(m, dict) and "role" in m for m in inputs
            )
            prompt_text = (
                "\n".join(str(m.get("content", "")) for m in inputs) if is_chat else str(inputs)
            )
            requested_tokens = int(params["max_new_tokens"])
            if self._auto_ctx:
                need = self._count_tokens(prompt_text) + (8 * len(inputs) if is_chat else 0) + requested_tokens + 64
                if need > (self._n_ctx or 4096):
                    self._grow_context(need)
            max_tokens, clamped = self._fit_to_context(prompt_text, requested_tokens)

            # Chat format
            if is_chat:
                response = self._llm.create_chat_completion(
                    messages=inputs,
                    max_tokens=max_tokens,
                    temperature=params["temperature"],
                    top_p=params["top_p"],
                    top_k=int(params["top_k"]),
                    repeat_penalty=params["repetition_penalty"],
                )
                text = response["choices"][0]["message"]["content"]
            else:
                # Completion format
                response = self._llm(
                    prompt_text,
                    max_tokens=max_tokens,
                    temperature=params["temperature"],
                    top_p=params["top_p"],
                    top_k=int(params["top_k"]),
                    repeat_penalty=params["repetition_penalty"],
                )
                text = response["choices"][0]["text"]

            elapsed = time.time() - start_time

            metadata = {
                "duration_seconds": round(elapsed, 2),
                "model_id": self._model_id,
                "backend": "llama-cpp-python",
                "n_ctx": self._n_ctx,
                "max_tokens_used": max_tokens,
            }
            if clamped:
                metadata["clamped_note"] = (
                    f"Requested {requested_tokens} tokens, but only {max_tokens} fit in the "
                    f"{self._n_ctx}-token context window alongside the current prompt"
                    + (" (the model's maximum)." if self._auto_ctx else
                       " — increase Context Window (n_ctx) when loading the model for more room.")
                )

            self._status = RunnerStatus.READY
            return RunResult(
                success=True,
                output=text.strip(),
                metadata=metadata,
            )

        except Exception as e:
            self._status = RunnerStatus.READY
            msg = str(e)
            if "exceed context window" in msg.lower():
                msg += (
                    f" — the prompt itself is longer than the {self._n_ctx}-token context "
                    f"window. Increase Context Window (n_ctx) when loading the model, or "
                    f"shorten the conversation/system prompt."
                )
            return RunResult(success=False, output=None, error=msg)

    def _fit_to_context(self, prompt_text: str, requested_tokens: int) -> "tuple[int, bool]":
        """Clamps max_tokens so prompt + generation can't exceed n_ctx.

        Without this, requesting more tokens than actually fit (easy to do
        now that the Max Tokens slider has no artificial ceiling) crashes
        with a raw llama.cpp "exceed context window" error instead of just
        generating as much as will fit.
        """
        available = self._n_ctx or 4096
        prompt_tokens = self._count_tokens(prompt_text)

        safety_margin = 64
        max_allowed = max(16, available - prompt_tokens - safety_margin)
        max_tokens = min(requested_tokens, max_allowed)
        return max_tokens, max_tokens < requested_tokens

    def _count_tokens(self, text: str) -> int:
        try:
            return len(self._llm.tokenize(text.encode("utf-8")))
        except Exception:
            return 0

    def unload(self) -> None:
        self._free_llm()
        self._n_ctx = None
        super().unload()

    def get_default_parameters(self) -> Dict[str, Any]:
        return {
            "max_new_tokens": 512,
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 50,
            "repetition_penalty": 1.1,
        }

    def validate_model(self, model_id: str) -> bool:
        return self.has_gguf_files(model_id)
