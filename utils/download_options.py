"""What can be downloaded from a Hugging Face repo, as a list of choices, so you
fetch one quantization/format instead of everything in the repo.

* GGUF repos: one choice per quantization (Q4_K_M, Q8_0, UD-Q4_K_XL, ...). If the
  repo has a vision projector (mmproj-*.gguf) the best one is added to each choice.
* transformers / diffusers repos: safetensors in half precision (fp16/bf16) when the
  repo offers it, safetensors full precision, or PyTorch .bin, each with the small
  config/tokenizer files they need. ONNX, OpenVINO, CoreML, TensorFlow and Flax copies
  are left out.
* "All files" (ALL_VARIANTS_LABEL) is always offered as well.
"""
import re
from typing import Dict, List, Optional, Tuple

from utils.gguf import ALL_VARIANTS_LABEL, GGUFVariant, group_gguf_variants, is_mmproj, pick_default_variant

WEIGHT_EXT = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".onnx_data", ".msgpack",
              ".h5", ".gguf", ".tflite", ".mlmodel", ".ot", ".npz", ".pb", ".keras")
OTHER_RUNTIME_DIRS = re.compile(r"(^|/)(onnx|openvino|coreml|tflite|tf|flax|mlx)(/|$)", re.I)
HALF = re.compile(r"[.\-_](fp16|bf16|f16|half)[.\-_]", re.I)
DOCS = re.compile(r"\.(png|jpe?g|gif|webp|mp4|mp3|wav|pdf)$", re.I)

FP16 = "safetensors (fp16 / half precision)"
FULL = "safetensors (full precision)"
BIN = "PyTorch .bin"


def _is_weight(name: str) -> bool:
    n = name.lower()
    return n.endswith(WEIGHT_EXT) or ".safetensors" in n and not n.endswith(".json")


def _pick_mmproj(siblings: List[Dict]) -> Optional[Dict]:
    projs = [s for s in siblings if s.get("filename", "").lower().endswith(".gguf") and is_mmproj(s["filename"])]
    if not projs:
        return None
    for pref in ("F16", "BF16", "Q8_0", "F32"):
        for s in projs:
            if pref.lower() in s["filename"].lower():
                return s
    return min(projs, key=lambda s: s.get("size") or 0)


def download_options(siblings: List[Dict]) -> Tuple[List[GGUFVariant], Optional[str], str]:
    """Returns (choices, default label, kind) where kind is 'gguf', 'weights' or ''."""
    gguf = group_gguf_variants(siblings)
    if gguf:
        proj = _pick_mmproj(siblings)
        if proj:
            for v in gguf:
                v.files.append(proj["filename"])
                v.size_bytes += proj.get("size") or 0
        return gguf, pick_default_variant(gguf), "gguf"

    support, safe_half, safe_full, bins = [], [], [], []
    is_diffusers = any(s.get("filename") == "model_index.json" for s in siblings)
    for s in siblings:
        name = s.get("filename", "")
        if OTHER_RUNTIME_DIRS.search(name) or DOCS.search(name):
            continue
        if is_diffusers and "/" not in name and _is_weight(name):
            continue   # top-level single-file checkpoints; the diffusers loader uses the folders
        if not _is_weight(name):
            support.append(s)
        elif ".safetensors" in name.lower():
            (safe_half if HALF.search(name) else safe_full).append(s)
        elif name.lower().endswith((".bin", ".pt", ".pth")):
            bins.append(s)

    def opt(label, files):
        chosen = support + files
        return GGUFVariant(label=label, files=[f["filename"] for f in chosen],
                           size_bytes=sum(f.get("size") or 0 for f in chosen))

    out = []
    if safe_half:   # folders without a half-precision file (e.g. some diffusers parts) keep full precision
        half_dirs = {f["filename"].rpartition("/")[0] for f in safe_half}
        out.append(opt(FP16, safe_half + [f for f in safe_full if f["filename"].rpartition("/")[0] not in half_dirs]))
    if safe_full:
        out.append(opt(FULL, safe_full))
    if bins and not (safe_half or safe_full):
        out.append(opt(BIN, bins))
    if not out:
        return [], None, ""
    return out, out[0].label, "weights"
