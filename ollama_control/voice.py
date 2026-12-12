"""Local voice for Ollama Control: speech-to-text with faster-whisper and text-to-speech
with Piper. Everything runs on this PC; no audio leaves it.

Optional: if the packages are missing, /api/voice/status says so and the pages fall back
to the browser's own speech synthesis for replies (microphone input needs faster-whisper).
Install: bash ollama_control/scripts/setup-voice.sh

Settings (environment variables):
  OLLAMA_VOICE_DIR        where Whisper models and Piper voices live
                          (default ~/.local/share/ollama-control)
  OLLAMA_VOICE_STT_MODEL  Whisper model: tiny, base, small, medium, large-v3, ...  (default small)
  OLLAMA_VOICE_STT_DEVICE auto | cuda | cpu   (default auto: GPU if it works, else CPU)
"""
import glob
import io
import logging
import os
import re
import threading
import wave

log = logging.getLogger("ollama_control.voice")

DATA = os.path.expanduser(os.environ.get("OLLAMA_VOICE_DIR", "~/.local/share/ollama-control"))
VOICES = os.path.join(DATA, "voices")
WHISPER_DIR = os.path.join(DATA, "whisper")
STT_MODEL = os.environ.get("OLLAMA_VOICE_STT_MODEL", "small")
STT_DEVICE = os.environ.get("OLLAMA_VOICE_STT_DEVICE", "auto")

_lock = threading.Lock()
_stt = None          # (WhisperModel, device)
_tts = {}            # voice id -> PiperVoice


def _have(mod):
    try:
        __import__(mod)
        return True
    except Exception:
        return False


def voices():
    return sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(VOICES, "*.onnx")))


def status():
    return {
        "stt": _have("faster_whisper"),
        "tts": _have("piper_tts") or _have("piper"),
        "stt_model": STT_MODEL,
        "stt_device": _stt[1] if _stt else None,
        "voices": voices(),
        "dir": DATA,
    }


# ---------- speech to text ----------
def _decode(audio: bytes):
    """Browser audio (webm/ogg/wav/...) -> 16 kHz mono float32, via PyAV.
    Done here rather than by faster-whisper's own decoder, which breaks on newer PyAV."""
    import av
    import numpy as np
    chunks = []
    with av.open(io.BytesIO(audio)) as container:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        for frame in container.decode(audio=0):
            chunks += [f.to_ndarray() for f in resampler.resample(frame)]
        chunks += [f.to_ndarray() for f in resampler.resample(None)]
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks, axis=1).reshape(-1).astype(np.float32) / 32768.0


def _load_stt():
    global _stt
    if _stt:
        return _stt
    import numpy as np
    from faster_whisper import WhisperModel
    os.makedirs(WHISPER_DIR, exist_ok=True)
    tries = [("cuda", "float16"), ("cpu", "int8")] if STT_DEVICE == "auto" else \
            [(STT_DEVICE, "float16" if STT_DEVICE == "cuda" else "int8")]
    last = None
    for device, ctype in tries:
        try:
            m = WhisperModel(STT_MODEL, device=device, compute_type=ctype, download_root=WHISPER_DIR)
            # warm-up: missing CUDA libraries only show up on first use
            list(m.transcribe(np.zeros(16000, dtype=np.float32))[0])
            _stt = (m, device)
            log.info("whisper %s loaded on %s", STT_MODEL, device)
            return _stt
        except Exception as e:  # try the next device
            last = e
            log.warning("whisper on %s failed: %s", device, e)
    raise RuntimeError(f"could not load Whisper: {last}")


def transcribe(audio: bytes, language=None):
    """audio: whatever the browser's MediaRecorder produced (usually webm/opus)."""
    samples = _decode(audio)
    if samples.size < 1600:  # < 0.1 s
        return {"text": "", "language": None, "device": _stt[1] if _stt else None}
    with _lock:
        model, device = _load_stt()
        segments, info = model.transcribe(samples, language=language or None, vad_filter=True, beam_size=5)
        text = " ".join(s.text.strip() for s in segments).strip()
    return {"text": text, "language": info.language, "device": device}


# ---------- text to speech ----------
def _load_tts(voice):
    if voice in _tts:
        return _tts[voice]
    try:
        from piper_tts import PiperVoice
    except ImportError:
        from piper import PiperVoice
    path = os.path.join(VOICES, voice + ".onnx")
    if not os.path.exists(path):
        raise FileNotFoundError(f"voice {voice!r} not found in {VOICES}")
    _tts[voice] = PiperVoice.load(path)
    return _tts[voice]


def clean_for_speech(text):
    text = re.sub(r"```.*?```", " (code omitted) ", text, flags=re.S)   # code blocks
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)              # links
    text = re.sub(r"^\s*[#>*\-|]+\s*", "", text, flags=re.M)            # headings, bullets, quotes
    text = re.sub(r"[*_~]{1,3}", "", text)
    return re.sub(r"\s+", " ", text).strip()


def speak(text, voice=None, speed=1.0):
    """Returns WAV bytes."""
    names = voices()
    if not names:
        raise FileNotFoundError(f"no Piper voices in {VOICES}; run scripts/setup-voice.sh")
    voice = voice if voice in names else names[0]
    text = clean_for_speech(text)
    if not text:
        text = "."
    try:
        from piper_tts.config import SynthesisConfig
    except ImportError:
        from piper.config import SynthesisConfig
    cfg = SynthesisConfig(length_scale=1.0 / max(0.5, min(2.0, float(speed or 1.0))))
    with _lock:
        pv = _load_tts(voice)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            pv.synthesize_wav(text, w, syn_config=cfg)
    return buf.getvalue()


def download_voice(voice):
    """Download a Piper voice by id (e.g. en_GB-alan-medium) into VOICES."""
    if not re.fullmatch(r"[a-zA-Z]{2,3}_[A-Za-z]{2}-[A-Za-z0-9_]+-(x_low|low|medium|high)", voice or ""):
        raise ValueError("voice id looks wrong; expected e.g. en_GB-alan-medium")
    try:
        from piper_tts.download_voices import download_voice as dl
    except ImportError:
        from piper.download_voices import download_voice as dl
    from pathlib import Path
    os.makedirs(VOICES, exist_ok=True)
    dl(voice, Path(VOICES))
    return voices()
