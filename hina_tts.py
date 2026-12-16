"""
H.I.N.A — Local Neural Soft Anime Voice Engine (kokoro-onnx)
============================================================
DynamicalStudios Pvt Ltd

Synthesizes natural, soft anime companion speech completely offline via
`kokoro-onnx` (kokoro-v1.0.int8.onnx + voices-v1.0.bin) with graceful fallback
signal when model files are absent.
"""

from __future__ import annotations

import io
import os
import re
import threading
import wave
from typing import Any, Dict, Optional, Tuple


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_KOKORO_DIR = os.environ.get("HINA_KOKORO_DIR", "").strip() or os.path.join(
    os.path.dirname(BASE_DIR), "hf_cache", "kokoro"
)
MODEL_FILE = os.path.join(DEFAULT_KOKORO_DIR, "kokoro-v1.0.int8.onnx")
VOICES_FILE = os.path.join(DEFAULT_KOKORO_DIR, "voices-v1.0.bin")

_KOKORO_LOCK = threading.Lock()
_KOKORO_INST: Optional[Any] = None

VOICE_PRESETS: Dict[str, Dict[str, Any]] = {
    "Anime Soft (H.I.N.A)": {"blend": [("af_nicole", 0.55), ("af_bella", 0.45)], "speed": 0.95},
    "Anime Bright": {"blend": [("af_heart", 0.7), ("af_bella", 0.3)], "speed": 1.02},
    "Velvet H.I.N.A": {"blend": [("af_sky", 0.65), ("af_nicole", 0.35)], "speed": 0.98},
}


def is_neural_tts_ready() -> bool:
    """Return True only when kokoro_onnx and local ONNX weights are present."""
    if not (os.path.isfile(MODEL_FILE) and os.path.getsize(MODEL_FILE) > 10_000_000):
        return False
    if not (os.path.isfile(VOICES_FILE) and os.path.getsize(VOICES_FILE) > 1_000_000):
        return False
    try:
        import kokoro_onnx  # noqa: F401
        return True
    except Exception:
        return False


def _get_kokoro() -> Any:
    global _KOKORO_INST
    with _KOKORO_LOCK:
        if _KOKORO_INST is None:
            from kokoro_onnx import Kokoro
            _KOKORO_INST = Kokoro(MODEL_FILE, VOICES_FILE)
        return _KOKORO_INST


def warm_neural_tts() -> bool:
    """Pre-load Kokoro ONNX voice model in RAM so the first voice reply has zero cold start delay."""
    if not is_neural_tts_ready():
        return False
    try:
        _get_kokoro()
        return True
    except Exception:
        return False


def clean_speech_text(text: str) -> str:
    """Strip markdown syntax, code fences, and URLs so spoken speech sounds natural."""
    s = re.sub(r"```[\s\S]*?```", " code snippet attached. ", text or "")
    s = re.sub(r"https?://\S+", "", s)
    s = re.sub(r"[`*_#>|~\[\]]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:650]


def synthesize_anime_wav(
    text: str,
    preset: str = "Anime Soft (H.I.N.A)",
    speed_label: str = "Normal",
) -> Tuple[bytes, int]:
    """Synthesize clean 16-bit mono PCM WAV audio bytes using blended Kokoro neural voices."""
    if not is_neural_tts_ready():
        raise RuntimeError("Kokoro neural voice weights are not ready on disk.")

    clean = clean_speech_text(text)
    if not clean:
        raise ValueError("Nothing speakable after cleaning text.")

    import numpy as np

    k = _get_kokoro()
    cfg = VOICE_PRESETS.get(preset) or VOICE_PRESETS["Anime Soft (H.I.N.A)"]
    voice_vec = None
    for v_name, weight in cfg["blend"]:
        style = k.get_voice_style(v_name)
        voice_vec = style * weight if voice_vec is None else (voice_vec + style * weight)

    mult = 1.15 if speed_label == "Fast" else (0.88 if speed_label == "Slow" else 1.0)
    eff_speed = max(0.75, min(1.35, float(cfg["speed"]) * mult))

    samples, sr = k.create(clean, voice=voice_vec, speed=eff_speed, lang="en-us")
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue(), int(sr)
