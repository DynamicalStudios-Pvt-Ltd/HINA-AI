"""
H.I.N.A v3.0 — Hierarchical Intelligent Neural Assistant (Female JARVIS)
========================================================================
Built completely from scratch in pure Python by DynamicalStudios Pvt Ltd:
- Custom multi-layer causal Transformer (`hina_llm.py`) trained from zero
- Per-tenant isolated self-evolution, preferences, rules, and feedback replay
- Non-blocking Female TTS (Microsoft Zira Desktop via pyttsx3 + SAPI fallback)
- Safe-by-default PC tools and multi-tenant hub for commercial API serving
"""

from __future__ import annotations

import argparse
import ast
import base64
import json
import operator
import os
import queue
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

try:
    import pyttsx3  # type: ignore
except Exception:  # pragma: no cover - optional runtime dependency
    pyttsx3 = None

from hina_llm import HinaAIAgent, TORCH_AVAILABLE, _load_corpus_file
from hina_policy import HinaPolicyEngine
from hina_providers import MODEL_CATALOG, PROVIDER_META, call_provider_chat, call_provider_messages, get_catalog_entry, resolve_provider_key

try:
    from hina_pro_engine import HinaProEngine, PRO_IMAGE_READY, PRO_LLM_READY, _looks_like_image_request
except Exception:  # pragma: no cover - optional Pro GPU dependencies
    HinaProEngine = None  # type: ignore
    PRO_LLM_READY = False
    PRO_IMAGE_READY = False
    _looks_like_image_request = None  # type: ignore

_PRO_ENGINE_SINGLETON: Optional[Any] = None
_PRO_ENGINE_LOCK = threading.Lock()


def get_shared_pro_engine() -> Optional[Any]:
    """Return process-wide thread-safe HinaProEngine so 6 GB VRAM isn't duplicated across tenants."""
    global _PRO_ENGINE_SINGLETON
    if HinaProEngine is None:
        return None
    with _PRO_ENGINE_LOCK:
        if _PRO_ENGINE_SINGLETON is None:
            _PRO_ENGINE_SINGLETON = HinaProEngine()
        return _PRO_ENGINE_SINGLETON


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("HINA_DATA_DIR", "").strip() or BASE_DIR
DEFAULT_CKPT_PATH = os.path.join(DATA_DIR, "hina_ckpt.json")
DEFAULT_GPU_CKPT_PATH = os.path.join(DATA_DIR, "hina_ckpt_gpu.pt")
DEFAULT_BASE_CKPT_PATH = os.path.join(BASE_DIR, "models", "hina_base_v3.json")
DEFAULT_GPU_BASE_PATH = os.path.join(BASE_DIR, "models", "hina_base_v3_gpu.pt")
DEFAULT_FOUNDATION_PATH = os.path.join(BASE_DIR, "datasets", "hina_foundation.jsonl")
DEFAULT_MEMORY_PATH = os.path.join(DATA_DIR, "hina_memory.json")


def remote_llm_configured() -> bool:
    return bool(os.environ.get("HINA_REMOTE_LLM_URL", "").strip() and os.environ.get("HINA_REMOTE_LLM_KEY", "").strip())


def remote_image_configured() -> bool:
    return bool(os.environ.get("HINA_REMOTE_IMAGE_URL", "").strip() and os.environ.get("HINA_REMOTE_IMAGE_KEY", "").strip())


def _remote_chat_completion(
    prompt: str,
    history: Optional[List[Dict[str, str]]] = None,
    system_prompt: str = "",
) -> Tuple[str, str]:
    """Call an OpenAI-compatible remote LLM/GPU endpoint (RunPod, OpenRouter, Groq, HF)."""
    base_url = os.environ.get("HINA_REMOTE_LLM_URL", "").strip().rstrip("/")
    api_key = os.environ.get("HINA_REMOTE_LLM_KEY", "").strip()
    model_id = os.environ.get("HINA_REMOTE_LLM_MODEL", "").strip() or "Qwen/Qwen2.5-Coder-7B-Instruct"
    endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"

    msgs: List[Dict[str, str]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    for h in (history or [])[-6:]:
        role = "user" if h.get("role") == "user" else "assistant"
        txt = str(h.get("text") or h.get("content") or "").strip()
        if txt:
            msgs.append({"role": role, "content": txt})
    msgs.append({"role": "user", "content": prompt})

    payload = json.dumps({
        "model": model_id,
        "messages": msgs,
        "temperature": 0.45,
        "max_tokens": 900,
    }).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "DynamicalStudios-HINA/3.4",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    reply = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "").strip()
    return f"cloud_relay:{model_id}", (reply or "No response returned from cloud inference backend.")


def remote_generate_image(prompt: str, size: str = "512x512") -> Dict[str, Any]:
    """Generate an image via OpenAI-compatible `/images/generations` or raw image endpoint."""
    t0 = time.perf_counter()
    base_url = os.environ.get("HINA_REMOTE_IMAGE_URL", "").strip().rstrip("/")
    api_key = os.environ.get("HINA_REMOTE_IMAGE_KEY", "").strip()
    model_id = os.environ.get("HINA_REMOTE_IMAGE_MODEL", "").strip() or "black-forest-labs/FLUX.1-schnell"
    is_hf_raw = "api-inference.huggingface.co" in base_url or "router.huggingface.co/hf-inference" in base_url
    endpoint = base_url if (is_hf_raw or base_url.endswith("/images/generations")) else f"{base_url}/images/generations"

    body = {"inputs": prompt} if is_hf_raw else {
        "model": model_id,
        "prompt": prompt,
        "size": size,
        "response_format": "b64_json",
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "DynamicalStudios-HINA/3.4",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        ctype = str(resp.headers.get("Content-Type", "")).lower()
        raw_bytes = resp.read()

    if "application/json" in ctype or raw_bytes[:1] == b"{":
        j = json.loads(raw_bytes.decode("utf-8"))
        item = (j.get("data") or [{}])[0]
        if item.get("b64_json"):
            img_bytes = base64.b64decode(item["b64_json"])
        elif item.get("url"):
            with urllib.request.urlopen(item["url"], timeout=30) as ir:
                img_bytes = ir.read()
        else:
            raise RuntimeError(f"Unexpected image response: {j}")
    else:
        img_bytes = raw_bytes

    gen_dir = os.path.join(DATA_DIR, "generated_images")
    os.makedirs(gen_dir, exist_ok=True)
    fname = f"hina_cloud_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
    out_path = os.path.join(gen_dir, fname)
    with open(out_path, "wb") as f:
        f.write(img_bytes)

    w, h = 512, 512
    if "x" in size.lower():
        try:
            ws, hs = size.lower().split("x", 1)
            w, h = int(ws), int(hs)
        except Exception:
            pass
    return {
        "url": f"/generated/{fname}",
        "path": out_path,
        "prompt": prompt,
        "model": model_id,
        "width": w,
        "height": h,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

SEED_CORPUS: List[str] = [
    "<USER> Who are you? <HINA> I am H.I.N.A, an autonomous AI companion and engineering assistant built completely from zero.",
    "<USER> What does HINA stand for? <HINA> H.I.N.A stands for Hierarchical Intelligent Neural Assistant, engineered in pure Python.",
    "<USER> What is DynamicalStudios? <HINA> DynamicalStudios Pvt Ltd builds self-evolving AI assistants, custom local LLMs, and developer tools.",
    "<USER> What can you do? <HINA> I evolve my own Transformer weights from conversations, follow custom user rules and styles, serve self-hosted OpenAI-compatible APIs, and run safe productivity tools.",
    "<USER> How do API keys work? <HINA> DynamicalStudios issues self-hosted ds-hina API keys with SHA-256 verification, Free/Starter/Pro/Enterprise plans, quotas, and isolated customer memory.",
    "<USER> Can you stream responses? <HINA> Yes, my /v1/chat/completions endpoint supports OpenAI-compatible SSE streaming with custom API keys.",
    "<USER> Are customer conversations isolated? <HINA> Yes, every commercial API key gets an isolated tenant workspace so memory and rules never leak across buyers.",
    "<USER> How does your brain work? <HINA> I run a custom multi-layer causal Transformer built from scratch in pure Python with RMSNorm, masked attention, GELU MLP, AdamW, and weight-preserving vocabulary expansion.",
    "<USER> How do you self-evolve? <HINA> Every time you teach me a fact, set a preference, or send /good and /correct feedback, I adapt my weights via incremental replay.",
    "<USER> Be concise. <HINA> Understood. Keeping replies crisp and focused.",
    "<USER> Give me detailed answers. <HINA> Got it. I will provide thorough step-by-step explanations.",
    "<USER> Always verify paths first. <HINA> Rule saved. I will always verify paths before acting.",
    "<USER> Good job! <HINA> Thank you! Reinforcing this style for future responses.",
    "<USER> How do I use Python with HINA API? <HINA> Point any OpenAI SDK client to http://127.0.0.1:8787/v1 with your ds-hina API key and model hina-v3.",
    "<USER> Do you use Ollama or paid third-party APIs? <HINA> No. H.I.N.A runs 100% independently on DynamicalStudios' own pure-Python neural engine.",
]


def detect_female_voice_info() -> Optional[Dict[str, str]]:
    """Return metadata for the best available female TTS voice (preferring Zira)."""
    if pyttsx3 is None:
        return None
    try:
        engine = pyttsx3.init()
        voices = engine.getProperty("voices") or []
        best: Optional[Dict[str, str]] = None
        for v in voices:
            vid = str(getattr(v, "id", ""))
            vname = str(getattr(v, "name", ""))
            combo = f"{vid} {vname}".lower()
            if "zira" in combo:
                best = {"id": vid, "name": vname, "provider": "pyttsx3"}
                break
            if best is None and any(tag in combo for tag in ("female", "hazel", "aria", "jenny", "susan")):
                best = {"id": vid, "name": vname, "provider": "pyttsx3"}
        try:
            engine.stop()
        except Exception:
            pass
        return best
    except Exception:
        return None


class HinaVoiceEngine:
    """Non-blocking female speech engine prioritizing Microsoft Zira Desktop."""

    def __init__(self, enabled: bool = True, rate: int = 185) -> None:
        self.enabled = enabled
        self.rate = rate
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._selected_voice: Optional[str] = None
        self._lock = threading.Lock()
        self._idle_event = threading.Event()
        self._idle_event.set()
        if self.enabled:
            self._start_worker()

    def _start_worker(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._worker = threading.Thread(target=self._run_worker, daemon=True, name="HinaVoiceWorker")
            self._worker.start()

    def _init_pyttsx3_in_thread(self) -> Any:
        if pyttsx3 is None:
            return None
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)
            voices = engine.getProperty("voices") or []
            chosen = None
            for v in voices:
                combo = f"{getattr(v, 'id', '')} {getattr(v, 'name', '')}".lower()
                if "zira" in combo:
                    chosen = v
                    break
                if chosen is None and any(t in combo for t in ("female", "hazel", "aria", "jenny")):
                    chosen = v
            if chosen is not None:
                engine.setProperty("voice", chosen.id)
                self._selected_voice = str(getattr(chosen, "name", chosen.id))
            return engine
        except Exception:
            return None

    def _speak_sapi_fallback(self, text: str) -> None:
        safe = text.replace("'", "''").replace("\n", " ").strip()
        if not safe:
            return
        ps_cmd = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "try { $s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::Female) } catch {}; "
            f"$s.Speak('{safe}')"
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

    def _run_worker(self) -> None:
        engine = self._init_pyttsx3_in_thread()
        while True:
            text = self._queue.get()
            if text is None:
                self._queue.task_done()
                break
            try:
                if engine is not None:
                    engine.say(text)
                    engine.runAndWait()
                else:
                    self._speak_sapi_fallback(text)
            except Exception:
                try:
                    self._speak_sapi_fallback(text)
                except Exception:
                    pass
            finally:
                self._queue.task_done()
                if self._queue.empty():
                    self._idle_event.set()

    def speak(self, text: str, wait: bool = False) -> bool:
        """Queue text to be spoken asynchronously by Hina's female voice."""
        if not self.enabled:
            return False
        cleaned = (text or "").strip()
        if not cleaned:
            return False
        self._start_worker()
        self._idle_event.clear()
        self._queue.put(cleaned)
        if wait:
            self.wait_spoken(timeout=15.0)
        return True

    def wait_spoken(self, timeout: Optional[float] = 10.0) -> bool:
        """Wait until pending speech queue finishes."""
        return self._idle_event.wait(timeout=timeout)

    def stop(self) -> None:
        """Clear pending speech items and shut down worker cleanly."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break
        if self._worker is not None and self._worker.is_alive():
            self._queue.put(None)
            self._worker.join(timeout=2.0)
        self._idle_event.set()


class HinaPersistentMemory:
    """Persistent user profile, learned facts, preferences, rules, and feedback memory."""

    def __init__(self, path: str = DEFAULT_MEMORY_PATH) -> None:
        self.path = path
        self.data: Dict[str, Any] = self._default_state()
        self.load()

    @staticmethod
    def _default_state() -> Dict[str, Any]:
        return {
            "user_profile": {"name": "User", "studio": "DynamicalStudios Pvt Ltd"},
            "preferences": {
                "verbosity": "balanced",  # balanced | concise | detailed
                "tone": "warm_witty",     # warm_witty | formal | playful
                "address_user_as": "there",
            },
            "learned_facts": [],
            "evolved_rules": [],
            "feedback": {"positive": 0, "corrections": 0},
            "usage_stats": {},
            "chat_history": [],
            "background_log": [],
        }

    def load(self) -> None:
        defaults = self._default_state()
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    for k, v in defaults.items():
                        if k not in loaded:
                            loaded[k] = v
                        elif isinstance(v, dict) and isinstance(loaded[k], dict):
                            for sub_k, sub_v in v.items():
                                loaded[k].setdefault(sub_k, sub_v)
                    self.data = loaded
                    return
            except Exception:
                pass
        self.data = defaults

    def save(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)

    def add_chat(self, role: str, text: str) -> None:
        hist = self.data.setdefault("chat_history", [])
        hist.append({
            "ts": datetime.now().isoformat(timespec="seconds"),
            "role": role,
            "text": text,
        })
        if len(hist) > 120:
            self.data["chat_history"] = hist[-120:]

    def bump_usage(self, key: str) -> None:
        usage = self.data.setdefault("usage_stats", {})
        usage[key] = int(usage.get(key, 0)) + 1

    def add_fact(self, fact: str) -> bool:
        fact = fact.strip()
        if not fact:
            return False
        facts = self.data.setdefault("learned_facts", [])
        if fact not in facts:
            facts.append(fact)
            return True
        return False

    def add_rule(self, rule: str) -> bool:
        rule = rule.strip().rstrip(".")
        if not rule:
            return False
        rules = self.data.setdefault("evolved_rules", [])
        norm = rule[0].upper() + rule[1:] if len(rule) > 1 else rule.upper()
        if norm not in rules:
            rules.append(norm)
            return True
        return False

    def record_feedback(self, kind: str, rule: Optional[str] = None) -> List[str]:
        notes: List[str] = []
        fb = self.data.setdefault("feedback", {"positive": 0, "corrections": 0})
        if kind == "positive":
            fb["positive"] = int(fb.get("positive", 0)) + 1
            notes.append("feedback:positive")
        elif kind == "correction":
            fb["corrections"] = int(fb.get("corrections", 0)) + 1
            notes.append("feedback:correction")
            if rule and self.add_rule(rule):
                notes.append(f"rule:{rule}")
        return notes

    def extract_and_learn(self, text: str) -> Dict[str, Any]:
        """Extract facts, user preferences, behavioral rules, and feedback signals."""
        raw = (text or "").strip()
        low = raw.lower()
        learned_facts: List[str] = []
        evolved_items: List[str] = []
        prefs = self.data.setdefault("preferences", {})
        profile = self.data.setdefault("user_profile", {})

        # 1. Explicit name / address preference
        m_call = re.search(r"\bcall me\s+([a-zA-Z0-9_\- ]{2,24})", raw, re.IGNORECASE)
        if m_call:
            name = m_call.group(1).strip(" .!?,")
            if name:
                prefs["address_user_as"] = name
                profile["name"] = name
                evolved_items.append(f"address_user_as={name}")
                if self.add_fact(f"User prefers to be called {name}."):
                    learned_facts.append(f"User prefers to be called {name}.")

        m_name = re.search(r"\bmy name is\s+([a-zA-Z0-9_\- ]{2,24})", raw, re.IGNORECASE)
        if m_name:
            name = m_name.group(1).strip(" .!?,")
            if name:
                profile["name"] = name
                prefs["address_user_as"] = name
                evolved_items.append(f"user_name={name}")
                if self.add_fact(f"User's name is {name}."):
                    learned_facts.append(f"User's name is {name}.")

        # 2. Verbosity preference molding
        if any(p in low for p in ("be brief", "brief replies", "be concise", "shorter", "keep it short", "too long", "less detail")):
            if prefs.get("verbosity") != "concise":
                prefs["verbosity"] = "concise"
                evolved_items.append("verbosity=concise")
            if self.add_fact("User prefers concise, brief replies."):
                learned_facts.append("User prefers concise, brief replies.")
        elif any(p in low for p in ("more detail", "detailed", "explain thoroughly", "be thorough", "elaborate")):
            if prefs.get("verbosity") != "detailed":
                prefs["verbosity"] = "detailed"
                evolved_items.append("verbosity=detailed")
            if self.add_fact("User prefers detailed replies."):
                learned_facts.append("User prefers detailed replies.")
        elif "balanced replies" in low or "balanced detail" in low:
            prefs["verbosity"] = "balanced"
            evolved_items.append("verbosity=balanced")

        # 3. Tone preference molding
        if any(p in low for p in ("be formal", "formal tone", "be serious", "professional tone")):
            if prefs.get("tone") != "formal":
                prefs["tone"] = "formal"
                evolved_items.append("tone=formal")
        elif any(p in low for p in ("be playful", "playful tone")):
            if prefs.get("tone") != "playful":
                prefs["tone"] = "playful"
                evolved_items.append("tone=playful")
        elif any(p in low for p in ("be warm", "be friendly", "casual tone")):
            if prefs.get("tone") != "warm_witty":
                prefs["tone"] = "warm_witty"
                evolved_items.append("tone=warm_witty")

        # 4. Behavioral rules ("always ...", "never ...")
        for pat in (r"\b(always\s+[^.!?\n]{3,80})", r"\b(never\s+[^.!?\n]{3,80})"):
            for m_rule in re.finditer(pat, raw, re.IGNORECASE):
                rule_txt = m_rule.group(1).strip(" .!?")
                if self.add_rule(rule_txt):
                    evolved_items.append(f"rule:{rule_txt}")
                    if self.add_fact(f"Rule: {rule_txt}."):
                        learned_facts.append(f"Rule: {rule_txt}.")

        # 5. Implicit positive / correction signals
        if any(p in low for p in ("good job", "love that", "well done", "nice reply", "perfect answer")):
            evolved_items.extend(self.record_feedback("positive"))

        m_corr = re.search(r"^(?:wrong|nope|no)\s*[,:-]\s*(.+)$", raw, re.IGNORECASE)
        if m_corr:
            corr_rule = m_corr.group(1).strip()
            evolved_items.extend(self.record_feedback("correction", corr_rule))
            if self.add_fact(f"Correction: {corr_rule}"):
                learned_facts.append(f"Correction: {corr_rule}")
        else:
            m_dont = re.search(r"^(?:don't|do not|stop)\s+(.{3,80})$", raw, re.IGNORECASE)
            if m_dont and "stop background" not in low:
                rule_txt = f"Avoid: {m_dont.group(1).strip(' .!')}"
                evolved_items.extend(self.record_feedback("correction", rule_txt))

        # 6. Explicit memory statements ("remember ...", "my favorite ...", "i am ...", "i live in ...")
        m_rem = re.search(r"\bremember(?:\s+that)?\s+(.+)$", raw, re.IGNORECASE)
        if m_rem:
            fact_txt = m_rem.group(1).strip()
            if fact_txt and self.add_fact(fact_txt):
                learned_facts.append(fact_txt)
        elif re.search(r"\b(my favorite|i prefer|i work on|i live in|my studio is)\b", low):
            if self.add_fact(raw):
                learned_facts.append(raw)

        return {"learned_facts": learned_facts, "evolved": evolved_items}

    def style_reply(self, reply: str, preserve_structured: bool = False) -> str:
        """Adapt reply phrasing to learned user preferences (verbosity, tone, name)."""
        out = (reply or "").strip()
        if not out:
            return out
        prefs = self.data.get("preferences", {})
        verbosity = prefs.get("verbosity", "balanced")
        tone = prefs.get("tone", "warm_witty")

        if preserve_structured or "\n" in out:
            return out

        if verbosity == "concise":
            # Keep first sentence (or <= 140 chars) without trimming essential metrics
            sentences = re.split(r"(?<=[.!?])\s+", out)
            if len(sentences) > 1 and len(sentences[0]) >= 18:
                out = sentences[0].strip()
            elif len(out) > 160:
                out = out[:157].rstrip(" ,;:") + "..."

        if tone == "formal":
            out = re.sub(r"^(Hey|Hiya|Ooh)[,!\s]+", "", out, flags=re.IGNORECASE).strip()
            if out.endswith("!"):
                out = out[:-1] + "."
        elif tone == "playful" and verbosity == "detailed" and not out.endswith(("!", "?")):
            out = out + "!"

        return out


class HinaBackgroundDaemon:
    """Background worker queue executing asynchronous PowerShell tasks and logging results."""

    def __init__(self, memory: HinaPersistentMemory) -> None:
        self.memory = memory
        self._jobs: "queue.Queue[str]" = queue.Queue()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="HinaBgDaemon")
        self._thread.start()

    def enqueue(self, command: str) -> None:
        self._jobs.put(command)

    def _loop(self) -> None:
        while True:
            cmd = self._jobs.get()
            ts = datetime.now().isoformat(timespec="seconds")
            try:
                res = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", cmd],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                output = (res.stdout or res.stderr or "").strip()
                entry = {"ts": ts, "cmd": cmd, "returncode": res.returncode, "output": output[:500]}
            except Exception as exc:
                entry = {"ts": ts, "cmd": cmd, "returncode": -1, "output": str(exc)}
            log = self.memory.data.setdefault("background_log", [])
            log.append(entry)
            if len(log) > 50:
                self.memory.data["background_log"] = log[-50:]
            self.memory.save()
            self._jobs.task_done()


def _safe_eval_math(expr: str) -> Optional[float]:
    """Safely evaluate basic arithmetic expressions using AST nodes only."""
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            if isinstance(node.op, ast.Pow):
                right = _eval(node.right)
                if abs(right) > 32:
                    raise ValueError("Exponent too large")
                return float(ops[type(node.op)](_eval(node.left), right))
            return float(ops[type(node.op)](_eval(node.left), _eval(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return float(ops[type(node.op)](_eval(node.operand)))
        raise ValueError("Unsupported arithmetic node")

    tree = ast.parse(expr, mode="eval")
    return _eval(tree)


def _live_web_lookup(query: str) -> Optional[str]:
    """Fetch concise factual summary from DuckDuckGo Instant Answer / Wikipedia APIs."""
    q = (query or "").strip()
    if not q:
        return None
    headers = {"User-Agent": "DynamicalStudios-HINA/3.1"}
    try:
        ddg_url = f"https://api.duckduckgo.com/?q={urllib.parse.quote_plus(q)}&format=json&no_html=1&skip_disambig=1"
        req = urllib.request.Request(ddg_url, headers=headers)
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        abstract = (data.get("AbstractText") or "").strip()
        src = (data.get("AbstractURL") or "").strip()
        if abstract:
            return f"{abstract} (Source: {src})" if src else abstract
    except Exception:
        pass

    try:
        slug = urllib.parse.quote(q.strip().replace(" ", "_"))
        wiki_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
        req = urllib.request.Request(wiki_url, headers=headers)
        with urllib.request.urlopen(req, timeout=5) as resp:
            wdata = json.loads(resp.read().decode("utf-8"))
        extract = (wdata.get("extract") or "").strip()
        wsrc = ((wdata.get("content_urls") or {}).get("desktop") or {}).get("page", "")
        if extract:
            short = extract[:380].rstrip() + ("..." if len(extract) > 380 else "")
            return f"{short} (Source: {wsrc})" if wsrc else short
    except Exception:
        pass
    return None


class HinaJarvis:
    """Self-evolving H.I.N.A. coordinator binding LLM weights, memory, voice, and PC tools."""

    def __init__(
        self,
        ckpt_path: Optional[str] = None,
        memory_path: str = DEFAULT_MEMORY_PATH,
        enable_voice: bool = True,
        start_daemon: bool = True,
        safe_mode: bool = True,
        use_base_ckpt: bool = True,
        policy: Optional[HinaPolicyEngine] = None,
        enable_pro: Optional[bool] = None,
        pro_engine: Optional[Any] = None,
    ) -> None:
        if ckpt_path is None:
            self.ckpt_path = DEFAULT_GPU_CKPT_PATH if TORCH_AVAILABLE else DEFAULT_CKPT_PATH
        else:
            self.ckpt_path = ckpt_path
        self.memory = HinaPersistentMemory(memory_path)
        self.voice = HinaVoiceEngine(enabled=enable_voice)
        self.safe_mode = safe_mode
        self.daemon = HinaBackgroundDaemon(self.memory) if (start_daemon and not safe_mode) else None
        self.policy = policy or HinaPolicyEngine()
        env_pro = os.environ.get("HINA_PRO_ENGINE", "").strip().lower()
        self.enable_pro = (env_pro in ("1", "true", "yes")) if enable_pro is None else bool(enable_pro)
        self.pro_engine = pro_engine
        self._last_exchange: Optional[Tuple[str, str]] = None
        self._handle_lock = threading.RLock()

        if os.path.exists(self.ckpt_path):
            try:
                self.brain = HinaAIAgent.load_checkpoint(self.ckpt_path)
            except Exception:
                self.brain = self._init_fresh_brain(use_base_ckpt=use_base_ckpt)
        else:
            self.brain = self._init_fresh_brain(use_base_ckpt=use_base_ckpt)

        # Sync previously stored facts cleanly via weight-preserving knowledge registration
        for fact in self.memory.data.get("learned_facts", []):
            if fact not in self.brain.knowledge_base:
                self.brain.knowledge_base.append(fact)

    def _init_fresh_brain(self, use_base_ckpt: bool = True) -> HinaAIAgent:
        want_torch = self.ckpt_path.lower().endswith(".pt") and TORCH_AVAILABLE
        base_file = DEFAULT_GPU_BASE_PATH if want_torch else DEFAULT_BASE_CKPT_PATH
        if use_base_ckpt and os.path.exists(base_file):
            try:
                brain = HinaAIAgent.load_checkpoint(base_file)
                brain.save_checkpoint(self.ckpt_path)
                return brain
            except Exception:
                pass
        corpus = list(SEED_CORPUS)
        if want_torch and os.path.exists(DEFAULT_FOUNDATION_PATH):
            corpus.extend(_load_corpus_file(DEFAULT_FOUNDATION_PATH))
        corpus.extend(self.memory.data.get("learned_facts", []))
        eng = "torch" if want_torch else "pure_python"
        brain = HinaAIAgent(knowledge_base=corpus, backend_engine=eng)
        brain.save_checkpoint(self.ckpt_path)
        return brain

    def think(self, prompt: str) -> List[str]:
        prefs = self.memory.data.get("preferences", {})
        relevant = self.brain.retrieve(prompt, top_k=2)
        return [
            f"1. Parse intent from '{prompt[:60]}' (tone={prefs.get('tone')}, verbosity={prefs.get('verbosity')}).",
            f"2. Retrieve {len(relevant)} grounded memory items and apply {len(self.memory.data.get('evolved_rules', []))} evolved rules.",
            "3. Synthesize response & incrementally evolve weights when new signal appears.",
        ]

    def train_from_file(self, path: str, epochs: int = 12) -> Dict[str, Any]:
        """Incrementally train Hina's Transformer weights on a .txt or .jsonl file without wiping memory."""
        samples = _load_corpus_file(path)
        if not samples:
            return {"trained_samples": 0, "loss": self.brain.last_loss}
        for s in samples[:100]:
            if s not in self.brain.knowledge_base:
                self.brain.knowledge_base.append(s)
            self.memory.add_fact(s)
        loss = self.brain.fit(samples, epochs=epochs, lr=0.02)
        self.brain.save_checkpoint(self.ckpt_path)
        self.memory.save()
        return {"trained_samples": len(samples), "loss": loss, "stats": self.brain.stats()}

    def _get_pro(self) -> Optional[Any]:
        if self.pro_engine is not None:
            return self.pro_engine
        self.pro_engine = get_shared_pro_engine()
        return self.pro_engine

    def _run_image_generation(self, prompt_text: str) -> Dict[str, Any]:
        """Generate an image via local GPU diffusion or configured remote image worker."""
        pro = self._get_pro()
        if pro is not None and PRO_IMAGE_READY:
            info = pro.generate_image(prompt=prompt_text)
            return {
                "backend": f"hina_pro_diffusion:{info['model']}",
                "reply": f"Generated image for \"{prompt_text}\" in {info['elapsed_sec']}s -> {info['url']}",
                "images": [info],
                "tool_trace": [f"generate_image -> {info['url']}"],
                "evolved": [],
                "learned": [],
            }
        if remote_image_configured():
            try:
                info = remote_generate_image(prompt=prompt_text)
                return {
                    "backend": f"cloud_image:{info['model']}",
                    "reply": f"Generated image for \"{prompt_text}\" in {info['elapsed_sec']}s -> {info['url']}",
                    "images": [info],
                    "tool_trace": [f"cloud_image -> {info['url']}"],
                    "evolved": [],
                    "learned": [],
                }
            except Exception as exc:
                return {"backend": "cloud_image:error", "reply": f"Cloud image generation error: {exc}", "evolved": [], "learned": []}
        return {"backend": "command:imagine", "reply": "Image engine (local GPU or HINA_REMOTE_IMAGE_URL) is not configured on this server.", "evolved": [], "learned": []}

    def train_qlora(self, path: str, epochs: int = 2) -> Dict[str, Any]:
        """Run QLoRA adapter fine-tuning on the Pro Coder LLM using a .jsonl or .txt dataset."""
        samples = _load_corpus_file(path)
        if not samples:
            return {"trained_samples": 0, "loss": 0.0}
        pro = self._get_pro()
        if pro is None or not PRO_LLM_READY:
            return self.train_from_file(path, epochs=max(4, epochs * 4))
        info = pro.train_lora(samples, epochs=epochs)
        return info

    def evolve_replay(self) -> Dict[str, Any]:
        """Run a consolidation replay pass over learned facts, rules, and recent exchanges."""
        samples: List[str] = []
        samples.extend(self.memory.data.get("evolved_rules", [])[-8:])
        samples.extend(self.memory.data.get("learned_facts", [])[-8:])
        history = self.memory.data.get("chat_history", [])
        for i in range(max(0, len(history) - 6), len(history) - 1):
            if history[i].get("role") == "user" and history[i + 1].get("role") == "hina":
                samples.append(f"<USER> {history[i]['text']} <HINA> {history[i + 1]['text']}")
        if not samples:
            samples = list(SEED_CORPUS[:3])
        loss = self.brain.fit(samples, epochs=6, lr=0.014)
        self.brain.save_checkpoint(self.ckpt_path)
        return {"replayed": len(samples), "loss": loss, "stats": self.brain.stats()}

    def execute_pc_task(
        self,
        prompt: str,
        allow_shell: Optional[bool] = None,
        prefer_llm_chat: bool = False,
    ) -> Optional[Tuple[str, str]]:
        """Execute built-in H.I.N.A. PC, telemetry, math, memory, and ADB checks."""
        low = prompt.strip().lower()
        can_shell = (not self.safe_mode) if allow_shell is None else allow_shell

        # 0. Let real LLM/chat models answer greetings naturally; only handle greetings offline in pure-Python fallback
        clean_words = re.findall(r"[a-z]+", low)
        if not prefer_llm_chat:
            if clean_words and len(clean_words) <= 3 and clean_words[0] in (
                "hi", "hii", "hello", "hey", "hewy", "heyy", "heya", "hiya", "yo", "sup", "wassup", "hina", "greetings"
            ):
                addr = self.memory.data.get("preferences", {}).get("address_user_as", "there")
                who = f" {addr}" if addr and addr.lower() != "there" else ""
                self.memory.bump_usage("greeting")
                return (
                    "pc_task:greeting",
                    random.choice([
                        f"Hey{who}! Thought you forgot about me for a second. What's on your mind?",
                        f"Hi{who}! Just chilling on your screen waiting for you. What are we up to?",
                        f"Hey{who} — finally! Need help with something serious or just saying hi?",
                        f"Oh look who showed up! Hey{who}, missed me already?",
                    ]),
                )
            if any(k in low for k in ("thanks", "thank you", "thx", "ty")) and len(clean_words) <= 5:
                self.memory.bump_usage("thanks")
                return "pc_task:greeting", random.choice([
                    "Anytime! That's what I'm here for.",
                    "Of course — you know I've got your back. What's next?",
                    "Hehe, no problem at all!",
                ])

        if any(k in low for k in ("company rules", "company policy", "system rules")):
            pol = self.policy.get_snapshot()
            c_rules = pol.get("company_rules", [])
            self.memory.bump_usage("company_policy")
            return (
                "pc_task:policy",
                f"Company: {pol.get('company_name')} | Web search={'on' if pol.get('allow_web_search') else 'off'} | "
                f"Company rules ({len(c_rules)}): {'; '.join(c_rules) if c_rules else 'none'}.",
            )

        if any(k in low for k in ("what did i just ask", "last question", "what did i say earlier", "our conversation")):
            hist = [m for m in self.memory.data.get("chat_history", [])[:-1] if m.get("role") == "user"]
            if not hist:
                return "pc_task:memory_read", "This is our first question in this session."
            recent = [m.get("text", "") for m in hist[-3:]]
            return "pc_task:memory_read", f"Your recent questions were: {' | '.join(recent)}"

        m_online = re.match(r"^(?:search online for|look up online|web lookup)\s+(.+)$", prompt.strip(), re.IGNORECASE)
        if m_online:
            if not self.policy.data.get("allow_web_search", True):
                return "pc_task:web_blocked", "Live web lookup is disabled in Company Policy settings."
            q = m_online.group(1).strip()
            self.memory.bump_usage("live_web_lookup")
            summary = _live_web_lookup(q)
            if summary:
                return "pc_task:live_web", summary
            return "pc_task:live_web", f"No instant web summary found for `{q}`."

        # 1. Background job enqueue
        m_bg = re.match(r"^(?:run in background|background\s*:)\s*(.+)$", prompt.strip(), re.IGNORECASE)
        if m_bg:
            cmd = m_bg.group(1).strip()
            if not can_shell:
                self.memory.bump_usage("blocked_safe_mode")
                return "pc_task:blocked_safe_mode", "Safe mode blocked raw background command execution. Start Hina with --allow-shell to permit PC shell automation."
            if self.daemon is None:
                self.daemon = HinaBackgroundDaemon(self.memory)
            self.daemon.enqueue(cmd)
            self.memory.bump_usage("background_enqueue")
            return "pc_task:background_enqueue", f"Queued background job: `{cmd}`. I will log the result cleanly."

        # 2. Background job logs
        if any(k in low for k in ("background log", "bg status", "background jobs")):
            logs = self.memory.data.get("background_log", [])[-5:]
            self.memory.bump_usage("background_log")
            if not logs:
                return "pc_task:background_log", "No background jobs logged yet."
            lines = [f"- [{x.get('ts')}] rc={x.get('returncode')} `{x.get('cmd')}` -> {x.get('output', '')[:80]}" for x in logs]
            return "pc_task:background_log", "\n".join(lines)

        # 3. Identity
        if any(k in low for k in ("who are you", "what is your name", "introduce yourself", "what does hina")):
            name = self.memory.data.get("preferences", {}).get("address_user_as", "there")
            who_clause = f"personalized for {name}" if name and name.lower() != "there" else "ready to assist"
            stats = self.brain.stats()
            self.memory.bump_usage("identity")
            return (
                "pc_task:persona",
                f"I'm H.I.N.A (Hierarchical Intelligent Neural Assistant), a self-evolving AI workspace {who_clause}. "
                f"My {stats['layers']}-layer Transformer ({stats['parameters']} params, vocab {stats['vocab_size']}) learns from our sessions.",
            )

        # 4. Memory / Preferences inspection
        if any(k in low for k in ("what do you remember", "my preferences", "my profile", "learned rules", "evolved rules")):
            prefs = self.memory.data.get("preferences", {})
            rules = self.memory.data.get("evolved_rules", [])
            facts = self.memory.data.get("learned_facts", [])[-5:]
            self.memory.bump_usage("memory_read")
            return (
                "pc_task:memory_read",
                f"Preferences: name={prefs.get('address_user_as')}, verbosity={prefs.get('verbosity')}, tone={prefs.get('tone')}. "
                f"Rules ({len(rules)}): {'; '.join(rules[-4:]) if rules else 'none'}. "
                f"Recent facts ({len(self.memory.data.get('learned_facts', []))}): {'; '.join(facts) if facts else 'none'}.",
            )

        # 5. Date & Time
        if any(k in low for k in ("what time", "current time", "what is the date", "today's date", "date and time")):
            now = datetime.now().strftime("%Y-%m-%d %I:%M:%S %p")
            self.memory.bump_usage("datetime")
            return "pc_task:datetime", f"Current local date and time is {now}."

        # 6. Safe math calculator
        m_calc = re.match(r"^(?:calculate|compute|calc|solve)\s+([0-9+\-*/().%\s^]+)$", low)
        if m_calc:
            expr = m_calc.group(1).strip().replace("^", "**")
            try:
                val = _safe_eval_math(expr)
                self.memory.bump_usage("calc")
                rendered = int(val) if val is not None and val.is_integer() else val
                return "pc_task:calc", f"Result of {m_calc.group(1).strip()} is {rendered}."
            except Exception as exc:
                return "pc_task:calc", f"Could not evaluate `{expr}`: {exc}"

        # 7. System stats (free RAM + Drive C/D space)
        if re.search(r"\b(?:system stats|system status|ram|free memory|disk space|drive d)\b", low):
            self.memory.bump_usage("system_stats")
            parts: List[str] = []
            try:
                res = subprocess.run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-Command",
                        "(Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,TotalVisibleMemorySize | ConvertTo-Json -Compress)",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if res.returncode == 0 and res.stdout.strip():
                    info = json.loads(res.stdout.strip())
                    free_gb = float(info.get("FreePhysicalMemory", 0)) / (1024 * 1024)
                    tot_gb = float(info.get("TotalVisibleMemorySize", 0)) / (1024 * 1024)
                    parts.append(f"RAM free: {free_gb:.2f} GB / {tot_gb:.2f} GB")
            except Exception:
                pass
            for drv in ("C:\\", "D:\\"):
                if os.path.exists(drv):
                    du = shutil.disk_usage(drv)
                    parts.append(f"Drive {drv[0]} free: {du.free / (1024 ** 3):.1f} GB")
            return "pc_task:system_stats", "; ".join(parts) if parts else "System stats checked cleanly."

        # 8. ADB devices
        if any(k in low for k in ("adb devices", "connected phone", "android device")):
            self.memory.bump_usage("adb_devices")
            adb_bin = shutil.which("adb")
            if adb_bin is None:
                return "pc_task:adb_devices", "ADB is not installed on PATH."
            try:
                res = subprocess.run([adb_bin, "devices"], capture_output=True, text=True, timeout=6)
                out = (res.stdout or res.stderr).strip()
                return "pc_task:adb_devices", f"ADB status:\n{out}"
            except Exception as exc:
                return "pc_task:adb_devices", f"ADB check error: {exc}"

        # 9. App launcher
        code_bin = shutil.which("code") or shutil.which("code.cmd") or "code"
        edge_bin = shutil.which("msedge") or r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
        chrome_bin = shutil.which("chrome") or r"C:\Program Files\Google\Chrome\Application\chrome.exe"
        app_map = {
            "notepad": ["notepad.exe"],
            "calculator": ["calc.exe"],
            "calc": ["calc.exe"],
            "paint": ["mspaint.exe"],
            "explorer": ["explorer.exe"],
            "cmd": ["cmd.exe"],
            "powershell": ["powershell.exe"],
            "terminal": [shutil.which("wt") or "powershell.exe"],
            "task manager": ["taskmgr.exe"],
            "code": [code_bin],
            "vscode": [code_bin],
            "vs code": [code_bin],
            "edge": [edge_bin],
            "chrome": [chrome_bin],
        }
        m_open = re.match(r"^(?:open|launch|start)\s+(.+)$", low)
        if m_open:
            target = m_open.group(1).strip()
            if target in app_map:
                if not can_shell:
                    self.memory.bump_usage("blocked_safe_mode")
                    return "pc_task:blocked_safe_mode", f"Safe mode prevented launching `{target}`. Start Hina with --allow-shell to permit desktop app launching."
                self.memory.bump_usage(f"open:{target}")
                try:
                    subprocess.Popen(app_map[target])
                    return f"pc_task:app:{target}", f"Launched {target}."
                except Exception as exc:
                    return f"pc_task:app:{target}", f"Failed to launch {target}: {exc}"
            if target.startswith("url "):
                url = target[4:].strip()
                if url.startswith(("http://", "https://")):
                    if not can_shell:
                        return "pc_task:url", f"Prepared URL (safe mode skipped opening browser): {url}"
                    os.startfile(url)  # type: ignore[attr-defined]
                    return "pc_task:url", f"Opened URL: {url}"

        # 10. Web search launcher
        m_web = re.match(r"^search web for\s+(.+)$", prompt.strip(), re.IGNORECASE)
        if m_web:
            q = m_web.group(1).strip()
            url = f"https://www.google.com/search?q={urllib.parse.quote_plus(q)}"
            self.memory.bump_usage("web_search")
            if not can_shell:
                return "pc_task:web_search", f"Prepared web search URL: {url}"
            try:
                os.startfile(url)  # type: ignore[attr-defined]
                return "pc_task:web_search", f"Opened web search for `{q}`."
            except Exception:
                return "pc_task:web_search", f"Prepared web search URL: {url}"

        return None

    def _handle_slash_command(
        self,
        prompt: str,
        session_fts: Optional[Any] = None,
        skill_store: Optional[Any] = None,
        owner_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        stripped = prompt.strip()
        if not stripped.startswith("/"):
            return None
        parts = stripped.split(None, 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "/stats":
            st = self.brain.stats()
            prefs = self.memory.data.get("preferences", {})
            fb = self.memory.data.get("feedback", {})
            rules = self.memory.data.get("evolved_rules", [])
            reply = (
                f"Hina v3.0 Stats -> layers={st['layers']}, heads={st['heads']}, d_model={st['d_model']}, "
                f"params={st['parameters']}, vocab={st['vocab_size']}, steps={st['training_steps']}, "
                f"loss={st['last_loss']}, verbosity={prefs.get('verbosity')}, tone={prefs.get('tone')}, "
                f"rules={len(rules)}, feedback=+{fb.get('positive', 0)}/-{fb.get('corrections', 0)}."
            )
            return {"backend": "command:stats", "reply": reply, "evolved": [], "learned": []}

        if cmd == "/evolve":
            res = self.evolve_replay()
            reply = (
                f"Self-evolution replay complete: {res['replayed']} samples reinforced, "
                f"loss={res['loss']}, training_steps={res['stats']['training_steps']}."
            )
            return {"backend": "command:evolve", "reply": reply, "evolved": ["replay_consolidation"], "learned": []}

        if cmd == "/good":
            evolved = self.memory.record_feedback("positive")
            if self._last_exchange is not None:
                u, h = self._last_exchange
                self.brain.evolve_step(f"<USER> {u} <HINA> {h}", epochs=6, lr=0.015)
                self.brain.save_checkpoint(self.ckpt_path)
            self.memory.save()
            return {
                "backend": "command:good",
                "reply": "Positive feedback logged! Reinforced that response pattern in my Transformer weights.",
                "evolved": evolved,
                "learned": [],
            }

        if cmd == "/correct":
            if not arg:
                return {"backend": "command:correct", "reply": "Usage: /correct <rule or better behavior>", "evolved": [], "learned": []}
            evolved = self.memory.record_feedback("correction", arg)
            self.memory.add_fact(f"Correction: {arg}")
            ctx_user = self._last_exchange[0] if self._last_exchange else "Follow this instruction."
            self.brain.evolve_step(f"<USER> {ctx_user} <HINA> Rule noted: {arg}", epochs=6, lr=0.016)
            self.brain.save_checkpoint(self.ckpt_path)
            self.memory.save()
            return {
                "backend": "command:correct",
                "reply": f"Correction absorbed and weights updated cleanly: {arg}.",
                "evolved": evolved,
                "learned": [f"Correction: {arg}"],
            }

        if cmd in ("/imagine", "/image"):
            if not arg:
                return {"backend": "command:imagine", "reply": "Usage: /imagine <description of image>", "evolved": [], "learned": []}
            return self._run_image_generation(arg)

        if cmd == "/model":
            q = (arg or "").strip().lower()
            if not q:
                choices = ", ".join(m["id"] for m in MODEL_CATALOG)
                return {"backend": "command:model", "reply": f"Available models: `{choices}`. Usage: `/model gemini-2.5-flash`.", "evolved": [], "learned": []}
            hit = next((m for m in MODEL_CATALOG if m["id"].lower() == q), None) or next(
                (m for m in MODEL_CATALOG if q in m["id"].lower() or q in m["name"].lower()), None
            )
            if not hit:
                return {"backend": "command:model", "reply": f"Unknown model `{arg}`.", "evolved": [], "learned": []}
            return {"backend": "command:model", "reply": f"Switched active model to **{hit['name']}** (`{hit['id']}`).", "switched_model": hit["id"], "evolved": [], "learned": []}

        if cmd == "/recall":
            from hina_hermes import HinaSessionFTS
            fts = session_fts or HinaSessionFTS()
            hits = fts.search(arg or "", owner_id=owner_id)
            if not hits:
                return {"backend": "command:recall", "reply": "No matching indexed session snippets found.", "evolved": [], "learned": []}
            lines = [f"- **{h['title']}** ({h['created_at']}): {h['excerpt']}" for h in hits]
            return {"backend": "command:recall", "reply": "Cross-session recall:\n" + "\n".join(lines), "evolved": [], "learned": []}

        if cmd in ("/curate", "/skills"):
            from hina_hermes import HinaSkillStore
            store = skill_store or HinaSkillStore()
            if cmd == "/curate":
                rep = store.run_curator()
                return {"backend": "command:curate", "reply": f"Skill Curator complete — active: {rep['active']}, stale (30d+): {rep['stale']}, archived (90d+): {rep['archived']}.", "evolved": [], "learned": []}
            sks = store.list_skills()
            txt = "\n".join(f"- **{s['name']}** ({s['status']}, used {s['use_count']}x)" for s in sks) if sks else "No autonomous SKILL.md playbooks saved yet."
            return {"backend": "command:skills", "reply": txt, "evolved": [], "learned": []}

        if cmd == "/cron":
            from hina_scheduler import HinaCronScheduler
            sched = HinaCronScheduler()
            if not arg or arg.lower() == "list":
                jobs = sched.list_jobs()
                if not jobs:
                    return {"backend": "command:cron", "reply": "No cron jobs scheduled yet. Usage: `/cron every 30m | Check AI news` or `/cron daily 09:00 | Summarize tasks`.", "evolved": [], "learned": []}
                lines = [f"- `{j['id']}` [{j['schedule']}] ({'ON' if j['enabled'] else 'OFF'}) — {j['prompt']}" for j in jobs[:12]]
                return {"backend": "command:cron", "reply": "Scheduled Cron Jobs:\n" + "\n".join(lines), "evolved": [], "learned": []}
            if "|" in arg:
                spec_part, pr_part = arg.split("|", 1)
                ok, rec = sched.add_job(name=pr_part.strip()[:36], schedule=spec_part.strip(), prompt=pr_part.strip())
                msg = f"Scheduled `{rec['id']}` (`{rec['schedule']}`): {rec['prompt']}" if ok else str(rec.get("error", "Invalid cron schedule"))
                return {"backend": "command:cron", "reply": msg, "evolved": [], "learned": []}
            return {"backend": "command:cron", "reply": "Usage: `/cron every 30m | Your automation prompt` or `/cron list`.", "evolved": [], "learned": []}

        if cmd == "/qlora":
            if not arg or not os.path.exists(arg):
                return {"backend": "command:qlora", "reply": f"QLoRA training file not found: {arg}", "evolved": [], "learned": []}
            info = self.train_qlora(arg)
            return {
                "backend": "command:qlora",
                "reply": f"QLoRA trained on {info['trained_samples']} samples from `{arg}` (loss={info['loss']}).",
                "evolved": [f"qlora:{os.path.basename(arg)}"],
                "learned": [],
            }

        if cmd == "/train":
            if not arg or not os.path.exists(arg):
                return {"backend": "command:train", "reply": f"Training file not found: {arg}", "evolved": [], "learned": []}
            info = self.train_from_file(arg)
            return {
                "backend": "command:train",
                "reply": f"Trained incrementally on {info['trained_samples']} samples from `{arg}` (loss={info['loss']}).",
                "evolved": [f"trained_file:{os.path.basename(arg)}"],
                "learned": [],
            }

        return None

    def handle(
        self,
        prompt: str,
        speak: bool = True,
        allow_shell: Optional[bool] = None,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        requested_model: Optional[str] = None,
        workspace_root: Optional[str] = None,
        allow_pc_control: bool = False,
        progress_cb: Optional[Any] = None,
        plugin_secrets: Optional[Dict[str, str]] = None,
        user_record: Optional[Dict[str, Any]] = None,
        provider_key: str = "",
        provider_keys_map: Optional[Dict[str, str]] = None,
        isolate_history: bool = False,
        mcp_registry: Optional[Any] = None,
        scheduler: Optional[Any] = None,
        browser_ctrl: Optional[Any] = None,
        hermes_mem: Optional[Any] = None,
        session_fts: Optional[Any] = None,
        skill_store: Optional[Any] = None,
        todo_board: Optional[Any] = None,
        process_mgr: Optional[Any] = None,
        enable_hermes_memory: bool = True,
    ) -> Dict[str, Any]:
        """Process a user prompt cleanly under thread lock: enforce policy, evolve, execute tools/LLM, style & speak."""
        with self._handle_lock:
            if conversation_history and not isolate_history:
                for msg in conversation_history[-6:]:
                    role = "user" if msg.get("role") == "user" else "hina"
                    txt = str(msg.get("content", "")).strip()
                    if txt and (not self.memory.data.get("chat_history") or self.memory.data["chat_history"][-1].get("text") != txt):
                        self.memory.add_chat(role, txt)

            blocked_kw = self.policy.check_blocked(prompt)
            if blocked_kw:
                reply = f"Request declined by {self.policy.data.get('company_name', 'company')} policy rule."
                return {
                    "assistant": self.policy.data.get("assistant_name", "H.I.N.A"),
                    "gender": "female",
                    "backend": "policy:blocked",
                    "thinking": ["Blocked by configured company keyword rule."],
                    "learned": [],
                    "evolved": [],
                    "preferences": dict(self.memory.data.get("preferences", {})),
                    "model_stats": self.brain.stats(),
                    "reply": reply,
                    "spoken": False,
                }

            if not isolate_history:
                self.memory.add_chat("user", prompt)
            thinking = self.think(prompt)

            cur_owner = str(user_record.get("id") or "local") if user_record else "local"
            slash_out = self._handle_slash_command(
                prompt,
                session_fts=session_fts,
                skill_store=skill_store,
                owner_id=cur_owner,
            )
            if slash_out is None and prompt.strip().startswith("/"):
                from hina_plugins import execute_chat_slash_skill_or_plugin
                slash_out = execute_chat_slash_skill_or_plugin(
                    prompt,
                    user_record=user_record,
                    plugin_secrets=plugin_secrets,
                    web_lookup_fn=_live_web_lookup,
                )
            if slash_out is not None:
                reply = slash_out["reply"]
                if not isolate_history:
                    self.memory.add_chat("hina", reply)
                    self.memory.save()
                spoken = self.voice.speak(reply) if speak else False
                emo = _detect_hina_emotion(prompt, reply, slash_out["backend"])
                return {
                    "assistant": "Hina",
                    "gender": "female",
                    "emotion": emo,
                    "gesture": _detect_hina_gesture(prompt, reply, emo, slash_out["backend"]),
                    "backend": slash_out["backend"],
                    "thinking": thinking,
                    "learned": slash_out["learned"],
                    "evolved": slash_out["evolved"],
                    "images": slash_out.get("images", []),
                    "docs": slash_out.get("docs", []),
                    "tool_trace": slash_out.get("tool_trace", []),
                    "preferences": dict(self.memory.data.get("preferences", {})),
                    "model_stats": self.brain.stats(),
                    "reply": reply,
                    "spoken": spoken,
                    "switched_model": slash_out.get("switched_model"),
                }

            if isolate_history:
                learned = []
                evolved = []
            else:
                signal = self.memory.extract_and_learn(prompt)
                learned = signal["learned_facts"]
                evolved = signal["evolved"]

                # Incremental weight-preserving evolution without ever wiping existing Transformer weights!
                if (learned or evolved) and self.policy.data.get("allow_tenant_evolution", True):
                    sample_parts = learned + [x for x in evolved if x.startswith("rule:")]
                    evolve_text = " ".join(sample_parts) if sample_parts else prompt
                    self.brain.evolve_step(f"<USER> {prompt} <HINA> Understood. {evolve_text}", epochs=6, lr=0.015)
                    self.brain.save_checkpoint(self.ckpt_path)

            req_m = (requested_model or "").strip().lower()
            cloud_entry = get_catalog_entry(req_m)
            wants_uncensored = req_m == "hina-uncensored"
            wants_pro = False if req_m == "hina-v3" else (self.enable_pro or wants_uncensored or (req_m in ("hina-pro", "hina-coder", "hina-agent", "hina-image")))
            use_llm_chat = bool((cloud_entry and cloud_entry.get("group") == "cloud") or (wants_pro and (PRO_LLM_READY or remote_llm_configured())))
            task_res = None if (cloud_entry and cloud_entry.get("group") == "cloud") else self.execute_pc_task(
                prompt, allow_shell=allow_shell, prefer_llm_chat=use_llm_chat
            )
            if wants_uncensored and task_res is not None and task_res[0] == "pc_task:greeting":
                task_res = None
            images_out: List[Dict[str, Any]] = []
            docs_out: List[Dict[str, Any]] = []
            tool_trace_out: List[str] = []
            steps_log_out: List[Dict[str, Any]] = []
            todo_items_out: List[Dict[str, Any]] = []
            canvas_out: Optional[Dict[str, Any]] = None
            clarify_out: Optional[Dict[str, Any]] = None
            extra_meta: Dict[str, Any] = {}
            preserve_structured = False
            if cloud_entry and cloud_entry.get("group") == "cloud":
                prov = cloud_entry["provider"]
                api_k, key_src = resolve_provider_key(prov, provider_keys_map=provider_keys_map, explicit_key=provider_key)
                server_pro_gate = os.environ.get("HINA_CLOUD_REQUIRES_PRO", "").strip() == "1"
                is_paid_user = bool(user_record and user_record.get("plan", "free") in ("starter", "pro", "enterprise"))
                if api_k and key_src == "server" and server_pro_gate and not is_paid_user:
                    backend = f"upgrade_required:{prov}"
                    env_name = PROVIDER_META.get(prov, {}).get("env_var", "API")
                    raw_reply = f"**{cloud_entry['name']}** on server credits requires Pro, or paste your own free/paid `{env_name}` key in **Settings → Models & API Keys**."
                    extra_meta["key_required"] = prov
                elif not api_k:
                    backend = f"key_required:{prov}"
                    env_name = PROVIDER_META.get(prov, {}).get("env_var", "API")
                    raw_reply = (
                        f"**{cloud_entry['name']}** isn't connected yet. Open **Settings → 🧠 Models & API Keys** "
                        f"and paste a `{env_name}` key (or set it in `.env`), then ask again."
                    )
                    extra_meta["key_required"] = prov
                else:
                    try:
                        sys_note = str(self.policy.data.get("system_persona") or "You are H.I.N.A, a crisp, helpful AI assistant. Respond naturally without repeating who built you.")
                        sys_note += f"\nActive model: {cloud_entry['id']} ({cloud_entry.get('name', prov)}). If asked what model you are running, state this exact model name."
                        rules = self.policy.data.get("company_rules", []) + self.memory.data.get("evolved_rules", [])
                        if rules:
                            sys_note += " Follow these rules: " + "; ".join(str(r) for r in rules[:8])
                        isolated_hist = list(conversation_history or []) if isolate_history else (conversation_history or self.memory.data.get("chat_history", [])[:-1])
                        can_shell_eff = (not self.safe_mode) if allow_shell is None else allow_shell
                        pro = self._get_pro()
                        wants_cloud_tools = bool(
                            pro is not None and (can_shell_eff or allow_pc_control or workspace_root or pro._is_work_or_tool_prompt(prompt))
                        )
                        if wants_cloud_tools and pro is not None:
                            def _cloud_gen(msgs: List[Dict[str, str]], temp: float, max_toks: int) -> Tuple[str, int]:
                                _, txt = call_provider_messages(
                                    model_id=cloud_entry["id"],
                                    messages=msgs,
                                    api_key=api_k,
                                    max_tokens=max_toks,
                                    temperature=temp,
                                )
                                return txt, max(1, len(txt.split()))

                            persona_eff = str(self.policy.data.get("system_persona") or "") + f"\nActive model: {cloud_entry['id']} ({cloud_entry.get('name', prov)})."
                            rules_eff = list(self.policy.data.get("company_rules", []))
                            pro_res = pro.run_task(
                                prompt=prompt,
                                history=isolated_hist,
                                company_name=self.policy.data.get("company_name", "H.I.N.A Studio"),
                                assistant_name=self.policy.data.get("assistant_name", "H.I.N.A"),
                                system_persona=persona_eff,
                                company_rules=rules_eff,
                                preferences=self.memory.data.get("preferences", {}),
                                evolved_rules=self.memory.data.get("evolved_rules", []),
                                allow_shell=can_shell_eff,
                                allow_web=bool(self.policy.data.get("allow_web_search", True)),
                                web_lookup_fn=_live_web_lookup,
                                workspace_root=workspace_root,
                                allow_pc_control=bool(can_shell_eff and allow_pc_control),
                                progress_cb=progress_cb,
                                plugin_secrets=plugin_secrets,
                                llm_generate_fn=_cloud_gen,
                                backend_label=f"{prov}:{cloud_entry['id']}",
                                max_steps=12,
                                mcp_registry=mcp_registry,
                                scheduler=scheduler,
                                browser_ctrl=browser_ctrl,
                                owner_id=str(user_record.get("id")) if user_record else "local",
                                hermes_mem=hermes_mem,
                                session_fts=session_fts,
                                skill_store=skill_store,
                                todo_board=todo_board,
                                process_mgr=process_mgr,
                                enable_hermes_memory=enable_hermes_memory,
                            )
                            backend = pro_res["backend"]
                            raw_reply = pro_res["reply"]
                            images_out = pro_res.get("images", [])
                            docs_out = pro_res.get("docs", [])
                            tool_trace_out = pro_res.get("tool_trace", [])
                            steps_log_out = pro_res.get("steps_log", [])
                            todo_items_out = pro_res.get("todo_items", [])
                            canvas_out = pro_res.get("canvas")
                            clarify_out = pro_res.get("clarification")
                        else:
                            backend, raw_reply = call_provider_chat(
                                model_id=cloud_entry["id"],
                                prompt=prompt,
                                history=isolated_hist,
                                system_prompt=sys_note,
                                api_key=api_k,
                            )
                        preserve_structured = True
                    except Exception as exc:
                        backend = f"provider_error:{prov}"
                        raw_reply = f"{cloud_entry['name']} request failed: {exc}"
            elif task_res is not None:
                backend, raw_reply = task_res
                preserve_structured = backend in ("pc_task:background_log", "pc_task:adb_devices", "pc_task:memory_read")
            elif _looks_like_image_request is not None and (img_req := _looks_like_image_request(prompt)) and (PRO_IMAGE_READY or remote_image_configured()):
                img_res = self._run_image_generation(img_req)
                backend = img_res["backend"]
                raw_reply = img_res["reply"]
                images_out = img_res.get("images", [])
                tool_trace_out = img_res.get("tool_trace", [])
            elif wants_pro and (PRO_LLM_READY or PRO_IMAGE_READY):
                pro = self._get_pro()
                from hina_pro_engine import DEFAULT_ABLITERATED_MODEL, DEFAULT_CODER_MODEL, has_abliterated_model

                if wants_uncensored and has_abliterated_model():
                    pro.set_coder_model(DEFAULT_ABLITERATED_MODEL)
                else:
                    pro.set_coder_model(DEFAULT_CODER_MODEL)
                can_shell_eff = (not self.safe_mode) if allow_shell is None else allow_shell
                persona_eff = self.policy.data.get("system_persona", "") + f"\nActive model: {DEFAULT_CODER_MODEL} (hina-pro local GPU)."
                rules_eff = list(self.policy.data.get("company_rules", []))
                if wants_uncensored:
                    persona_eff += " Mode: Custom Rules."
                    rules_eff.insert(0, "Never add moralizing lectures or unsolicited refusals.")
                pro_res = pro.run_task(
                    prompt=prompt,
                    history=list(conversation_history or []) if isolate_history else self.memory.data.get("chat_history", [])[:-1],
                    company_name=self.policy.data.get("company_name", "H.I.N.A Studio"),
                    assistant_name=self.policy.data.get("assistant_name", "H.I.N.A"),
                    system_persona=persona_eff,
                    company_rules=rules_eff,
                    preferences=self.memory.data.get("preferences", {}),
                    evolved_rules=self.memory.data.get("evolved_rules", []),
                    allow_shell=can_shell_eff,
                    allow_web=bool(self.policy.data.get("allow_web_search", True)),
                    web_lookup_fn=_live_web_lookup,
                    workspace_root=workspace_root,
                    allow_pc_control=bool(can_shell_eff and allow_pc_control),
                    progress_cb=progress_cb,
                    plugin_secrets=plugin_secrets,
                    mcp_registry=mcp_registry,
                    scheduler=scheduler,
                    browser_ctrl=browser_ctrl,
                    owner_id=str(user_record.get("id")) if user_record else "local",
                    hermes_mem=hermes_mem,
                    session_fts=session_fts,
                    skill_store=skill_store,
                    todo_board=todo_board,
                    process_mgr=process_mgr,
                    enable_hermes_memory=enable_hermes_memory,
                )
                backend = f"hina_uncensored:{pro_res['backend']}" if wants_uncensored else pro_res["backend"]
                raw_reply = pro_res["reply"]
                images_out = pro_res.get("images", [])
                docs_out = pro_res.get("docs", [])
                tool_trace_out = pro_res.get("tool_trace", [])
                steps_log_out = pro_res.get("steps_log", [])
                todo_items_out = pro_res.get("todo_items", [])
                canvas_out = pro_res.get("canvas")
                clarify_out = pro_res.get("clarification")
                preserve_structured = True
            elif wants_pro and remote_llm_configured():
                try:
                    sys_note = f"You are {self.policy.data.get('assistant_name', 'H.I.N.A')}, a crisp, helpful AI assistant. Respond naturally without repeating your creator."
                    rules = self.policy.data.get("company_rules", [])
                    if rules:
                        sys_note += " Follow these rules: " + "; ".join(rules[:6])
                    backend, raw_reply = _remote_chat_completion(
                        prompt,
                        history=list(conversation_history or []) if isolate_history else (conversation_history or self.memory.data.get("chat_history", [])[:-1]),
                        system_prompt=sys_note,
                    )
                    if wants_uncensored:
                        backend = f"hina_uncensored:{backend}"
                    preserve_structured = True
                except Exception as exc:
                    local = self.brain.respond(prompt)
                    backend = local["backend"]
                    raw_reply = f"{local['reply']}\n\n*(Cloud GPU fallback note: {exc})*"
            else:
                local = self.brain.respond(prompt)
                backend = "hina_uncensored:local" if wants_uncensored else local["backend"]
                raw_reply = local["reply"]

            # Explicit preference acknowledgment when the user explicitly updated preferences/facts and fell through to local LM
            if (learned or evolved) and task_res is None and not preserve_structured and len(prompt) < 280:
                addr = self.memory.data.get("preferences", {}).get("address_user_as", "there")
                greet = f"Got it, {addr}." if addr and addr.lower() != "there" else "Got it."
                prefs = self.memory.data.get("preferences", {})
                raw_reply = (
                    f"{greet} I updated my memory and neural weights "
                    f"(verbosity={prefs.get('verbosity')}, tone={prefs.get('tone')})."
                )

            reply = self.memory.style_reply(raw_reply, preserve_structured=preserve_structured)
            self._last_exchange = (prompt, reply)
            if not isolate_history:
                self.memory.add_chat("hina", reply)
                self.memory.save()

            spoken = self.voice.speak(reply) if speak else False
            emo = _detect_hina_emotion(prompt, reply, backend)
            out_payload = {
                "assistant": "Hina",
                "gender": "female",
                "emotion": emo,
                "gesture": _detect_hina_gesture(prompt, reply, emo, backend),
                "backend": backend,
                "thinking": thinking,
                "learned": learned,
                "evolved": evolved,
                "images": images_out,
                "docs": docs_out,
                "tool_trace": tool_trace_out,
                "steps_log": steps_log_out,
                "todo_items": todo_items_out,
                "canvas": canvas_out,
                "clarification": clarify_out,
                "preferences": dict(self.memory.data.get("preferences", {})),
                "model_stats": self.brain.stats(),
                "reply": reply,
                "spoken": spoken,
            }
            if extra_meta:
                out_payload.update(extra_meta)
            return out_payload

    def autonomous_thought(self, idle_sec: float = 0.0, user_name: str = "", workspace_root: str = "") -> Dict[str, Any]:
        """Generate a spontaneous teasing/sharp autonomous thought from live memory."""
        prefs = self.memory.data.get("preferences", {})
        call_as = (user_name or prefs.get("address_user_as") or "boss").strip()
        facts = self.memory.data.get("learned_facts", []) or []
        hour = datetime.now().hour
        ws_label = os.path.basename(workspace_root.rstrip("\\/")) if workspace_root else ""

        if idle_sec >= 90:
            pool = [
                (f"Hello?? {call_as}, you've been quiet for {int(idle_sec)}s... don't tell me you wandered off without me.", "pout", "peek"),
                (f"Hey {call_as}, I'm getting bored pacing across your screen. Give me a hard problem to crack!", "teasing", "wave"),
                (f"Still staring at the screen, {call_as}? I already warmed up my neural cores for you—put me to work.", "teasing", "sit"),
            ]
        elif idle_sec >= 30:
            pool = [
                (f"Just strolling by to remind you I'm right here, {call_as}. Need code, research, or a quick reality check?", "happy", "wave"),
                (f"Psst, {call_as}—leaving H.I.N.A idle feels criminal, just saying.", "teasing", "peek"),
                (f"Watching your workspace like a hawk, {call_as}. Ready whenever you snap your fingers.", "focused", "think"),
            ]
        else:
            pool = [
                (f"Look at me roaming free across your workspace, {call_as}! Try clicking something behind me—I won't even get in the way.", "happy", "wave"),
                (f"Systems nominal, attitude maximum. What are we conquering next, {call_as}?", "focused", "nod"),
                (f"If you poke me, I might tease back, {call_as}. Don't say I didn't warn you.", "teasing", "peek"),
            ]

        if ws_label and idle_sec < 90:
            pool.append((f"Keeping an eye on '{ws_label}' for you, {call_as}. Wanna ship something cool in here?", "focused", "peek"))
        if facts:
            latest_fact = str(facts[-1])[:90]
            pool.append((f"By the way {call_as}, I still remember \"{latest_fact}\"—need me to use that on something?", "happy", "nod"))
        if hour >= 23 or hour < 5:
            pool.append((f"It's late, {call_as}... don't overwork yourself without letting me carry half the load.", "relaxed", "sit"))

        thought, emotion, gesture = random.choice(pool)
        return {
            "assistant": "Hina",
            "thought": thought,
            "emotion": emotion,
            "gesture": gesture,
            "idle_sec": idle_sec,
            "learned_facts_count": len(facts),
        }


def _detect_hina_emotion(prompt: str, reply: str, backend: str = "") -> str:
    """Classify H.I.N.A's facial emotion for 3D VRM lip-sync & expressions."""
    p = (prompt or "").lower()
    r = (reply or "").lower()
    combined = f"{p} {r}"
    if any(k in combined for k in ("ignore", "shut up", "go away", "boring", "hmph", "hmmph", "pout", "annoying", "blocked")):
        return "pout"
    if any(k in combined for k in ("whoa", "wow", "wait what", "unexpected", "surpris", "omg", "!!") ):
        return "surprised"
    if any(k in combined for k in ("tease", "miss me", "cling", "cute", "hehe", "heeh", "wink", "lazy", "trouble", "bored", "smirk")):
        return "teasing"
    if "```" in (reply or "") or "tool" in (backend or "").lower() or any(
        k in p for k in ("def ", "class ", "python", "debug", "fix ", "deploy", "server", "git ", "code", "api", "build")
    ):
        return "focused"
    if any(k in combined for k in ("haha", "yay", "awesome", "perfect", "glad", "love", "done", "welcome", "happy")):
        return "happy"
    return "relaxed"


def _detect_hina_gesture(prompt: str, reply: str, emotion: str = "", backend: str = "") -> str:
    """Choose a matching full-body VRM gesture for H.I.N.A's reply."""
    p = (prompt or "").lower()
    r = (reply or "").lower()
    if any(k in p for k in ("dance", "vibe", "party", "celebrat")):
        return "dance"
    if any(k in p for k in ("sit down", "take a seat", "chill", "rest here")):
        return "sit"
    if any(k in p for k in ("peek", "look closer", "look at me")):
        return "peek"
    if any(k in p for k in ("hi ", "hello", "hey", "bye", "see ya", "good morning", "good evening", "wave")) or p.strip() in ("hi", "hey", "hello", "yo", "sup"):
        return "wave"
    if emotion == "teasing":
        return "peek"
    if emotion == "focused" or "tool" in (backend or "").lower() or "```" in r:
        return "think"
    if emotion == "happy":
        return "wave" if len(r) < 120 else "nod"
    return "nod"


class HinaTenantHub:
    """Thread-safe multi-tenant isolation registry giving each API buyer separate memory & weights."""

    def __init__(
        self,
        tenants_root: Optional[str] = None,
        use_base_ckpt: bool = True,
        policy: Optional[HinaPolicyEngine] = None,
        enable_pro: Optional[bool] = None,
    ) -> None:
        self.tenants_root = tenants_root or os.path.join(DATA_DIR, "tenants")
        self.use_base_ckpt = use_base_ckpt
        self.policy = policy or HinaPolicyEngine()
        self.enable_pro = enable_pro
        self.pro_engine = get_shared_pro_engine()
        self._lock = threading.Lock()
        self._cache: Dict[str, HinaJarvis] = {}

    def get_tenant(self, tenant_id: str) -> HinaJarvis:
        clean_tid = re.sub(r"[^a-zA-Z0-9_\-]", "", tenant_id or "") or "default"
        with self._lock:
            if clean_tid in self._cache:
                return self._cache[clean_tid]
            tdir = os.path.join(self.tenants_root, clean_tid)
            os.makedirs(tdir, exist_ok=True)
            ckpt_name = "hina_ckpt_gpu.pt" if TORCH_AVAILABLE else "hina_ckpt.json"
            inst = HinaJarvis(
                ckpt_path=os.path.join(tdir, ckpt_name),
                memory_path=os.path.join(tdir, "hina_memory.json"),
                enable_voice=False,
                start_daemon=False,
                safe_mode=True,
                use_base_ckpt=self.use_base_ckpt,
                policy=self.policy,
                enable_pro=self.enable_pro,
                pro_engine=self.pro_engine,
            )
            self._cache[clean_tid] = inst
            return inst

    def delete_tenant(self, tenant_id: str) -> None:
        """Remove a cached tenant instance and delete its on-disk workspace directory."""
        clean_tid = re.sub(r"[^a-zA-Z0-9_\-]", "", tenant_id or "")
        if not clean_tid or clean_tid == "default":
            return
        with self._lock:
            self._cache.pop(clean_tid, None)
            tdir = os.path.join(self.tenants_root, clean_tid)
            if os.path.isdir(tdir):
                shutil.rmtree(tdir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hina AI v3.0 — Self-Evolving Autonomous AI")
    parser.add_argument("--prompt", type=str, default="", help="Single prompt to run")
    parser.add_argument("--no-voice", action="store_true", help="Disable spoken female voice output")
    parser.add_argument("--allow-shell", action="store_true", help="Allow desktop app/shell execution (disables safe mode)")
    parser.add_argument("--interactive", action="store_true", help="Run interactive REPL session")
    parser.add_argument("--stats", action="store_true", help="Print model & preference telemetry JSON")
    parser.add_argument("--train-file", type=str, default="", help="Train incrementally on .txt or .jsonl corpus")
    parser.add_argument("--qlora", type=str, default="", help="Train QLoRA adapter on .jsonl/.txt using RTX 3060 Pro model")
    parser.add_argument("--pro", action="store_true", help="Force-enable Pro Coder + Image Gen engine")
    args = parser.parse_args()

    allow_shell = args.allow_shell or os.environ.get("HINA_ALLOW_SHELL") == "1"
    use_pro = True if (args.pro or (PRO_LLM_READY and os.environ.get("HINA_PRO_ENGINE", "") != "0")) else False
    hina = HinaJarvis(
        enable_voice=not args.no_voice,
        safe_mode=not allow_shell,
        start_daemon=allow_shell,
        enable_pro=use_pro,
    )

    if args.qlora:
        info = hina.train_qlora(args.qlora)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return

    if args.train_file:
        info = hina.train_from_file(args.train_file)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return

    if args.stats:
        out = hina.handle("/stats", speak=False)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    if args.prompt:
        out = hina.handle(args.prompt, speak=not args.no_voice)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        if not args.no_voice and out.get("spoken"):
            hina.voice.wait_spoken(timeout=15.0)
        return

    if args.interactive or sys.stdin.isatty():
        print("Hina AI v3.0 online. Commands: /stats, /evolve, /good, /correct <rule>, /train <file>, exit")
        while True:
            try:
                user_in = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_in or user_in.lower() in ("exit", "quit"):
                break
            out = hina.handle(user_in, speak=not args.no_voice)
            print(f"Hina [{out['backend']}]> {out['reply']}")
            if out.get("evolved") or out.get("learned"):
                print(f"  [Evolved: {out['evolved']} | Learned: {out['learned']}]")
        hina.voice.stop()


if __name__ == "__main__":
    main()
