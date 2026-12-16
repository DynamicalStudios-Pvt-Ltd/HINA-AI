"""
H.I.N.A — Multi-Provider AI Model Catalog & Router (BYOK + Server Keys)
=======================================================================
DynamicalStudios Pvt Ltd

Routes prompts cleanly across:
- Built-in local H.I.N.A engines (H.I.N.A Pro Local, H.I.N.A Core, H.I.N.A Uncensored, Agent Team)
- Cloud frontier APIs when server env keys or user BYOK keys are provided:
  Google Gemini, Anthropic Claude, OpenAI ChatGPT, xAI Grok, and OpenRouter.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


PROVIDER_META: Dict[str, Dict[str, str]] = {
    "gemini": {
        "label": "Google Gemini",
        "env_var": "GEMINI_API_KEY",
        "alt_env_var": "GOOGLE_API_KEY",
        "placeholder": "AIzaSy... (Free tier available at aistudio.google.com)",
        "docs_url": "https://aistudio.google.com/apikey",
    },
    "anthropic": {
        "label": "Anthropic Claude",
        "env_var": "ANTHROPIC_API_KEY",
        "alt_env_var": "",
        "placeholder": "sk-ant-api03-...",
        "docs_url": "https://console.anthropic.com/settings/keys",
    },
    "openai": {
        "label": "OpenAI ChatGPT",
        "env_var": "OPENAI_API_KEY",
        "alt_env_var": "",
        "placeholder": "sk-proj-...",
        "docs_url": "https://platform.openai.com/api-keys",
    },
    "grok": {
        "label": "xAI Grok",
        "env_var": "XAI_API_KEY",
        "alt_env_var": "GROK_API_KEY",
        "placeholder": "xai-...",
        "docs_url": "https://console.x.ai/",
    },
    "openrouter": {
        "label": "OpenRouter (DeepSeek / Llama / Claude / GPT)",
        "env_var": "OPENROUTER_API_KEY",
        "alt_env_var": "",
        "placeholder": "sk-or-v1-...",
        "docs_url": "https://openrouter.ai/keys",
    },
}

MODEL_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "hina-pro",
        "name": "Auto · H.I.N.A Pro",
        "group": "local",
        "provider": "local",
        "badge": "Local GPU",
        "description": "Local Qwen 2.5 Coder 1.5B + PC Tools + SD 1.5 Images",
    },
    {
        "id": "hina-v3",
        "name": "Fast · H.I.N.A Core",
        "group": "local",
        "provider": "local",
        "badge": "Offline",
        "description": "Lightweight self-evolving H.I.N.A Transformer core",
    },
    {
        "id": "openrouter/free",
        "name": "OpenRouter Free Router ($0)",
        "group": "cloud",
        "provider": "openrouter",
        "badge": "Free Tier",
        "description": "Automatically picks live $0/M free models via OpenRouter key",
    },
    {
        "id": "google/gemma-4-31b-it:free",
        "name": "Google Gemma 4 31B (Free)",
        "group": "cloud",
        "provider": "openrouter",
        "badge": "Free Tier",
        "description": "Google open-weight Gemma 4 31B Instruct ($0/M via OpenRouter)",
    },
    {
        "id": "nvidia/nemotron-3-ultra-550b-a55b:free",
        "name": "NVIDIA Nemotron 3 Ultra (Free)",
        "group": "cloud",
        "provider": "openrouter",
        "badge": "Free Tier",
        "description": "NVIDIA 550B MoE frontier reasoning model (1M context, $0/M via OpenRouter)",
    },
    {
        "id": "recursive/flint-v1.1:free",
        "name": "Recursive Flint 1.1 (Free)",
        "group": "cloud",
        "provider": "openrouter",
        "badge": "Free Tier",
        "description": "Open-weight MoE built for coding agents (262K context, $0/M via OpenRouter)",
    },
]

_CATALOG_BY_ID: Dict[str, Dict[str, Any]] = {m["id"].lower(): m for m in MODEL_CATALOG}

_DATA_DIR = os.environ.get("HINA_DATA_DIR", "").strip() or os.path.dirname(os.path.abspath(__file__))
CUSTOM_MODELS_PATH = os.path.join(_DATA_DIR, "custom_models.json")


def load_custom_models(path: str = CUSTOM_MODELS_PATH) -> List[Dict[str, Any]]:
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return [m for m in raw if isinstance(m, dict) and m.get("id")] if isinstance(raw, list) else []
    except Exception:
        return []


def register_custom_model(
    model_id: str,
    name: str = "",
    provider: str = "openrouter",
    badge: str = "SaaS Model",
    description: str = "",
    base_url: str = "",
    min_plan: str = "free",
    path: str = CUSTOM_MODELS_PATH,
) -> Dict[str, Any]:
    cid = str(model_id or "").strip()
    if not cid:
        raise ValueError("model_id is required")
    prov = str(provider or "openrouter").strip().lower()
    entry: Dict[str, Any] = {
        "id": cid,
        "name": (name or cid).strip(),
        "group": "cloud",
        "provider": prov,
        "badge": (badge or "SaaS Model").strip(),
        "description": (description or f"Custom SaaS model via {prov}").strip(),
        "min_plan": (min_plan or "free").strip().lower(),
        "custom": True,
    }
    if base_url and base_url.strip().startswith(("https://", "http://")):
        entry["base_url"] = base_url.strip().rstrip("/")
    items = [m for m in load_custom_models(path) if m.get("id", "").lower() != cid.lower()]
    items.append(entry)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)
    return entry


def remove_custom_model(model_id: str, path: str = CUSTOM_MODELS_PATH) -> bool:
    cid = str(model_id or "").strip().lower()
    items = load_custom_models(path)
    kept = [m for m in items if m.get("id", "").lower() != cid]
    if len(kept) == len(items):
        return False
    with open(path, "w", encoding="utf-8") as f:
        json.dump(kept, f, indent=2, ensure_ascii=False)
    return True


def mask_secret(val: str) -> str:
    """Return a short masked preview of an API key, never exposing the secret."""
    s = (val or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:4]}...{s[-4:]}"


def get_catalog_entry(model_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if not model_id:
        return None
    low = model_id.strip().lower()
    if low in _CATALOG_BY_ID:
        return _CATALOG_BY_ID[low]
    for cm in load_custom_models():
        if str(cm.get("id", "")).lower() == low:
            return cm
    return None


def resolve_provider_key(
    provider: str,
    provider_keys_map: Optional[Dict[str, str]] = None,
    explicit_key: str = "",
) -> Tuple[str, str]:
    """Resolve API key with precedence: explicit request key -> saved user key -> server env."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip(), "byok"
    p = (provider or "").strip().lower()
    if isinstance(provider_keys_map, dict):
        uk = str(provider_keys_map.get(p, "") or "").strip()
        if uk:
            return uk, "user"
    meta = PROVIDER_META.get(p, {})
    for env_k in (meta.get("env_var", ""), meta.get("alt_env_var", "")):
        if env_k:
            ev = os.environ.get(env_k, "").strip()
            if ev:
                return ev, "server"
    return "", ""


def list_models_for_client(
    provider_keys_map: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Build client-safe model catalog with readiness & key source flags."""
    out: List[Dict[str, Any]] = []
    for item in MODEL_CATALOG + load_custom_models():
        row = dict(item)
        prov = item["provider"]
        if item["group"] == "local":
            row["configured"] = True
            row["key_source"] = "local"
        else:
            key, src = resolve_provider_key(prov, provider_keys_map=provider_keys_map)
            row["configured"] = bool(key)
            row["key_source"] = src
            meta = PROVIDER_META.get(prov, {})
            row["env_var"] = meta.get("env_var", "")
            row["docs_url"] = meta.get("docs_url", "")
        out.append(row)
    return out


def _sanitize_url(url: str) -> str:
    return re.sub(r"([?&](?:key|api_key|token)=)[^&\s]+", r"\1***", str(url or ""))


def _http_post_json(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: int = 45) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "DynamicalStudios-HINA/3.7", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:320]
        except Exception:
            pass
        safe_url = _sanitize_url(url)
        raise RuntimeError(f"HTTP {exc.code} from {safe_url}: {err_body or exc.reason}") from exc


def call_provider_messages(
    model_id: str,
    messages: List[Dict[str, str]],
    api_key: str = "",
    max_tokens: int = 1600,
    temperature: float = 0.55,
) -> Tuple[str, str]:
    """Send a full multi-turn `[system, user, assistant, ...]` conversation to Gemini, Claude, OpenAI, Grok, or OpenRouter."""
    entry = get_catalog_entry(model_id)
    if not entry:
        raise ValueError(f"Unknown model id: {model_id}")
    prov = entry["provider"]
    if not api_key:
        meta = PROVIDER_META.get(prov, {})
        raise ValueError(f"Missing {meta.get('label', prov)} API key")

    sys_parts: List[str] = []
    turns: List[Dict[str, str]] = []
    for m in messages:
        role = str(m.get("role", "user")).strip().lower()
        txt = str(m.get("content") or m.get("text") or "").strip()
        if not txt:
            continue
        if role == "system":
            sys_parts.append(txt)
        else:
            turns.append({"role": ("assistant" if role in ("assistant", "hina", "model") else "user"), "content": txt})
    system_prompt = "\n\n".join(sys_parts).strip()

    if prov == "gemini":
        contents = [
            {"role": ("user" if m["role"] == "user" else "model"), "parts": [{"text": m["content"]}]}
            for m in turns
        ]
        body: Dict[str, Any] = {
            "contents": contents or [{"role": "user", "parts": [{"text": "Hello"}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        candidates: List[str] = [entry["id"]]
        for alt in ("gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash"):
            if alt not in candidates:
                candidates.append(alt)

        tried: set[str] = set()
        last_err: Optional[Exception] = None
        idx = 0
        while idx < len(candidates):
            cand_id = candidates[idx]
            idx += 1
            if cand_id in tried:
                continue
            tried.add(cand_id)
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{cand_id}:generateContent"
            try:
                data = _http_post_json(url, {"x-goog-api-key": api_key}, body, timeout=60)
                cands = data.get("candidates") or []
                parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
                reply = "\n".join(str(p.get("text", "")) for p in parts if p.get("text")).strip()
                return f"gemini:{cand_id}", (reply or "No response text returned from Gemini API.")
            except RuntimeError as exc:
                last_err = exc
                msg = str(exc)
                if "HTTP 404" in msg or "no longer available" in msg.lower():
                    for m_alt in re.findall(r"models/([a-zA-Z0-9._-]+)", msg):
                        if m_alt not in tried and m_alt not in candidates:
                            candidates.insert(idx, m_alt)
                    continue
                raise
        assert last_err is not None
        raise last_err

    if prov == "anthropic":
        body = {
            "model": entry["id"],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": turns or [{"role": "user", "content": "Hello"}],
        }
        if system_prompt:
            body["system"] = system_prompt
        data = _http_post_json(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": api_key, "anthropic-version": "2023-06-01"},
            body,
            timeout=60,
        )
        blocks = data.get("content") or []
        reply = "\n".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text").strip()
        return f"claude:{entry['id']}", (reply or "No response text returned from Anthropic API.")

    endpoint_map = {
        "openai": "https://api.openai.com/v1/chat/completions",
        "grok": "https://api.x.ai/v1/chat/completions",
        "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    }
    url = entry.get("base_url") or endpoint_map.get(prov)
    if entry.get("base_url") and not str(url).endswith("/chat/completions"):
        url = str(url).rstrip("/") + "/chat/completions"
    if not url:
        raise ValueError(f"Unsupported cloud provider: {prov}")
    msgs: List[Dict[str, str]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.extend(turns or [{"role": "user", "content": "Hello"}])
    payload: Dict[str, Any] = {
        "model": entry["id"],
        "messages": msgs,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if prov == "openrouter":
        payload["reasoning"] = {"exclude": True}
    used_model = entry["id"]
    try:
        data = _http_post_json(
            url,
            {"Authorization": f"Bearer {api_key}"},
            payload,
            timeout=60,
        )
    except RuntimeError as exc:
        err_s = str(exc)
        if prov == "openrouter" and used_model != "openrouter/free" and (":free" in used_model or used_model == "openrouter/auto") and any(c in err_s for c in ("HTTP 429", "HTTP 502", "HTTP 503")):
            used_model = "openrouter/free"
            payload["model"] = used_model
            data = _http_post_json(
                url,
                {"Authorization": f"Bearer {api_key}"},
                payload,
                timeout=60,
            )
        else:
            raise
    msg_obj = (data.get("choices") or [{}])[0].get("message") or {}
    reply = str(msg_obj.get("content") or msg_obj.get("reasoning") or msg_obj.get("reasoning_content") or "").strip()
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
    return f"{prov}:{used_model}", (reply or f"No response text returned from {prov}.")


def call_provider_chat(
    model_id: str,
    prompt: str,
    history: Optional[List[Dict[str, str]]] = None,
    system_prompt: str = "",
    api_key: str = "",
    max_tokens: int = 4096,
) -> Tuple[str, str]:
    """Call Gemini, Anthropic Claude, OpenAI, xAI Grok, or OpenRouter cleanly."""
    msgs: List[Dict[str, str]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    for h in (history or [])[-8:]:
        role = "user" if h.get("role") == "user" else "assistant"
        txt = str(h.get("text") or h.get("content") or "").strip()
        if txt:
            msgs.append({"role": role, "content": txt})
    msgs.append({"role": "user", "content": prompt})
    return call_provider_messages(model_id=model_id, messages=msgs, api_key=api_key, max_tokens=max_tokens, temperature=0.65)
