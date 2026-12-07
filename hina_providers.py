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
        "id": "hina-uncensored",
        "name": "Uncensored · Custom Rules",
        "group": "local",
        "provider": "local_uncensored",
        "badge": "Unfiltered",
        "description": "Follows DynamicalStudios custom rules with zero third-party refusal wrappers",
    },
    {
        "id": "hina-agents",
        "name": "Agent Team",
        "group": "local",
        "provider": "agents",
        "badge": "Multi-Agent",
        "description": "Planner -> Researcher -> Coder -> Reviewer orchestration",
    },
    {
        "id": "gemini-3.5-flash-lite",
        "name": "Gemini 3.5 Flash Lite",
        "group": "cloud",
        "provider": "gemini",
        "badge": "Gemini API",
        "description": "Latest fast multimodal Gemini via Google AI API key",
    },
    {
        "id": "gemini-2.5-flash",
        "name": "Gemini 2.5 Flash",
        "group": "cloud",
        "provider": "gemini",
        "badge": "Gemini API",
        "description": "Fast multimodal Gemini via Google AI API key",
    },
    {
        "id": "gemini-2.5-pro",
        "name": "Gemini 2.5 Pro",
        "group": "cloud",
        "provider": "gemini",
        "badge": "Gemini API",
        "description": "Deep reasoning Gemini Pro via Google AI API key",
    },
    {
        "id": "claude-sonnet-4-20250514",
        "name": "Claude Sonnet 4",
        "group": "cloud",
        "provider": "anthropic",
        "badge": "Anthropic Key",
        "description": "Anthropic Claude Sonnet via ANTHROPIC_API_KEY",
    },
    {
        "id": "claude-opus-4-20250514",
        "name": "Claude Opus 4",
        "group": "cloud",
        "provider": "anthropic",
        "badge": "Anthropic Key",
        "description": "Anthropic Claude Opus via ANTHROPIC_API_KEY",
    },
    {
        "id": "gpt-4o-mini",
        "name": "ChatGPT (GPT-4o Mini)",
        "group": "cloud",
        "provider": "openai",
        "badge": "OpenAI Key",
        "description": "Fast ChatGPT model via OPENAI_API_KEY",
    },
    {
        "id": "gpt-4.1",
        "name": "ChatGPT (GPT-4.1)",
        "group": "cloud",
        "provider": "openai",
        "badge": "OpenAI Key",
        "description": "Flagship coding & reasoning ChatGPT via OPENAI_API_KEY",
    },
    {
        "id": "grok-3-mini",
        "name": "Grok 3 Mini",
        "group": "cloud",
        "provider": "grok",
        "badge": "xAI Key",
        "description": "Fast Grok model via XAI_API_KEY",
    },
    {
        "id": "grok-3",
        "name": "Grok 3",
        "group": "cloud",
        "provider": "grok",
        "badge": "xAI Key",
        "description": "Full xAI Grok 3 model via XAI_API_KEY",
    },
    {
        "id": "openrouter/auto",
        "name": "OpenRouter Auto",
        "group": "cloud",
        "provider": "openrouter",
        "badge": "Multi-Model",
        "description": "Routes across Llama, DeepSeek, Claude & GPT via OpenRouter key",
    },
]

_CATALOG_BY_ID: Dict[str, Dict[str, Any]] = {m["id"].lower(): m for m in MODEL_CATALOG}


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
    return _CATALOG_BY_ID.get(model_id.strip().lower())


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
    for item in MODEL_CATALOG:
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
    url = endpoint_map.get(prov)
    if not url:
        raise ValueError(f"Unsupported cloud provider: {prov}")
    msgs: List[Dict[str, str]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.extend(turns or [{"role": "user", "content": "Hello"}])
    data = _http_post_json(
        url,
        {"Authorization": f"Bearer {api_key}"},
        {"model": entry["id"], "messages": msgs, "temperature": temperature, "max_tokens": max_tokens},
        timeout=60,
    )
    reply = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "").strip()
    return f"{prov}:{entry['id']}", (reply or f"No response text returned from {prov}.")


def call_provider_chat(
    model_id: str,
    prompt: str,
    history: Optional[List[Dict[str, str]]] = None,
    system_prompt: str = "",
    api_key: str = "",
    max_tokens: int = 1024,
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
