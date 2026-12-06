"""
H.I.N.A v3.5 — Built-in Plugins, Connected Apps & Repeatable Skills Engine
===========================================================================
DynamicalStudios Pvt Ltd

Provides real, zero-dependency plugins and chat skill execution:
- Live Web Search & Webpage Reader (`web_search`, `fetch_url`)
- GitHub Repo & Issue Lookup (`github` — public or PAT token)
- Custom Webhook / Slack / Discord Sender (`webhook`)
- Notion Workspace Search (`notion`)
- Live Weather (`weather`) & Wikipedia (`wiki`)
- Document Studio Skill (`docs` — .pdf, .docx, .pptx, .xlsx generation)
- Custom Personal Skills (`skills` triggers & prompt templates)
"""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Any, Callable, Dict, List, Optional, Tuple


PLUGIN_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "web_search",
        "name": "Live Web Search & Reader",
        "cat": "Apps",
        "desc": "DuckDuckGo & webpage reader",
        "requires_secret": False,
        "builtin_active": True,
        "placeholder": "",
        "sample_cmd": "/fetch https://example.com",
    },
    {
        "id": "github",
        "name": "GitHub",
        "cat": "Developer",
        "desc": "Repos, issues & commits",
        "requires_secret": False,
        "builtin_active": True,
        "placeholder": "Optional GitHub PAT (ghp_...) for private repos",
        "sample_cmd": "/github DynamicalStudios-Pvt-Ltd/HINA-AI",
    },
    {
        "id": "wiki",
        "name": "Wikipedia Knowledge",
        "cat": "Research",
        "desc": "Encyclopedia summaries",
        "requires_secret": False,
        "builtin_active": True,
        "sample_cmd": "/wiki Transformer deep learning",
        "placeholder": "",
    },
    {
        "id": "weather",
        "name": "Live Weather",
        "cat": "Apps",
        "desc": "Live city forecasts",
        "requires_secret": False,
        "builtin_active": True,
        "placeholder": "Default city (optional, e.g. Mumbai)",
        "sample_cmd": "/weather London",
    },
    {
        "id": "webhook",
        "name": "Custom Webhook",
        "cat": "Developer",
        "desc": "Discord, Slack & REST webhooks",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "https://hooks.example.com/... webhook URL",
        "sample_cmd": "/webhook Build finished cleanly!",
    },
    {
        "id": "notion",
        "name": "Notion",
        "cat": "Productivity",
        "desc": "Workspace page search",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Notion secret (secret_... or ntn_...)",
        "sample_cmd": "/plugin notion roadmap",
    },
    {
        "id": "gmail",
        "name": "Gmail",
        "cat": "Google",
        "desc": "Google OAuth & SMTP mail",
        "requires_secret": False,
        "builtin_active": False,
        "placeholder": "",
    },
    {
        "id": "developer_api",
        "name": "Developer API",
        "cat": "Developer",
        "section": "everyday",
        "desc": "OpenAI-compatible REST & SDK",
        "requires_secret": False,
        "builtin_active": True,
        "placeholder": "",
    },
    {
        "id": "google_workspace",
        "name": "Google Workspace",
        "cat": "Google",
        "section": "recommended",
        "desc": "Docs, Drive, Sheets & Calendar",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "OAuth Client / MCP Workspace bridge URL or token",
    },
    {
        "id": "youtube",
        "name": "YouTube",
        "cat": "Google",
        "section": "everyday",
        "desc": "Search videos, transcripts & playlists",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "YouTube Data API v3 Key (optional for public MCP)",
    },
    {
        "id": "youtube_music",
        "name": "YouTube Music",
        "cat": "Google",
        "section": "recommended",
        "desc": "Play, search & discover music playlists",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "YouTube Music OAuth / session token",
    },
    {
        "id": "google_photos",
        "name": "Google Photos",
        "cat": "Google",
        "section": "everyday",
        "desc": "Search albums, memories & photo library",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Google Photos OAuth Client / MCP bridge token",
    },
    {
        "id": "canva",
        "name": "Canva",
        "cat": "Productivity",
        "section": "recommended",
        "desc": "Create, edit, resize & export Canva designs",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Canva Connect OAuth / MCP Server Token",
    },
    {
        "id": "dropbox",
        "name": "Dropbox",
        "cat": "Productivity",
        "section": "recommended",
        "desc": "Search, upload & summarize Dropbox files",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Dropbox App Access Token (sl....)",
    },
    {
        "id": "shopify",
        "name": "Shopify",
        "cat": "Business",
        "section": "recommended",
        "desc": "Set up store, manage orders & products",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Shopify Admin API Token + Store Domain",
    },
    {
        "id": "monday",
        "name": "monday.com",
        "cat": "Business",
        "section": "business",
        "desc": "Manage monday boards, sprints & items",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "monday.com API v2 Token",
    },
    {
        "id": "adobe",
        "name": "Adobe",
        "cat": "Productivity",
        "section": "everyday",
        "desc": "PDF Services, Express & creative assets",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Adobe Developer Client Token",
    },
    {
        "id": "bigin",
        "name": "Bigin CRM",
        "cat": "Business",
        "section": "business",
        "desc": "AI-powered CRM pipelines, contacts & deals",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Zoho Bigin OAuth / CRM API Token",
    },
    {
        "id": "wix",
        "name": "Wix",
        "cat": "Business",
        "section": "business",
        "desc": "Build, manage & automate Wix sites",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Wix Headless / API Key",
    },
    {
        "id": "anydo",
        "name": "Any.do",
        "cat": "Productivity",
        "section": "everyday",
        "desc": "Sync to-dos, reminders & daily planner",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Any.do API Token",
    },
    {
        "id": "granola",
        "name": "Granola",
        "cat": "Business",
        "section": "business",
        "desc": "Search & summarize meeting notes",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "Granola MCP / API Token",
    },
    {
        "id": "telegram",
        "name": "Telegram Bot",
        "cat": "Apps",
        "section": "recommended",
        "desc": "Two-way Telegram Bot gateway & alerts",
        "requires_secret": True,
        "builtin_active": False,
        "placeholder": "BotFather Token (123456:ABC...)",
    },
]


class _VisibleTextExtractor(HTMLParser):
    """Strip scripts/styles and collect readable text from HTML."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self.parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg"):
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg") and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            txt = " ".join(data.split())
            if txt:
                self.parts.append(txt)


def _is_safe_public_url(url: str) -> Tuple[bool, str]:
    """Validate HTTP(S) URL and block loopback / private network SSRF targets."""
    parsed = urllib.parse.urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False, "Only public http:// or https:// URLs are allowed."
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        return False, "Localhost/loopback URLs are blocked for security."
    try:
        ip = ipaddress.ip_address(socket.gethostbyname(host))
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False, "Private or internal network addresses are blocked."
    except Exception:
        pass
    return True, parsed.geturl()


def fetch_webpage_text(url: str, max_chars: int = 2400) -> str:
    """Fetch a public webpage and extract concise readable text."""
    ok, clean_or_err = _is_safe_public_url(url)
    if not ok:
        raise ValueError(clean_or_err)
    req = urllib.request.Request(
        clean_or_err,
        headers={"User-Agent": "DynamicalStudios-HINA/3.5 (+https://github.com/DynamicalStudios-Pvt-Ltd/HINA-AI)"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        ctype = str(resp.headers.get("Content-Type", "")).lower()
        raw = resp.read(250_000).decode("utf-8", errors="replace")
    if "html" in ctype or "<html" in raw[:400].lower():
        parser = _VisibleTextExtractor()
        parser.feed(raw)
        txt = " ".join(parser.parts)
    else:
        txt = " ".join(raw.split())
    return txt[:max_chars] + ("..." if len(txt) > max_chars else "")


def run_plugin_action(
    plugin_id: str,
    query: str = "",
    action: str = "query",
    secret: str = "",
    web_lookup_fn: Optional[Callable[[str], Optional[str]]] = None,
) -> Tuple[bool, str]:
    """Execute a real built-in or user-connected plugin action cleanly."""
    pid = (plugin_id or "").strip().lower()
    q = (query or "").strip()

    if pid in ("web_search", "fetch_url", "fetch"):
        if q.startswith(("http://", "https://")):
            try:
                summary = fetch_webpage_text(q)
                return True, f"Fetched `{q}`:\n\n{summary}"
            except Exception as exc:
                return False, f"Could not fetch URL: {exc}"
        if not q:
            return False, "Provide a search query or https:// URL."
        if web_lookup_fn:
            res = web_lookup_fn(q)
            if res:
                return True, res
        return True, run_plugin_action("wiki", query=q)[1]

    if pid == "wiki":
        if not q:
            return False, "Provide a topic for Wikipedia lookup."
        slug = urllib.parse.quote(q.replace(" ", "_"))
        try:
            req = urllib.request.Request(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}",
                headers={"User-Agent": "DynamicalStudios-HINA/3.5"},
            )
            with urllib.request.urlopen(req, timeout=8) as r:
                d = json.loads(r.read().decode("utf-8"))
            title = d.get("title", q)
            ext = d.get("extract", "").strip()
            if ext:
                return True, f"**{title} (Wikipedia):**\n{ext}"
            return False, f"No Wikipedia summary found for '{q}'."
        except Exception as exc:
            return False, f"Wikipedia lookup failed: {exc}"

    if pid == "weather":
        city = q or secret or "London"
        try:
            url = f"https://wttr.in/{urllib.parse.quote(city)}?format=3"
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8.0"})
            with urllib.request.urlopen(req, timeout=8) as r:
                line = r.read().decode("utf-8", errors="replace").strip()
            return True, f"Weather update: {line}"
        except Exception as exc:
            return False, f"Weather lookup failed: {exc}"

    if pid == "github":
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "DynamicalStudios-HINA/3.5"}
        if secret:
            headers["Authorization"] = f"Bearer {secret}"
        try:
            if action == "test":
                ep = "https://api.github.com/user" if secret else "https://api.github.com/orgs/DynamicalStudios-Pvt-Ltd"
                with urllib.request.urlopen(urllib.request.Request(ep, headers=headers), timeout=8) as r:
                    info = json.loads(r.read().decode("utf-8"))
                return True, f"GitHub connected ({info.get('login', 'ok')})."

            target = q or "DynamicalStudios-Pvt-Ltd/HINA-AI"
            if "/" in target and " " not in target:
                repo_slug = target.strip("/")
                with urllib.request.urlopen(
                    urllib.request.Request(f"https://api.github.com/repos/{repo_slug}", headers=headers), timeout=8
                ) as r:
                    repo = json.loads(r.read().decode("utf-8"))
                with urllib.request.urlopen(
                    urllib.request.Request(f"https://api.github.com/repos/{repo_slug}/issues?state=open&per_page=5", headers=headers),
                    timeout=8,
                ) as ir:
                    issues = json.loads(ir.read().decode("utf-8"))
                iss_txt = "\n".join(f"- #{i['number']}: {i['title']}" for i in issues[:5]) or "None open"
                return True, (
                    f"**GitHub `{repo.get('full_name', repo_slug)}`** ⭐ {repo.get('stargazers_count', 0)} · "
                    f"Forks {repo.get('forks_count', 0)} · Branch `{repo.get('default_branch', 'main')}`\n"
                    f"{repo.get('description') or ''}\n\nOpen issues:\n{iss_txt}"
                )
            srch_url = f"https://api.github.com/search/repositories?q={urllib.parse.quote(target)}&per_page=4"
            with urllib.request.urlopen(urllib.request.Request(srch_url, headers=headers), timeout=8) as r:
                items = (json.loads(r.read().decode("utf-8")).get("items") or [])[:4]
            lines = [f"- **{it['full_name']}** (⭐ {it['stargazers_count']}): {it.get('description') or ''}" for it in items]
            return True, "GitHub repositories:\n" + ("\n".join(lines) or "No matching repositories found.")
        except Exception as exc:
            return False, f"GitHub plugin error: {exc}"

    if pid == "notion":
        if not secret:
            return False, "Connect your Notion Integration Token in Settings -> Connect Apps first."
        hdrs = {
            "Authorization": f"Bearer {secret}",
            "Notion-Version": "2022-06-28",
            "Content-Type": "application/json",
        }
        try:
            if action == "test":
                with urllib.request.urlopen(urllib.request.Request("https://api.notion.com/v1/users/me", headers=hdrs), timeout=8) as r:
                    me = json.loads(r.read().decode("utf-8"))
                return True, f"Notion connected as {me.get('name', 'Bot')}."
            body = json.dumps({"query": q, "page_size": 5}).encode("utf-8")
            with urllib.request.urlopen(urllib.request.Request("https://api.notion.com/v1/search", data=body, headers=hdrs, method="POST"), timeout=8) as r:
                res = json.loads(r.read().decode("utf-8")).get("results") or []
            titles = []
            for item in res[:5]:
                url_i = item.get("url", "")
                titles.append(f"- {item.get('object', 'page')} `{item.get('id', '')}` {url_i}")
            return True, "Notion search results:\n" + ("\n".join(titles) or "No matching Notion pages found.")
        except Exception as exc:
            return False, f"Notion plugin error: {exc}"

    if pid == "webhook":
        hook_url = secret.strip()
        if not hook_url:
            return False, "Connect a Custom Webhook URL in Settings -> Connect Apps first."
        ok, clean_or_err = _is_safe_public_url(hook_url)
        if not ok:
            return False, clean_or_err
        msg_txt = q or ("Test ping from H.I.N.A AI Studio!" if action == "test" else "H.I.N.A notification")
        payload = json.dumps({
            "source": "H.I.N.A AI Studio",
            "content": msg_txt,
            "text": msg_txt,
            "event": action,
        }).encode("utf-8")
        try:
            req = urllib.request.Request(
                clean_or_err,
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "DynamicalStudios-HINA/3.5"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as r:
                return True, f"Webhook delivered (HTTP {r.status}): {msg_txt}"
        except Exception as exc:
            return False, f"Webhook delivery failed: {exc}"

    return False, f"Unknown plugin '{plugin_id}'."


def mask_secret(val: str) -> str:
    s = (val or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "••••"
    return f"{s[:4]}••••{s[-4:]}"


def execute_chat_slash_skill_or_plugin(
    prompt: str,
    user_record: Optional[Dict[str, Any]] = None,
    plugin_secrets: Optional[Dict[str, str]] = None,
    web_lookup_fn: Optional[Callable[[str], Optional[str]]] = None,
) -> Optional[Dict[str, Any]]:
    """Handle explicit plugin/skill/document slash commands directly in chat."""
    raw = (prompt or "").strip()
    low = raw.lower()
    secrets_map = plugin_secrets or {}

    # 1. Document Skill command: /doc <fmt> <title> | <content>
    m_doc = re.match(r"^/doc\s+(pdf|docx|pptx|xlsx)\s+(.+)$", raw, flags=re.IGNORECASE | re.DOTALL)
    if m_doc:
        fmt = m_doc.group(1).lower()
        rest = m_doc.group(2).strip()
        if "|" in rest:
            title, body = [x.strip() for x in rest.split("|", 1)]
        else:
            title, body = rest[:60], rest
        try:
            from hina_docs import create_document
            info = create_document(fmt=fmt, title=title or "H.I.N.A Document", content=body or title)
            return {
                "backend": f"skill:doc_{fmt}",
                "reply": f"Created **{info['filename']}** ({info['bytes']} bytes). Click below to download it.",
                "docs": [info],
                "tool_trace": [f"create_document({fmt}) -> {info['url']}"],
                "evolved": [],
                "learned": [],
            }
        except Exception as exc:
            return {
                "backend": "skill:doc_error",
                "reply": f"Could not create .{fmt} document: {exc}",
                "evolved": [],
                "learned": [],
            }

    # 2. Direct plugin slash commands: /github, /weather, /wiki, /fetch, /webhook, /notion, /plugin <id> <arg>
    direct_cmds = ("/github", "/weather", "/wiki", "/fetch", "/webhook", "/notion")
    for dc in direct_cmds:
        if low == dc or low.startswith(dc + " "):
            pid = dc[1:]
            arg = raw[len(dc):].strip()
            ok, out = run_plugin_action(pid, query=arg, secret=secrets_map.get(pid, ""), web_lookup_fn=web_lookup_fn)
            return {
                "backend": f"plugin:{pid}",
                "reply": out if ok else f"⚠️ {out}",
                "tool_trace": [f"plugin:{pid}({arg[:50]})"],
                "evolved": [],
                "learned": [],
            }

    m_plug = re.match(r"^/plugin\s+([a-zA-Z0-9_\-]+)(?:\s+(.*))?$", raw, flags=re.DOTALL)
    if m_plug:
        pid = m_plug.group(1).lower()
        arg = (m_plug.group(2) or "").strip()
        ok, out = run_plugin_action(pid, query=arg, secret=secrets_map.get(pid, ""), web_lookup_fn=web_lookup_fn)
        return {
            "backend": f"plugin:{pid}",
            "reply": out if ok else f"⚠️ {out}",
            "tool_trace": [f"plugin:{pid}({arg[:50]})"],
            "evolved": [],
            "learned": [],
        }

    return None


def resolve_personal_skill_prompt(prompt: str, user_record: Optional[Dict[str, Any]]) -> Tuple[str, List[str]]:
    """Expand `/skill <name> ...` or include user's active skills context cleanly."""
    raw = (prompt or "").strip()
    skills = ((user_record or {}).get("settings") or {}).get("skills") or []
    active_notes: List[str] = []

    m_sk = re.match(r"^/skill\s+([^\s:]+)(?:\s+(.*))?$", raw, flags=re.IGNORECASE | re.DOTALL)
    if m_sk:
        target = m_sk.group(1).strip().lower()
        tail = (m_sk.group(2) or "").strip()
        for sk in skills:
            sk_name = str(sk.get("name", "")).strip()
            sk_trig = str(sk.get("trigger", "")).strip().lower().lstrip("/")
            if target in (sk_name.lower(), sk_trig, str(sk.get("id", "")).lower()):
                tpl = str(sk.get("prompt") or sk.get("description") or "").strip()
                expanded = f"[Follow Skill '{sk_name}': {tpl}]\nUser input: {tail or sk_name}"
                return expanded, [f"skill:{sk_name}"]

    for sk in skills:
        if sk.get("builtin"):
            continue
        sk_name = str(sk.get("name", "")).strip()
        sk_prompt = str(sk.get("prompt") or sk.get("description") or "").strip()
        sk_trig = str(sk.get("trigger", "")).strip().lower()
        if sk_trig and sk_trig in raw.lower():
            active_notes.append(f"[Matched Skill '{sk_name}': {sk_prompt}]")
        elif sk_name and sk_prompt:
            active_notes.append(f"[Available Skill '{sk_name}': {sk_prompt[:120]}]")
    return raw, active_notes
