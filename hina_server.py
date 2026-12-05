"""
H.I.N.A v3.0 — Web Studio & Commercial Self-Hosted OpenAI-Compatible API Server
===============================================================================
DynamicalStudios Pvt Ltd

Serves the H.I.N.A AI Studio UI (`GET /`) and multi-tenant, metered REST API
(`/v1/chat/completions` with SSE streaming, `/v1/models`, `/api/keys/*`) using
DynamicalStudios' own pure-Python self-evolving LLM and `ds-hina-...` API keys.
"""

from __future__ import annotations

import argparse
import base64
import hmac
import http.cookies
import json
import os
import re
import secrets
import threading
import time
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from hina_auth import DEFAULT_USERS_PATH, HinaAccountManager, default_user_settings
from hina_docs import DOCS_DIR, create_document
from hina_jarvis import HinaJarvis, HinaTenantHub, PRO_IMAGE_READY, PRO_LLM_READY, get_shared_pro_engine
from hina_keys import DEFAULT_KEYS_PATH, HinaKeyManager, PLAN_PRESETS
from hina_policy import HinaPolicyEngine

try:
    from hina_pro_engine import GENERATED_DIR
except Exception:  # pragma: no cover
    GENERATED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "generated_images")

PUBLIC_PLANS = [
    {"id": "free", "name": "Sandbox Trial", "price": "$0 / 7 days", "rpm_limit": 10, "quota_requests": 25, "features": ["hina-pro Coding", "SD 1.5 Images", "Isolated Memory"]},
    {"id": "starter", "name": "Starter", "price": "Commercial", "rpm_limit": 60, "quota_requests": 5000, "features": ["hina-pro + hina-v3", "Streaming SSE", "Custom System Rules"]},
    {"id": "pro", "name": "Pro Studio", "price": "Commercial", "rpm_limit": 240, "quota_requests": 50000, "features": ["Priority GPU Queue", "HD Image Generation", "Multi-Step Tools"]},
    {"id": "enterprise", "name": "Enterprise Dedicated", "price": "Custom", "rpm_limit": 1000, "quota_requests": 0, "features": ["Unlimited Quota", "Custom QLoRA Weights", "Private Deployment"]},
]


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STUDIO_HTML_PATH = os.path.join(BASE_DIR, "hina_studio.html")


class HinaServerContext:
    """Shared thread-safe runtime state for HTTP request handlers."""

    def __init__(
        self,
        jarvis: HinaJarvis,
        keys: HinaKeyManager,
        tenants: Optional[HinaTenantHub] = None,
        policy: Optional[HinaPolicyEngine] = None,
        admin_secret: Optional[str] = None,
        bind_host: str = "127.0.0.1",
        allow_remote_keys_admin: bool = False,
        accounts: Optional[HinaAccountManager] = None,
    ) -> None:
        self.policy = policy or jarvis.policy
        self.jarvis = jarvis
        self.keys = keys
        self.tenants = tenants or HinaTenantHub(policy=self.policy)
        self.accounts = accounts or HinaAccountManager(DEFAULT_USERS_PATH)
        env_sec = os.environ.get("HINA_ADMIN_SECRET", "").strip()
        self.admin_secret = admin_secret if admin_secret is not None else env_sec
        self.bind_host = bind_host
        self.allow_remote_keys_admin = allow_remote_keys_admin
        self.allow_trial_keys = os.environ.get("HINA_ALLOW_TRIAL_KEYS", "1").strip() != "0"
        self._trial_lock = threading.Lock()
        self._trial_ips: Dict[str, List[float]] = {}
        self._oauth_states: Dict[str, float] = {}
        self.studio_html = self._load_studio_html()

    @staticmethod
    def _load_studio_html() -> bytes:
        if os.path.exists(STUDIO_HTML_PATH):
            with open(STUDIO_HTML_PATH, "rb") as f:
                return f.read()
        return b"<h1>H.I.N.A AI Studio</h1><p>hina_studio.html not found.</p>"


def _extract_bearer(headers: Any) -> str:
    auth = str(headers.get("Authorization", "")).strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def make_handler(ctx: HinaServerContext):
    class HinaRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover
            return

        def _send_json(self, status: int, payload: Dict[str, Any], extra_headers: Optional[Dict[str, str]] = None) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(raw)

        def _send_sse_completion(
            self,
            model_name: str,
            content: str,
            extra_headers: Optional[Dict[str, str]] = None,
        ) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.end_headers()
            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            words = content.split(" ")
            for idx, word in enumerate(words):
                piece = word if idx == len(words) - 1 else word + " "
                chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()
            end_chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            self.wfile.write(f"data: {json.dumps(end_chunk)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def _read_json(self) -> Optional[Dict[str, Any]]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return None
            if length <= 0 or length > 1_048_576:
                return {}
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
                return data if isinstance(data, dict) else None
            except Exception:
                return None

        def _is_local_admin_allowed(self) -> bool:
            if ctx.allow_remote_keys_admin:
                return True
            x_admin = str(self.headers.get("X-Admin-Key", "")).strip()
            if ctx.admin_secret and x_admin:
                return hmac.compare_digest(x_admin, ctx.admin_secret)
            token = _extract_bearer(self.headers)
            if token:
                ok, _, _ = ctx.keys.verify_key(token, required_scope="admin")
                if ok:
                    return True
            # Reject implicit localhost bypass if admin_secret is configured OR traffic came via a reverse proxy / tunnel!
            has_proxy_hdr = any(self.headers.get(h) for h in ("X-Forwarded-For", "CF-Connecting-IP", "Forwarded", "X-Real-IP"))
            is_loopback_bind = ctx.bind_host in ("127.0.0.1", "localhost", "::1")
            if not ctx.admin_secret and is_loopback_bind and not has_proxy_hdr and self.client_address[0] in ("127.0.0.1", "::1"):
                return True
            return False

        def _session_token(self) -> str:
            hdr_tok = str(self.headers.get("X-Session-Token", "")).strip()
            if hdr_tok:
                return hdr_tok
            raw_cookie = str(self.headers.get("Cookie", "")).strip()
            if raw_cookie:
                c = http.cookies.SimpleCookie()
                try:
                    c.load(raw_cookie)
                    if "hina_session" in c:
                        return c["hina_session"].value
                except Exception:
                    pass
            return ""

        def _current_user(self) -> Optional[Dict[str, Any]]:
            return ctx.accounts.get_user_by_session(self._session_token())

        def _authorize_v1(self, required_scope: str = "chat") -> Tuple[bool, Optional[Dict[str, Any]]]:
            token = _extract_bearer(self.headers)
            if not token:
                self._send_json(401, {"error": {"message": "Missing Authorization: Bearer ds-hina-... API key", "type": "auth_error"}})
                return False, None
            ok, rec, msg = ctx.keys.verify_key(token, required_scope=required_scope)
            if not ok:
                lower = msg.lower()
                status = 429 if "rate limit" in lower else (402 if "quota" in lower or "expired" in lower else 401)
                self._send_json(status, {"error": {"message": msg, "type": "auth_error"}})
                return False, None
            return True, rec

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Admin-Key")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(ctx.studio_html)))
                self.end_headers()
                self.wfile.write(ctx.studio_html)
                return

            if path == "/health":
                pro = get_shared_pro_engine()
                self._send_json(200, {
                    "status": "ok",
                    "product": "H.I.N.A AI",
                    "version": "3.2.0",
                    "vendor": "DynamicalStudios Pvt Ltd",
                    "engine": ctx.jarvis.brain.stats().get("engine", "pure_python"),
                    "pro_llm_ready": PRO_LLM_READY,
                    "pro_image_ready": PRO_IMAGE_READY,
                    "pro_status": pro.status() if pro else None,
                    "safe_mode": ctx.jarvis.safe_mode,
                    "active_api_keys": ctx.keys.active_count(),
                })
                return

            if path == "/api/plans":
                self._send_json(200, {
                    "vendor": "DynamicalStudios Pvt Ltd",
                    "allow_trial_keys": ctx.allow_trial_keys,
                    "pro_llm_ready": PRO_LLM_READY,
                    "pro_image_ready": PRO_IMAGE_READY,
                    "plans": PUBLIC_PLANS,
                })
                return

            if path.startswith("/generated/"):
                fname = path[len("/generated/"):]
                if not re.fullmatch(r"[a-zA-Z0-9_\-]+\.png", fname):
                    self._send_json(400, {"error": "Invalid image filename"})
                    return
                fpath = os.path.join(GENERATED_DIR, fname)
                if not os.path.isfile(fpath):
                    self._send_json(404, {"error": "Generated image not found"})
                    return
                with open(fpath, "rb") as imgf:
                    img_bytes = imgf.read()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(img_bytes)))
                self.send_header("Cache-Control", "public, max-age=3600")
                self.end_headers()
                self.wfile.write(img_bytes)
                return

            if path == "/api/stats":
                out = ctx.jarvis.handle("/stats", speak=False, allow_shell=False)
                out["feedback"] = ctx.jarvis.memory.data.get("feedback", {})
                out["evolved_rules"] = ctx.jarvis.memory.data.get("evolved_rules", [])
                out["safe_mode"] = ctx.jarvis.safe_mode
                out["plans"] = PLAN_PRESETS
                out["pro_llm_ready"] = PRO_LLM_READY
                out["pro_image_ready"] = PRO_IMAGE_READY
                out["enable_pro"] = ctx.jarvis.enable_pro
                self._send_json(200, out)
                return

            if path == "/api/auth/me":
                u = self._current_user()
                gid = bool(os.environ.get("GOOGLE_CLIENT_ID", "").strip() and os.environ.get("GOOGLE_CLIENT_SECRET", "").strip())
                ghid = bool(os.environ.get("GITHUB_CLIENT_ID", "").strip() and os.environ.get("GITHUB_CLIENT_SECRET", "").strip())
                self._send_json(200, {
                    "user": HinaAccountManager._public_user(u) if u else None,
                    "google_oauth_enabled": gid,
                    "github_oauth_enabled": ghid,
                    "smtp_otp_enabled": HinaAccountManager.smtp_configured(),
                    "guest_settings": default_user_settings(),
                })
                return

            if path == "/api/auth/google/start":
                cid = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
                csec = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()
                if not cid or not csec:
                    self._send_json(501, {
                        "error": "Google 1-Click OAuth is not configured yet (set GOOGLE_CLIENT_ID & GOOGLE_CLIENT_SECRET in .env). Use Gmail/Email Sign-Up right in the login modal!"
                    })
                    return
                state = secrets.token_urlsafe(16)
                ctx._oauth_states[state] = time.time()
                host_hdr = str(self.headers.get("Host") or "127.0.0.1:8787")
                proto = "https" if (self.headers.get("X-Forwarded-Proto") == "https" or ".trycloudflare.com" in host_hdr) else "http"
                redir = f"{proto}://{host_hdr}/api/auth/google/callback"
                g_url = "https://accounts.google.com/o/oauth2/v2/auth?" + urllib.parse.urlencode({
                    "client_id": cid, "redirect_uri": redir, "response_type": "code",
                    "scope": "openid email profile", "state": state, "prompt": "select_account",
                })
                self.send_response(302)
                self.send_header("Location", g_url)
                self.end_headers()
                return

            if path == "/api/auth/google/callback":
                qs = parse_qs(parsed.query)
                code = (qs.get("code") or [""])[0]
                state = (qs.get("state") or [""])[0]
                if not code or state not in ctx._oauth_states:
                    self._send_json(400, {"error": "Invalid OAuth state or code"})
                    return
                ctx._oauth_states.pop(state, None)
                cid = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
                csec = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()
                host_hdr = str(self.headers.get("Host") or "127.0.0.1:8787")
                proto = "https" if (self.headers.get("X-Forwarded-Proto") == "https" or ".trycloudflare.com" in host_hdr) else "http"
                redir = f"{proto}://{host_hdr}/api/auth/google/callback"
                token_data = urllib.parse.urlencode({
                    "code": code, "client_id": cid, "client_secret": csec,
                    "redirect_uri": redir, "grant_type": "authorization_code",
                }).encode("utf-8")
                req = urllib.request.Request("https://oauth2.googleapis.com/token", data=token_data, method="POST")
                with urllib.request.urlopen(req, timeout=10) as resp:
                    tok_json = json.loads(resp.read().decode("utf-8"))
                ureq = urllib.request.Request(
                    "https://openidconnect.googleapis.com/v1/userinfo",
                    headers={"Authorization": f"Bearer {tok_json['access_token']}"},
                )
                with urllib.request.urlopen(ureq, timeout=10) as uresp:
                    prof = json.loads(uresp.read().decode("utf-8"))
                uinfo = ctx.accounts.upsert_oauth_user(
                    email=prof["email"],
                    name=prof.get("name", ""),
                    provider="google",
                    key_factory=lambda lbl, em: ctx.keys.create_key(
                        label=f"User: {lbl}", plan="free", scopes=["chat", "image"],
                        rpm_limit=15, quota_requests=50, quota_tokens=30_000, expires_days=30, customer_email=em,
                    ),
                )
                self.send_response(302)
                self.send_header("Set-Cookie", f"hina_session={uinfo['session_token']}; Path=/; HttpOnly; SameSite=Lax")
                self.send_header("Location", "/")
                self.end_headers()
                return

            if path == "/api/auth/github/start":
                cid = os.environ.get("GITHUB_CLIENT_ID", "").strip()
                csec = os.environ.get("GITHUB_CLIENT_SECRET", "").strip()
                if not cid or not csec:
                    self._send_json(501, {"error": "GitHub OAuth requires GITHUB_CLIENT_ID & GITHUB_CLIENT_SECRET in .env."})
                    return
                state = secrets.token_urlsafe(16)
                ctx._oauth_states[state] = time.time()
                host_hdr = str(self.headers.get("Host") or "127.0.0.1:8787")
                proto = "https" if (self.headers.get("X-Forwarded-Proto") == "https" or ".trycloudflare.com" in host_hdr) else "http"
                redir = f"{proto}://{host_hdr}/api/auth/github/callback"
                gh_url = "https://github.com/login/oauth/authorize?" + urllib.parse.urlencode({
                    "client_id": cid, "redirect_uri": redir, "scope": "read:user user:email", "state": state,
                })
                self.send_response(302)
                self.send_header("Location", gh_url)
                self.end_headers()
                return

            if path == "/api/auth/github/callback":
                qs = parse_qs(parsed.query)
                code = (qs.get("code") or [""])[0]
                state = (qs.get("state") or [""])[0]
                if not code or state not in ctx._oauth_states:
                    self._send_json(400, {"error": "Invalid GitHub OAuth state or code"})
                    return
                ctx._oauth_states.pop(state, None)
                cid = os.environ.get("GITHUB_CLIENT_ID", "").strip()
                csec = os.environ.get("GITHUB_CLIENT_SECRET", "").strip()
                tok_req = urllib.request.Request(
                    "https://github.com/login/oauth/access_token",
                    data=urllib.parse.urlencode({"client_id": cid, "client_secret": csec, "code": code}).encode("utf-8"),
                    headers={"Accept": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(tok_req, timeout=10) as resp:
                    tok_json = json.loads(resp.read().decode("utf-8"))
                gh_tok = tok_json["access_token"]
                gh_hdrs = {"Authorization": f"Bearer {gh_tok}", "User-Agent": "DynamicalStudios-HINA/3.3"}
                with urllib.request.urlopen(urllib.request.Request("https://api.github.com/user", headers=gh_hdrs), timeout=10) as ur:
                    prof = json.loads(ur.read().decode("utf-8"))
                gh_email = (prof.get("email") or "").strip()
                if not gh_email:
                    try:
                        with urllib.request.urlopen(urllib.request.Request("https://api.github.com/user/emails", headers=gh_hdrs), timeout=10) as er:
                            emails = json.loads(er.read().decode("utf-8"))
                            prim = next((e["email"] for e in emails if e.get("primary")), None) or emails[0]["email"]
                            gh_email = prim
                    except Exception:
                        gh_email = f"{prof.get('login', 'github')}@users.noreply.github.com"
                uinfo = ctx.accounts.upsert_oauth_user(
                    email=gh_email,
                    name=prof.get("name") or prof.get("login") or "GitHub User",
                    provider="github",
                    key_factory=lambda lbl, em: ctx.keys.create_key(
                        label=f"GitHub: {lbl}", plan="free", scopes=["chat", "image"],
                        rpm_limit=15, quota_requests=50, quota_tokens=30_000, expires_days=30, customer_email=em,
                    ),
                )
                self.send_response(302)
                self.send_header("Set-Cookie", f"hina_session={uinfo['session_token']}; Path=/; HttpOnly; SameSite=Lax")
                self.send_header("Location", "/")
                self.end_headers()
                return

            if path.startswith("/docs/"):
                fname = path[len("/docs/"):]
                if not re.fullmatch(r"[a-zA-Z0-9_\-]+\.(?:docx|pdf|pptx|xlsx)", fname):
                    self._send_json(400, {"error": "Invalid document filename"})
                    return
                fpath = os.path.join(DOCS_DIR, fname)
                if not os.path.isfile(fpath):
                    self._send_json(404, {"error": "Document not found"})
                    return
                with open(fpath, "rb") as df:
                    d_bytes = df.read()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                self.send_header("Content-Length", str(len(d_bytes)))
                self.end_headers()
                self.wfile.write(d_bytes)
                return

            if path.startswith("/share/"):
                sid = path[len("/share/"):]
                srec = ctx.accounts.get_shared_link(sid) if re.fullmatch(r"[a-zA-Z0-9_\-]+", sid) else None
                if not srec:
                    self._send_json(404, {"error": "Shared chat link not found or revoked"})
                    return
                msgs_html = "".join(
                    f'<div style="padding:10px 14px;border-radius:12px;margin:8px 0;background:{"#262629" if m.get("role")=="user" else "#161618"};border:1px solid #2c2c30;">'
                    f'<strong style="font-size:11px;color:#8e8e93;">{"USER" if m.get("role")=="user" else "H.I.N.A"}</strong><div>{str(m.get("text","")).replace("<","&lt;")}</div></div>'
                    for m in srec.get("messages", [])
                )
                html = f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{srec["title"]} — H.I.N.A Shared Chat</title></head><body style="background:#141414;color:#f3f4f6;font-family:system-ui,sans-serif;max-width:740px;margin:32px auto;padding:0 16px;"><h2>{srec["title"]}</h2><p style="color:#8e8e93;font-size:12px;">Shared by {srec.get("owner_name","User")} · {srec.get("created_at","")}</p>{msgs_html}</body></html>'.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if path == "/api/storage":
                total_b = 0
                for dpath in (GENERATED_DIR, DOCS_DIR):
                    if os.path.isdir(dpath):
                        for fn in os.listdir(dpath):
                            fp = os.path.join(dpath, fn)
                            if os.path.isfile(fp):
                                total_b += os.path.getsize(fp)
                self._send_json(200, {"used_bytes": total_b, "used_mb": round(total_b / (1024 * 1024), 2), "limit_gb": 1.0})
                return

            if path == "/api/chats/deleted":
                u = self._current_user()
                self._send_json(200, {"deleted": ctx.accounts.list_deleted_chats(u["id"]) if u else []})
                return

            if path == "/api/chats/shared":
                u = self._current_user()
                self._send_json(200, {"shared": ctx.accounts.list_shared_links(u["id"]) if u else []})
                return

            if path == "/api/chats":
                u = self._current_user()
                if not u:
                    self._send_json(200, {"chats": []})
                    return
                qs = parse_qs(parsed.query)
                cid = (qs.get("id") or [""])[0]
                if cid:
                    chat = ctx.accounts.get_chat(u["id"], cid)
                    self._send_json(200 if chat else 404, {"chat": chat} if chat else {"error": "Chat not found"})
                else:
                    self._send_json(200, {"chats": ctx.accounts.list_chats(u["id"])})
                return

            if path == "/api/bots":
                u = self._current_user()
                self._send_json(200, {"bots": list(u.get("bots", [])) if u else []})
                return

            if path == "/api/projects":
                u = self._current_user()
                self._send_json(200, {"projects": list(u.get("projects", [])) if u else []})
                return

            if path == "/api/settings":
                u = self._current_user()
                self._send_json(200, {"settings": u.get("settings", default_user_settings()) if u else default_user_settings()})
                return

            if path == "/api/library":
                u = self._current_user()
                if u:
                    self._send_json(200, {"items": list(u.get("library", []))})
                    return
                items = []
                if os.path.isdir(GENERATED_DIR):
                    for fn in sorted(os.listdir(GENERATED_DIR), reverse=True)[:24]:
                        if fn.endswith(".png"):
                            items.append({"id": fn, "url": f"/generated/{fn}", "prompt": "Generated Studio Image"})
                self._send_json(200, {"items": items})
                return

            if path == "/api/keys":
                if not self._is_local_admin_allowed():
                    self._send_json(403, {"error": "Admin secret (X-Admin-Key) or admin API key required"})
                    return
                self._send_json(200, {"plans": PLAN_PRESETS, "keys": ctx.keys.list_keys()})
                return

            if path == "/api/policy":
                if not self._is_local_admin_allowed():
                    self._send_json(403, {"error": "Admin secret (X-Admin-Key) or admin API key required"})
                    return
                self._send_json(200, ctx.policy.get_snapshot())
                return

            if path == "/v1/models":
                ok, _ = self._authorize_v1("chat")
                if not ok:
                    return
                now_ts = int(time.time())
                models_list = [
                    {
                        "id": "hina-v3",
                        "object": "model",
                        "created": now_ts,
                        "owned_by": "dynamicalstudios-pvt-ltd",
                        "stats": ctx.jarvis.brain.stats(),
                    }
                ]
                if PRO_LLM_READY:
                    models_list.append({
                        "id": "hina-pro",
                        "object": "model",
                        "created": now_ts,
                        "owned_by": "dynamicalstudios-pvt-ltd",
                        "capabilities": ["complex-coding", "agentic-tools", "image-generation"],
                    })
                if PRO_IMAGE_READY:
                    models_list.append({
                        "id": "hina-image",
                        "object": "model",
                        "created": now_ts,
                        "owned_by": "dynamicalstudios-pvt-ltd",
                        "capabilities": ["text-to-image"],
                    })
                self._send_json(200, {"object": "list", "data": models_list})
                return

            self._send_json(404, {"error": f"Unknown GET endpoint: {path}"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            body = self._read_json()
            if body is None:
                self._send_json(400, {"error": "Invalid JSON body"})
                return

            if path == "/api/auth/signup":
                email = str(body.get("email", "")).strip()
                password = str(body.get("password", ""))
                name = str(body.get("name", "")).strip()
                key_info = None
                if email:
                    key_info = ctx.keys.create_key(
                        label=f"User: {name or email.split('@')[0]}",
                        plan="free",
                        scopes=["chat", "image"],
                        rpm_limit=15,
                        quota_requests=50,
                        quota_tokens=30_000,
                        expires_days=30,
                        customer_email=email,
                    )
                ok, res = ctx.accounts.signup(email=email, password=password, name=name, provider="email", api_key_info=key_info)
                if not ok:
                    if key_info:
                        ctx.keys.revoke_key(key_info["id"])
                    self._send_json(400, res)
                    return
                self._send_json(201, res, extra_headers={"Set-Cookie": f"hina_session={res['session_token']}; Path=/; HttpOnly; SameSite=Lax"})
                return

            if path == "/api/auth/login":
                ok, res = ctx.accounts.login(email=str(body.get("email", "")), password=str(body.get("password", "")))
                if not ok:
                    self._send_json(401, res)
                    return
                self._send_json(200, res, extra_headers={"Set-Cookie": f"hina_session={res['session_token']}; Path=/; HttpOnly; SameSite=Lax"})
                return

            if path == "/api/auth/logout":
                ctx.accounts.logout(self._session_token())
                self._send_json(200, {"logged_out": True}, extra_headers={"Set-Cookie": "hina_session=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax"})
                return

            if path == "/api/auth/apikey":
                raw_k = str(body.get("api_key", "")).strip()
                ok, rec, msg = ctx.keys.verify_key(raw_k, required_scope="chat", consume=False)
                if not ok or rec is None:
                    self._send_json(401, {"error": msg})
                    return
                uinfo = ctx.accounts.upsert_apikey_user(rec)
                self._send_json(200, uinfo, extra_headers={"Set-Cookie": f"hina_session={uinfo['session_token']}; Path=/; HttpOnly; SameSite=Lax"})
                return

            if path == "/api/auth/otp/request":
                ok, msg = ctx.accounts.send_otp(str(body.get("email", "")))
                self._send_json(200 if ok else 400, {"sent": ok, "message": msg} if ok else {"error": msg})
                return

            if path == "/api/auth/otp/verify":
                ok, res = ctx.accounts.verify_otp(
                    email=str(body.get("email", "")),
                    code=str(body.get("code", "")),
                    key_factory=lambda lbl, em: ctx.keys.create_key(
                        label=f"User: {lbl}", plan="free", scopes=["chat", "image"],
                        rpm_limit=15, quota_requests=50, quota_tokens=30_000, expires_days=30, customer_email=em,
                    ),
                )
                if not ok:
                    self._send_json(400, res)
                    return
                self._send_json(200, res, extra_headers={"Set-Cookie": f"hina_session={res['session_token']}; Path=/; HttpOnly; SameSite=Lax"})
                return

            if path == "/api/settings":
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Sign in to save personal settings across devices."})
                    return
                updated = ctx.accounts.update_settings(u["id"], body)
                tj = ctx.tenants.get_tenant(u["tenant_id"])
                cust = updated["settings"].get("customize", {})
                beh = updated["settings"].get("behavior", {})
                if cust.get("nickname"):
                    tj.memory.data.setdefault("preferences", {})["address_user_as"] = cust["nickname"]
                pers_map = {"Warm & Witty": "warm_witty", "Formal": "formal", "Playful": "playful", "Assistant": "warm_witty"}
                if beh.get("personality") in pers_map:
                    tj.memory.data.setdefault("preferences", {})["tone"] = pers_map[beh["personality"]]
                tj.memory.save()
                self._send_json(200, {"user": updated, "settings": updated["settings"]})
                return

            if path == "/api/bots":
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Sign in to create custom bots."})
                    return
                bots = ctx.accounts.manage_collection(u["id"], "bots", "create", body)
                self._send_json(201, {"bots": bots})
                return

            if path == "/api/projects":
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Sign in to create projects."})
                    return
                projects = ctx.accounts.manage_collection(u["id"], "projects", "create", body)
                self._send_json(201, {"projects": projects})
                return

            if path == "/api/chat":
                prompt = str(body.get("prompt", "")).strip()
                if not prompt:
                    self._send_json(400, {"error": "Missing prompt"})
                    return
                req_model = str(body.get("model", "")).strip() or None
                is_private = bool(body.get("private", False))
                chat_id = str(body.get("chat_id", "")).strip() or None
                bot_id = str(body.get("bot_id", "")).strip() or None
                project_id = str(body.get("project_id", "")).strip() or None

                u = self._current_user()
                runner = ctx.tenants.get_tenant(u["tenant_id"]) if u else ctx.jarvis
                hist = None
                effective_prompt = prompt
                if u:
                    # Apply custom bot / project context when active
                    extra_ctx: List[str] = []
                    if bot_id:
                        for b in u.get("bots", []):
                            if b["id"] == bot_id and b.get("system_prompt"):
                                extra_ctx.append(f"[Bot '{b['name']}': {b['system_prompt']}]")
                    if project_id:
                        for p in u.get("projects", []):
                            if p["id"] == project_id and (p.get("description") or p.get("system_prompt")):
                                extra_ctx.append(f"[Project '{p['name']}': {p.get('system_prompt') or p.get('description')}]")
                    cust_inst = (u.get("settings", {}).get("customize", {}).get("custom_instructions") or "").strip()
                    if cust_inst:
                        extra_ctx.append(f"[User Instructions: {cust_inst}]")
                    wants_pro_ctx = runner.enable_pro or ((req_model or "").lower() in ("hina-pro", "hina-coder", "hina-agent"))
                    if extra_ctx and wants_pro_ctx and not prompt.startswith("/"):
                        effective_prompt = "\n".join(extra_ctx) + "\nUser request: " + prompt
                    if chat_id and not is_private:
                        existing_chat = ctx.accounts.get_chat(u["id"], chat_id)
                        if existing_chat:
                            hist = [{"role": "user" if m["role"] == "user" else "assistant", "content": m["text"]} for m in existing_chat.get("messages", [])[-6:]]

                res = runner.handle(effective_prompt, speak=False, allow_shell=False, conversation_history=hist, requested_model=req_model)
                res["private"] = is_private
                if u and not is_private and u.get("settings", {}).get("data_controls", {}).get("personalize_history", True):
                    saved_chat = ctx.accounts.add_chat_message(
                        u["id"], chat_id, prompt, res["reply"], meta=res, project_id=project_id, bot_id=bot_id
                    )
                    res["chat_id"] = saved_chat["id"]
                    res["chat_title"] = saved_chat["title"]
                self._send_json(200, res)
                return

            if path == "/api/evolve":
                res = ctx.jarvis.handle("/evolve", speak=False, allow_shell=False)
                self._send_json(200, res)
                return

            if path == "/api/feedback":
                kind = str(body.get("kind", "positive")).strip().lower()
                rule = str(body.get("rule", "")).strip()
                cmd = f"/correct {rule}" if (kind == "correction" and rule) else "/good"
                res = ctx.jarvis.handle(cmd, speak=False, allow_shell=False)
                self._send_json(200, res)
                return

            if path == "/api/preferences":
                prefs = ctx.jarvis.memory.data.setdefault("preferences", {})
                profile = ctx.jarvis.memory.data.setdefault("user_profile", {})
                if "address_user_as" in body and str(body["address_user_as"]).strip():
                    name = str(body["address_user_as"]).strip()[:32]
                    prefs["address_user_as"] = name
                    profile["name"] = name
                if body.get("verbosity") in ("concise", "balanced", "detailed"):
                    prefs["verbosity"] = body["verbosity"]
                if body.get("tone") in ("warm_witty", "formal", "playful"):
                    prefs["tone"] = body["tone"]
                ctx.jarvis.memory.save()
                ctx.jarvis.brain.evolve_step(
                    f"<USER> Update preferences: verbosity={prefs.get('verbosity')}, tone={prefs.get('tone')}, name={prefs.get('address_user_as')} <HINA> Preferences updated.",
                    epochs=4,
                    lr=0.012,
                )
                ctx.jarvis.brain.save_checkpoint(ctx.jarvis.ckpt_path)
                self._send_json(200, {
                    "backend": "api:preferences",
                    "reply": f"Updated preferences (name={prefs.get('address_user_as')}, verbosity={prefs.get('verbosity')}, tone={prefs.get('tone')}).",
                    "preferences": dict(prefs),
                    "evolved": ["preferences_updated"],
                })
                return

            if path == "/api/keys":
                if not self._is_local_admin_allowed():
                    self._send_json(403, {"error": "Admin API key or localhost required"})
                    return
                label = str(body.get("label", "Company Client"))
                plan = str(body.get("plan", "pro"))
                email = str(body.get("customer_email", ""))
                rpm = int(body["rpm_limit"]) if body.get("rpm_limit") is not None else None
                q_req = int(body["quota_requests"]) if body.get("quota_requests") is not None else None
                q_tok = int(body["quota_tokens"]) if body.get("quota_tokens") is not None else None
                days = int(body["expires_days"]) if body.get("expires_days") is not None else None
                scopes = body.get("scopes") if isinstance(body.get("scopes"), list) else None
                created = ctx.keys.create_key(
                    label=label,
                    plan=plan,
                    scopes=scopes,
                    rpm_limit=rpm,
                    quota_requests=q_req,
                    quota_tokens=q_tok,
                    expires_days=days,
                    customer_email=email,
                )
                self._send_json(201, created)
                return

            if path == "/api/auth/password":
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Sign in required"})
                    return
                ok, msg = ctx.accounts.change_password(u["id"], str(body.get("old_password", "")), str(body.get("new_password", "")))
                self._send_json(200 if ok else 400, {"updated": ok, "message": msg} if ok else {"error": msg})
                return

            if path == "/api/docs/create":
                fmt = str(body.get("format", "docx")).strip().lower()
                title = str(body.get("title", "H.I.N.A Document")).strip()
                content = str(body.get("content", "")).strip()
                try:
                    info = create_document(fmt=fmt, title=title, content=content)
                    self._send_json(201, info)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if path == "/api/chats/restore":
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Sign in required"})
                    return
                cid = str(body.get("id", "")).strip()
                ok = ctx.accounts.restore_chat(u["id"], cid)
                self._send_json(200 if ok else 404, {"restored": ok, "chats": ctx.accounts.list_chats(u["id"])})
                return

            if path == "/api/chats/share":
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Sign in required"})
                    return
                ok, info = ctx.accounts.create_shared_link(u["id"], str(body.get("id", "")).strip())
                self._send_json(201 if ok else 400, info)
                return

            if path == "/api/keys/trial":
                if not ctx.allow_trial_keys:
                    self._send_json(403, {"error": "Self-serve trial keys are disabled on this host."})
                    return
                client_ip = str(self.headers.get("X-Forwarded-For") or self.client_address[0]).split(",")[0].strip()
                now_t = time.time()
                with ctx._trial_lock:
                    hist_t = [ts for ts in ctx._trial_ips.get(client_ip, []) if now_t - ts < 3600]
                    if len(hist_t) >= 3:
                        self._send_json(429, {"error": "Trial key limit reached for this hour. Contact DynamicalStudios for Starter/Pro plans."})
                        return
                    hist_t.append(now_t)
                    ctx._trial_ips[client_ip] = hist_t
                label = str(body.get("label", "GitHub Tester")).strip()[:48] or "GitHub Tester"
                email = str(body.get("customer_email", "")).strip()[:80]
                created = ctx.keys.create_key(
                    label=f"Trial: {label}",
                    plan="free",
                    scopes=["chat", "image"],
                    rpm_limit=10,
                    quota_requests=25,
                    quota_tokens=20_000,
                    expires_days=7,
                    customer_email=email,
                )
                self._send_json(201, created)
                return

            if path == "/api/keys/topup":
                if not self._is_local_admin_allowed():
                    self._send_json(403, {"error": "Admin secret (X-Admin-Key) or admin API key required"})
                    return
                updated = ctx.keys.topup_key(
                    key_id_or_prefix=str(body.get("id", "")),
                    extra_requests=int(body.get("extra_requests", 0)),
                    extra_tokens=int(body.get("extra_tokens", 0)),
                    extend_days=int(body.get("extend_days", 0)),
                )
                self._send_json(200 if updated else 404, {"updated": updated})
                return

            if path == "/api/policy":
                if not self._is_local_admin_allowed():
                    self._send_json(403, {"error": "Admin secret (X-Admin-Key) or admin API key required"})
                    return
                if "add_rule" in body and str(body["add_rule"]).strip():
                    ctx.policy.add_rule(str(body["add_rule"]))
                    self._send_json(200, ctx.policy.get_snapshot())
                    return
                updated_pol = ctx.policy.update(body)
                self._send_json(200, updated_pol)
                return

            if path == "/v1/chat/completions":
                ok, key_rec = self._authorize_v1("chat")
                if not ok:
                    return
                messages = body.get("messages")
                if not isinstance(messages, list) or not messages:
                    self._send_json(400, {"error": {"message": "Missing non-empty 'messages' list", "type": "invalid_request_error"}})
                    return

                tenant_id = (key_rec or {}).get("tenant_id") or (key_rec or {}).get("id") or "default"
                tenant_jarvis = ctx.tenants.get_tenant(tenant_id)

                # Apply optional system persona note or user prompt cleanly inside tenant workspace
                user_msgs = [str(m.get("content", "")) for m in messages if isinstance(m, dict) and m.get("role") == "user"]
                prompt_text = user_msgs[-1].strip() if user_msgs else str(messages[-1].get("content", "")).strip()
                if not prompt_text:
                    self._send_json(400, {"error": {"message": "Empty user prompt", "type": "invalid_request_error"}})
                    return

                model_name = str(body.get("model", "hina-v3"))
                res = tenant_jarvis.handle(
                    prompt_text,
                    speak=False,
                    allow_shell=False,
                    conversation_history=messages[:-1],
                    requested_model=model_name,
                )
                prompt_toks = max(1, len(prompt_text.split()))
                comp_toks = max(1, len(res["reply"].split()))
                total_toks = prompt_toks + comp_toks
                if key_rec:
                    ctx.keys.record_usage(key_rec["id"], tokens_used=total_toks)

                meter_headers = {
                    "X-HINA-Plan": str((key_rec or {}).get("plan", "pro")),
                    "X-HINA-Tenant": str(tenant_id),
                    "X-HINA-Requests-Used": str((key_rec or {}).get("requests", 0)),
                    "X-HINA-Quota-Requests": str((key_rec or {}).get("quota_requests", 0)),
                }

                if bool(body.get("stream", False)):
                    self._send_sse_completion(model_name=model_name, content=res["reply"], extra_headers=meter_headers)
                    return

                self._send_json(
                    200,
                    {
                        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": res["reply"]},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": prompt_toks,
                            "completion_tokens": comp_toks,
                            "total_tokens": total_toks,
                        },
                        "images": res.get("images", []),
                        "hina_telemetry": {
                            "backend": res["backend"],
                            "evolved": res["evolved"],
                            "tool_trace": res.get("tool_trace", []),
                            "tenant_id": tenant_id,
                            "key_id": key_rec["id"] if key_rec else None,
                        },
                    },
                    extra_headers=meter_headers,
                )
                return

            if path == "/v1/images/generations":
                ok, key_rec = self._authorize_v1("chat")
                if not ok:
                    return
                img_prompt = str(body.get("prompt", "")).strip()
                if not img_prompt:
                    self._send_json(400, {"error": {"message": "Missing non-empty 'prompt'", "type": "invalid_request_error"}})
                    return
                blocked_kw = ctx.policy.check_blocked(img_prompt)
                if blocked_kw:
                    self._send_json(400, {"error": {"message": f"Declined by {ctx.policy.data.get('company_name', 'company')} policy rule.", "type": "policy_error"}})
                    return
                pro = get_shared_pro_engine()
                if pro is None or not PRO_IMAGE_READY:
                    self._send_json(503, {"error": {"message": "Local image diffusion engine (diffusers) is not installed on this server.", "type": "service_unavailable"}})
                    return

                size_str = str(body.get("size", "512x512")).lower()
                width, height = 512, 512
                if "x" in size_str:
                    try:
                        w_s, h_s = size_str.split("x", 1)
                        width, height = int(w_s), int(h_s)
                    except Exception:
                        pass
                info = pro.generate_image(
                    prompt=img_prompt,
                    negative_prompt=str(body.get("negative_prompt", "blurry, low quality, distorted, watermark")),
                    steps=int(body.get("steps", 20)),
                    guidance_scale=float(body.get("guidance_scale", 7.0)),
                    width=width,
                    height=height,
                    seed=int(body["seed"]) if body.get("seed") is not None else None,
                )
                if key_rec:
                    ctx.keys.record_usage(key_rec["id"], tokens_used=250)
                item: Dict[str, Any] = {"url": info["url"], "revised_prompt": info["prompt"]}
                if str(body.get("response_format", "url")).lower() == "b64_json":
                    with open(info["path"], "rb") as f_img:
                        item["b64_json"] = base64.b64encode(f_img.read()).decode("ascii")
                self._send_json(200, {
                    "created": int(time.time()),
                    "data": [item],
                    "hina_telemetry": {
                        "model": info["model"],
                        "elapsed_sec": info["elapsed_sec"],
                        "size": f"{info['width']}x{info['height']}",
                        "key_id": key_rec["id"] if key_rec else None,
                    },
                })
                return

            self._send_json(404, {"error": f"Unknown POST endpoint: {path}"})

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path == "/api/chats/shared":
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Authentication required"})
                    return
                sid = (qs.get("id") or [""])[0]
                ok = ctx.accounts.revoke_shared_link(u["id"], sid)
                self._send_json(200 if ok else 404, {"revoked": ok, "shared": ctx.accounts.list_shared_links(u["id"])})
                return

            if parsed.path in ("/api/chats", "/api/bots", "/api/projects"):
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Authentication required"})
                    return
                tid = (qs.get("id") or [""])[0]
                if parsed.path == "/api/chats":
                    ok = ctx.accounts.delete_chat(u["id"], tid)
                    self._send_json(200 if ok else 404, {"deleted": ok, "chats": ctx.accounts.list_chats(u["id"])})
                elif parsed.path == "/api/bots":
                    bots = ctx.accounts.manage_collection(u["id"], "bots", "delete", {"id": tid})
                    self._send_json(200, {"bots": bots})
                else:
                    projs = ctx.accounts.manage_collection(u["id"], "projects", "delete", {"id": tid})
                    self._send_json(200, {"projects": projs})
                return
            if parsed.path == "/api/policy":
                if not self._is_local_admin_allowed():
                    self._send_json(403, {"error": "Admin secret (X-Admin-Key) or admin API key required"})
                    return
                rule_idx = (qs.get("index") or [""])[0]
                ok = ctx.policy.remove_rule(int(rule_idx)) if rule_idx.isdigit() else False
                self._send_json(200 if ok else 404, {"removed": ok, "policy": ctx.policy.get_snapshot()})
                return
            if parsed.path != "/api/keys":
                self._send_json(404, {"error": f"Unknown DELETE endpoint: {parsed.path}"})
                return
            if not self._is_local_admin_allowed():
                self._send_json(403, {"error": "Admin secret (X-Admin-Key) or admin API key required"})
                return
            target = (qs.get("id") or [""])[0]
            ok = ctx.keys.revoke_key(target)
            self._send_json(200 if ok else 404, {"revoked": ok, "id": target})

    return HinaRequestHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8787,
    jarvis: Optional[HinaJarvis] = None,
    keys: Optional[HinaKeyManager] = None,
    tenants: Optional[HinaTenantHub] = None,
    policy: Optional[HinaPolicyEngine] = None,
    admin_secret: Optional[str] = None,
    accounts: Optional[HinaAccountManager] = None,
) -> Tuple[ThreadingHTTPServer, HinaServerContext]:
    """Create configured HTTP server instance cleanly for production or automated tests."""
    pol = policy or (jarvis.policy if jarvis else HinaPolicyEngine())
    j = jarvis or HinaJarvis(enable_voice=False, safe_mode=True, start_daemon=False, policy=pol)
    k = keys or HinaKeyManager(DEFAULT_KEYS_PATH)
    t = tenants or HinaTenantHub(policy=pol)
    acc = accounts or HinaAccountManager(DEFAULT_USERS_PATH)
    ctx = HinaServerContext(jarvis=j, keys=k, tenants=t, policy=pol, admin_secret=admin_secret, bind_host=host, accounts=acc)
    srv = ThreadingHTTPServer((host, port), make_handler(ctx))
    return srv, ctx


def main() -> None:
    parser = argparse.ArgumentParser(description="H.I.N.A v3.1 — Web Studio & Commercial Self-Hosted API Server")
    parser.add_argument("--host", type=str, default=os.environ.get("HINA_HOST", "127.0.0.1"), help="Bind host (use 0.0.0.0 for online/Docker)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("HINA_PORT", "8787")), help="Bind port (default 8787)")
    parser.add_argument("--admin-secret", type=str, default=os.environ.get("HINA_ADMIN_SECRET", ""), help="Admin secret required for /api/keys and /api/policy")
    parser.add_argument("--allow-shell", action="store_true", help="Allow desktop shell tasks locally")
    args = parser.parse_args()

    admin_sec = args.admin_secret.strip()
    if args.host not in ("127.0.0.1", "localhost", "::1") and not admin_sec:
        admin_sec = secrets.token_urlsafe(24)
        print(f"[SECURITY] Public bind detected! Generated Admin Secret (X-Admin-Key): {admin_sec}")

    keys = HinaKeyManager(DEFAULT_KEYS_PATH)
    if keys.active_count() == 0:
        first = keys.create_key(label="Default Company Admin Key", plan="enterprise", scopes=["chat", "evolve", "admin"])
        print(f"[DynamicalStudios H.I.N.A] Generated initial API key (save this now): {first['api_key']}")

    pol = HinaPolicyEngine()
    pro_on = PRO_LLM_READY and os.environ.get("HINA_PRO_ENGINE", "") != "0"
    jarvis = HinaJarvis(enable_voice=False, safe_mode=not args.allow_shell, start_daemon=args.allow_shell, policy=pol, enable_pro=pro_on)
    tenants = HinaTenantHub(policy=pol, enable_pro=pro_on)
    srv, _ = create_server(host=args.host, port=args.port, jarvis=jarvis, keys=keys, tenants=tenants, policy=pol, admin_secret=admin_sec)
    print(f"H.I.N.A AI Studio running at http://{args.host}:{args.port}/ (OpenAI endpoint: http://{args.host}:{args.port}/v1/chat/completions)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down H.I.N.A AI Server...")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
