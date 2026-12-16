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
import hashlib
import hmac
import http.cookies
import json
import os
import re
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from hina_agents import BUILTIN_AGENTS, HinaAgentOrchestrator
from hina_auth import DEFAULT_USERS_PATH, HinaAccountManager, default_user_settings
from hina_browser import HinaBrowserController
from hina_docs import DOCS_DIR, create_document, read_document
from hina_gateways import DEFAULT_GATEWAYS_PATH, HinaAutomationScheduler, HinaGatewayRegistry
from hina_hermes import DEFAULT_HERMES_DIR, HinaHermesMemory, HinaSessionFTS, HinaSkillStore, HinaTodoBoard
from hina_jarvis import (
    HinaJarvis,
    HinaTenantHub,
    PRO_IMAGE_READY,
    PRO_LLM_READY,
    _live_web_lookup,
    get_shared_pro_engine,
    remote_generate_image,
    remote_image_configured,
    remote_llm_configured,
)
from hina_keys import DEFAULT_KEYS_PATH, HinaKeyManager, PLAN_PRESETS
from hina_mcp import DEFAULT_MCP_PATH, HinaMcpRegistry
from hina_oauth import (
    build_github_pkce_url,
    build_google_pkce_url,
    build_microsoft_pkce_url,
    exchange_oauth_code,
    generate_pkce_pair,
    load_dpapi_oauth_token,
    save_dpapi_oauth_token,
)
from hina_plugins import PLUGIN_CATALOG, resolve_personal_skill_prompt, run_plugin_action
from hina_policy import HinaPolicyEngine
from hina_providers import (
    PROVIDER_META,
    list_models_for_client,
    load_custom_models,
    register_custom_model,
    remove_custom_model,
)
from hina_scheduler import DEFAULT_CRON_PATH, HinaCronScheduler
from hina_scraper import HinaScraperStore
from hina_tts import is_neural_tts_ready, synthesize_anime_wav, warm_neural_tts
from hina_voice_calls import HinaVoiceCallStore
from hina_enterprise import TenantMeteringService

try:
    from hina_pro_engine import GENERATED_DIR
except Exception:  # pragma: no cover
    GENERATED_DIR = os.path.join(os.environ.get("HINA_DATA_DIR", "").strip() or os.path.dirname(os.path.abspath(__file__)), "generated_images")

PUBLIC_PLANS = [
    {"id": "free", "name": "Free Studio", "price": "$0 / mo", "amount_cents": 0, "rpm_limit": 20, "quota_requests": 50, "features": ["Local GPU + Free Router", "BYOK (Your Own API Key)", "Isolated Memory"]},
    {"id": "starter", "name": "Plus", "price": "$20 / mo", "amount_cents": 2000, "rpm_limit": 60, "quota_requests": 5000, "features": ["Browser + Coder Workspace", "Agent Blueprints", "Pay-As-You-Go Credits or BYOK"]},
    {"id": "pro", "name": "Pro", "price": "$100 / mo", "amount_cents": 10000, "rpm_limit": 240, "quota_requests": 50000, "features": ["Priority GPU + Neural Voice", "Multi-Agent + Cron + Gateways", "Pay-As-You-Go Credits ($10+ Top-Ups)"]},
    {"id": "enterprise", "name": "Ultra / Enterprise", "price": "$200 / mo", "amount_cents": 20000, "rpm_limit": 1000, "quota_requests": 0, "features": ["Postgres + Redis Isolation", "Custom QLoRA Weights", "Dedicated SLA & Private Deployment"]},
]


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_local_dotenv() -> None:
    env_path = os.path.join(BASE_DIR, ".env")
    if not os.path.isfile(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as ef:
            for raw_line in ef:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and v and not os.environ.get(k, "").strip():
                    os.environ[k] = v
    except Exception:
        pass


_load_local_dotenv()
STUDIO_HTML_PATH = os.path.join(BASE_DIR, "hina_studio.html")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")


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
        self.agents = HinaAgentOrchestrator()
        self.mcp_registry = HinaMcpRegistry(DEFAULT_MCP_PATH, allow_stdio=False, allow_local_urls=False)
        self.browser_ctrl = HinaBrowserController(allow_local_urls=False)
        self.scheduler = HinaCronScheduler(DEFAULT_CRON_PATH, runner_fn=self._run_cron_job, start_daemon=False)
        self.hermes_root = DEFAULT_HERMES_DIR
        self._hermes_cache: Dict[str, HinaHermesMemory] = {}
        self.session_fts = HinaSessionFTS(os.path.join(self.hermes_root, "hina_sessions.db"))
        self.skill_store = HinaSkillStore(os.path.join(self.hermes_root, "skills"), seed_starters=True)
        self.todo_board = HinaTodoBoard()
        self.gateways = HinaGatewayRegistry(DEFAULT_GATEWAYS_PATH)
        self.automations = HinaAutomationScheduler(os.path.join(self.hermes_root, "hina_automations.json"))
        self.automations.start(lambda job: str(self.jarvis.handle(job["prompt"], speak=False, allow_shell=False).get("reply") or ""))
        env_sec = os.environ.get("HINA_ADMIN_SECRET", "").strip()
        self.admin_secret = admin_secret if admin_secret is not None else env_sec
        self.bind_host = bind_host
        self.allow_remote_keys_admin = allow_remote_keys_admin
        self.allow_trial_keys = os.environ.get("HINA_ALLOW_TRIAL_KEYS", "1").strip() != "0"
        self._trial_lock = threading.Lock()
        self._trial_ips: Dict[str, List[float]] = {}
        self._auth_lock = threading.Lock()
        self._auth_ips: Dict[str, List[float]] = {}
        self._tts_lock = threading.Lock()
        self._tts_ips: Dict[str, List[float]] = {}
        self.tts_rate_limit = int(os.environ.get("HINA_TTS_RATE_LIMIT", "40") or "40")
        self._guest_lock = threading.Lock()
        self._guest_ips: Dict[str, List[float]] = {}
        self.guest_daily_limit = int(os.environ.get("HINA_GUEST_DAILY_LIMIT", "25") or "25")
        self._oauth_states: Dict[str, Any] = {}
        self.oauth_vault_dir = os.path.join(self.hermes_root, "oauth_vault")
        self.scraper_store = HinaScraperStore(os.path.join(self.hermes_root, "hina_scraper.db"))
        self.enterprise = TenantMeteringService(os.path.join(self.hermes_root, "hina_enterprise.db"))
        self.voice_calls = HinaVoiceCallStore(os.path.join(self.hermes_root, "hina_voice_calls.db"))
        self.studio_html = self._load_studio_html()

    def get_hermes_mem(self, owner_id: str = "local") -> HinaHermesMemory:
        clean_id = re.sub(r"[^a-zA-Z0-9_\-]", "", owner_id or "") or "local"
        if clean_id not in self._hermes_cache:
            mdir = os.path.join(self.hermes_root, "users", clean_id)
            self._hermes_cache[clean_id] = HinaHermesMemory(mdir)
        return self._hermes_cache[clean_id]

    def _run_cron_job(self, job: Dict[str, Any]) -> str:
        owner_id = str(job.get("owner_id") or "local")
        runner = self.jarvis
        u = None
        if owner_id != "local":
            u = self.accounts.get_user_by_id(owner_id) if hasattr(self.accounts, "get_user_by_id") else self.accounts.users.get(owner_id)
            if u and u.get("tenant_id"):
                runner = self.tenants.get_tenant(u["tenant_id"])
        res = runner.handle(
            str(job.get("prompt", "")),
            speak=False,
            allow_shell=False,
            user_record=u,
            mcp_registry=self.mcp_registry,
            scheduler=self.scheduler,
            browser_ctrl=self.browser_ctrl,
        )
        return str(res.get("reply", ""))

    def check_auth_rate(self, client_ip: str, limit: int = 25, window_sec: float = 300.0) -> bool:
        now_t = time.time()
        with self._auth_lock:
            hist = [ts for ts in self._auth_ips.get(client_ip, []) if now_t - ts < window_sec]
            if len(hist) >= limit:
                self._auth_ips[client_ip] = hist
                return False
            hist.append(now_t)
            self._auth_ips[client_ip] = hist
            return True

    def check_tts_rate(self, client_ip: str, limit: Optional[int] = None, window_sec: float = 300.0) -> bool:
        eff_limit = self.tts_rate_limit if limit is None else limit
        if eff_limit <= 0:
            return True
        now_t = time.time()
        with self._tts_lock:
            hist = [ts for ts in self._tts_ips.get(client_ip, []) if now_t - ts < window_sec]
            if len(hist) >= eff_limit:
                self._tts_ips[client_ip] = hist
                return False
            hist.append(now_t)
            self._tts_ips[client_ip] = hist
            return True

    def check_guest_quota(self, client_ip: str, consume: bool = True) -> Tuple[bool, int, int]:
        limit = self.guest_daily_limit
        if limit <= 0:
            return True, 999999, 0
        now_t = time.time()
        with self._guest_lock:
            hist = [ts for ts in self._guest_ips.get(client_ip, []) if now_t - ts < 86400.0]
            if consume and len(hist) >= limit:
                self._guest_ips[client_ip] = hist
                return False, 0, limit
            if consume:
                hist.append(now_t)
            self._guest_ips[client_ip] = hist
            return True, max(0, limit - len(hist)), limit

    def user_key_factory(self, label: str, email: str, plan: str = "free", prefix_tag: str = "User") -> Dict[str, Any]:
        preset = PLAN_PRESETS.get(plan, PLAN_PRESETS["free"])
        return self.keys.create_key(
            label=f"{prefix_tag}: {label}",
            plan=plan,
            scopes=["chat", "image"],
            rpm_limit=preset["rpm_limit"],
            quota_requests=preset["quota_requests"],
            quota_tokens=preset["quota_tokens"],
            expires_days=preset["days_valid"],
            customer_email=email,
            auto_reset_days=preset.get("auto_reset_days", 0),
        )

    def upgrade_user_account(self, user_id: str, plan: str) -> Optional[Dict[str, Any]]:
        clean_plan = (plan or "pro").strip().lower()
        if clean_plan not in PLAN_PRESETS:
            return None
        u_pub = self.accounts.update_user_plan(user_id, clean_plan)
        if not u_pub:
            return None
        kid = u_pub.get("api_key_id", "")
        upgraded_key = self.keys.upgrade_key_plan(kid, clean_plan) if kid else None
        created_key = None
        if upgraded_key is None:
            created_key = self.user_key_factory(u_pub.get("name", "User"), u_pub.get("email", ""), plan=clean_plan)
            u_pub = self.accounts.update_user_plan(user_id, clean_plan, api_key_info=created_key) or u_pub
        return {"user": u_pub, "key": created_key or upgraded_key}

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
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-Session-Token, X-Admin-Key, X-Provider-Key")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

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

        def _client_ip(self) -> str:
            return str(self.headers.get("X-Forwarded-For") or self.headers.get("CF-Connecting-IP") or self.client_address[0]).split(",")[0].strip()

        def _is_https_request(self) -> bool:
            host_hdr = str(self.headers.get("Host") or "")
            return (
                self.headers.get("X-Forwarded-Proto") == "https"
                or ".trycloudflare.com" in host_hdr
                or os.environ.get("HINA_PUBLIC_HTTPS", "").strip() == "1"
            )

        def _base_origin(self) -> str:
            pub = os.environ.get("HINA_PUBLIC_URL", "").strip().rstrip("/")
            if pub:
                return pub
            host_hdr = str(self.headers.get("Host") or f"{ctx.bind_host}:8787")
            proto = "https" if self._is_https_request() else "http"
            return f"{proto}://{host_hdr}"

        def _session_cookie_header(self, token: str, max_age: int = 30 * 86400) -> str:
            sec = "; Secure" if self._is_https_request() else ""
            return f"hina_session={token}; Path=/; Max-Age={max_age}; HttpOnly; SameSite=Lax{sec}"

        def _send_html(self, status: int, html_body: str) -> None:
            raw = html_body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

        def _integrations_status(self, origin: str = "") -> Dict[str, Any]:
            base = origin or self._base_origin()
            return {
                "google_oauth": bool(os.environ.get("GOOGLE_CLIENT_ID", "").strip()),
                "github_oauth": bool(os.environ.get("GITHUB_CLIENT_ID", "").strip() and os.environ.get("GITHUB_CLIENT_SECRET", "").strip()),
                "microsoft_oauth": bool(os.environ.get("MICROSOFT_CLIENT_ID", "").strip()),
                "oauth_pkce": True,
                "smtp_otp": HinaAccountManager.smtp_configured(),
                "stripe": bool(os.environ.get("STRIPE_SECRET_KEY", "").strip()),
                "payment_link": os.environ.get("HINA_PAYMENT_LINK", "").strip(),
                "public_url": os.environ.get("HINA_PUBLIC_URL", "").strip() or base,
                "google_redirect_uri": f"{base}/api/auth/google/callback",
                "github_redirect_uri": f"{base}/api/auth/github/callback",
                "microsoft_redirect_uri": f"{base}/api/auth/microsoft/callback",
            }

        def _enforce_web_quota(self, u: Optional[Dict[str, Any]]) -> Tuple[bool, Optional[int]]:
            """Check user API-key quota or guest daily quota before running chat/agents."""
            bound_key_id = u.get("api_key_id", "") if u else ""
            if u and bound_key_id and ctx.keys.get_key(bound_key_id) is not None:
                ok_k, _, msg_k = ctx.keys.consume_key_by_id(bound_key_id, required_scope="chat")
                if not ok_k:
                    status_code = 429 if "rate limit" in msg_k.lower() else 402
                    self._send_json(status_code, {"error": f"{msg_k}. Upgrade your plan in Upgrade & API Keys."})
                    return False, None
                return True, None
            if not u:
                ok_g, guest_rem, g_lim = ctx.check_guest_quota(self._client_ip(), consume=True)
                if not ok_g:
                    self._send_json(429, {"error": f"Guest daily limit ({g_lim} chats) reached. Sign up for a free account to unlock 50 auto-refreshing daily chats!"})
                    return False, None
                return True, guest_rem
            return True, None

        def _read_raw_body(self) -> bytes:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return b""
            if length <= 0 or length > 4_194_304:
                return b""
            return self.rfile.read(length)

        def _read_json(self) -> Optional[Dict[str, Any]]:
            raw = self._read_raw_body()
            if not raw:
                return {}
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

            if path == "/robots.txt":
                txt = b"User-agent: *\nAllow: /\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(txt)))
                self.end_headers()
                self.wfile.write(txt)
                return

            if path == "/favicon.ico":
                fav_path = os.path.join(ASSETS_DIR, "favicon.svg")
                if os.path.isfile(fav_path):
                    with open(fav_path, "rb") as ff:
                        fav_bytes = ff.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/svg+xml")
                    self.send_header("Content-Length", str(len(fav_bytes)))
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.end_headers()
                    self.wfile.write(fav_bytes)
                    return

            if path == "/manifest.webmanifest":
                manifest = json.dumps({
                    "name": "H.I.N.A AI Studio",
                    "short_name": "H.I.N.A AI",
                    "description": "Self-hosted & cloud AI coding, 3D companion, voice, and agent automation studio by DynamicalStudios Pvt Ltd.",
                    "start_url": "/",
                    "display": "standalone",
                    "background_color": "#0e0e10",
                    "theme_color": "#0e0e10",
                    "icons": [{"src": "/assets/favicon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": "any maskable"}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/manifest+json; charset=utf-8")
                self.send_header("Content-Length", str(len(manifest)))
                self.end_headers()
                self.wfile.write(manifest)
                return

            if path == "/sw.js":
                sw_js = (
                    "self.addEventListener('install', () => self.skipWaiting());\n"
                    "self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));\n"
                    "self.addEventListener('fetch', (e) => {\n"
                    "  if (e.request.method !== 'GET' || e.request.url.includes('/api/')) return;\n"
                    "  e.respondWith(fetch(e.request).catch(() => caches.match(e.request)));\n"
                    "});\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(sw_js)))
                self.end_headers()
                self.wfile.write(sw_js)
                return

            if path in ("/terms", "/privacy", "/cookies"):
                nav_links = (
                    f'<div style="display:flex;gap:10px;flex-wrap:wrap;margin:14px 0 22px;">'
                    f'<a href="/terms" style="padding:6px 14px;border-radius:999px;text-decoration:none;font-size:12.5px;font-weight:600;{"background:#fff;color:#111;" if path=="/terms" else "background:#222227;color:#d4d4d8;border:1px solid #32323a;"}">Terms &amp; Conditions</a>'
                    f'<a href="/privacy" style="padding:6px 14px;border-radius:999px;text-decoration:none;font-size:12.5px;font-weight:600;{"background:#fff;color:#111;" if path=="/privacy" else "background:#222227;color:#d4d4d8;border:1px solid #32323a;"}">Privacy Policy</a>'
                    f'<a href="/cookies" style="padding:6px 14px;border-radius:999px;text-decoration:none;font-size:12.5px;font-weight:600;{"background:#fff;color:#111;" if path=="/cookies" else "background:#222227;color:#d4d4d8;border:1px solid #32323a;"}">Cookie Policy</a>'
                    f'</div>'
                )
                if path == "/terms":
                    title = "Terms of Service &amp; Conditions"
                    body_copy = (
                        "<p>These Terms of Service and Conditions (&ldquo;Terms&rdquo;) govern your access to and use of <strong>H.I.N.A AI Studio</strong>, local and hosted AI assistants, APIs, 3D companion features, and developer tools provided by <strong>DynamicalStudios Pvt Ltd</strong> (&ldquo;Company&rdquo;, &ldquo;we&rdquo;, &ldquo;us&rdquo;).</p>"
                        "<h3>1. Acceptance of Terms</h3><p>By accessing, signing up for, or sending prompts through H.I.N.A AI Studio or our OpenAI-compatible API endpoints, you agree to be bound by these Terms, our Privacy Policy, and our Cookie Policy. If you do not agree, stop using the service immediately.</p>"
                        "<h3>2. Eligibility &amp; User Accounts</h3><ul><li>You must be at least 13 years old (or the minimum legal age in your jurisdiction) to use H.I.N.A AI Studio.</li><li>You are responsible for maintaining the confidentiality of your password, session cookies, and personal <code>ds-hina-*</code> API keys.</li><li>You must provide accurate registration details when creating an account via email, Google OAuth, or GitHub OAuth, and notify us promptly if you suspect unauthorized access.</li></ul>"
                        "<h3>3. Scope of Services</h3><p>H.I.N.A AI Studio offers conversational AI, local and GPU-accelerated code assistance, text-to-image generation, document export (<code>.pdf</code>, <code>.docx</code>, <code>.pptx</code>, <code>.xlsx</code>), multi-agent orchestration, optional offline neural voice synthesis, and interactive 3D VRM companion rendering.</p>"
                        "<h3>4. Bring-Your-Own-Key (BYOK) &amp; External AI Providers</h3><ul><li>When you enter your own third-party API keys (such as Google Gemini, Anthropic Claude, OpenAI, xAI Grok, or OpenRouter) in Settings or connect external plugins/webhooks, your prompts are routed to those third-party providers under their respective terms, pricing, and privacy policies.</li><li>You are solely responsible for charges, rate limits, key security, and compliance on your external provider accounts.</li></ul>"
                        "<h3>5. Acceptable Use &amp; Prohibited Conduct</h3><p>You agree NOT to use H.I.N.A AI Studio or its APIs to:</p><ul><li>Violate any applicable local, national, or international law or regulation.</li><li>Create, distribute, or facilitate malware, ransomware, exploits, phishing, DDoS tools, or unauthorized access to systems you do not own or have explicit permission to test.</li><li>Generate or share child sexual abuse material (CSAM), non-consensual intimate imagery, extreme violence, harassment, doxxing, or fraud.</li><li>Circumvent quota controls, forge session tokens, probe restricted host endpoints, or scrape platform services beyond documented plan limits.</li></ul>"
                        "<h3>6. Custom Rules &amp; Unfiltered / Uncensored Modes</h3><p>Self-hosted deployments and custom policy tools allow administrators to configure custom instructions and rule lists. You are solely responsible for ensuring that custom personas, workspace prompts, and outputs produced under custom/unfiltered rules comply with applicable laws and do not infringe third-party rights.</p>"
                        "<h3>7. Intellectual Property &amp; Generated Content</h3><ul><li><strong>Your Inputs &amp; Outputs:</strong> As between you and DynamicalStudios Pvt Ltd, you retain ownership of your prompts and uploaded files, and you are granted full commercial and personal rights to use code, text, images, and documents generated for you by H.I.N.A, subject to applicable open-source/third-party model licenses.</li><li><strong>Our Platform:</strong> DynamicalStudios Pvt Ltd retains all rights, title, and interest in the H.I.N.A brand, studio interface, orchestration software, base model architectures, and service infrastructure.</li></ul>"
                        "<h3>8. Privacy, Private Mode &amp; Model Improvement</h3><ul><li>Chats started in <strong>Private</strong> mode are excluded from persistent conversation history.</li><li>Unless you explicitly opt into <em>Improve the Model</em> in Data Controls or run local training commands, your private conversations are not used to retrain base weights.</li><li>Multi-tenant API workspaces isolate memory, preferences, and checkpoints per tenant ID.</li></ul>"
                        "<h3>9. Plans, Quotas, Billing &amp; Refunds</h3><ul><li>Guest sessions, Free Studio, Starter, Pro, and Enterprise plans include distinct monthly request quotas, token limits, and requests-per-minute (RPM) caps displayed in the Upgrade panel and <code>/api/plans</code>.</li><li>Paid upgrades activate higher quotas upon verified payment confirmation or admin approval. You may cancel future renewals at any time; past metered usage is non-refundable except where required by law.</li><li>We reserve the right to adjust free tier limits or pricing with reasonable advance notice.</li></ul>"
                        "<h3>10. Plugins, Web Search, Desktop Tools &amp; Execution Risks</h3><p>Optional web search, GitHub/API plugins, and local workspace/shell execution tools (when explicitly enabled with `--allow-shell`) interact with external sites or your local machine. You assume full responsibility for reviewing generated scripts, commands, and file modifications before running them in production or on sensitive systems.</p>"
                        "<h3>11. 3D Avatar &amp; Voice Features</h3><p>Interactive 3D VRM avatar rendering and synthesized voice output are provided solely as user-interface enhancements and carry no warranty of uninterrupted hardware/WebGL compatibility across all browsers.</p>"
                        "<h3>12. Service Availability &amp; Changes</h3><p>We strive to keep H.I.N.A AI Studio reliable, but do not guarantee 100% uptime, uninterrupted access, or permanent retention of free/guest data. We may update, suspend, or discontinue features to maintain security, performance, or compliance.</p>"
                        "<h3>13. Disclaimers &amp; AI Accuracy Notice</h3><p>H.I.N.A AI Studio and all outputs are provided strictly on an <strong>&ldquo;AS IS&rdquo; and &ldquo;AS AVAILABLE&rdquo;</strong> basis without warranties of any kind. AI-generated outputs can contain inaccuracies, bugs, or outdated facts; you must independently verify outputs before relying on them for medical, legal, financial, safety-critical, or production engineering decisions.</p>"
                        "<h3>14. Limitation of Liability &amp; Indemnification</h3><p>To the maximum extent permitted by law, DynamicalStudios Pvt Ltd and its founders, employees, and partners shall not be liable for any indirect, incidental, consequential, special, or punitive damages, loss of data, loss of profits, or third-party API costs arising from your use of the platform. You agree to indemnify DynamicalStudios Pvt Ltd against claims resulting from your breach of these Terms or misuse of self-hosted/API features.</p>"
                        "<h3>15. Termination, Governing Law &amp; Contact</h3><ul><li>We may suspend or revoke access or API keys that violate these Terms or threaten platform security. You may stop using the service, clear conversations, rotate/revoke keys, or request account deletion at any time.</li><li>These Terms are governed by the laws applicable to <strong>DynamicalStudios Pvt Ltd</strong> (Hyderabad, India), without regard to conflict-of-law principles.</li><li>For legal notices, enterprise licensing, or support, contact DynamicalStudios Pvt Ltd via our official GitHub repository (<code>DynamicalStudios-Pvt-Ltd/HINA-AI</code>) or studio admin channels.</li></ul>"
                    )
                elif path == "/privacy":
                    title = "Privacy Policy"
                    body_copy = (
                        "<p>This Privacy Policy explains how <strong>DynamicalStudios Pvt Ltd</strong> collects, stores, and protects information in H.I.N.A AI Studio.</p>"
                        "<h3>1. Information We Collect</h3><ul><li><strong>Account Data:</strong> Display name, email address, OAuth provider identifier (if using Google/GitHub sign-in), salted PBKDF2 password hash, and plan tier.</li><li><strong>Workspace Content:</strong> Saved chats, custom bots, projects, uploaded attachments, and learned preferences when you are signed in and not using Private Mode.</li><li><strong>API &amp; Quota Metrics:</strong> Request counts, token counters, and SHA-256 hashed <code>ds-hina-*</code> API keys (raw keys are never stored in plaintext).</li><li><strong>BYOK Provider Keys:</strong> Optional third-party API keys saved in Settings are stored server-side per account and returned to browsers strictly masked.</li></ul>"
                        "<h3>2. Private Chats &amp; Guest Sessions</h3><p>Chats started in <strong>Private</strong> mode are never written to saved chat history. Guest usage is metered solely by IP rate limits and optional local browser preferences.</p>"
                        "<h3>3. How We Use Information</h3><p>We use your data strictly to authenticate sessions, isolate multi-tenant memory, enforce plan quotas, generate requested outputs, and remember preferences you explicitly save.</p>"
                        "<h3>4. Data Controls, Export &amp; Deletion</h3><p>Under <strong>Settings &rarr; Data Controls</strong>, you can export your conversations as JSON, clear all chats into Trash, permanently delete deleted chats or your entire account, revoke shared links, rotate personal API keys, or sign out of all devices.</p>"
                    )
                else:
                    title = "Cookie Policy"
                    body_copy = (
                        "<p>This Cookie Policy describes how H.I.N.A AI Studio uses cookies and browser storage.</p>"
                        "<h3>1. Essential Cookies</h3><p>We use essential HTTP-only session cookies (<code>hina_session</code>) strictly to keep your sign-in session authenticated and secure across requests.</p>"
                        "<h3>2. Local Browser Preferences</h3><p>Optional UI preferences (such as cookie consent selection, dark/midnight theme choice, guest settings, and optional guest BYOK keys) are saved in browser <code>localStorage</code> and can be cleared or updated anytime via <strong>Your privacy choices</strong>.</p>"
                    )
                self._send_html(
                    200,
                    f'<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                    f'<title>{title} — H.I.N.A AI Studio</title>'
                    f'<style>body{{background:#111114;color:#e5e7eb;font-family:Inter,system-ui,-apple-system,sans-serif;max-width:820px;margin:40px auto;padding:0 20px 60px;line-height:1.68;}}h1{{margin:14px 0 4px;font-size:28px;color:#fff;}}h3{{margin:24px 0 8px;font-size:16px;color:#93c5fd;}}p,li{{font-size:14px;color:#d4d4d8;}}ul{{padding-left:20px;margin:6px 0 12px;}}li{{margin:4px 0;}}code{{background:#1f2026;padding:2px 6px;border-radius:6px;font-size:12.5px;color:#f3f4f6;}}.card{{background:#18181d;border:1px solid #2a2a32;border-radius:16px;padding:22px 26px;}}</style>'
                    f'</head><body>'
                    f'<a href="/" style="color:#93c5fd;text-decoration:none;font-size:13.5px;">&larr; Back to H.I.N.A AI Studio</a>'
                    f'<h1>{title}</h1>'
                    f'<p style="color:#8e8e93;font-size:13px;margin-top:0;">DynamicalStudios Pvt Ltd &middot; H.I.N.A AI Studio &middot; Last updated: December 6, 2026</p>'
                    f'{nav_links}'
                    f'<div class="card">{body_copy}</div>'
                    f'</body></html>',
                )
                return

            if path == "/" or path == "/index.html":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store, must-revalidate")
                self.send_header("Content-Length", str(len(ctx.studio_html)))
                self.end_headers()
                self.wfile.write(ctx.studio_html)
                self.wfile.flush()
                return

            if path == "/health":
                pro = get_shared_pro_engine()
                self._send_json(200, {
                    "status": "ok",
                    "product": "H.I.N.A AI",
                    "version": "3.4.0",
                    "vendor": "DynamicalStudios Pvt Ltd",
                    "engine": ctx.jarvis.brain.stats().get("engine", "pure_python"),
                    "pro_llm_ready": PRO_LLM_READY or remote_llm_configured(),
                    "pro_image_ready": PRO_IMAGE_READY or remote_image_configured(),
                    "remote_llm_ready": remote_llm_configured(),
                    "remote_image_ready": remote_image_configured(),
                    "pro_status": pro.status() if pro else None,
                    "safe_mode": ctx.jarvis.safe_mode,
                    "active_api_keys": ctx.keys.active_count(),
                })
                return

            if path == "/api/plans":
                self._send_json(200, {
                    "vendor": "DynamicalStudios Pvt Ltd",
                    "allow_trial_keys": ctx.allow_trial_keys,
                    "pro_llm_ready": PRO_LLM_READY or remote_llm_configured(),
                    "pro_image_ready": PRO_IMAGE_READY or remote_image_configured(),
                    "plans": PUBLIC_PLANS,
                })
                return

            if path.startswith("/assets/"):
                fname = path[len("/assets/"):]
                if not re.fullmatch(r"[a-zA-Z0-9_\-]+\.(?:vrm|glb|png|jpg|svg|webp)", fname):
                    self._send_json(400, {"error": "Invalid asset filename"})
                    return
                fpath = os.path.join(ASSETS_DIR, fname)
                if not os.path.isfile(fpath):
                    self._send_json(404, {"error": "Asset not found"})
                    return
                ext = fname.rsplit(".", 1)[-1].lower()
                mime_map = {
                    "vrm": "model/gltf-binary",
                    "glb": "model/gltf-binary",
                    "png": "image/png",
                    "jpg": "image/jpeg",
                    "svg": "image/svg+xml",
                    "webp": "image/webp",
                }
                fsize = os.path.getsize(fpath)
                self.send_response(200)
                self.send_header("Content-Type", mime_map.get(ext, "application/octet-stream"))
                self.send_header("Content-Length", str(fsize))
                self.send_header("Cache-Control", "public, max-age=86400")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                with open(fpath, "rb") as af:
                    while True:
                        chunk = af.read(65536)
                        if not chunk:
                            break
                        try:
                            self.wfile.write(chunk)
                        except (BrokenPipeError, ConnectionResetError):
                            break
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

            if path == "/api/hina/thought":
                u = self._current_user()
                runner = ctx.tenants.get_tenant(u["tenant_id"]) if (u and u.get("tenant_id")) else ctx.jarvis
                q_params = parse_qs(parsed.query)
                try:
                    idle_sec = float((q_params.get("idle") or ["0"])[0])
                except Exception:
                    idle_sec = 0.0
                uname = (u.get("name") or "") if u else ""
                self._send_json(200, runner.autonomous_thought(idle_sec=idle_sec, user_name=uname))
                return

            if path == "/api/models":
                u = self._current_user()
                pkm = ctx.accounts.get_raw_provider_keys(u["id"]) if u else None
                self._send_json(200, {
                    "models": list_models_for_client(provider_keys_map=pkm),
                    "custom_models": load_custom_models(),
                    "providers": PROVIDER_META,
                })
                return

            if path == "/api/models/custom":
                self._send_json(200, {"models": load_custom_models()})
                return

            if path == "/api/enterprise/status":
                u = self._current_user()
                tid = (u.get("tenant_id") or u.get("id")) if u else f"guest:{self._client_ip()}"
                plan = (u.get("plan") or "free") if u else "free"
                usage_summary = ctx.enterprise.get_tenant_usage(tid, default_plan=plan)
                usage_summary["neural_tts_ready"] = is_neural_tts_ready()
                self._send_json(200, usage_summary)
                return

            if path == "/api/system/diagnostics":
                u = self._current_user()
                tid = (u.get("tenant_id") or u.get("id")) if u else f"guest:{self._client_ip()}"
                plan = (u.get("plan") or "free") if u else "free"
                usage_summary = ctx.enterprise.get_tenant_usage(tid, default_plan=plan)
                self._send_json(200, {
                    "ok": True,
                    "neural_tts_ready": is_neural_tts_ready(),
                    "db_backend": usage_summary.get("db_backend", "sqlite"),
                    "cache_backend": usage_summary.get("cache_backend", "memory"),
                    "active_runs": len(ctx.agents.list_runs(u["id"] if u else None)),
                    "telegram_daemons": ctx.gateways.get_daemon_status(),
                    "automations_count": len(ctx.automations.list_jobs(u["id"] if u else None)),
                    "skills_count": len(ctx.skill_store.list_skills()),
                    "plans_count": len(PUBLIC_PLANS),
                })
                return

            if path == "/api/welcome":
                u = self._current_user()
                qs = parse_qs(parsed.query)
                display_name = str((qs.get("name") or [""])[0] or (u.get("name") if u else "") or "Dynamical Studios").strip()[:48]
                recent = getattr(ctx, "_recent_welcomes", [])
                avoid = "; ".join(recent[-8:])
                prompt = (
                    f"Write ONE fresh, crisp, professional 5-9 word studio welcome headline addressed to {display_name}. "
                    f"Include '{display_name}' naturally. No quotes, no emojis, no subtitle. "
                    + (f"Do NOT repeat any of these: {avoid}." if avoid else "")
                )
                greeting = ""
                try:
                    res = ctx.jarvis.handle(prompt, speak=False, allow_shell=False, requested_model="openrouter/free", user_record=u)
                    cand = str(res.get("reply") or "").strip().strip('"\'').splitlines()[0].strip()
                    if cand and len(cand) <= 100 and cand not in recent:
                        greeting = cand
                except Exception:
                    greeting = ""
                if not greeting:
                    pool = [
                        f"Welcome back, {display_name}. What are we building?",
                        f"Systems online, {display_name}. Ready when you are.",
                        f"What is on the agenda today, {display_name}?",
                        f"Good to see you, {display_name}. Let's get started.",
                        f"Studio primed for {display_name}.",
                        f"Where should we focus next, {display_name}?",
                    ]
                    greeting = next((p for p in pool if p not in recent), pool[int(time.time()) % len(pool)])
                recent.append(greeting)
                if len(recent) > 20:
                    del recent[:-20]
                ctx._recent_welcomes = recent
                self._send_json(200, {"greeting": greeting, "name": display_name})
                return

            if path == "/api/automations":
                u = self._current_user()
                self._send_json(200, {"jobs": ctx.automations.list_jobs(u["id"] if u else "local")})
                return

            if path == "/api/memory/sync":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Authentication required"})
                    return
                hm = ctx.get_hermes_mem(u["id"] if u else "local")
                self._send_json(200, {
                    "memory_md": hm.read_file("MEMORY.md"),
                    "user_md": hm.read_file("USER.md"),
                    "soul_md": hm.read_file("SOUL.md"),
                    "skills": ctx.skill_store.list_skills(),
                })
                return

            if path == "/api/workspace/files":
                u = self._current_user()
                ws_root = BASE_DIR if (self.headers.get("Host", "").startswith(("127.0.0.1", "localhost")) or (u and u.get("role") in ("admin", "owner"))) else (
                    ctx.accounts.user_workspace(u["id"]) if u else os.path.join(self.hermes_root, "guest_workspace")
                )
                os.makedirs(ws_root, exist_ok=True)
                files: List[Dict[str, Any]] = []
                for root_dir, dirs, fnames in os.walk(ws_root):
                    dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "node_modules", ".venv", "hf_cache", "generated_images")]
                    for fn in sorted(fnames):
                        if fn.endswith((".pyc", ".onnx", ".bin", ".safetensors", ".pt")):
                            continue
                        full = os.path.join(root_dir, fn)
                        rel = os.path.relpath(full, ws_root).replace("\\", "/")
                        files.append({"path": rel, "size": os.path.getsize(full)})
                        if len(files) >= 120:
                            break
                    if len(files) >= 120:
                        break
                self._send_json(200, {"root": os.path.basename(ws_root), "files": files})
                return

            if path == "/api/workspace/read":
                u = self._current_user()
                ws_root = BASE_DIR if (self.headers.get("Host", "").startswith(("127.0.0.1", "localhost")) or (u and u.get("role") in ("admin", "owner"))) else (
                    ctx.accounts.user_workspace(u["id"]) if u else os.path.join(self.hermes_root, "guest_workspace")
                )
                rel = (qs.get("path", [""])[0] or "").strip().lstrip("/\\")
                target = os.path.abspath(os.path.join(ws_root, rel))
                if not rel or not target.startswith(os.path.abspath(ws_root)) or not os.path.isfile(target):
                    self._send_json(404, {"error": "Workspace file not found"})
                    return
                with open(target, "r", encoding="utf-8", errors="replace") as wf:
                    content = wf.read(120_000)
                self._send_json(200, {"path": rel, "content": content})
                return

            if path == "/api/auth/me":
                u = self._current_user()
                integ = self._integrations_status()
                usage = ctx.keys.get_key(u["api_key_id"]) if (u and u.get("api_key_id")) else None
                _, g_rem, g_lim = ctx.check_guest_quota(self._client_ip(), consume=False)
                pkm = ctx.accounts.get_raw_provider_keys(u["id"]) if u else None
                self._send_json(200, {
                    "user": HinaAccountManager._public_user(u) if u else None,
                    "usage": usage,
                    "guest_usage": {"remaining": g_rem, "limit": g_lim},
                    "models": list_models_for_client(provider_keys_map=pkm),
                    "providers": PROVIDER_META,
                    "google_oauth_enabled": integ["google_oauth"],
                    "google_client_id": os.environ.get("GOOGLE_CLIENT_ID", "").strip() if integ["google_oauth"] else "",
                    "github_oauth_enabled": integ["github_oauth"],
                    "microsoft_oauth_enabled": integ["microsoft_oauth"],
                    "oauth_pkce": True,
                    "smtp_otp_enabled": integ["smtp_otp"],
                    "stripe_enabled": integ["stripe"],
                    "payment_link": integ["payment_link"],
                    "public_url": integ["public_url"],
                    "guest_settings": default_user_settings(),
                })
                return

            if path == "/api/auth/google/start":
                cid = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
                if not cid:
                    self._send_json(501, {
                        "error": "Google OAuth PKCE requires GOOGLE_CLIENT_ID in .env. Use Email Sign-Up or set GOOGLE_CLIENT_ID!"
                    })
                    return
                now_t = time.time()
                for st_k in [k for k, v in list(ctx._oauth_states.items()) if now_t - (v["ts"] if isinstance(v, dict) else v) > 600]:
                    ctx._oauth_states.pop(st_k, None)
                state = secrets.token_urlsafe(16)
                verifier, challenge = generate_pkce_pair()
                ctx._oauth_states[state] = {"ts": now_t, "verifier": verifier}
                redir = f"{self._base_origin()}/api/auth/google/callback"
                extra_g = os.environ.get("GOOGLE_EXTRA_SCOPES", "").strip() == "1"
                g_url = build_google_pkce_url(cid, redir, state, challenge, extra_scopes=extra_g)
                self.send_response(302)
                self.send_header("Location", g_url)
                self.end_headers()
                return

            if path == "/api/auth/google/callback":
                qs = parse_qs(parsed.query)
                code = (qs.get("code") or [""])[0]
                state = (qs.get("state") or [""])[0]
                st_rec = ctx._oauth_states.pop(state, None)
                ts = st_rec.get("ts") if isinstance(st_rec, dict) else st_rec
                verifier = st_rec.get("verifier", "") if isinstance(st_rec, dict) else ""
                if not code or ts is None or (time.time() - ts > 600):
                    self._send_html(400, "<h3>Invalid or expired Google sign-in state.</h3><a href='/'>Return to H.I.N.A Studio</a>")
                    return
                cid = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
                csec = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()
                redir = f"{self._base_origin()}/api/auth/google/callback"
                try:
                    tok_json = exchange_oauth_code("https://oauth2.googleapis.com/token", cid, code, redir, code_verifier=verifier, client_secret=csec)
                    ureq = urllib.request.Request(
                        "https://openidconnect.googleapis.com/v1/userinfo",
                        headers={"Authorization": f"Bearer {tok_json['access_token']}"},
                    )
                    with urllib.request.urlopen(ureq, timeout=10) as uresp:
                        prof = json.loads(uresp.read().decode("utf-8"))
                except Exception as exc:
                    self._send_html(502, f"<h3>Google Sign-In failed: {str(exc).replace('<', '&lt;')}</h3><a href='/'>Return to H.I.N.A Studio</a>")
                    return
                uinfo = ctx.accounts.upsert_oauth_user(
                    email=prof["email"],
                    name=prof.get("name", ""),
                    provider="google",
                    key_factory=lambda lbl, em: ctx.user_key_factory(lbl, em, plan="free", prefix_tag="Google"),
                )
                save_dpapi_oauth_token(ctx.oauth_vault_dir, uinfo["id"], "google", tok_json)
                tok_sec = json.dumps({"access_token": tok_json.get("access_token", ""), "refresh_token": tok_json.get("refresh_token", "")})
                for g_app in ("gmail", "google_workspace", "gdrive", "gdocs", "gsheets", "gcalendar"):
                    ctx.accounts.set_plugin_connection(uinfo["id"], g_app, True, detail=prof["email"], secret=tok_sec)
                self.send_response(302)
                self.send_header("Set-Cookie", self._session_cookie_header(uinfo["session_token"]))
                self.send_header("Location", "/")
                self.end_headers()
                return

            if path == "/api/auth/github/start":
                cid = os.environ.get("GITHUB_CLIENT_ID", "").strip()
                csec = os.environ.get("GITHUB_CLIENT_SECRET", "").strip()
                if not cid or not csec:
                    self._send_json(501, {"error": "GitHub OAuth requires GITHUB_CLIENT_ID & GITHUB_CLIENT_SECRET in .env."})
                    return
                now_t = time.time()
                for st_k in [k for k, v in list(ctx._oauth_states.items()) if now_t - (v["ts"] if isinstance(v, dict) else v) > 600]:
                    ctx._oauth_states.pop(st_k, None)
                state = secrets.token_urlsafe(16)
                verifier, challenge = generate_pkce_pair()
                ctx._oauth_states[state] = {"ts": now_t, "verifier": verifier}
                redir = f"{self._base_origin()}/api/auth/github/callback"
                gh_url = build_github_pkce_url(cid, redir, state, challenge)
                self.send_response(302)
                self.send_header("Location", gh_url)
                self.end_headers()
                return

            if path == "/api/auth/github/callback":
                qs = parse_qs(parsed.query)
                code = (qs.get("code") or [""])[0]
                state = (qs.get("state") or [""])[0]
                st_rec = ctx._oauth_states.pop(state, None)
                ts = st_rec.get("ts") if isinstance(st_rec, dict) else st_rec
                verifier = st_rec.get("verifier", "") if isinstance(st_rec, dict) else ""
                if not code or ts is None or (time.time() - ts > 600):
                    self._send_html(400, "<h3>Invalid or expired GitHub sign-in state.</h3><a href='/'>Return to H.I.N.A Studio</a>")
                    return
                cid = os.environ.get("GITHUB_CLIENT_ID", "").strip()
                csec = os.environ.get("GITHUB_CLIENT_SECRET", "").strip()
                redir = f"{self._base_origin()}/api/auth/github/callback"
                try:
                    tok_json = exchange_oauth_code("https://github.com/login/oauth/access_token", cid, code, redir, code_verifier=verifier, client_secret=csec)
                    gh_tok = tok_json["access_token"]
                    gh_hdrs = {"Authorization": f"Bearer {gh_tok}", "User-Agent": "HINA-Studio/3.7"}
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
                except Exception as exc:
                    self._send_html(502, f"<h3>GitHub Sign-In failed: {str(exc).replace('<', '&lt;')}</h3><a href='/'>Return to H.I.N.A Studio</a>")
                    return
                uinfo = ctx.accounts.upsert_oauth_user(
                    email=gh_email,
                    name=prof.get("name") or prof.get("login") or "GitHub User",
                    provider="github",
                    key_factory=lambda lbl, em: ctx.user_key_factory(lbl, em, plan="free", prefix_tag="GitHub"),
                )
                save_dpapi_oauth_token(ctx.oauth_vault_dir, uinfo["id"], "github", tok_json)
                ctx.accounts.set_plugin_connection(uinfo["id"], "github", True, detail=gh_email, secret=gh_tok)
                self.send_response(302)
                self.send_header("Set-Cookie", self._session_cookie_header(uinfo["session_token"]))
                self.send_header("Location", "/")
                self.end_headers()
                return

            if path == "/api/auth/microsoft/start":
                cid = os.environ.get("MICROSOFT_CLIENT_ID", "").strip()
                if not cid:
                    self._send_json(501, {"error": "Microsoft OAuth requires MICROSOFT_CLIENT_ID in .env."})
                    return
                now_t = time.time()
                state = secrets.token_urlsafe(16)
                verifier, challenge = generate_pkce_pair()
                ctx._oauth_states[state] = {"ts": now_t, "verifier": verifier}
                redir = f"{self._base_origin()}/api/auth/microsoft/callback"
                ms_url = build_microsoft_pkce_url(cid, redir, state, challenge)
                self.send_response(302)
                self.send_header("Location", ms_url)
                self.end_headers()
                return

            if path == "/api/auth/microsoft/callback":
                qs = parse_qs(parsed.query)
                code = (qs.get("code") or [""])[0]
                state = (qs.get("state") or [""])[0]
                st_rec = ctx._oauth_states.pop(state, None)
                ts = st_rec.get("ts") if isinstance(st_rec, dict) else st_rec
                verifier = st_rec.get("verifier", "") if isinstance(st_rec, dict) else ""
                if not code or ts is None or (time.time() - ts > 600):
                    self._send_html(400, "<h3>Invalid or expired Microsoft sign-in state.</h3><a href='/'>Return to H.I.N.A Studio</a>")
                    return
                cid = os.environ.get("MICROSOFT_CLIENT_ID", "").strip()
                csec = os.environ.get("MICROSOFT_CLIENT_SECRET", "").strip()
                redir = f"{self._base_origin()}/api/auth/microsoft/callback"
                try:
                    tok_json = exchange_oauth_code("https://login.microsoftonline.com/common/oauth2/v2.0/token", cid, code, redir, code_verifier=verifier, client_secret=csec)
                    m_hdrs = {"Authorization": f"Bearer {tok_json['access_token']}"}
                    with urllib.request.urlopen(urllib.request.Request("https://graph.microsoft.com/v1.0/me", headers=m_hdrs), timeout=10) as mr:
                        prof = json.loads(mr.read().decode("utf-8"))
                    ms_email = prof.get("mail") or prof.get("userPrincipalName") or ""
                except Exception as exc:
                    self._send_html(502, f"<h3>Microsoft Sign-In failed: {str(exc).replace('<', '&lt;')}</h3><a href='/'>Return to H.I.N.A Studio</a>")
                    return
                uinfo = ctx.accounts.upsert_oauth_user(
                    email=ms_email,
                    name=prof.get("displayName") or ms_email,
                    provider="microsoft",
                    key_factory=lambda lbl, em: ctx.user_key_factory(lbl, em, plan="free", prefix_tag="Microsoft"),
                )
                save_dpapi_oauth_token(ctx.oauth_vault_dir, uinfo["id"], "microsoft", tok_json)
                ctx.accounts.set_plugin_connection(uinfo["id"], "msteams", True, detail=ms_email, secret=tok_json.get("access_token", ""))
                self.send_response(302)
                self.send_header("Set-Cookie", self._session_cookie_header(uinfo["session_token"]))
                self.send_header("Location", "/")
                self.end_headers()
                return

            if path == "/api/hermes/memory":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Authentication required"})
                    return
                owner_id = u["id"] if u else "local"
                hm = ctx.get_hermes_mem(owner_id)
                self._send_json(200, {
                    "memory_md": hm.read_file("MEMORY.md"),
                    "user_md": hm.read_file("USER.md"),
                    "soul_md": hm.read_file("SOUL.md"),
                    "skills": ctx.skill_store.list_skills(),
                    "todos": ctx.todo_board.manage("list", owner_id=owner_id),
                })
                return

            if path == "/api/hermes/recall":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Authentication required"})
                    return
                owner_id = u["id"] if u else "local"
                qs = parse_qs(parsed.query)
                q_str = (qs.get("q") or [""])[0].strip()
                self._send_json(200, {"hits": ctx.session_fts.search(q_str, owner_id=owner_id, limit=8)})
                return

            if path == "/api/gateways":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Authentication required"})
                    return
                owner_id = u["id"] if u else "local"
                self._send_json(200, {
                    "gateways": ctx.gateways.list_gateways(owner_id),
                    "logs": ctx.gateways.list_logs(owner_id),
                })
                return

            if path == "/api/billing/orders":
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Sign in required"})
                    return
                self._send_json(200, {"orders": ctx.accounts.list_orders(u["id"])})
                return

            if path == "/api/cron":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Authentication required"})
                    return
                owner_id = u["id"] if u else "local"
                self._send_json(200, {"jobs": ctx.scheduler.list_jobs(owner_id=owner_id)})
                return

            if path == "/api/mcp":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Authentication required"})
                    return
                self._send_json(200, {"servers": ctx.mcp_registry.list_public_servers()})
                return

            if path == "/api/admin/overview":
                if not self._is_local_admin_allowed():
                    self._send_json(403, {"error": "Admin secret (X-Admin-Key) or admin API key required"})
                    return
                self._send_json(200, {
                    "users": ctx.accounts.list_users_admin(),
                    "keys": ctx.keys.list_keys(),
                    "orders": ctx.accounts.list_orders(),
                    "audit_events": ctx.accounts.list_audit_events(limit=60),
                    "integrations": self._integrations_status(),
                    "guest_daily_limit": ctx.guest_daily_limit,
                })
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
                elif (qs.get("export") or [""])[0] == "1":
                    self._send_json(200, {"chats": list(u.get("chats", []))})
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

            if path == "/api/plugins":
                u = self._current_user()
                qs = parse_qs(parsed.query)
                q_str = (qs.get("q") or [""])[0].strip().lower()
                cat_str = (qs.get("cat") or [""])[0].strip().lower()
                plugs = ctx.accounts.get_plugins_view(u["id"] if u else None)
                if q_str or (cat_str and cat_str != "all"):
                    plugs = [
                        p for p in plugs
                        if (not cat_str or cat_str == "all" or str(p.get("cat", "")).lower() == cat_str)
                        and (not q_str or q_str in str(p.get("id", "")).lower() or q_str in str(p.get("name", "")).lower() or q_str in str(p.get("desc", "")).lower())
                    ]
                self._send_json(200, {"plugins": plugs, "total_catalog": len(PLUGIN_CATALOG)})
                return

            if path == "/api/v3/scrape":
                self._send_json(200, {"jobs": ctx.scraper_store.list_jobs()})
                return

            if path == "/api/v3/voice/calls":
                self._send_json(200, {"calls": ctx.voice_calls.list_calls()})
                return

            if path == "/api/agents/blueprint":
                self._send_json(200, {"nodes": ctx.agents.get_blueprint()})
                return

            if path == "/api/agents":
                u = self._current_user()
                custom_ag: List[Dict[str, Any]] = []
                if u:
                    _, custom_ag = ctx.accounts.manage_agents(u["id"], "list")
                self._send_json(200, {
                    "builtin": BUILTIN_AGENTS,
                    "custom": custom_ag,
                    "runs": ctx.agents.list_runs(u["id"] if u else None),
                })
                return

            if path == "/api/agents/run":
                u = self._current_user()
                rid = (parse_qs(parsed.query).get("id") or [""])[0]
                run = ctx.agents.get_run(rid, user_id=u["id"] if u else None)
                self._send_json(200 if run else 404, {"run": run} if run else {"error": "Agent run not found"})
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
                for cm in list_models_for_client():
                    if cm.get("group") == "cloud" and cm.get("configured"):
                        models_list.append({
                            "id": cm["id"],
                            "object": "model",
                            "created": now_ts,
                            "owned_by": cm["provider"],
                            "capabilities": ["chat"],
                        })
                self._send_json(200, {"object": "list", "data": models_list})
                return

            self._send_json(404, {"error": f"Unknown GET endpoint: {path}"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/api/avatar/upload":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Authentication required"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
                if length <= 0 or length > 52_428_800:
                    self._send_json(400, {"error": "VRM file must be between 1 byte and 50 MB."})
                    return
                raw_vrm = self.rfile.read(length)
                if not raw_vrm.startswith(b"glTF"):
                    self._send_json(400, {"error": "Invalid VRM/glTF binary header."})
                    return
                assets_dir = os.path.join(BASE_DIR, "web", "public", "assets")
                os.makedirs(assets_dir, exist_ok=True)
                out_path = os.path.join(assets_dir, "custom_hina.vrm")
                with open(out_path, "wb") as f:
                    f.write(raw_vrm)
                self._send_json(200, {"ok": True, "url": f"/assets/custom_hina.vrm?v={int(time.time())}", "bytes": len(raw_vrm)})
                return

            if path == "/api/v3/voice/twiml":
                raw_payload = self._read_raw_body()
                ct = str(self.headers.get("Content-Type", "")).lower()
                say_txt = "Hello from H.I.N.A Studio. How can I help you today?"
                speech_in = ""
                if "application/x-www-form-urlencoded" in ct:
                    form = parse_qs(raw_payload.decode("utf-8", errors="replace"))
                    speech_in = (form.get("SpeechResult", [""])[0] or "").strip()
                    if form.get("say", [""])[0].strip():
                        say_txt = form["say"][0].strip()
                else:
                    try:
                        jb = json.loads(raw_payload.decode("utf-8")) if raw_payload else {}
                    except Exception:
                        jb = {}
                    speech_in = str(jb.get("SpeechResult") or jb.get("speech") or "").strip()
                    if jb.get("say"):
                        say_txt = str(jb["say"]).strip()
                if speech_in:
                    req_m = "openrouter/free" if os.environ.get("OPENROUTER_API_KEY", "").strip() else "hina-v3"
                    out = ctx.jarvis.handle(
                        f"{ctx.voice_calls.DEFAULT_SYSTEM}\n\nCaller said on phone: {speech_in}",
                        speak=False,
                        allow_shell=False,
                        requested_model=req_m,
                    )
                    say_txt = str(out.get("reply") or "").strip() or "I heard you, go ahead."
                pub = os.environ.get("HINA_PUBLIC_URL", "").strip().rstrip("/")
                act_url = f"{pub}/api/v3/voice/twiml" if pub else "/api/v3/voice/twiml"
                xml_t = ctx.voice_calls.build_twiml(say_txt[:600], action_url=act_url)
                raw_x = xml_t.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/xml; charset=utf-8")
                self.send_header("Content-Length", str(len(raw_x)))
                self.end_headers()
                self.wfile.write(raw_x)
                return

            if path == "/api/billing/webhook":
                raw_payload = self._read_raw_body()
                rzp_sig = str(self.headers.get("X-Razorpay-Signature", "")).strip()
                if rzp_sig:
                    rzp_sec = os.environ.get("RAZORPAY_WEBHOOK_SECRET", "").strip()
                    if not rzp_sec:
                        self._send_json(503, {"error": "Razorpay webhook secret is not configured"})
                        return
                    expected_rzp = hmac.new(rzp_sec.encode("utf-8"), raw_payload, hashlib.sha256).hexdigest()
                    if not hmac.compare_digest(expected_rzp, rzp_sig):
                        self._send_json(400, {"error": "Invalid Razorpay webhook signature"})
                        return
                    try:
                        event = json.loads(raw_payload.decode("utf-8")) if raw_payload else {}
                    except Exception:
                        self._send_json(400, {"error": "Invalid webhook JSON"})
                        return
                    if event.get("event") in ("payment.captured", "order.paid", "payment_link.paid"):
                        pay_ent = (((event.get("payload") or {}).get("payment") or {}).get("entity") or {})
                        notes = pay_ent.get("notes") or {}
                        uid = str(notes.get("user_id", ""))
                        plan = str(notes.get("plan", "pro"))
                        ord_id = str(notes.get("order_id", ""))
                        if ord_id:
                            ctx.accounts.mark_order_paid(ord_id)
                        if uid:
                            upd_u = ctx.upgrade_user_account(uid, plan)
                            if upd_u:
                                ctx.enterprise.set_tenant_plan(upd_u.get("tenant_id") or uid, plan)
                    self._send_json(200, {"received": True, "provider": "razorpay"})
                    return

                wh_sec = os.environ.get("STRIPE_WEBHOOK_SECRET", "").strip()
                if not wh_sec:
                    self._send_json(503, {"error": "Stripe webhook secret is not configured"})
                    return
                sig_hdr = str(self.headers.get("Stripe-Signature", ""))
                parts = dict(item.split("=", 1) for item in sig_hdr.split(",") if "=" in item)
                ts_part = parts.get("t", "")
                v1_sig = parts.get("v1", "")
                signed = f"{ts_part}.{raw_payload.decode('utf-8', errors='replace')}".encode("utf-8")
                expected = hmac.new(wh_sec.encode("utf-8"), signed, hashlib.sha256).hexdigest()
                if not ts_part or not v1_sig or not hmac.compare_digest(expected, v1_sig):
                    self._send_json(400, {"error": "Invalid Stripe webhook signature"})
                    return
                try:
                    event = json.loads(raw_payload.decode("utf-8")) if raw_payload else {}
                except Exception:
                    self._send_json(400, {"error": "Invalid webhook JSON"})
                    return
                if event.get("type") == "checkout.session.completed":
                    sess_obj = (event.get("data") or {}).get("object") or {}
                    meta = sess_obj.get("metadata") or {}
                    uid = str(meta.get("user_id", ""))
                    plan = str(meta.get("plan", "pro"))
                    ord_id = str(meta.get("order_id", ""))
                    if ord_id:
                        ctx.accounts.mark_order_paid(ord_id)
                    if uid:
                        ctx.upgrade_user_account(uid, plan)
                        u_rec = ctx.accounts.get_user_by_id(uid)
                        if u_rec:
                            ctx.enterprise.set_tenant_plan(u_rec.get("tenant_id") or uid, plan)
                self._send_json(200, {"received": True})
                return

            body = self._read_json()
            if body is None:
                self._send_json(400, {"error": "Invalid JSON body"})
                return

            if path in (
                "/api/auth/signup",
                "/api/auth/login",
                "/api/auth/apikey",
                "/api/auth/otp/request",
                "/api/auth/otp/verify",
                "/api/auth/google/onetap",
                "/api/auth/password/forgot",
                "/api/auth/password/reset",
            ):
                if not ctx.check_auth_rate(self._client_ip()):
                    self._send_json(429, {"error": "Too many authentication attempts. Please wait a few minutes and try again."})
                    return

            if path == "/api/auth/google/onetap":
                cid = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
                cred = str(body.get("credential", "")).strip()
                if not cid or not cred:
                    self._send_json(400, {"error": "Missing Google credential or client ID"})
                    return
                try:
                    turl = "https://oauth2.googleapis.com/tokeninfo?" + urllib.parse.urlencode({"id_token": cred})
                    with urllib.request.urlopen(urllib.request.Request(turl), timeout=10) as tresp:
                        tinfo = json.loads(tresp.read().decode("utf-8"))
                    if tinfo.get("aud") != cid or not tinfo.get("email"):
                        self._send_json(401, {"error": "Invalid Google ID token audience or email"})
                        return
                    uinfo = ctx.accounts.upsert_oauth_user(
                        email=tinfo["email"],
                        name=tinfo.get("name", ""),
                        provider="google",
                        key_factory=lambda lbl, em: ctx.user_key_factory(lbl, em, plan="free", prefix_tag="Google"),
                    )
                    self._send_json(200, uinfo, extra_headers={"Set-Cookie": self._session_cookie_header(uinfo["session_token"])})
                    return
                except Exception as exc:
                    self._send_json(401, {"error": f"Google One-Tap verification failed: {exc}"})
                    return

            if path == "/api/auth/signup":
                email = str(body.get("email", "")).strip()
                password = str(body.get("password", ""))
                name = str(body.get("name", "")).strip()
                key_info = None
                if email:
                    key_info = ctx.user_key_factory(name or email.split("@")[0], email, plan="free", prefix_tag="User")
                ok, res = ctx.accounts.signup(email=email, password=password, name=name, provider="email", api_key_info=key_info)
                if not ok:
                    if key_info:
                        ctx.keys.revoke_key(key_info["id"])
                    self._send_json(400, res)
                    return
                if ctx.accounts.smtp_configured():
                    ok_mail, _ = ctx.accounts.send_otp(email)
                    res["verification_email_sent"] = bool(ok_mail)
                self._send_json(201, res, extra_headers={"Set-Cookie": self._session_cookie_header(res["session_token"])})
                return

            if path == "/api/auth/login":
                ok, res = ctx.accounts.login(
                    email=str(body.get("email", "")),
                    password=str(body.get("password", "")),
                    totp_code=str(body.get("totp_code", "")),
                )
                if not ok:
                    self._send_json(401, res)
                    return
                self._send_json(200, res, extra_headers={"Set-Cookie": self._session_cookie_header(res["session_token"])})
                return

            if path == "/api/auth/logout":
                ctx.accounts.logout(self._session_token())
                self._send_json(200, {"logged_out": True}, extra_headers={"Set-Cookie": self._session_cookie_header("", max_age=0)})
                return

            if path == "/api/auth/logout-all":
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Sign in required"})
                    return
                revoked_n = ctx.accounts.logout_all(u["id"])
                self._send_json(200, {"logged_out_sessions": revoked_n}, extra_headers={"Set-Cookie": self._session_cookie_header("", max_age=0)})
                return

            if path == "/api/auth/apikey":
                raw_k = str(body.get("api_key", "")).strip()
                ok, rec, msg = ctx.keys.verify_key(raw_k, required_scope="chat", consume=False)
                if not ok or rec is None:
                    self._send_json(401, {"error": msg})
                    return
                uinfo = ctx.accounts.upsert_apikey_user(rec)
                self._send_json(200, uinfo, extra_headers={"Set-Cookie": self._session_cookie_header(uinfo["session_token"])})
                return

            if path == "/api/auth/otp/request":
                ok, msg = ctx.accounts.send_otp(str(body.get("email", "")))
                self._send_json(200 if ok else 400, {"sent": ok, "message": msg} if ok else {"error": msg})
                return

            if path == "/api/auth/otp/verify":
                ok, res = ctx.accounts.verify_otp(
                    email=str(body.get("email", "")),
                    code=str(body.get("code", "")),
                    key_factory=lambda lbl, em: ctx.user_key_factory(lbl, em, plan="free", prefix_tag="User"),
                )
                if not ok:
                    self._send_json(400, res)
                    return
                self._send_json(200, res, extra_headers={"Set-Cookie": self._session_cookie_header(res["session_token"])})
                return

            if path == "/api/auth/password/forgot":
                ok, msg = ctx.accounts.request_password_reset(str(body.get("email", "")))
                self._send_json(200 if ok else 400, {"sent": ok, "message": msg} if ok else {"error": msg})
                return

            if path == "/api/auth/password/reset":
                ok, res = ctx.accounts.reset_password(
                    email=str(body.get("email", "")),
                    code=str(body.get("code", "")),
                    new_password=str(body.get("new_password", "")),
                )
                if not ok:
                    self._send_json(400, res)
                    return
                self._send_json(200, res, extra_headers={"Set-Cookie": self._session_cookie_header(res["session_token"])})
                return

            if path == "/api/auth/totp/setup":
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Sign in required"})
                    return
                ok, res = ctx.accounts.setup_totp(u["id"])
                self._send_json(200 if ok else 400, res)
                return

            if path == "/api/auth/totp/enable":
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Sign in required"})
                    return
                ok, msg = ctx.accounts.enable_totp(u["id"], str(body.get("code", "")))
                self._send_json(200 if ok else 400, {"totp_enabled": ok, "message": msg} if ok else {"error": msg})
                return

            if path == "/api/auth/totp/disable":
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Sign in required"})
                    return
                ok, msg = ctx.accounts.disable_totp(u["id"], str(body.get("code", "")))
                self._send_json(200 if ok else 400, {"totp_enabled": not ok, "message": msg} if ok else {"error": msg})
                return

            if path == "/api/auth/key/rotate":
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Sign in required"})
                    return
                old_kid = u.get("api_key_id", "")
                if old_kid:
                    ctx.keys.revoke_key(old_kid)
                new_key = ctx.user_key_factory(u.get("name", "User"), u.get("email", ""), plan=u.get("plan", "free"), prefix_tag="User")
                upd_u = ctx.accounts.update_user_plan(u["id"], u.get("plan", "free"), api_key_info=new_key)
                self._send_json(200, {"user": upd_u, "api_key": new_key["api_key"], "prefix": new_key["prefix"]})
                return

            if path == "/api/billing/checkout":
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Sign in first so we know which account to upgrade."})
                    return
                plan = str(body.get("plan", "pro")).strip().lower()
                plan_info = next((p for p in PUBLIC_PLANS if p["id"] == plan), None)
                if not plan_info or plan == "free":
                    self._send_json(400, {"error": "Choose starter, pro, or enterprise plan to upgrade."})
                    return
                note = str(body.get("note", "")).strip()
                stripe_sk = os.environ.get("STRIPE_SECRET_KEY", "").strip()
                rzp_id = os.environ.get("RAZORPAY_KEY_ID", "").strip()
                rzp_sec = os.environ.get("RAZORPAY_KEY_SECRET", "").strip()
                pay_link = os.environ.get("HINA_PAYMENT_LINK", "").strip()
                order = ctx.accounts.create_order(
                    user_id=u["id"],
                    email=u["email"],
                    plan=plan,
                    payment_method="stripe" if stripe_sk else ("razorpay" if (rzp_id and rzp_sec) else ("payment_link" if pay_link else "manual_request")),
                    note=note,
                )
                if rzp_id and rzp_sec and not stripe_sk:
                    try:
                        auth_b = base64.b64encode(f"{rzp_id}:{rzp_sec}".encode("utf-8")).decode("ascii")
                        inr_paise = int(plan_info.get("amount_cents", 2000)) * 85
                        pl_body = json.dumps({
                            "amount": inr_paise,
                            "currency": "INR",
                            "description": f"H.I.N.A AI {plan_info['name']}",
                            "customer": {"email": u["email"], "name": u.get("name", "User")},
                            "notes": {"user_id": u["id"], "plan": plan, "order_id": order["id"]},
                            "callback_url": f"{self._base_origin()}/?upgraded={plan}",
                            "callback_method": "get",
                        }).encode("utf-8")
                        r_req = urllib.request.Request(
                            "https://api.razorpay.com/v1/payment_links",
                            data=pl_body,
                            headers={"Authorization": f"Basic {auth_b}", "Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(r_req, timeout=12) as r_resp:
                            rzp_data = json.loads(r_resp.read().decode("utf-8"))
                        self._send_json(200, {"order": order, "checkout_url": rzp_data.get("short_url", ""), "provider": "razorpay"})
                        return
                    except Exception as exc:
                        self._send_json(502, {"error": f"Razorpay checkout error: {exc}"})
                        return
                if stripe_sk:
                    origin = self._base_origin()
                    price_id = os.environ.get(f"STRIPE_PRICE_{plan.upper()}", "").strip()
                    form_fields: Dict[str, str] = {
                        "mode": "payment",
                        "customer_email": u["email"],
                        "success_url": f"{origin}/?upgraded={plan}",
                        "cancel_url": f"{origin}/?upgrade_cancelled=1",
                        "metadata[user_id]": u["id"],
                        "metadata[plan]": plan,
                        "metadata[order_id]": order["id"],
                        "line_items[0][quantity]": "1",
                    }
                    if price_id:
                        form_fields["line_items[0][price]"] = price_id
                    else:
                        form_fields["line_items[0][price_data][currency]"] = "usd"
                        form_fields["line_items[0][price_data][unit_amount]"] = str(plan_info.get("amount_cents", 4900))
                        form_fields["line_items[0][price_data][product_data][name]"] = f"H.I.N.A AI {plan_info['name']}"
                    try:
                        s_req = urllib.request.Request(
                            "https://api.stripe.com/v1/checkout/sessions",
                            data=urllib.parse.urlencode(form_fields).encode("utf-8"),
                            headers={"Authorization": f"Bearer {stripe_sk}"},
                            method="POST",
                        )
                        with urllib.request.urlopen(s_req, timeout=12) as s_resp:
                            sess_data = json.loads(s_resp.read().decode("utf-8"))
                        self._send_json(200, {"order": order, "checkout_url": sess_data.get("url", ""), "provider": "stripe"})
                        return
                    except Exception as exc:
                        self._send_json(502, {"error": f"Stripe checkout error: {exc}"})
                        return
                self._send_json(201, {
                    "order": order,
                    "payment_link": pay_link,
                    "provider": "payment_link" if pay_link else "manual",
                    "message": (
                        f"Order {order['id']} created for {plan_info['name']}. Complete payment via the link or ask Admin to approve it in Admin Panel."
                        if pay_link
                        else f"Upgrade request {order['id']} ({plan_info['name']}) saved! Admin can approve it in one click under Upgrade -> Founder Admin Panel."
                    ),
                })
                return

            if path == "/api/admin/upgrade-user":
                if not self._is_local_admin_allowed():
                    self._send_json(403, {"error": "Admin secret (X-Admin-Key) or admin API key required"})
                    return
                target_uid = str(body.get("user_id", "")).strip()
                target_email = str(body.get("email", "")).strip().lower()
                plan = str(body.get("plan", "pro")).strip().lower()
                order_id = str(body.get("order_id", "")).strip()
                if not target_uid and target_email:
                    for u_row in ctx.accounts.list_users_admin():
                        if u_row["email"].lower() == target_email:
                            target_uid = u_row["id"]
                            break
                upd = ctx.upgrade_user_account(target_uid, plan)
                if not upd:
                    self._send_json(404, {"error": "User not found or invalid plan"})
                    return
                if order_id:
                    ctx.accounts.mark_order_paid(order_id)
                ctx.accounts.record_audit("admin.upgrade_user", actor="admin", target_id=target_uid, detail={"plan": plan})
                self._send_json(200, upd)
                return

            if path == "/api/admin/set-role":
                if not self._is_local_admin_allowed():
                    self._send_json(403, {"error": "Admin secret (X-Admin-Key) or admin API key required"})
                    return
                uid = str(body.get("user_id", "")).strip()
                role = str(body.get("role", "member")).strip().lower()
                ok_r, r_res = ctx.accounts.set_user_role(uid, role)
                if not ok_r:
                    self._send_json(400, {"error": r_res})
                    return
                ctx.accounts.record_audit("admin.set_role", actor="admin", target_id=uid, detail={"role": role})
                self._send_json(200, {"user": r_res})
                return

            if path == "/api/models/custom":
                u = self._current_user()
                if not self._is_local_admin_allowed() and not (u and ctx.accounts.has_role(u["id"], "admin")):
                    self._send_json(403, {"error": "Admin role or X-Admin-Key required to register SaaS models"})
                    return
                try:
                    entry = register_custom_model(
                        model_id=str(body.get("id", "")),
                        name=str(body.get("name", "")),
                        provider=str(body.get("provider", "openrouter")),
                        badge=str(body.get("badge", "SaaS Model")),
                        description=str(body.get("description", "")),
                        base_url=str(body.get("base_url", "")),
                        min_plan=str(body.get("min_plan", "free")),
                    )
                    ctx.accounts.record_audit("saas.model_add", actor=(u["id"] if u else "admin"), target_id=entry["id"])
                    self._send_json(201, {"model": entry, "models": list_models_for_client()})
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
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
                pkm = ctx.accounts.get_raw_provider_keys(u["id"])
                self._send_json(200, {
                    "user": updated,
                    "settings": updated["settings"],
                    "models": list_models_for_client(provider_keys_map=pkm),
                })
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
                ok_q, guest_rem = self._enforce_web_quota(u)
                if not ok_q:
                    return
                tid = (u.get("tenant_id") or u.get("id")) if u else f"guest:{self._client_ip()}"
                ent_ok, ent_msg, _ = ctx.enterprise.check_quota(tid, default_plan=(u.get("plan") or "free") if u else "free")
                if not ent_ok:
                    self._send_json(429, {"error": ent_msg})
                    return
                bound_key_id = u.get("api_key_id", "") if u else ""

                free_local_only = os.environ.get("HINA_FREE_LOCAL_ONLY", "").strip() == "1"
                is_paid_tier = bool(u and u.get("plan", "free") in ("starter", "pro", "enterprise"))
                if free_local_only and not is_paid_tier:
                    from hina_pro_engine import _looks_like_image_request
                    if prompt.lower().startswith(("/imagine", "/image")) or _looks_like_image_request(prompt):
                        self._send_json(402, {"error": "Cloud Image Generation requires a Starter or Pro plan. Click Upgrade to unlock!"})
                        return
                    req_model = "hina-v3"

                runner = ctx.tenants.get_tenant(u["tenant_id"]) if u else ctx.jarvis
                hist = None
                if not u or is_private:
                    raw_hist = body.get("history")
                    if isinstance(raw_hist, list):
                        clean_hist: List[Dict[str, str]] = []
                        for h_item in raw_hist[-8:]:
                            if isinstance(h_item, dict):
                                h_role = "user" if h_item.get("role") == "user" else "assistant"
                                h_txt = str(h_item.get("content") or h_item.get("text") or "").strip()[:1000]
                                if h_txt:
                                    clean_hist.append({"role": h_role, "content": h_txt})
                        hist = clean_hist
                p_secrets = ctx.accounts.get_plugin_secrets(u["id"]) if u else {}
                a_secrets = ctx.accounts.get_agent_secrets(u["id"]) if u else {}

                # Check Multi-Agent triggers: Agent Team mode, `/agent ...`, `/team ...`, `/research ...`, or `@AgentName ...`
                custom_agents: List[Dict[str, Any]] = []
                if u:
                    _, custom_agents = ctx.accounts.manage_agents(u["id"], "list")
                target_agent: Optional[str] = str(body.get("agent_id", "")).strip() or None
                agent_goal = prompt
                wants_agents = bool(body.get("agent_mode", False)) or ((req_model or "").lower() == "hina-agents")
                m_at = re.match(r"^@([a-zA-Z0-9_\-]+)\s+(.+)$", prompt, flags=re.DOTALL)
                m_cmd_ag = re.match(r"^/(agent|team|research)\s+(.+)$", prompt, flags=re.IGNORECASE | re.DOTALL)
                if m_cmd_ag:
                    wants_agents = True
                    if m_cmd_ag.group(1).lower() == "research":
                        target_agent = "researcher"
                    agent_goal = m_cmd_ag.group(2).strip()
                elif m_at:
                    wants_agents = True
                    target_agent = m_at.group(1).strip()
                    agent_goal = m_at.group(2).strip()

                if wants_agents:
                    mission = ctx.agents.start_mission(
                        goal=agent_goal,
                        runner=runner,
                        user_id=u["id"] if u else None,
                        target_agent=target_agent,
                        custom_agents=custom_agents,
                        plugin_secrets=p_secrets,
                        agent_secrets=a_secrets,
                        web_lookup_fn=_live_web_lookup,
                        requested_model=None if req_model == "hina-agents" else req_model,
                        async_run=False,
                    )
                    res = {
                        "assistant": "Hina",
                        "backend": mission.get("backend", "hina_agents:team"),
                        "reply": mission.get("final_reply", ""),
                        "docs": mission.get("docs", []),
                        "images": mission.get("images", []),
                        "agent_run_id": mission["id"],
                        "agent_steps": mission["steps"],
                        "elapsed_sec": mission.get("elapsed_sec", 0.0),
                        "evolved": [],
                        "learned": [],
                        "private": is_private,
                    }
                    if u and bound_key_id:
                        used_toks = max(1, len(prompt.split()) + len(res["reply"].split()))
                        ctx.keys.record_usage(bound_key_id, tokens_used=used_toks)
                        res["usage"] = ctx.keys.get_key(bound_key_id)
                    elif guest_rem is not None:
                        res["guest_remaining"] = guest_rem
                    if u and not is_private and u.get("settings", {}).get("data_controls", {}).get("personalize_history", True):
                        saved_chat = ctx.accounts.add_chat_message(u["id"], chat_id, prompt, res["reply"], meta=res, project_id=project_id, bot_id=bot_id)
                        res["chat_id"] = saved_chat["id"]
                        res["chat_title"] = saved_chat["title"]
                    self._send_json(200, res)
                    return
                eff_input, skill_notes = resolve_personal_skill_prompt(prompt, u)
                effective_prompt = eff_input
                attach_txt = str(body.get("attachment_text", "")).strip()
                attach_name = str(body.get("attachment_name", "")).strip()[:80]
                if u or attach_txt:
                    extra_ctx: List[str] = list(skill_notes)
                    if attach_txt:
                        extra_ctx.append(f"[Attached File '{attach_name or 'document'}':\n{attach_txt[:4500]}]")
                    if u:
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
                        if chat_id and not is_private:
                            existing_chat = ctx.accounts.get_chat(u["id"], chat_id)
                            if existing_chat:
                                hist = [{"role": "user" if m["role"] == "user" else "assistant", "content": m["text"]} for m in existing_chat.get("messages", [])[-6:]]
                    wants_pro_ctx = runner.enable_pro or remote_llm_configured() or ((req_model or "").lower() in ("hina-pro", "hina-coder", "hina-agent"))
                    if extra_ctx and (wants_pro_ctx or attach_txt) and not eff_input.startswith("/"):
                        effective_prompt = "\n".join(extra_ctx) + "\nUser request: " + eff_input

                prov_key = str(body.get("provider_key") or self.headers.get("X-Provider-Key") or "").strip()
                pkm = ctx.accounts.get_raw_provider_keys(u["id"]) if u else None
                pers_mem = bool(body.get("personal_memory", True)) and not is_private
                hm = ctx.get_hermes_mem(u["id"] if u else "guest") if (pers_mem and u) else None
                res = runner.handle(
                    effective_prompt,
                    speak=False,
                    allow_shell=False,
                    conversation_history=hist,
                    requested_model=req_model,
                    plugin_secrets=p_secrets,
                    user_record=u,
                    provider_key=prov_key,
                    provider_keys_map=pkm,
                    isolate_history=(u is None or is_private),
                    mcp_registry=ctx.mcp_registry,
                    scheduler=ctx.scheduler,
                    browser_ctrl=ctx.browser_ctrl,
                    hermes_mem=hm,
                    session_fts=ctx.session_fts,
                    skill_store=ctx.skill_store,
                    todo_board=ctx.todo_board,
                    enable_hermes_memory=pers_mem,
                )
                res["private"] = is_private
                if u and bound_key_id:
                    used_toks = max(1, len(prompt.split()) + len(str(res.get("reply", "")).split()))
                    ctx.keys.record_usage(bound_key_id, tokens_used=used_toks)
                    res["usage"] = ctx.keys.get_key(bound_key_id)
                elif guest_rem is not None:
                    res["guest_remaining"] = guest_rem
                tid = (u.get("tenant_id") or u.get("id")) if u else f"guest:{self._client_ip()}"
                ctx.enterprise.record_usage(
                    tenant_id=tid,
                    user_id=u["id"] if u else "guest",
                    provider=str(res.get("provider", "local")),
                    model=str(res.get("model", req_model or "auto")),
                    prompt_tokens=max(1, len(prompt.split())),
                    completion_tokens=max(1, len(str(res.get("reply", "")).split())),
                )
                if u and not is_private and u.get("settings", {}).get("data_controls", {}).get("personalize_history", True):
                    saved_chat = ctx.accounts.add_chat_message(
                        u["id"], chat_id, prompt, res["reply"], meta=res, project_id=project_id, bot_id=bot_id
                    )
                    res["chat_id"] = saved_chat["id"]
                    res["chat_title"] = saved_chat["title"]
                    if pers_mem:
                        ctx.session_fts.index_turn(u["id"], saved_chat["id"], saved_chat["title"], "user", prompt)
                        ctx.session_fts.index_turn(u["id"], saved_chat["id"], saved_chat["title"], "assistant", str(res["reply"]))
                self._send_json(200, res)
                return

            if path == "/api/evolve":
                if not self._is_local_admin_allowed():
                    self._send_json(403, {"error": "Admin secret (X-Admin-Key) or localhost required"})
                    return
                res = ctx.jarvis.handle("/evolve", speak=False, allow_shell=False)
                self._send_json(200, res)
                return

            if path == "/api/feedback":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Sign in required to save feedback rules."})
                    return
                runner = ctx.tenants.get_tenant(u["tenant_id"]) if u else ctx.jarvis
                kind = str(body.get("kind", "positive")).strip().lower()
                rule = str(body.get("rule", "")).strip()
                cmd = f"/correct {rule}" if (kind == "correction" and rule) else "/good"
                res = runner.handle(cmd, speak=False, allow_shell=False)
                self._send_json(200, res)
                return

            if path == "/api/preferences":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Sign in required to save persistent preferences."})
                    return
                runner = ctx.tenants.get_tenant(u["tenant_id"]) if u else ctx.jarvis
                prefs = runner.memory.data.setdefault("preferences", {})
                profile = runner.memory.data.setdefault("user_profile", {})
                if "address_user_as" in body and str(body["address_user_as"]).strip():
                    name = str(body["address_user_as"]).strip()[:32]
                    prefs["address_user_as"] = name
                    profile["name"] = name
                if body.get("verbosity") in ("concise", "balanced", "detailed"):
                    prefs["verbosity"] = body["verbosity"]
                if body.get("tone") in ("warm_witty", "formal", "playful"):
                    prefs["tone"] = body["tone"]
                runner.memory.save()
                runner.brain.evolve_step(
                    f"<USER> Update preferences: verbosity={prefs.get('verbosity')}, tone={prefs.get('tone')}, name={prefs.get('address_user_as')} <HINA> Preferences updated.",
                    epochs=4,
                    lr=0.012,
                )
                runner.brain.save_checkpoint(runner.ckpt_path)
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

            if path == "/api/docs/upload":
                fname = os.path.basename(str(body.get("filename", "upload.txt")).strip() or "upload.txt")
                raw_b64 = str(body.get("content_b64", "")).strip()
                if not raw_b64:
                    self._send_json(400, {"error": "Missing file data (content_b64)"})
                    return
                try:
                    raw_bytes = base64.b64decode(raw_b64)
                    if len(raw_bytes) > 2_500_000:
                        self._send_json(413, {"error": "Uploaded file exceeds 2.5 MB limit."})
                        return
                    os.makedirs(DOCS_DIR, exist_ok=True)
                    safe_name = re.sub(r"[^a-zA-Z0-9._\-]", "_", fname)[:64]
                    tmp_path = os.path.join(DOCS_DIR, f"up_{uuid.uuid4().hex[:6]}_{safe_name}")
                    with open(tmp_path, "wb") as uf:
                        uf.write(raw_bytes)
                    try:
                        extracted = read_document(tmp_path)
                    finally:
                        try:
                            os.remove(tmp_path)
                        except OSError:
                            pass
                    self._send_json(200, {
                        "filename": fname,
                        "chars": len(extracted),
                        "text": extracted[:6000],
                    })
                except Exception as exc:
                    self._send_json(400, {"error": f"Could not read file: {exc}"})
                return

            if path == "/api/agents/blueprint":
                nodes = body.get("nodes") if isinstance(body.get("nodes"), list) else []
                saved = ctx.agents.save_blueprint(nodes)
                self._send_json(200, {"ok": True, "nodes": saved})
                return

            if path == "/api/plugins/connect":
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Sign in to connect apps & plugins."})
                    return
                pid = str(body.get("id", "")).strip().lower()
                connected = bool(body.get("connected", True))
                detail = str(body.get("detail", "")).strip()
                secret = body.get("secret")
                sec_str = None if secret is None else str(secret)
                res_conn = ctx.accounts.set_plugin_connection(u["id"], pid, connected, detail=detail, secret=sec_str)
                if not res_conn:
                    self._send_json(404, {"error": "Unknown user or plugin"})
                    return
                test_msg = None
                if connected and bool(body.get("test", False)):
                    p_sec = ctx.accounts.get_plugin_secrets(u["id"]).get(pid, "")
                    _, test_msg = run_plugin_action(pid, action="test", secret=p_sec, web_lookup_fn=_live_web_lookup)
                self._send_json(200, {
                    **res_conn,
                    "test_result": test_msg,
                    "plugins": ctx.accounts.get_plugins_view(u["id"]),
                })
                return

            if path == "/api/agents/blueprint":
                self._send_json(200, {"nodes": ctx.agents.get_blueprint()})
                return

            if path == "/api/agents":
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Sign in to add custom or external agents."})
                    return
                ok_ag, res_ag = ctx.accounts.manage_agents(u["id"], "create", body)
                self._send_json(201 if ok_ag else 400, {"agents": res_ag} if ok_ag else {"error": res_ag})
                return

            if path == "/api/agents/swarm":
                u = self._current_user()
                goals = body.get("goals") if isinstance(body.get("goals"), list) else []
                runner = ctx.tenants.get_tenant(u["tenant_id"]) if u else ctx.jarvis
                res = ctx.agents.run_parallel_swarm(
                    goals=goals,
                    runner=runner,
                    user_id=u["id"] if u else None,
                    requested_model=str(body.get("model", "")).strip() or None,
                    hermes_mem=ctx.get_hermes_mem(u["id"] if u else "guest"),
                    skill_store=ctx.skill_store,
                    mcp_registry=ctx.mcp_registry,
                    browser_ctrl=ctx.browser_ctrl,
                )
                self._send_json(200 if res.get("status") == "completed" else 400, res)
                return

            if path == "/api/gateways/telegram/poll":
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Sign in required"})
                    return
                gid = str(body.get("gateway_id", "")).strip()
                offset = int(body.get("offset", 0) or 0)
                runner = ctx.tenants.get_tenant(u["tenant_id"])
                try:
                    res = ctx.gateways.poll_telegram_once(
                        gid,
                        reply_fn=lambda p: str(runner.handle(p, speak=False, allow_shell=False, user_record=u).get("reply") or ""),
                        offset=offset,
                    )
                    self._send_json(200 if res.get("ok") else 400, res)
                except Exception as exc:
                    self._send_json(502, {"ok": False, "error": str(exc)})
                return

            if path == "/api/agents/self-heal":
                u = self._current_user()
                goal = str(body.get("goal", "")).strip()
                test_cmd = str(body.get("test_cmd", "")).strip() or None
                max_retries = int(body.get("max_retries", 3) or 3)
                runner = ctx.tenants.get_tenant(u["tenant_id"]) if u else ctx.jarvis
                res = ctx.agents.run_self_healing_loop(
                    goal=goal,
                    runner=runner,
                    test_cmd=test_cmd,
                    max_retries=max_retries,
                    user_id=u["id"] if u else None,
                    requested_model=str(body.get("model", "")).strip() or None,
                    hermes_mem=ctx.get_hermes_mem(u["id"] if u else "guest"),
                    skill_store=ctx.skill_store,
                    mcp_registry=ctx.mcp_registry,
                    browser_ctrl=ctx.browser_ctrl,
                )
                self._send_json(200 if res.get("status") == "passed" else 400, res)
                return

            if path == "/api/gateways/telegram/daemon":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Sign in required"})
                    return
                act = str(body.get("action", "status")).strip().lower()
                gid = str(body.get("gateway_id", "")).strip()
                if act == "start":
                    runner = ctx.tenants.get_tenant(u["tenant_id"]) if u else ctx.jarvis
                    res = ctx.gateways.start_telegram_poller_daemon(
                        gid,
                        reply_fn=lambda p: str(runner.handle(p, speak=False, allow_shell=False, user_record=u).get("reply") or ""),
                        interval_sec=float(body.get("interval_sec", 3.0) or 3.0),
                    )
                    self._send_json(200 if res.get("ok") else 400, res)
                    return
                if act == "stop":
                    self._send_json(200, ctx.gateways.stop_telegram_poller_daemon(gid))
                    return
                self._send_json(200, {"daemons": ctx.gateways.get_daemon_status()})
                return

            if path == "/api/automations":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Sign in required"})
                    return
                owner_id = u["id"] if u else "local"
                act = str(body.get("action", "create")).strip().lower()
                if act == "delete":
                    ok_d = ctx.automations.delete_job(owner_id, str(body.get("id", "")).strip())
                    self._send_json(200 if ok_d else 404, {"ok": ok_d, "jobs": ctx.automations.list_jobs(owner_id)})
                    return
                prompt = str(body.get("prompt", "")).strip()
                if not prompt:
                    self._send_json(400, {"error": "Missing automation prompt"})
                    return
                job = ctx.automations.add_job(
                    user_id=owner_id,
                    name=str(body.get("name", "Scheduled Task")).strip(),
                    prompt=prompt,
                    interval_minutes=int(body.get("interval_minutes", 60) or 60),
                )
                self._send_json(201, {"job": job, "jobs": ctx.automations.list_jobs(owner_id)})
                return

            if path == "/api/gateways/twilio/voice":
                speech = str(body.get("SpeechResult") or body.get("prompt") or "").strip()
                runner = ctx.jarvis
                reply_txt = "Hello, H.I.N.A is online. How can I help you today?"
                if speech:
                    res = runner.handle(speech, speak=False, allow_shell=False)
                    reply_txt = str(res.get("reply") or reply_txt)
                safe_xml = (
                    reply_txt.replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                    .replace('"', "&quot;")
                )
                twiml = (
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    "<Response>"
                    f"<Say>{safe_xml[:1200]}</Say>"
                    '<Gather input="speech" action="/api/gateways/twilio/voice" method="POST" timeout="4"/>'
                    "</Response>"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/xml; charset=utf-8")
                self.send_header("Content-Length", str(len(twiml)))
                self.end_headers()
                self.wfile.write(twiml)
                return

            if path == "/api/memory/sync":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Authentication required"})
                    return
                hm = ctx.get_hermes_mem(u["id"] if u else "local")
                for fname, key in (("MEMORY.md", "memory_md"), ("USER.md", "user_md"), ("SOUL.md", "soul_md")):
                    if isinstance(body.get(key), str):
                        hm.update_file(fname, "replace", body[key])
                for sk in (body.get("skills") or []):
                    if isinstance(sk, dict) and sk.get("name"):
                        ctx.skill_store.save_skill(
                            name=str(sk["name"]),
                            description=str(sk.get("description") or ""),
                            content=str(sk.get("content") or sk.get("description") or ""),
                        )
                self._send_json(200, {"ok": True, "skills_count": len(ctx.skill_store.list_skills())})
                return

            if path == "/api/chat/stream":
                prompt = str(body.get("prompt", "")).strip()
                if not prompt:
                    self._send_json(400, {"error": "Missing prompt"})
                    return
                u = self._current_user()
                req_model = str(body.get("model", "")).strip() or None
                runner = ctx.tenants.get_tenant(u["tenant_id"]) if u else ctx.jarvis
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def _emit(evt: Dict[str, Any]) -> None:
                    self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                try:
                    _emit({"type": "status", "stage": "thinking", "message": "Routing through H.I.N.A core..."})
                    res = runner.handle(
                        prompt,
                        speak=False,
                        allow_shell=False,
                        requested_model=req_model,
                        user_record=u,
                    )
                    reply_txt = str(res.get("reply") or "")
                    words = reply_txt.split(" ")
                    chunk: List[str] = []
                    for w in words:
                        chunk.append(w)
                        if len(chunk) >= 6:
                            _emit({"type": "delta", "text": " ".join(chunk) + " "})
                            chunk = []
                    if chunk:
                        _emit({"type": "delta", "text": " ".join(chunk)})
                    _emit({"type": "done", "reply": reply_txt, "model": res.get("model") or req_model or "auto"})
                except Exception as exc:
                    _emit({"type": "error", "error": str(exc)})
                return

            if path == "/api/agents/run":
                u = self._current_user()
                ok_q, guest_rem = self._enforce_web_quota(u)
                if not ok_q:
                    return
                goal = str(body.get("goal", body.get("prompt", ""))).strip()
                if not goal:
                    self._send_json(400, {"error": "Missing goal for agent mission."})
                    return
                target_ag = str(body.get("agent_id", "")).strip() or None
                is_async = bool(body.get("async", False))
                runner = ctx.tenants.get_tenant(u["tenant_id"]) if u else ctx.jarvis
                custom_agents = ctx.accounts.manage_agents(u["id"], "list")[1] if u else []
                mission = ctx.agents.start_mission(
                    goal=goal,
                    runner=runner,
                    user_id=u["id"] if u else None,
                    target_agent=target_ag,
                    custom_agents=custom_agents,
                    plugin_secrets=ctx.accounts.get_plugin_secrets(u["id"]) if u else {},
                    agent_secrets=ctx.accounts.get_agent_secrets(u["id"]) if u else {},
                    web_lookup_fn=_live_web_lookup,
                    requested_model=str(body.get("model", "")).strip() or None,
                    async_run=is_async,
                    hermes_mem=ctx.get_hermes_mem(u["id"] if u else "guest"),
                    skill_store=ctx.skill_store,
                    mcp_registry=ctx.mcp_registry,
                    browser_ctrl=ctx.browser_ctrl,
                )
                if u and u.get("api_key_id"):
                    ctx.keys.record_usage(u["api_key_id"], tokens_used=max(5, len(goal.split()) * 3))
                self._send_json(202 if is_async else 200, {"run": mission, "guest_remaining": guest_rem})
                return

            if path == "/api/plugins/run":
                u = self._current_user()
                pid = str(body.get("id", "")).strip().lower()
                query = str(body.get("query", "")).strip()
                action = str(body.get("action", "query")).strip()
                p_sec = ctx.accounts.get_plugin_secrets(u["id"]).get(pid, "") if u else ""
                ok_p, out_p = run_plugin_action(pid, query=query, action=action, secret=p_sec, web_lookup_fn=_live_web_lookup)
                self._send_json(200 if ok_p else 400, {"ok": ok_p, "plugin": pid, "output": out_p} if ok_p else {"error": out_p, "ok": False})
                return

            if path == "/api/v3/scrape":
                url = str(body.get("url", "")).strip()
                if not url.startswith(("http://", "https://")):
                    self._send_json(400, {"error": "Valid http(s) URL required."})
                    return
                fields = body.get("fields") if isinstance(body.get("fields"), dict) else {"title": "h1"}
                res = ctx.scraper_store.run_scrape(
                    url=url,
                    fields=fields,
                    item_selector=str(body.get("item_selector", "")),
                    next_page_selector=str(body.get("next_page_selector", "")),
                    engine_mode=str(body.get("engine_mode", "http_fetch")),
                    name=str(body.get("name", "Studio Scrape")),
                    user_id=(self._current_user() or {}).get("id", ""),
                    max_pages=max(1, min(15, int(body.get("max_pages", 3) or 3))),
                )
                self._send_json(200, res)
                return

            if path.startswith("/api/v3/voice/"):
                u = self._current_user()
                uid = u["id"] if u else ""
                try:
                    if path == "/api/v3/voice/start":
                        sess = ctx.voice_calls.start_call(
                            direction=str(body.get("direction", "webrtc")),
                            peer_label=str(body.get("peer_label", "Live Studio Call")),
                            user_id=uid,
                        )
                        self._send_json(200, {"ok": True, "session": sess})
                    elif path == "/api/v3/voice/turn":
                        runner = ctx.tenants.get_tenant(u["tenant_id"]) if u else ctx.jarvis
                        req_m = str(body.get("model", "")).strip() or ("openrouter/free" if os.environ.get("OPENROUTER_API_KEY", "").strip() else "hina-v3")
                        def _voice_reply(prompt_txt: str) -> str:
                            full_p = f"{ctx.voice_calls.DEFAULT_SYSTEM}\n\n{prompt_txt}"
                            out = runner.handle(full_p, speak=False, allow_shell=False, requested_model=req_m, user_record=u)
                            return str(out.get("reply") or "").strip() or "Got it."
                        res = ctx.voice_calls.process_turn(str(body.get("call_id", "")), str(body.get("speech", "")), reply_fn=_voice_reply)
                        self._send_json(200 if res.get("ok") else 400, res)
                    elif path == "/api/v3/voice/end":
                        self._send_json(200, ctx.voice_calls.end_call(str(body.get("call_id", ""))))
                    elif path == "/api/v3/voice/outbound":
                        to_num = str(body.get("to_number", "")).strip()
                        if not to_num.startswith("+"):
                            self._send_json(400, {"error": "Enter a valid E.164 phone number starting with + (e.g. +919876543210)."})
                            return
                        sid = str(body.get("account_sid") or os.environ.get("TWILIO_ACCOUNT_SID", "")).strip()
                        tok = str(body.get("auth_token") or os.environ.get("TWILIO_AUTH_TOKEN", "")).strip()
                        frm = str(body.get("from_number") or os.environ.get("TWILIO_FROM_NUMBER", "")).strip()
                        pub = os.environ.get("HINA_PUBLIC_URL", "").strip().rstrip("/")
                        tw_url = str(body.get("twiml_url") or (f"{pub}/api/v3/voice/twiml" if pub else "")).strip()
                        if not (sid and tok and frm):
                            self._send_json(400, {"error": "Set TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, and TWILIO_FROM_NUMBER in .env first."})
                            return
                        if not tw_url.startswith("https://"):
                            self._send_json(400, {"error": "Set a public HTTPS HINA_PUBLIC_URL in .env (e.g. via ngrok or Cloudflare Tunnel) so Twilio can reach /api/v3/voice/twiml."})
                            return
                        res = ctx.voice_calls.place_twilio_outbound(to_num, tw_url, sid, tok, frm)
                        self._send_json(200, res)
                    else:
                        self._send_json(404, {"error": "Unknown voice endpoint"})
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return

            if path == "/api/browser/action":
                try:
                    out_txt, shot_info = ctx.browser_ctrl.run_action(
                        action=str(body.get("action", "goto")),
                        url=str(body.get("url", "")),
                        selector=str(body.get("selector", "")),
                        text=str(body.get("text", "")),
                        script=str(body.get("script", "")),
                        press_enter=bool(body.get("press_enter", False)),
                        allow_eval=False,
                    )
                    parsed_out: Any = out_txt
                    try:
                        parsed_out = json.loads(out_txt)
                    except Exception:
                        pass
                    self._send_json(200, {"ok": True, "output": parsed_out, "screenshot": shot_info})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                return

            if path == "/api/workspace/write":
                u = self._current_user()
                ws_root = BASE_DIR if (self.headers.get("Host", "").startswith(("127.0.0.1", "localhost")) or (u and u.get("role") in ("admin", "owner"))) else (
                    ctx.accounts.user_workspace(u["id"]) if u else os.path.join(self.hermes_root, "guest_workspace")
                )
                rel = str(body.get("path", "")).strip().lstrip("/\\")
                target = os.path.abspath(os.path.join(ws_root, rel))
                if not rel or not target.startswith(os.path.abspath(ws_root)):
                    self._send_json(400, {"error": "Invalid workspace path"})
                    return
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(target, "w", encoding="utf-8") as wf:
                    wf.write(str(body.get("content", "")))
                self._send_json(200, {"ok": True, "path": rel})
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

            if path == "/api/tts":
                if not ctx.check_tts_rate(self._client_ip()):
                    self._send_json(429, {"error": "Voice synthesis rate limit reached. Please wait a moment and try again.", "fallback": "browser"})
                    return
                tts_text = str(body.get("text", "")).strip()
                if not tts_text:
                    self._send_json(400, {"error": "Missing text"})
                    return
                if not is_neural_tts_ready():
                    self._send_json(503, {"error": "Neural anime voice not installed on disk", "fallback": "browser"})
                    return
                preset = str(body.get("voice") or "Anime Soft (H.I.N.A)").strip()
                spd = str(body.get("speed") or "Normal").strip()
                try:
                    wav_bytes, _ = synthesize_anime_wav(tts_text, preset=preset, speed_label=spd)
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Content-Length", str(len(wav_bytes)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(wav_bytes)
                except Exception as exc:
                    self._send_json(500, {"error": f"TTS error: {exc}", "fallback": "browser"})
                return

            if path == "/api/stt":
                self._send_json(501, {"error": "Offline Whisper STT not installed", "fallback": "browser"})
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
                    auto_reset_days=0,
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
                size_str = str(body.get("size", "512x512")).lower()
                width, height = 512, 512
                if "x" in size_str:
                    try:
                        w_s, h_s = size_str.split("x", 1)
                        width, height = int(w_s), int(h_s)
                    except Exception:
                        pass
                if pro is not None and PRO_IMAGE_READY:
                    info = pro.generate_image(
                        prompt=img_prompt,
                        negative_prompt=str(body.get("negative_prompt", "blurry, low quality, distorted, watermark")),
                        steps=int(body.get("steps", 20)),
                        guidance_scale=float(body.get("guidance_scale", 7.0)),
                        width=width,
                        height=height,
                        seed=int(body["seed"]) if body.get("seed") is not None else None,
                    )
                elif remote_image_configured():
                    try:
                        info = remote_generate_image(prompt=img_prompt, size=f"{width}x{height}")
                    except Exception as exc:
                        self._send_json(502, {"error": {"message": f"Cloud image worker error: {exc}", "type": "upstream_error"}})
                        return
                else:
                    self._send_json(503, {"error": {"message": "Image engine (local GPU or HINA_REMOTE_IMAGE_URL) is not configured on this server.", "type": "service_unavailable"}})
                    return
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

            if path == "/api/cron":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Authentication required"})
                    return
                owner_id = u["id"] if u else "local"
                act = str(body.get("action", "add")).strip().lower()
                if act == "toggle":
                    ok, rec = ctx.scheduler.toggle_job(str(body.get("id", "")), owner_id=owner_id)
                    self._send_json(200 if ok else 404, {"job": rec, "jobs": ctx.scheduler.list_jobs(owner_id=owner_id)})
                    return
                ok, rec = ctx.scheduler.add_job(
                    name=str(body.get("name", "")),
                    schedule=str(body.get("schedule", "every 30m")),
                    prompt=str(body.get("prompt", "")),
                    owner_id=owner_id,
                )
                self._send_json(201 if ok else 400, {"job": rec if ok else None, "error": None if ok else rec.get("error"), "jobs": ctx.scheduler.list_jobs(owner_id=owner_id)})
                return

            if path == "/api/mcp":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Authentication required"})
                    return
                act = str(body.get("action", "add")).strip().lower()
                if act == "refresh":
                    sid = str(body.get("id", "")).strip()
                    ok_d, msg_d = ctx.mcp_registry.discover_tools(sid)
                    self._send_json(200 if ok_d else 400, {"ok": ok_d, "detail": msg_d, "servers": ctx.mcp_registry.list_public_servers()})
                    return
                tr = str(body.get("transport", "http")).strip().lower()
                if tr == "stdio" and not self._is_local_admin_allowed():
                    self._send_json(403, {"error": "Local stdio MCP commands require Desktop App or admin privileges. Use an https:// MCP server URL on the web."})
                    return
                ok_s, info = ctx.mcp_registry.add_server(
                    name=str(body.get("name", "")),
                    transport=tr,
                    url=str(body.get("url", "")),
                    command=str(body.get("command", "")),
                    args=body.get("args") if isinstance(body.get("args"), list) else [],
                    headers=body.get("headers") if isinstance(body.get("headers"), dict) else None,
                )
                self._send_json(201 if ok_s else 400, {**info, "servers": ctx.mcp_registry.list_public_servers()})
                return

            if path == "/api/hermes/memory":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Authentication required"})
                    return
                owner_id = u["id"] if u else "local"
                act = str(body.get("action", "update")).strip().lower()
                if act == "curate":
                    self._send_json(200, {"curator": ctx.skill_store.run_curator(), "skills": ctx.skill_store.list_skills()})
                    return
                hm = ctx.get_hermes_mem(owner_id)
                msg = hm.update_file(str(body.get("file", "MEMORY.md")), act, str(body.get("content", "")))
                self._send_json(200, {"message": msg, "memory_md": hm.read_file("MEMORY.md"), "user_md": hm.read_file("USER.md"), "soul_md": hm.read_file("SOUL.md")})
                return

            if path == "/api/hermes/skill":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Authentication required"})
                    return
                act = str(body.get("action", "save")).strip().lower()
                sname = str(body.get("name", "")).strip()
                if act == "toggle":
                    rec = ctx.skill_store.toggle_skill(sname)
                    self._send_json(200 if rec else 404, {"skill": rec, "skills": ctx.skill_store.list_skills()})
                    return
                if not sname:
                    self._send_json(400, {"error": "Skill name required"})
                    return
                rec = ctx.skill_store.save_skill(
                    name=sname,
                    content=str(body.get("content", "") or body.get("description", "")),
                    description=str(body.get("description", "")),
                )
                self._send_json(201, {"skill": rec, "skills": ctx.skill_store.list_skills()})
                return

            if path == "/api/agents/batch":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Authentication required"})
                    return
                prompts_in = body.get("prompts") if isinstance(body.get("prompts"), list) else []
                clean_prompts = [str(p).strip() for p in prompts_in[:8] if str(p).strip()]
                if not clean_prompts:
                    self._send_json(400, {"error": "Provide a non-empty 'prompts' list."})
                    return
                runner = ctx.tenants.get_tenant(u["tenant_id"]) if u else ctx.jarvis
                pkm = ctx.accounts.get_raw_provider_keys(u["id"]) if u else None
                req_m = str(body.get("model", "")).strip() or None
                from concurrent.futures import ThreadPoolExecutor
                def _run_one(pr: str) -> Dict[str, Any]:
                    r = runner.handle(pr, speak=False, allow_shell=False, requested_model=req_m, user_record=u, provider_keys_map=pkm, isolate_history=True)
                    return {"prompt": pr, "backend": r.get("backend"), "reply": r.get("reply", "")}
                with ThreadPoolExecutor(max_workers=min(4, len(clean_prompts))) as pool:
                    results = list(pool.map(_run_one, clean_prompts))
                self._send_json(200, {"count": len(results), "results": results})
                return

            if path == "/api/gateways":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Authentication required"})
                    return
                owner_id = u["id"] if u else "local"
                gw = ctx.gateways.create_gateway(
                    owner_id=owner_id,
                    name=str(body.get("name", "Webhook Bridge")),
                    platform=str(body.get("platform", "webhook")),
                    bot_token=str(body.get("bot_token", "")),
                    prompt_prefix=str(body.get("prompt_prefix", "")),
                    bot_id=str(body.get("bot_id", "")),
                )
                self._send_json(201, {"gateway": gw, "gateways": ctx.gateways.list_gateways(owner_id)})
                return

            if path.startswith("/api/gateways/inbound/"):
                gid = path[len("/api/gateways/inbound/"):].strip("/")
                sec = str(
                    self.headers.get("X-Hina-Hook-Secret")
                    or self.headers.get("X-Telegram-Bot-Api-Secret-Token")
                    or parse_qs(parsed.query).get("secret", [""])[0]
                    or ""
                ).strip()
                ok_gw, gw = ctx.gateways.verify_inbound(gid, sec)
                if not ok_gw or gw is None:
                    self._send_json(401, {"error": "Invalid or disabled gateway webhook secret"})
                    return
                tg_msg = body.get("message") if isinstance(body.get("message"), dict) else {}
                tg_chat_id = (tg_msg.get("chat") or {}).get("id") if isinstance(tg_msg.get("chat"), dict) else None
                in_text = str(
                    tg_msg.get("text")
                    or body.get("prompt")
                    or body.get("text")
                    or (f"GitHub event on {(body.get('repository') or {}).get('full_name', 'repo')}: {body.get('action', 'push')}" if body.get("repository") else "")
                ).strip()
                if not in_text:
                    self._send_json(400, {"error": "Empty inbound event text"})
                    return
                pref = gw.get("prompt_prefix") or ""
                eff_in = f"{pref}\n{in_text}".strip() if pref else in_text
                owner_rec = ctx.accounts.users.get(gw["owner_id"])
                runner = ctx.tenants.get_tenant(owner_rec["tenant_id"]) if (owner_rec and owner_rec.get("tenant_id")) else ctx.jarvis
                pkm = ctx.accounts.get_raw_provider_keys(owner_rec["id"]) if owner_rec else None
                res = runner.handle(eff_in, speak=False, allow_shell=False, user_record=owner_rec, provider_keys_map=pkm, isolate_history=True)
                reply_txt = str(res.get("reply", ""))
                ctx.gateways.record_event(gid, gw.get("platform", "webhook"), in_text, reply_txt)
                if gw.get("platform") == "telegram" and gw.get("bot_token") and tg_chat_id is not None:
                    ctx.gateways.send_telegram_reply(gw["bot_token"], tg_chat_id, reply_txt)
                self._send_json(200, {"ok": True, "reply": reply_txt, "backend": res.get("backend")})
                return

            self._send_json(404, {"error": f"Unknown POST endpoint: {path}"})

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path == "/api/cron":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Authentication required"})
                    return
                owner_id = u["id"] if u else "local"
                jid = (qs.get("id") or [""])[0]
                ok = ctx.scheduler.delete_job(jid, owner_id=owner_id)
                self._send_json(200 if ok else 404, {"deleted": ok, "jobs": ctx.scheduler.list_jobs(owner_id=owner_id)})
                return

            if parsed.path == "/api/mcp":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Authentication required"})
                    return
                sid = (qs.get("id") or [""])[0]
                ok = ctx.mcp_registry.remove_server(sid)
                self._send_json(200 if ok else 404, {"deleted": ok, "servers": ctx.mcp_registry.list_public_servers()})
                return

            if parsed.path == "/api/gateways":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Authentication required"})
                    return
                owner_id = u["id"] if u else "local"
                gid = (qs.get("id") or [""])[0]
                ok = ctx.gateways.delete_gateway(gid, owner_id=owner_id)
                self._send_json(200 if ok else 404, {"deleted": ok, "gateways": ctx.gateways.list_gateways(owner_id)})
                return

            if parsed.path == "/api/hermes/skill":
                u = self._current_user()
                if not u and not self._is_local_admin_allowed():
                    self._send_json(401, {"error": "Authentication required"})
                    return
                sname = (qs.get("name") or [""])[0]
                ok = ctx.skill_store.delete_skill(sname)
                self._send_json(200 if ok else 404, {"deleted": ok, "skills": ctx.skill_store.list_skills()})
                return

            if parsed.path == "/api/auth/account":
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Authentication required"})
                    return
                removed = ctx.accounts.delete_account(u["id"])
                if removed and removed.get("api_key_id"):
                    ctx.keys.revoke_key(removed["api_key_id"])
                if removed and removed.get("tenant_id"):
                    ctx.tenants.delete_tenant(removed["tenant_id"])
                self._send_json(200, {"deleted": bool(removed)}, extra_headers={"Set-Cookie": self._session_cookie_header("", max_age=0)})
                return

            if parsed.path == "/api/chats/shared":
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Authentication required"})
                    return
                sid = (qs.get("id") or [""])[0]
                ok = ctx.accounts.revoke_shared_link(u["id"], sid)
                self._send_json(200 if ok else 404, {"revoked": ok, "shared": ctx.accounts.list_shared_links(u["id"])})
                return

            if parsed.path in ("/api/chats", "/api/bots", "/api/projects", "/api/agents"):
                u = self._current_user()
                if not u:
                    self._send_json(401, {"error": "Authentication required"})
                    return
                tid = (qs.get("id") or [""])[0]
                if parsed.path == "/api/chats":
                    if (qs.get("all") or [""])[0] == "1":
                        cnt = ctx.accounts.clear_all_chats(u["id"])
                        self._send_json(200, {"cleared": cnt, "chats": []})
                    else:
                        ok = ctx.accounts.delete_chat(u["id"], tid)
                        self._send_json(200 if ok else 404, {"deleted": ok, "chats": ctx.accounts.list_chats(u["id"])})
                elif parsed.path == "/api/bots":
                    bots = ctx.accounts.manage_collection(u["id"], "bots", "delete", {"id": tid})
                    self._send_json(200, {"bots": bots})
                elif parsed.path == "/api/agents":
                    _, ags = ctx.accounts.manage_agents(u["id"], "delete", {"id": tid})
                    self._send_json(200, {"agents": ags})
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
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", os.environ.get("HINA_PORT", "8787"))), help="Bind port (default 8787 or $PORT)")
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
    srv, ctx_srv = create_server(host=args.host, port=args.port, jarvis=jarvis, keys=keys, tenants=tenants, policy=pol, admin_secret=admin_sec)
    ctx_srv.scheduler.start()
    threading.Thread(target=warm_neural_tts, daemon=True, name="HinaTTSWarm").start()
    print(f"H.I.N.A AI Studio running at http://{args.host}:{args.port}/ (OpenAI endpoint: http://{args.host}:{args.port}/v1/chat/completions)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down H.I.N.A AI Server...")
    finally:
        ctx_srv.scheduler.stop()
        ctx_srv.browser_ctrl.close()
        srv.server_close()


if __name__ == "__main__":
    main()
