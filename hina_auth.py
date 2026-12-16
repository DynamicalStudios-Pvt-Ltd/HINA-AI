"""
H.I.N.A v3.3 — Account Auth (Gmail/Email + Optional Google OAuth) & User Workspace Store
=======================================================================================
DynamicalStudios Pvt Ltd

Provides commercial multi-user sign-up & login (salted PBKDF2-HMAC-SHA256 passwords,
session cookies, isolated tenant workspaces, personal chats, custom bots, projects,
skills, automations, library items, and 9-section Settings persistence).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import smtplib
import ssl
import struct
import threading
import time
import urllib.parse
import uuid
from datetime import datetime
from email.message import EmailMessage
from typing import Any, Dict, List, Optional, Tuple
from hina_providers import mask_secret


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("HINA_DATA_DIR", "").strip() or BASE_DIR
DEFAULT_USERS_PATH = os.path.join(DATA_DIR, "hina_users.json")

EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$")
SESSION_TTL_SECONDS = 30 * 86400
OTP_TTL_SECONDS = 600.0


def default_user_settings() -> Dict[str, Any]:
    """Default 9-section user settings structure mirroring H.I.N.A Studio Settings."""
    return {
        "account": {"language": "English", "birth_year": ""},
        "appearance": {
            "theme": "dark",
            "wrap_code_blocks": True,
            "reduce_motion": False,
            "show_suggestions": True,
        },
        "behavior": {
            "ctrl_enter_submit": False,
            "auto_scroll": True,
            "voice": "Anime Soft (H.I.N.A)",
            "speak_out": False,
            "speed": "Normal",
            "personality": "Warm & Witty",
            "dictation_refinement": "Tidy up",
        },
        "notifications": {"browser_notifications": False, "product_updates": True},
        "customize": {"response_style": "Default", "custom_instructions": "", "nickname": ""},
        "data_controls": {"improve_model": False, "personalize_history": True, "allow_link_sharing": False},
        "skills": [
            {"id": "skill_code", "name": "Code Architect", "description": "Write complete, tested production modules.", "builtin": True},
            {"id": "skill_img", "name": "Studio Diffusion", "description": "Generate 512x512 artwork on RTX 3060.", "builtin": True},
            {"id": "skill_web", "name": "Live Web Search", "description": "Fetch verified summaries online.", "builtin": True},
        ],
        "automations": [
            {"id": "auto_news", "category": "News", "name": "AI News Digest", "prompt": "Search online for latest open-source AI model releases and summarize cleanly.", "enabled": False},
            {"id": "auto_brief", "category": "News", "name": "Morning Brief", "prompt": "Summarize today's date, latest tech/AI headlines, and my top project goals.", "enabled": False},
            {"id": "auto_tasks", "category": "Productivity", "name": "Task Extractor", "prompt": "Review recent chat messages and extract a prioritized action checklist.", "enabled": False},
            {"id": "auto_planner", "category": "Productivity", "name": "Daily Planner", "prompt": "Build a focused hourly work schedule for software & AI development today.", "enabled": False},
            {"id": "auto_code", "category": "Research", "name": "Code Reviewer", "prompt": "Audit code snippets for security, edge cases, and cleaner structure.", "enabled": False},
            {"id": "auto_week", "category": "Lifestyle", "name": "Weekly Review", "prompt": "Summarize progress across projects and suggest next week's milestones.", "enabled": False},
        ],
        "connected_apps": {
            "developer_api": {"connected": True, "detail": "ds-hina-... OpenAI SDK"},
            "web_search": {"connected": True, "detail": "DuckDuckGo & Wikipedia"},
            "github": {"connected": False, "detail": ""},
            "notion": {"connected": False, "detail": ""},
            "gmail": {"connected": False, "detail": ""},
            "google_drive": {"connected": False, "detail": ""},
            "google_calendar": {"connected": False, "detail": ""},
            "webhook": {"connected": False, "detail": ""},
        },
        "provider_keys": {
            "gemini": "",
            "anthropic": "",
            "openai": "",
            "grok": "",
            "openrouter": "",
        },
    }


def _hash_password(password: str, salt_hex: Optional[str] = None) -> Tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000)
    return salt.hex(), dk.hex()


def _verify_password(password: str, salt_hex: str, expected_hex: str) -> bool:
    _, actual = _hash_password(password, salt_hex=salt_hex)
    return hmac.compare_digest(actual, expected_hex)


def _totp_code(secret_b32: str, counter: Optional[int] = None) -> str:
    """Compute a 6-digit RFC 6238 TOTP code using pure Python stdlib."""
    pad = "=" * ((8 - len(secret_b32) % 8) % 8)
    key = base64.b32decode(secret_b32.upper() + pad, casefold=True)
    step = int(time.time() // 30) if counter is None else int(counter)
    msg = struct.pack(">Q", step)
    digest = hmac.new(key, msg, hashlib.sha1).digest()
    off = digest[-1] & 0x0F
    code_int = (struct.unpack(">I", digest[off:off + 4])[0] & 0x7FFFFFFF) % 1_000_000
    return f"{code_int:06d}"


def verify_totp_code(secret_b32: str, code: str, window: int = 1) -> bool:
    clean = re.sub(r"\s+", "", str(code or ""))
    if not re.fullmatch(r"\d{6}", clean) or not secret_b32:
        return False
    now_step = int(time.time() // 30)
    for delta in range(-window, window + 1):
        if hmac.compare_digest(clean, _totp_code(secret_b32, counter=now_step + delta)):
            return True
    return False


class HinaAccountManager:
    """Thread-safe local user auth + per-user chats, bots, projects, library, and settings."""

    def __init__(self, path: str = DEFAULT_USERS_PATH) -> None:
        self.path = path
        self._lock = threading.RLock()
        self.users: Dict[str, Dict[str, Any]] = {}  # keyed by user_id
        self.sessions: Dict[str, Dict[str, Any]] = {}  # token -> {user_id, created_at}
        self.shared_links: Dict[str, Dict[str, Any]] = {}  # share_id -> snapshot
        self.orders: List[Dict[str, Any]] = []  # billing / upgrade orders
        self._otp_codes: Dict[str, Dict[str, Any]] = {}  # email -> {code, exp, attempts}
        self._reset_codes: Dict[str, Dict[str, Any]] = {}  # email -> {code, exp, attempts}
        self.load()

    def load(self) -> None:
        with self._lock:
            if os.path.exists(self.path):
                try:
                    with open(self.path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    if isinstance(data, dict):
                        self.users = data.get("users", {}) or {}
                        self.sessions = data.get("sessions", {}) or {}
                        self.shared_links = data.get("shared_links", {}) or {}
                        self.orders = data.get("orders", []) or []
                        return
                except Exception:
                    pass
            self.users = {}
            self.sessions = {}
            self.shared_links = {}
            self.orders = []

    def _save_unlocked(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "version": 3,
                    "users": self.users,
                    "sessions": self.sessions,
                    "shared_links": self.shared_links,
                    "orders": self.orders,
                },
                f,
                indent=2,
            )

    def _new_session_unlocked(self, user_id: str) -> str:
        now = time.time()
        expired = [t for t, s in self.sessions.items() if now - float(s.get("created_at", 0)) > SESSION_TTL_SECONDS]
        for t in expired:
            self.sessions.pop(t, None)
        tok = secrets.token_urlsafe(32)
        self.sessions[tok] = {"user_id": user_id, "created_at": now}
        return tok

    def _find_by_email_unlocked(self, email: str) -> Optional[Dict[str, Any]]:
        low = email.strip().lower()
        for u in self.users.values():
            if str(u.get("email", "")).lower() == low:
                return u
        return None

    @staticmethod
    def _public_user(u: Dict[str, Any]) -> Dict[str, Any]:
        raw_st = u.get("settings", default_user_settings())
        pub_st = dict(raw_st)
        raw_pk = raw_st.get("provider_keys") if isinstance(raw_st.get("provider_keys"), dict) else {}
        pub_st["provider_keys"] = {
            k: mask_secret(str(raw_pk.get(k, "") or ""))
            for k in ("gemini", "anthropic", "openai", "grok", "openrouter")
        }
        pub_st["provider_keys_set"] = {
            k: bool(str(raw_pk.get(k, "") or "").strip())
            for k in ("gemini", "anthropic", "openai", "grok", "openrouter")
        }
        return {
            "id": u["id"],
            "name": u["name"],
            "email": u["email"],
            "email_verified": bool(u.get("email_verified", u.get("provider", "email") != "email")),
            "totp_enabled": bool(u.get("totp_enabled", False)),
            "role": u.get("role", "member"),
            "provider": u.get("provider", "email"),
            "plan": u.get("plan", "free"),
            "tenant_id": u["tenant_id"],
            "api_key_id": u.get("api_key_id", ""),
            "api_key_prefix": u.get("api_key_prefix", ""),
            "created_at": u.get("created_at"),
            "settings": pub_st,
        }

    def get_raw_provider_keys(self, user_id: str) -> Dict[str, str]:
        with self._lock:
            u = self.users.get(user_id)
            if not u:
                return {}
            pk = u.get("settings", {}).get("provider_keys", {})
            if not isinstance(pk, dict):
                return {}
            return {str(k): str(v).strip() for k, v in pk.items() if str(v or "").strip()}

    def signup(
        self,
        email: str,
        password: str,
        name: str = "",
        provider: str = "email",
        api_key_info: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, Dict[str, Any]]:
        """Register a new account (Gmail or any email); returns (ok, user_and_token_or_error)."""
        clean_email = (email or "").strip().lower()
        if not EMAIL_RE.match(clean_email):
            return False, {"error": "Please enter a valid email address (e.g. name@gmail.com)."}
        if provider == "email" and len(password or "") < 6:
            return False, {"error": "Password must be at least 6 characters."}

        with self._lock:
            if self._find_by_email_unlocked(clean_email) is not None:
                return False, {"error": "An account with this email already exists. Please sign in."}

            uid = f"usr_{secrets.token_hex(5)}"
            tid = (api_key_info or {}).get("tenant_id") or f"tenant_{secrets.token_hex(4)}"
            disp_name = (name or "").strip()[:48] or clean_email.split("@", 1)[0]
            salt_hex, pw_hash = _hash_password(password or secrets.token_urlsafe(24))

            user_rec: Dict[str, Any] = {
                "id": uid,
                "name": disp_name,
                "email": clean_email,
                "email_verified": (provider != "email"),
                "role": ("owner" if not self.users else "member"),
                "provider": provider,
                "plan": (api_key_info or {}).get("plan", "free"),
                "tenant_id": tid,
                "api_key_prefix": (api_key_info or {}).get("prefix", ""),
                "api_key_id": (api_key_info or {}).get("id", ""),
                "salt": salt_hex,
                "pw_hash": pw_hash,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "settings": default_user_settings(),
                "plugin_secrets": {},
                "agent_secrets": {},
                "agents": [],
                "chats": [],
                "projects": [],
                "bots": [
                    {"id": "bot_coder", "name": "H.I.N.A Coder", "system_prompt": "Focus strictly on clean architecture, algorithms, and runnable code."},
                    {"id": "bot_artist", "name": "H.I.N.A Designer", "system_prompt": "Craft detailed visual prompts and UI/UX critiques for DynamicalStudios."},
                ],
                "library": [],
            }
            tok = self._new_session_unlocked(uid)
            self.users[uid] = user_rec
            self._save_unlocked()
            out = self._public_user(user_rec)
            out["session_token"] = tok
            if api_key_info and api_key_info.get("api_key"):
                out["api_key"] = api_key_info["api_key"]
            return True, out

    def login(self, email: str, password: str, totp_code: str = "") -> Tuple[bool, Dict[str, Any]]:
        clean_email = (email or "").strip().lower()
        with self._lock:
            u = self._find_by_email_unlocked(clean_email)
            if not u or not _verify_password(password or "", u.get("salt", ""), u.get("pw_hash", "")):
                return False, {"error": "Invalid email or password."}
            if u.get("totp_enabled") and not verify_totp_code(str(u.get("totp_secret", "")), totp_code):
                return False, {"error": "2FA authenticator code required.", "totp_required": True}
            tok = self._new_session_unlocked(u["id"])
            self._save_unlocked()
            out = self._public_user(u)
            out["session_token"] = tok
            return True, out

    def upsert_oauth_user(
        self,
        email: str,
        name: str,
        provider: str = "google",
        key_factory: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Log in or auto-create a user authenticated via Google OAuth."""
        clean_email = (email or "").strip().lower()
        with self._lock:
            u = self._find_by_email_unlocked(clean_email)
            if u is None:
                key_info = key_factory(name or clean_email, clean_email) if key_factory else None
                _, created = self.signup(email=clean_email, password="", name=name, provider=provider, api_key_info=key_info)
                u_new = self._find_by_email_unlocked(clean_email)
                if u_new and provider in ("google", "github"):
                    app_k = "gmail" if provider == "google" else "github"
                    u_new.setdefault("settings", default_user_settings()).setdefault("connected_apps", {})[app_k] = {
                        "connected": True,
                        "detail": clean_email,
                    }
                    self._save_unlocked()
                    created["settings"] = u_new["settings"]
                return created
            if provider in ("google", "github"):
                app_k = "gmail" if provider == "google" else "github"
                u.setdefault("settings", default_user_settings()).setdefault("connected_apps", {})[app_k] = {
                    "connected": True,
                    "detail": clean_email,
                }
            tok = self._new_session_unlocked(u["id"])
            self._save_unlocked()
            out = self._public_user(u)
            out["session_token"] = tok
            return out

    def upsert_apikey_user(self, key_rec: Dict[str, Any]) -> Dict[str, Any]:
        """Log into an existing or newly created account bound to a verified ds-hina API key."""
        kid = str(key_rec.get("id", ""))
        tid = str(key_rec.get("tenant_id", ""))
        with self._lock:
            found = None
            for u in self.users.values():
                if (kid and u.get("api_key_id") == kid) or (tid and u.get("tenant_id") == tid):
                    found = u
                    break
            if found is None:
                uid = f"usr_{secrets.token_hex(5)}"
                lbl = str(key_rec.get("label") or "API Developer").strip()[:48]
                em = str(key_rec.get("customer_email") or f"{tid}@api.local").strip().lower()
                found = {
                    "id": uid,
                    "name": lbl,
                    "email": em,
                    "provider": "apikey",
                    "plan": key_rec.get("plan", "pro"),
                    "tenant_id": tid or f"tenant_{secrets.token_hex(4)}",
                    "api_key_prefix": key_rec.get("prefix", ""),
                    "api_key_id": kid,
                    "salt": "",
                    "pw_hash": "",
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "settings": default_user_settings(),
                    "plugin_secrets": {},
                    "chats": [],
                    "projects": [],
                    "bots": [
                        {"id": "bot_coder", "name": "H.I.N.A Coder", "system_prompt": "Focus strictly on clean architecture, algorithms, and runnable code."},
                        {"id": "bot_artist", "name": "H.I.N.A Designer", "system_prompt": "Craft detailed visual prompts and UI/UX critiques for DynamicalStudios."},
                    ],
                    "library": [],
                }
                self.users[uid] = found
            tok = self._new_session_unlocked(found["id"])
            self._save_unlocked()
            out = self._public_user(found)
            out["session_token"] = tok
            return out

    @staticmethod
    def smtp_configured() -> bool:
        return bool(os.environ.get("SMTP_USER", "").strip() and os.environ.get("SMTP_PASS", "").strip())

    def _issue_code_and_send(
        self,
        store: Dict[str, Dict[str, Any]],
        email: str,
        subject: str,
        body_template: str,
        send_fn: Optional[Any] = None,
        require_existing: bool = False,
    ) -> Tuple[bool, str]:
        clean_email = (email or "").strip().lower()
        if not EMAIL_RE.match(clean_email):
            return False, "Please enter a valid email address."
        if require_existing:
            with self._lock:
                if self._find_by_email_unlocked(clean_email) is None:
                    return False, "No account found for that email address."
        if send_fn is None and not self.smtp_configured():
            return False, "Email 6-digit codes require SMTP_USER & SMTP_PASS (e.g. Gmail App Password) in .env. Use Email + Password, API Key, or GitHub/Google instead."
        code = f"{secrets.randbelow(1_000_000):06d}"
        with self._lock:
            store[clean_email] = {"code": code, "exp": time.time() + OTP_TTL_SECONDS, "attempts": 0}
        try:
            if send_fn is not None:
                send_fn(clean_email, code)
            else:
                host = os.environ.get("SMTP_HOST", "smtp.gmail.com").strip() or "smtp.gmail.com"
                port = int(os.environ.get("SMTP_PORT", "465") or "465")
                suser = os.environ.get("SMTP_USER", "").strip()
                spass = os.environ.get("SMTP_PASS", "").strip()
                msg = EmailMessage()
                msg["Subject"] = subject
                msg["From"] = suser
                msg["To"] = clean_email
                msg.set_content(body_template.format(code=code))
                ctx_ssl = ssl.create_default_context()
                with smtplib.SMTP_SSL(host, port, context=ctx_ssl, timeout=10) as srv:
                    srv.login(suser, spass)
                    srv.send_message(msg)
            return True, f"Sent a 6-digit code to {clean_email}."
        except Exception as exc:
            return False, f"Could not send email code: {exc}"

    def _consume_code(self, store: Dict[str, Dict[str, Any]], email: str, code: str) -> Tuple[bool, str]:
        clean_email = (email or "").strip().lower()
        clean_code = (code or "").strip()
        with self._lock:
            rec = store.get(clean_email)
            if not rec:
                return False, "No active code for this email. Request a new code first."
            if time.time() > rec["exp"]:
                store.pop(clean_email, None)
                return False, "Verification code expired. Please request a new one."
            rec["attempts"] += 1
            if rec["attempts"] > 5:
                store.pop(clean_email, None)
                return False, "Too many failed attempts. Request a new code."
            if not hmac.compare_digest(clean_code, rec["code"]):
                return False, "Invalid 6-digit verification code."
            store.pop(clean_email, None)
            return True, clean_email

    def send_otp(self, email: str, send_fn: Optional[Any] = None) -> Tuple[bool, str]:
        return self._issue_code_and_send(
            self._otp_codes,
            email=email,
            subject="Your H.I.N.A AI Studio Verification Code",
            body_template="Your 6-digit H.I.N.A sign-in code is: {code}\n\nValid for 10 minutes.",
            send_fn=send_fn,
            require_existing=False,
        )

    def verify_otp(self, email: str, code: str, key_factory: Optional[Any] = None) -> Tuple[bool, Dict[str, Any]]:
        ok, msg_or_email = self._consume_code(self._otp_codes, email, code)
        if not ok:
            return False, {"error": msg_or_email}
        uinfo = self.upsert_oauth_user(msg_or_email, msg_or_email.split("@", 1)[0], provider="email_otp", key_factory=key_factory)
        with self._lock:
            u_rec = self.users.get(uinfo["id"])
            if u_rec is not None and not u_rec.get("email_verified"):
                u_rec["email_verified"] = True
                self._save_unlocked()
                uinfo["email_verified"] = True
        return True, uinfo

    def request_password_reset(self, email: str, send_fn: Optional[Any] = None) -> Tuple[bool, str]:
        return self._issue_code_and_send(
            self._reset_codes,
            email=email,
            subject="Reset Your H.I.N.A AI Studio Password",
            body_template="Your 6-digit password reset code is: {code}\n\nValid for 10 minutes. Ignore this if you did not request a reset.",
            send_fn=send_fn,
            require_existing=True,
        )

    def reset_password(self, email: str, code: str, new_password: str) -> Tuple[bool, Dict[str, Any]]:
        if len(new_password or "") < 6:
            return False, {"error": "New password must be at least 6 characters."}
        ok, msg_or_email = self._consume_code(self._reset_codes, email, code)
        if not ok:
            return False, {"error": msg_or_email}
        with self._lock:
            u = self._find_by_email_unlocked(msg_or_email)
            if not u:
                return False, {"error": "Account not found."}
            s, h = _hash_password(new_password)
            u["salt"] = s
            u["pw_hash"] = h
            # Revoke older sessions for safety on password reset, then create fresh session
            for tok in [t for t, sess in self.sessions.items() if sess.get("user_id") == u["id"]]:
                self.sessions.pop(tok, None)
            new_tok = self._new_session_unlocked(u["id"])
            self._save_unlocked()
            out = self._public_user(u)
            out["session_token"] = new_tok
            return True, out

    def get_user_by_session(self, token: str) -> Optional[Dict[str, Any]]:
        tok = (token or "").strip()
        if not tok:
            return None
        with self._lock:
            sess = self.sessions.get(tok)
            if not sess:
                return None
            if time.time() - float(sess.get("created_at", 0)) > SESSION_TTL_SECONDS:
                self.sessions.pop(tok, None)
                self._save_unlocked()
                return None
            u = self.users.get(sess["user_id"])
            return u

    def logout(self, token: str) -> None:
        tok = (token or "").strip()
        if not tok:
            return
        with self._lock:
            if tok in self.sessions:
                self.sessions.pop(tok, None)
                self._save_unlocked()

    def logout_all(self, user_id: str) -> int:
        with self._lock:
            tokens = [t for t, s in self.sessions.items() if s.get("user_id") == user_id]
            for t in tokens:
                self.sessions.pop(t, None)
            if tokens:
                self._save_unlocked()
            return len(tokens)

    def delete_account(self, user_id: str) -> Optional[Dict[str, str]]:
        """Permanently delete a user record, active sessions, and shared links."""
        with self._lock:
            user = self.users.pop(user_id, None)
            if not user:
                return None
            tokens = [t for t, s in self.sessions.items() if s.get("user_id") == user_id]
            for t in tokens:
                self.sessions.pop(t, None)
            shared_ids = [sid for sid, snap in self.shared_links.items() if snap.get("owner_id") == user_id]
            for sid in shared_ids:
                self.shared_links.pop(sid, None)
            self._save_unlocked()
            return {
                "id": user_id,
                "api_key_id": str(user.get("api_key_id") or ""),
                "tenant_id": str(user.get("tenant_id") or ""),
            }

    def update_settings(self, user_id: str, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            u = self.users[user_id]
            if "name" in patch and str(patch["name"]).strip():
                u["name"] = str(patch["name"]).strip()[:48]
            st = u.setdefault("settings", default_user_settings())
            for section in ("account", "appearance", "behavior", "notifications", "customize", "data_controls", "connected_apps"):
                if isinstance(patch.get(section), dict):
                    st.setdefault(section, {}).update(patch[section])
            if isinstance(patch.get("provider_keys"), dict):
                pk = st.setdefault("provider_keys", {})
                for k, v in patch["provider_keys"].items():
                    kl = str(k).strip().lower()
                    if kl in ("gemini", "anthropic", "openai", "grok", "openrouter"):
                        sv = str(v or "").strip()
                        if sv != "__KEEP__":
                            pk[kl] = sv[:256]
            for arr_key in ("skills", "automations"):
                if isinstance(patch.get(arr_key), list):
                    st[arr_key] = patch[arr_key][:40]
            self._save_unlocked()
            return self._public_user(u)

    def add_chat_message(
        self,
        user_id: str,
        chat_id: Optional[str],
        user_msg: str,
        hina_reply: str,
        meta: Optional[Dict[str, Any]] = None,
        project_id: Optional[str] = None,
        bot_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            u = self.users[user_id]
            chats: List[Dict[str, Any]] = u.setdefault("chats", [])
            target = None
            if chat_id:
                for c in chats:
                    if c["id"] == chat_id:
                        target = c
                        break
            if target is None:
                title = (user_msg.strip().splitlines()[0] if user_msg.strip() else "New chat")[:46]
                target = {
                    "id": chat_id or f"chat_{uuid.uuid4().hex[:8]}",
                    "title": title,
                    "project_id": project_id,
                    "bot_id": bot_id,
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                    "messages": [],
                }
                chats.insert(0, target)
            target["updated_at"] = datetime.now().isoformat(timespec="seconds")
            target["messages"].append({"role": "user", "text": user_msg})
            target["messages"].append({
                "role": "hina",
                "text": hina_reply,
                "backend": (meta or {}).get("backend", ""),
                "images": (meta or {}).get("images", []),
                "evolved": (meta or {}).get("evolved", []),
            })
            target["messages"] = target["messages"][-80:]
            if meta and isinstance(meta.get("images"), list):
                lib: List[Dict[str, Any]] = u.setdefault("library", [])
                for im in meta["images"]:
                    lib.insert(0, {
                        "id": f"lib_{uuid.uuid4().hex[:6]}",
                        "url": im.get("url"),
                        "prompt": im.get("prompt", user_msg),
                        "created_at": target["updated_at"],
                    })
                u["library"] = lib[:100]
            u["chats"] = chats[:60]
            self._save_unlocked()
            return target

    def list_chats(self, user_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            u = self.users.get(user_id)
            if not u:
                return []
            return [
                {"id": c["id"], "title": c["title"], "project_id": c.get("project_id"), "bot_id": c.get("bot_id"), "updated_at": c.get("updated_at"), "count": len(c.get("messages", []))}
                for c in u.get("chats", [])
            ]

    def get_chat(self, user_id: str, chat_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            u = self.users.get(user_id)
            if not u:
                return None
            for c in u.get("chats", []):
                if c["id"] == chat_id:
                    return c
            return None

    def delete_chat(self, user_id: str, chat_id: str) -> bool:
        with self._lock:
            u = self.users.get(user_id)
            if not u:
                return False
            kept = []
            removed = None
            for c in u.get("chats", []):
                if c["id"] == chat_id and removed is None:
                    removed = dict(c)
                    removed["deleted_at"] = datetime.now().isoformat(timespec="seconds")
                else:
                    kept.append(c)
            if removed is None:
                return False
            u["chats"] = kept
            trash = u.setdefault("deleted_chats", [])
            trash.insert(0, removed)
            u["deleted_chats"] = trash[:40]
            self._save_unlocked()
            return True

    def clear_all_chats(self, user_id: str) -> int:
        with self._lock:
            u = self.users.get(user_id)
            if not u:
                return 0
            existing = list(u.get("chats", []))
            if not existing:
                return 0
            now_iso = datetime.now().isoformat(timespec="seconds")
            trash = u.setdefault("deleted_chats", [])
            for c in existing:
                item = dict(c)
                item["deleted_at"] = now_iso
                trash.insert(0, item)
            u["chats"] = []
            u["deleted_chats"] = trash[:40]
            self._save_unlocked()
            return len(existing)

    def list_deleted_chats(self, user_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            u = self.users.get(user_id)
            if not u:
                return []
            return [
                {"id": c["id"], "title": c["title"], "deleted_at": c.get("deleted_at"), "count": len(c.get("messages", []))}
                for c in u.get("deleted_chats", [])
            ]

    def restore_chat(self, user_id: str, chat_id: str) -> bool:
        with self._lock:
            u = self.users.get(user_id)
            if not u:
                return False
            restored = None
            rem_trash = []
            for c in u.get("deleted_chats", []):
                if c["id"] == chat_id and restored is None:
                    restored = dict(c)
                    restored.pop("deleted_at", None)
                else:
                    rem_trash.append(c)
            if restored is None:
                return False
            u["deleted_chats"] = rem_trash
            u.setdefault("chats", []).insert(0, restored)
            self._save_unlocked()
            return True

    def create_shared_link(self, user_id: str, chat_id: str) -> Tuple[bool, Dict[str, Any]]:
        with self._lock:
            u = self.users.get(user_id)
            if not u:
                return False, {"error": "User not found"}
            if not u.get("settings", {}).get("data_controls", {}).get("allow_link_sharing", False):
                return False, {"error": "Enable 'Allow Chat Link Sharing' in Data Controls first."}
            chat = None
            for c in u.get("chats", []):
                if c["id"] == chat_id:
                    chat = c
                    break
            if chat is None:
                return False, {"error": "Chat not found."}
            sid = f"shr_{secrets.token_urlsafe(8)}"
            rec = {
                "id": sid,
                "user_id": user_id,
                "owner_name": u["name"],
                "title": chat["title"],
                "messages": list(chat.get("messages", [])),
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }
            self.shared_links[sid] = rec
            self._save_unlocked()
            return True, {"id": sid, "url": f"/share/{sid}", "title": rec["title"], "created_at": rec["created_at"]}

    def list_shared_links(self, user_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {"id": s["id"], "url": f"/share/{s['id']}", "title": s["title"], "created_at": s["created_at"]}
                for s in self.shared_links.values() if s.get("user_id") == user_id
            ]

    def revoke_shared_link(self, user_id: str, share_id: str) -> bool:
        with self._lock:
            rec = self.shared_links.get(share_id)
            if not rec or rec.get("user_id") != user_id:
                return False
            self.shared_links.pop(share_id, None)
            self._save_unlocked()
            return True

    def get_shared_link(self, share_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self.shared_links.get(share_id)

    def change_password(self, user_id: str, old_pw: str, new_pw: str) -> Tuple[bool, str]:
        if len(new_pw or "") < 6:
            return False, "New password must be at least 6 characters."
        with self._lock:
            u = self.users.get(user_id)
            if not u:
                return False, "Account not found."
            if not _verify_password(old_pw or "", u.get("salt", ""), u.get("pw_hash", "")):
                return False, "Current password is incorrect."
            s, h = _hash_password(new_pw)
            u["salt"] = s
            u["pw_hash"] = h
            self._save_unlocked()
            return True, "Password updated."

    def setup_totp(self, user_id: str) -> Tuple[bool, Dict[str, Any]]:
        with self._lock:
            u = self.users.get(user_id)
            if not u:
                return False, {"error": "Account not found."}
            secret = base64.b32encode(secrets.token_bytes(20)).decode("ascii").rstrip("=")
            u["totp_pending_secret"] = secret
            self._save_unlocked()
            label = urllib.parse.quote(f"H.I.N.A:{u['email']}")
            uri = f"otpauth://totp/{label}?secret={secret}&issuer=DynamicalStudios-HINA"
            return True, {"secret": secret, "otpauth_uri": uri}

    def enable_totp(self, user_id: str, code: str) -> Tuple[bool, str]:
        with self._lock:
            u = self.users.get(user_id)
            if not u:
                return False, "Account not found."
            secret = str(u.get("totp_pending_secret") or u.get("totp_secret") or "").strip()
            if not secret:
                return False, "Initialize 2FA setup first."
            if not verify_totp_code(secret, code):
                return False, "Invalid 6-digit authenticator code."
            u["totp_secret"] = secret
            u["totp_enabled"] = True
            u.pop("totp_pending_secret", None)
            self._save_unlocked()
            return True, "Two-factor authentication enabled."

    def disable_totp(self, user_id: str, code: str) -> Tuple[bool, str]:
        with self._lock:
            u = self.users.get(user_id)
            if not u or not u.get("totp_enabled"):
                return False, "2FA is not enabled."
            if not verify_totp_code(str(u.get("totp_secret", "")), code):
                return False, "Invalid 6-digit authenticator code."
            u["totp_enabled"] = False
            u.pop("totp_secret", None)
            self._save_unlocked()
            return True, "Two-factor authentication disabled."

    VALID_ROLES = ("viewer", "member", "admin", "owner")

    def set_user_role(self, user_id: str, role: str) -> Tuple[bool, Any]:
        clean = (role or "").strip().lower()
        if clean not in self.VALID_ROLES:
            return False, f"Invalid role '{role}'. Choose from: {', '.join(self.VALID_ROLES)}"
        with self._lock:
            u = self.users.get(user_id)
            if not u:
                return False, "User not found."
            u["role"] = clean
            self._save_unlocked()
            return True, self._public_user(u)

    def has_role(self, user_id: str, min_role: str = "member") -> bool:
        rank = {r: idx for idx, r in enumerate(self.VALID_ROLES)}
        with self._lock:
            u = self.users.get(user_id)
            if not u:
                return False
            cur = str(u.get("role", "member")).lower()
            return rank.get(cur, 1) >= rank.get(min_role.lower(), 1)

    def record_audit(self, action: str, actor: str = "", target_id: str = "", detail: Optional[Dict[str, Any]] = None) -> None:
        with self._lock:
            log = self.audit_events if hasattr(self, "audit_events") else []
            if not hasattr(self, "audit_events"):
                self.audit_events = log
            log.insert(0, {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "action": action,
                "actor": actor,
                "target_id": target_id,
                "detail": detail or {},
            })
            if len(log) > 200:
                del log[200:]

    def list_audit_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            return list(getattr(self, "audit_events", [])[:limit])

    def manage_collection(
        self,
        user_id: str,
        field: str,  # "projects" | "bots"
        action: str,  # "list" | "create" | "delete"
        payload: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            u = self.users[user_id]
            items: List[Dict[str, Any]] = u.setdefault(field, [])
            if action == "create" and payload:
                rec = {
                    "id": f"{field[:3]}_{uuid.uuid4().hex[:6]}",
                    "name": str(payload.get("name", "Untitled")).strip()[:48] or "Untitled",
                    "description": str(payload.get("description", "")).strip()[:240],
                    "system_prompt": str(payload.get("system_prompt", "")).strip()[:600],
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                }
                items.insert(0, rec)
                self._save_unlocked()
            elif action == "delete" and payload:
                tid = str(payload.get("id", ""))
                u[field] = [x for x in items if x["id"] != tid]
                self._save_unlocked()
            return list(u.get(field, []))

    def update_user_plan(
        self,
        user_id: str,
        plan: str,
        api_key_info: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            u = self.users.get(user_id)
            if not u:
                return None
            if plan:
                u["plan"] = plan.strip().lower()
            if api_key_info:
                u["api_key_id"] = api_key_info.get("id", u.get("api_key_id", ""))
                u["api_key_prefix"] = api_key_info.get("prefix", u.get("api_key_prefix", ""))
            self._save_unlocked()
            return self._public_user(u)

    def list_users_admin(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "id": u["id"],
                    "name": u.get("name", ""),
                    "email": u.get("email", ""),
                    "provider": u.get("provider", "email"),
                    "plan": u.get("plan", "free"),
                    "api_key_id": u.get("api_key_id", ""),
                    "api_key_prefix": u.get("api_key_prefix", ""),
                    "created_at": u.get("created_at", ""),
                    "chats_count": len(u.get("chats", [])),
                }
                for u in self.users.values()
            ]

    def create_order(
        self,
        user_id: str,
        email: str,
        plan: str,
        payment_method: str = "request",
        note: str = "",
        external_id: str = "",
    ) -> Dict[str, Any]:
        with self._lock:
            order = {
                "id": f"ord_{secrets.token_hex(4)}",
                "user_id": user_id,
                "email": email,
                "plan": plan.strip().lower(),
                "payment_method": payment_method,
                "note": note.strip()[:200],
                "external_id": external_id,
                "status": "pending",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "paid_at": None,
            }
            self.orders.insert(0, order)
            self.orders = self.orders[:200]
            self._save_unlocked()
            return dict(order)

    def list_orders(self, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            if user_id:
                return [dict(o) for o in self.orders if o.get("user_id") == user_id]
            return [dict(o) for o in self.orders]

    def set_plugin_connection(
        self,
        user_id: str,
        plugin_id: str,
        connected: bool,
        detail: str = "",
        secret: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Persist user plugin connection & private credential without exposing raw tokens publicly."""
        pid = (plugin_id or "").strip().lower()
        if not pid:
            return None
        with self._lock:
            u = self.users.get(user_id)
            if not u:
                return None
            st = u.setdefault("settings", default_user_settings())
            ca = st.setdefault("connected_apps", {})
            p_sec = u.setdefault("plugin_secrets", {})
            if not connected:
                p_sec.pop(pid, None)
                ca[pid] = {"connected": False, "detail": ""}
            else:
                if secret is not None:
                    clean_sec = secret.strip()
                    if clean_sec:
                        p_sec[pid] = clean_sec
                    else:
                        p_sec.pop(pid, None)
                from hina_plugins import mask_secret
                masked = mask_secret(p_sec.get(pid, ""))
                eff_detail = detail.strip() or (f"Token {masked}" if masked else "Configured")
                ca[pid] = {"connected": True, "detail": eff_detail}
            self._save_unlocked()
            return {"connected": bool(connected), "detail": ca[pid].get("detail", ""), "has_secret": bool(p_sec.get(pid))}

    def get_plugin_secrets(self, user_id: str) -> Dict[str, str]:
        with self._lock:
            u = self.users.get(user_id)
            return dict((u or {}).get("plugin_secrets") or {})

    def get_plugins_view(self, user_id: Optional[str]) -> List[Dict[str, Any]]:
        from hina_plugins import PLUGIN_CATALOG, mask_secret
        with self._lock:
            u = self.users.get(user_id) if user_id else None
            ca = ((u or {}).get("settings") or default_user_settings()).get("connected_apps") or {}
            p_sec = (u or {}).get("plugin_secrets") or {}
            out: List[Dict[str, Any]] = []
            for item in PLUGIN_CATALOG:
                pid = item["id"]
                entry = ca.get(pid)
                raw_conn = entry.get("connected", False) if isinstance(entry, dict) else bool(entry)
                is_conn = bool(raw_conn or item.get("builtin_active", False))
                sec_val = str(p_sec.get(pid, ""))
                out.append({
                    **item,
                    "connected": is_conn,
                    "user_connected": bool(raw_conn),
                    "detail": entry.get("detail", "") if isinstance(entry, dict) else "",
                    "has_secret": bool(sec_val),
                    "masked_secret": mask_secret(sec_val),
                })
            return out

    def manage_agents(
        self,
        user_id: str,
        action: str = "list",  # "list" | "create" | "delete"
        payload: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, Any]:
        """Manage per-user internal specialist agents and external OpenAI/webhook agents."""
        from hina_plugins import _is_safe_public_url, mask_secret
        with self._lock:
            u = self.users.get(user_id)
            if not u:
                return False, "Account not found."
            agents: List[Dict[str, Any]] = u.setdefault("agents", [])
            a_sec: Dict[str, str] = u.setdefault("agent_secrets", {})

            if action == "create" and payload:
                name = str(payload.get("name", "")).strip()[:40]
                if not name:
                    return False, "Agent name is required."
                atype = str(payload.get("type", "internal")).strip().lower()
                if atype not in ("internal", "external_openai", "webhook"):
                    atype = "internal"
                endpoint = str(payload.get("endpoint_url", "")).strip()
                if atype in ("external_openai", "webhook"):
                    ok_u, clean_or_err = _is_safe_public_url(endpoint)
                    if not ok_u:
                        return False, clean_or_err
                    endpoint = clean_or_err
                aid = f"agt_{uuid.uuid4().hex[:6]}"
                rec = {
                    "id": aid,
                    "name": name,
                    "role": str(payload.get("role", "Custom Specialist")).strip()[:60] or "Custom Specialist",
                    "type": atype,
                    "system_prompt": str(payload.get("system_prompt", "")).strip()[:800],
                    "endpoint_url": endpoint,
                    "model": str(payload.get("model", "")).strip()[:80],
                    "tools": [str(t).strip()[:32] for t in (payload.get("tools") or []) if str(t).strip()][:10],
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                }
                raw_sec = str(payload.get("api_key", "")).strip()
                if raw_sec:
                    a_sec[aid] = raw_sec
                agents.insert(0, rec)
                u["agents"] = agents[:30]
                self._save_unlocked()
            elif action == "delete" and payload:
                tid = str(payload.get("id", "")).strip()
                u["agents"] = [a for a in agents if a.get("id") != tid]
                a_sec.pop(tid, None)
                self._save_unlocked()

            safe_list = [
                {
                    **a,
                    "has_secret": bool(a_sec.get(a["id"])),
                    "masked_secret": mask_secret(a_sec.get(a["id"], "")),
                }
                for a in u.get("agents", [])
            ]
            return True, safe_list

    def get_agent_secrets(self, user_id: str) -> Dict[str, str]:
        with self._lock:
            u = self.users.get(user_id)
            return dict((u or {}).get("agent_secrets") or {})

    def mark_order_paid(self, order_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            for o in self.orders:
                if o.get("id") == order_id:
                    o["status"] = "paid"
                    o["paid_at"] = datetime.now().isoformat(timespec="seconds")
                    self._save_unlocked()
                    return dict(o)
        return None
