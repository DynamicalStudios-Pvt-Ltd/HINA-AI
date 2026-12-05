"""
H.I.N.A v3.3 — Account Auth (Gmail/Email + Optional Google OAuth) & User Workspace Store
=======================================================================================
DynamicalStudios Pvt Ltd

Provides commercial multi-user sign-up & login (salted PBKDF2-HMAC-SHA256 passwords,
session cookies, isolated tenant workspaces, personal chats, custom bots, projects,
skills, automations, library items, and 9-section Settings persistence).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_USERS_PATH = os.path.join(BASE_DIR, "hina_users.json")

EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$")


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
            "voice": "Microsoft Zira",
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
            {"id": "auto_news", "name": "AI News Digest", "prompt": "Search online for latest open-source AI model releases and summarize cleanly.", "enabled": False},
            {"id": "auto_tasks", "name": "Task Extractor", "prompt": "Review recent chat messages and extract a prioritized action checklist.", "enabled": False},
            {"id": "auto_code", "name": "Code Reviewer", "prompt": "Audit code snippets for security, edge cases, and cleaner structure.", "enabled": False},
        ],
        "connected_apps": {"github": False, "web_search": True, "developer_api": True},
    }


def _hash_password(password: str, salt_hex: Optional[str] = None) -> Tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000)
    return salt.hex(), dk.hex()


def _verify_password(password: str, salt_hex: str, expected_hex: str) -> bool:
    _, actual = _hash_password(password, salt_hex=salt_hex)
    return hmac.compare_digest(actual, expected_hex)


class HinaAccountManager:
    """Thread-safe local user auth + per-user chats, bots, projects, library, and settings."""

    def __init__(self, path: str = DEFAULT_USERS_PATH) -> None:
        self.path = path
        self._lock = threading.RLock()
        self.users: Dict[str, Dict[str, Any]] = {}  # keyed by user_id
        self.sessions: Dict[str, Dict[str, Any]] = {}  # token -> {user_id, created_at}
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
                        return
                except Exception:
                    pass
            self.users = {}
            self.sessions = {}

    def _save_unlocked(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "users": self.users, "sessions": self.sessions}, f, indent=2)

    def _find_by_email_unlocked(self, email: str) -> Optional[Dict[str, Any]]:
        low = email.strip().lower()
        for u in self.users.values():
            if str(u.get("email", "")).lower() == low:
                return u
        return None

    @staticmethod
    def _public_user(u: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": u["id"],
            "name": u["name"],
            "email": u["email"],
            "provider": u.get("provider", "email"),
            "plan": u.get("plan", "free"),
            "tenant_id": u["tenant_id"],
            "api_key_prefix": u.get("api_key_prefix", ""),
            "created_at": u.get("created_at"),
            "settings": u.get("settings", default_user_settings()),
        }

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
                "provider": provider,
                "plan": (api_key_info or {}).get("plan", "free"),
                "tenant_id": tid,
                "api_key_prefix": (api_key_info or {}).get("prefix", ""),
                "api_key_id": (api_key_info or {}).get("id", ""),
                "salt": salt_hex,
                "pw_hash": pw_hash,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "settings": default_user_settings(),
                "chats": [],
                "projects": [],
                "bots": [
                    {"id": "bot_coder", "name": "H.I.N.A Coder", "system_prompt": "Focus strictly on clean architecture, algorithms, and runnable code."},
                    {"id": "bot_artist", "name": "H.I.N.A Designer", "system_prompt": "Craft detailed visual prompts and UI/UX critiques for DynamicalStudios."},
                ],
                "library": [],
            }
            tok = secrets.token_urlsafe(32)
            self.users[uid] = user_rec
            self.sessions[tok] = {"user_id": uid, "created_at": time.time()}
            self._save_unlocked()
            out = self._public_user(user_rec)
            out["session_token"] = tok
            if api_key_info and api_key_info.get("api_key"):
                out["api_key"] = api_key_info["api_key"]
            return True, out

    def login(self, email: str, password: str) -> Tuple[bool, Dict[str, Any]]:
        clean_email = (email or "").strip().lower()
        with self._lock:
            u = self._find_by_email_unlocked(clean_email)
            if not u or not _verify_password(password or "", u.get("salt", ""), u.get("pw_hash", "")):
                return False, {"error": "Invalid email or password."}
            tok = secrets.token_urlsafe(32)
            self.sessions[tok] = {"user_id": u["id"], "created_at": time.time()}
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
                return created
            tok = secrets.token_urlsafe(32)
            self.sessions[tok] = {"user_id": u["id"], "created_at": time.time()}
            self._save_unlocked()
            out = self._public_user(u)
            out["session_token"] = tok
            return out

    def get_user_by_session(self, token: str) -> Optional[Dict[str, Any]]:
        tok = (token or "").strip()
        if not tok:
            return None
        with self._lock:
            sess = self.sessions.get(tok)
            if not sess:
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

    def update_settings(self, user_id: str, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            u = self.users[user_id]
            if "name" in patch and str(patch["name"]).strip():
                u["name"] = str(patch["name"]).strip()[:48]
            st = u.setdefault("settings", default_user_settings())
            for section in ("account", "appearance", "behavior", "notifications", "customize", "data_controls", "connected_apps"):
                if isinstance(patch.get(section), dict):
                    st.setdefault(section, {}).update(patch[section])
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
            before = len(u.get("chats", []))
            u["chats"] = [c for c in u.get("chats", []) if c["id"] != chat_id]
            changed = len(u["chats"]) != before
            if changed:
                self._save_unlocked()
            return changed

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
