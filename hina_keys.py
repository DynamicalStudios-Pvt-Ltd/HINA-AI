"""
H.I.N.A v3.0 — Commercial Self-Hosted API Key & Metering Engine
===============================================================
DynamicalStudios Pvt Ltd

Mint, SHA-256 hash, meter (requests & tokens), tier-limit (Free/Starter/Pro/Enterprise),
expire, top-up, and revoke `ds-hina-...` API keys completely from scratch with
per-customer `tenant_id` isolation and zero third-party API costs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import threading
import time
from collections import deque
from datetime import datetime, timedelta
from typing import Any, Deque, Dict, List, Optional, Tuple


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("HINA_DATA_DIR", "").strip() or BASE_DIR
DEFAULT_KEYS_PATH = os.path.join(DATA_DIR, "hina_keys.json")

PLAN_PRESETS: Dict[str, Dict[str, Any]] = {
    "free": {"rpm_limit": 20, "quota_requests": 50, "quota_tokens": 50_000, "days_valid": 0, "auto_reset_days": 1},
    "starter": {"rpm_limit": 60, "quota_requests": 5_000, "quota_tokens": 500_000, "days_valid": 30, "auto_reset_days": 0},
    "pro": {"rpm_limit": 240, "quota_requests": 50_000, "quota_tokens": 5_000_000, "days_valid": 30, "auto_reset_days": 0},
    "enterprise": {"rpm_limit": 1_000, "quota_requests": 0, "quota_tokens": 0, "days_valid": 365, "auto_reset_days": 0},
}


def _hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class HinaKeyManager:
    """Thread-safe commercial API key store with plans, quotas, expiry, and RPM limits."""

    def __init__(self, path: str = DEFAULT_KEYS_PATH) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._windows: Dict[str, Deque[float]] = {}
        self.records: List[Dict[str, Any]] = []
        self.load()

    def load(self) -> None:
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and isinstance(data.get("keys"), list):
                    self.records = data["keys"]
                    return
            except Exception:
                pass
        self.records = []

    def _save_unlocked(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump({"version": 2, "keys": self.records}, f, indent=2)

    def create_key(
        self,
        label: str = "Studio Client",
        plan: str = "pro",
        scopes: Optional[List[str]] = None,
        rpm_limit: Optional[int] = None,
        quota_requests: Optional[int] = None,
        quota_tokens: Optional[int] = None,
        expires_days: Optional[int] = None,
        customer_email: str = "",
        auto_reset_days: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Generate a new commercial `ds-hina-...` API key; returns plaintext `api_key` once."""
        plan_key = (plan or "pro").strip().lower()
        preset = PLAN_PRESETS.get(plan_key, PLAN_PRESETS["pro"])
        clean_plan = plan_key if plan_key in PLAN_PRESETS else "pro"

        clean_label = (label or "Studio Client").strip()[:64]
        clean_scopes = list(dict.fromkeys(scopes or ["chat", "evolve"]))
        eff_rpm = max(1, int(preset["rpm_limit"] if rpm_limit is None else rpm_limit))
        eff_q_req = max(0, int(preset["quota_requests"] if quota_requests is None else quota_requests))
        eff_q_tok = max(0, int(preset["quota_tokens"] if quota_tokens is None else quota_tokens))
        days = int(preset["days_valid"] if expires_days is None else expires_days)
        reset_days = int(preset.get("auto_reset_days", 0) if auto_reset_days is None else auto_reset_days)
        if expires_days is not None and expires_days > 0 and auto_reset_days is None:
            reset_days = 0

        now_dt = datetime.now()
        exp_at = (now_dt + timedelta(days=days)).isoformat(timespec="seconds") if days > 0 else None
        reset_at = (now_dt + timedelta(days=reset_days)).isoformat(timespec="seconds") if reset_days > 0 else None

        token = secrets.token_urlsafe(24)
        raw_key = f"ds-hina-{token}"
        key_id = f"key_{secrets.token_hex(4)}"
        tenant_id = f"tenant_{secrets.token_hex(4)}"
        preview = f"{raw_key[:14]}...{raw_key[-4:]}"

        rec = {
            "id": key_id,
            "tenant_id": tenant_id,
            "prefix": preview,
            "label": clean_label,
            "customer_email": (customer_email or "").strip()[:80],
            "plan": clean_plan,
            "scopes": clean_scopes,
            "rpm_limit": eff_rpm,
            "quota_requests": eff_q_req,
            "quota_tokens": eff_q_tok,
            "requests": 0,
            "tokens_used": 0,
            "key_hash": _hash_key(raw_key),
            "created_at": now_dt.isoformat(timespec="seconds"),
            "expires_at": exp_at,
            "auto_reset_days": reset_days,
            "reset_at": reset_at,
            "last_used_at": None,
            "revoked": False,
        }
        with self._lock:
            self.records.append(rec)
            self._save_unlocked()
        out = {k: v for k, v in rec.items() if k != "key_hash"}
        out["api_key"] = raw_key
        return out

    def list_keys(self) -> List[Dict[str, Any]]:
        """List safe key metadata without exposing key hashes or secrets."""
        with self._lock:
            return [{k: v for k, v in r.items() if k != "key_hash"} for r in self.records]

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for r in self.records if not r.get("revoked", False))

    def revoke_key(self, key_id_or_prefix: str) -> bool:
        target = (key_id_or_prefix or "").strip()
        if not target:
            return False
        with self._lock:
            changed = False
            for r in self.records:
                if r.get("id") == target or r.get("prefix") == target:
                    if not r.get("revoked", False):
                        r["revoked"] = True
                        changed = True
            if changed:
                self._save_unlocked()
            return changed

    def get_key(self, key_id_or_prefix: str) -> Optional[Dict[str, Any]]:
        """Fetch safe metadata for a single key by id or prefix."""
        target = (key_id_or_prefix or "").strip()
        if not target:
            return None
        with self._lock:
            for r in self.records:
                if r.get("id") == target or r.get("prefix") == target:
                    self._maybe_refresh_period_unlocked(r, datetime.now())
                    return {k: v for k, v in r.items() if k != "key_hash"}
        return None

    def upgrade_key_plan(self, key_id_or_prefix: str, plan: str) -> Optional[Dict[str, Any]]:
        """Upgrade or switch a customer key to a commercial plan preset."""
        target = (key_id_or_prefix or "").strip()
        plan_key = (plan or "pro").strip().lower()
        if not target or plan_key not in PLAN_PRESETS:
            return None
        preset = PLAN_PRESETS[plan_key]
        with self._lock:
            for r in self.records:
                if r.get("id") == target or r.get("prefix") == target:
                    r["plan"] = plan_key
                    r["rpm_limit"] = int(preset["rpm_limit"])
                    r["quota_requests"] = int(preset["quota_requests"])
                    r["quota_tokens"] = int(preset["quota_tokens"])
                    r["revoked"] = False
                    days = int(preset["days_valid"])
                    reset_days = int(preset.get("auto_reset_days", 0))
                    now_dt = datetime.now()
                    r["expires_at"] = (now_dt + timedelta(days=days)).isoformat(timespec="seconds") if days > 0 else None
                    r["auto_reset_days"] = reset_days
                    r["reset_at"] = (now_dt + timedelta(days=reset_days)).isoformat(timespec="seconds") if reset_days > 0 else None
                    self._save_unlocked()
                    return {k: v for k, v in r.items() if k != "key_hash"}
        return None

    def topup_key(
        self,
        key_id_or_prefix: str,
        extra_requests: int = 0,
        extra_tokens: int = 0,
        extend_days: int = 0,
    ) -> Optional[Dict[str, Any]]:
        """Add request/token credits or extend validity for a customer key."""
        target = (key_id_or_prefix or "").strip()
        if not target:
            return None
        with self._lock:
            for r in self.records:
                if r.get("id") == target or r.get("prefix") == target:
                    if extra_requests > 0:
                        r["quota_requests"] = int(r.get("quota_requests", 0)) + int(extra_requests)
                    if extra_tokens > 0:
                        r["quota_tokens"] = int(r.get("quota_tokens", 0)) + int(extra_tokens)
                    if extend_days > 0:
                        base_dt = datetime.now()
                        if r.get("expires_at"):
                            try:
                                prev_dt = datetime.fromisoformat(r["expires_at"])
                                if prev_dt > base_dt:
                                    base_dt = prev_dt
                            except Exception:
                                pass
                        r["expires_at"] = (base_dt + timedelta(days=int(extend_days))).isoformat(timespec="seconds")
                    self._save_unlocked()
                    return {k: v for k, v in r.items() if k != "key_hash"}
        return None

    def record_usage(self, key_id: str, tokens_used: int = 0) -> None:
        """Record actual completion + prompt token count after serving a request."""
        if not key_id or tokens_used <= 0:
            return
        with self._lock:
            for r in self.records:
                if r.get("id") == key_id:
                    r["tokens_used"] = int(r.get("tokens_used", 0)) + int(tokens_used)
                    self._save_unlocked()
                    return

    def _maybe_refresh_period_unlocked(self, match: Dict[str, Any], now_dt: datetime) -> None:
        """Automatically reset recurring Free-tier counters once their refresh window elapses."""
        reset_days = int(match.get("auto_reset_days") or 0)
        if reset_days <= 0 and match.get("plan") == "free" and not str(match.get("label", "")).startswith("Trial:"):
            reset_days = int(PLAN_PRESETS["free"].get("auto_reset_days", 1))
            if reset_days > 0:
                match["auto_reset_days"] = reset_days
                match["expires_at"] = None
        if reset_days <= 0:
            return
        reset_raw = match.get("reset_at")
        if not reset_raw:
            match["reset_at"] = (now_dt + timedelta(days=reset_days)).isoformat(timespec="seconds")
            self._save_unlocked()
            return
        try:
            reset_dt = datetime.fromisoformat(reset_raw)
        except Exception:
            match["reset_at"] = (now_dt + timedelta(days=reset_days)).isoformat(timespec="seconds")
            self._save_unlocked()
            return
        if now_dt >= reset_dt:
            match["requests"] = 0
            match["tokens_used"] = 0
            match["reset_at"] = (now_dt + timedelta(days=reset_days)).isoformat(timespec="seconds")
            self._save_unlocked()

    def _validate_and_consume_unlocked(
        self,
        match: Optional[Dict[str, Any]],
        required_scope: str = "chat",
        consume: bool = True,
    ) -> Tuple[bool, Optional[Dict[str, Any]], str]:
        now_mono = time.monotonic()
        now_dt = datetime.now()
        if match is None:
            return False, None, "Unknown API key"
        if match.get("revoked", False):
            return False, None, "API key has been revoked"

        self._maybe_refresh_period_unlocked(match, now_dt)

        exp_raw = match.get("expires_at")
        if exp_raw:
            try:
                if now_dt > datetime.fromisoformat(exp_raw):
                    return False, None, "API key license expired"
            except Exception:
                pass

        scopes = match.get("scopes", [])
        if required_scope and required_scope not in scopes and "admin" not in scopes:
            return False, None, f"API key lacks required scope '{required_scope}'"

        q_req = int(match.get("quota_requests", 0))
        if q_req > 0 and int(match.get("requests", 0)) >= q_req:
            return False, None, f"Monthly request quota exceeded ({q_req} requests)"

        q_tok = int(match.get("quota_tokens", 0))
        if q_tok > 0 and int(match.get("tokens_used", 0)) >= q_tok:
            return False, None, f"Token quota exceeded ({q_tok} tokens)"

        if consume:
            rpm = max(1, int(match.get("rpm_limit", 60)))
            win = self._windows.setdefault(match["id"], deque())
            while win and now_mono - win[0] > 60.0:
                win.popleft()
            if len(win) >= rpm:
                return False, None, f"Rate limit exceeded ({rpm} req/min)"
            win.append(now_mono)

            match["requests"] = int(match.get("requests", 0)) + 1
            match["last_used_at"] = now_dt.isoformat(timespec="seconds")
            self._save_unlocked()
        safe_rec = {k: v for k, v in match.items() if k != "key_hash"}
        return True, safe_rec, "ok"

    def verify_key(self, raw_key: str, required_scope: str = "chat", consume: bool = True) -> Tuple[bool, Optional[Dict[str, Any]], str]:
        """Validate bearer key, expiration, quota, scope, and sliding 60-second rate limit."""
        token = (raw_key or "").strip()
        if not token.startswith("ds-hina-"):
            return False, None, "Invalid API key format (expected ds-hina-...)"
        digest = _hash_key(token)
        with self._lock:
            match = next((r for r in self.records if r.get("key_hash") == digest), None)
            return self._validate_and_consume_unlocked(match, required_scope=required_scope, consume=consume)

    def consume_key_by_id(self, key_id: str, required_scope: str = "chat") -> Tuple[bool, Optional[Dict[str, Any]], str]:
        """Enforce quota & RPM limits for a signed-in Studio user's bound API key id."""
        kid = (key_id or "").strip()
        if not kid:
            return False, None, "No bound API key"
        with self._lock:
            match = next((r for r in self.records if r.get("id") == kid), None)
            return self._validate_and_consume_unlocked(match, required_scope=required_scope, consume=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="DynamicalStudios H.I.N.A Commercial API Key Manager")
    parser.add_argument("--keys-file", type=str, default=DEFAULT_KEYS_PATH, help="Path to keys JSON store")
    parser.add_argument("--create", type=str, default="", help="Create a new API key with the given label")
    parser.add_argument("--plan", type=str, default="pro", choices=list(PLAN_PRESETS.keys()), help="Billing tier preset")
    parser.add_argument("--email", type=str, default="", help="Customer email")
    parser.add_argument("--scopes", type=str, default="chat,evolve", help="Comma-separated scopes (chat,evolve,admin)")
    parser.add_argument("--rpm", type=int, default=None, help="Override RPM limit")
    parser.add_argument("--quota-requests", type=int, default=None, help="Override max requests (0=unlimited)")
    parser.add_argument("--quota-tokens", type=int, default=None, help="Override max tokens (0=unlimited)")
    parser.add_argument("--days", type=int, default=None, help="Override license validity days (0=lifetime)")
    parser.add_argument("--list", action="store_true", help="List existing API keys")
    parser.add_argument("--revoke", type=str, default="", help="Revoke a key by id (key_xxxx) or prefix")
    parser.add_argument("--topup", type=str, default="", help="Top up key by id or prefix")
    parser.add_argument("--add-requests", type=int, default=0, help="Requests to add during --topup")
    parser.add_argument("--add-tokens", type=int, default=0, help="Tokens to add during --topup")
    parser.add_argument("--extend-days", type=int, default=0, help="Days to extend during --topup")
    args = parser.parse_args()

    mgr = HinaKeyManager(path=args.keys_file)
    if args.create:
        scopes = [s.strip() for s in args.scopes.split(",") if s.strip()]
        created = mgr.create_key(
            label=args.create,
            plan=args.plan,
            scopes=scopes,
            rpm_limit=args.rpm,
            quota_requests=args.quota_requests,
            quota_tokens=args.quota_tokens,
            expires_days=args.days,
            customer_email=args.email,
        )
        print(json.dumps(created, indent=2))
        return
    if args.topup:
        res = mgr.topup_key(
            args.topup,
            extra_requests=args.add_requests,
            extra_tokens=args.add_tokens,
            extend_days=args.extend_days,
        )
        print(json.dumps({"updated": res}, indent=2))
        return
    if args.revoke:
        ok = mgr.revoke_key(args.revoke)
        print(json.dumps({"revoked": ok, "target": args.revoke}, indent=2))
        return
    if args.list or True:
        print(json.dumps({"plans": PLAN_PRESETS, "keys": mgr.list_keys()}, indent=2))


if __name__ == "__main__":
    main()
