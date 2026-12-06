"""
H.I.N.A Omnichannel Gateways & Inbound Event Webhooks
=====================================================
DynamicalStudios Pvt Ltd

Routes external messaging platforms (Telegram Bot webhooks, Discord/Slack
outgoing webhooks, GitHub/alert event webhooks) safely into tenant H.I.N.A agents.
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
import threading
import urllib.request
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_GATEWAYS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hina_gateways.json")


class HinaGatewayRegistry:
    """Thread-safe registry for inbound webhooks & messaging bot bridges."""

    def __init__(self, path: str = DEFAULT_GATEWAYS_PATH) -> None:
        self.path = path
        self._lock = threading.RLock()
        self.gateways: Dict[str, Dict[str, Any]] = {}
        self.logs: List[Dict[str, Any]] = []
        self.load()

    def load(self) -> None:
        with self._lock:
            if not os.path.isfile(self.path):
                self.gateways = {}
                self.logs = []
                return
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self.gateways = raw.get("gateways", {}) if isinstance(raw, dict) else {}
                self.logs = raw.get("logs", []) if isinstance(raw, dict) else []
            except Exception:
                self.gateways = {}
                self.logs = []

    def save(self) -> None:
        with self._lock:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump({"gateways": self.gateways, "logs": self.logs[-60:]}, f, indent=2)

    def create_gateway(
        self,
        owner_id: str,
        name: str,
        platform: str = "webhook",
        bot_token: str = "",
        prompt_prefix: str = "",
        bot_id: str = "",
    ) -> Dict[str, Any]:
        gid = "gw_" + uuid.uuid4().hex[:10]
        sec = "hwh_" + secrets.token_urlsafe(16)
        rec = {
            "id": gid,
            "owner_id": owner_id,
            "name": (name or platform or "Webhook").strip()[:48],
            "platform": (platform or "webhook").strip().lower(),
            "secret": sec,
            "bot_token": (bot_token or "").strip(),
            "prompt_prefix": (prompt_prefix or "").strip(),
            "bot_id": (bot_id or "").strip(),
            "enabled": True,
            "events": 0,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        with self._lock:
            self.gateways[gid] = rec
            self.save()
        pub = self._public_rec(rec)
        pub["secret"] = sec  # Shown once upon creation
        return pub

    @staticmethod
    def _public_rec(rec: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": rec["id"],
            "name": rec["name"],
            "platform": rec["platform"],
            "webhook_path": f"/api/gateways/inbound/{rec['id']}",
            "enabled": bool(rec.get("enabled", True)),
            "has_bot_token": bool(rec.get("bot_token")),
            "events": int(rec.get("events", 0)),
            "created_at": rec.get("created_at", ""),
        }

    def list_gateways(self, owner_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = [self._public_rec(g) for g in self.gateways.values() if g.get("owner_id") == owner_id]
            rows.sort(key=lambda r: r.get("created_at", ""), reverse=True)
            return rows

    def list_logs(self, owner_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(l) for l in reversed(self.logs) if l.get("owner_id") == owner_id][:20]

    def delete_gateway(self, gid: str, owner_id: str) -> bool:
        with self._lock:
            g = self.gateways.get(gid)
            if not g or g.get("owner_id") != owner_id:
                return False
            self.gateways.pop(gid, None)
            self.save()
            return True

    def verify_inbound(self, gid: str, provided_secret: str) -> Tuple[bool, Optional[Dict[str, Any]]]:
        with self._lock:
            g = self.gateways.get(gid)
            if not g or not g.get("enabled", True):
                return False, None
            if not provided_secret or not hmac.compare_digest(provided_secret.strip(), str(g.get("secret", ""))):
                return False, None
            return True, dict(g)

    def record_event(self, gid: str, source: str, message: str, reply: str) -> None:
        with self._lock:
            g = self.gateways.get(gid)
            owner = g.get("owner_id", "local") if g else "local"
            if g:
                g["events"] = int(g.get("events", 0)) + 1
            self.logs.append({
                "gateway_id": gid,
                "owner_id": owner,
                "source": source,
                "message": message[:240],
                "reply": reply[:400],
                "at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            })
            self.save()

    @staticmethod
    def send_telegram_reply(bot_token: str, chat_id: Any, text: str) -> None:
        if not bot_token or not chat_id or not text:
            return
        url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        req = urllib.request.Request(
            url,
            data=json.dumps({"chat_id": chat_id, "text": text[:4000]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8):
                pass
        except Exception:
            pass
