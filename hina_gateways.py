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
import time
import urllib.request
import uuid
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple


DEFAULT_GATEWAYS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hina_gateways.json")


class HinaGatewayRegistry:
    """Thread-safe registry for inbound webhooks & messaging bot bridges."""

    def __init__(self, path: str = DEFAULT_GATEWAYS_PATH) -> None:
        self.path = path
        self._lock = threading.RLock()
        self.gateways: Dict[str, Dict[str, Any]] = {}
        self.logs: List[Dict[str, Any]] = []
        self._daemons: Dict[str, Dict[str, Any]] = {}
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

    def poll_telegram_once(
        self,
        gid: str,
        reply_fn: Any,
        offset: int = 0,
        base_url: str = "https://api.telegram.org",
    ) -> Dict[str, Any]:
        """Pull new Telegram bot updates once and dispatch replies without a public webhook."""
        with self._lock:
            g = self.gateways.get(gid)
            if not g or g.get("platform") != "telegram" or not g.get("bot_token"):
                return {"ok": False, "error": "Telegram gateway with bot_token not found.", "processed": 0, "next_offset": offset}
            tok = str(g["bot_token"])
            prefix = str(g.get("prompt_prefix") or "")

        url = f"{base_url.rstrip('/')}/bot{tok}/getUpdates?timeout=2&offset={int(offset)}"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        updates = data.get("result") or []
        processed = 0
        next_off = offset
        for upd in updates:
            uid_num = int(upd.get("update_id", 0))
            next_off = max(next_off, uid_num + 1)
            msg = upd.get("message") or {}
            text = str(msg.get("text") or "").strip()
            chat_id = (msg.get("chat") or {}).get("id")
            if not text or chat_id is None:
                continue
            full_prompt = f"{prefix}\n{text}".strip() if prefix else text
            reply_txt = str(reply_fn(full_prompt) or "Done.")
            self.send_telegram_reply(tok, chat_id, reply_txt)
            self.record_event(gid, f"telegram:{chat_id}", text, reply_txt)
            processed += 1
        return {"ok": True, "processed": processed, "next_offset": next_off}

    def start_telegram_poller_daemon(
        self,
        gid: str,
        reply_fn: Callable[[str], str],
        interval_sec: float = 3.0,
        base_url: str = "https://api.telegram.org",
    ) -> Dict[str, Any]:
        """Run Telegram getUpdates polling continuously in a background daemon thread."""
        with self._lock:
            g = self.gateways.get(gid)
            if not g or g.get("platform") != "telegram" or not g.get("bot_token"):
                return {"ok": False, "error": "Telegram gateway with bot_token not found."}
            existing = self._daemons.get(gid)
            if existing and existing.get("running"):
                return {"ok": True, "gateway_id": gid, "status": "already_running", "processed_total": existing.get("processed_total", 0)}
            stop_ev = threading.Event()
            state: Dict[str, Any] = {
                "gateway_id": gid,
                "running": True,
                "stop_event": stop_ev,
                "offset": 0,
                "processed_total": 0,
                "last_error": "",
                "started_at": datetime.now().isoformat(timespec="seconds"),
            }
            self._daemons[gid] = state

        def _loop() -> None:
            while not stop_ev.is_set():
                try:
                    res = self.poll_telegram_once(gid, reply_fn, offset=state["offset"], base_url=base_url)
                    state["offset"] = int(res.get("next_offset", state["offset"]))
                    state["processed_total"] += int(res.get("processed", 0))
                    state["last_error"] = ""
                except Exception as exc:
                    state["last_error"] = str(exc)
                stop_ev.wait(max(1.0, float(interval_sec or 3.0)))
            state["running"] = False

        t = threading.Thread(target=_loop, daemon=True, name=f"tg-poller-{gid[:8]}")
        state["thread"] = t
        t.start()
        return {"ok": True, "gateway_id": gid, "status": "started"}

    def stop_telegram_poller_daemon(self, gid: str) -> Dict[str, Any]:
        with self._lock:
            st = self._daemons.get(gid)
            if not st:
                return {"ok": True, "gateway_id": gid, "status": "not_running"}
            ev = st.get("stop_event")
            if ev is not None:
                ev.set()
            st["running"] = False
            return {"ok": True, "gateway_id": gid, "status": "stopped", "processed_total": st.get("processed_total", 0)}

    def get_daemon_status(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "gateway_id": gid,
                    "running": bool(st.get("running")),
                    "processed_total": int(st.get("processed_total", 0)),
                    "offset": int(st.get("offset", 0)),
                    "last_error": str(st.get("last_error") or ""),
                    "started_at": str(st.get("started_at") or ""),
                }
                for gid, st in self._daemons.items()
            ]


DEFAULT_AUTOMATIONS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hina_automations.json")


class HinaAutomationScheduler:
    """Persistent interval-based autonomous job scheduler for recurring H.I.N.A tasks."""

    def __init__(self, path: str = DEFAULT_AUTOMATIONS_PATH) -> None:
        self.path = path
        self._lock = threading.RLock()
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.load()

    def load(self) -> None:
        with self._lock:
            if not os.path.isfile(self.path):
                self.jobs = {}
                return
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self.jobs = raw.get("jobs", {}) if isinstance(raw, dict) else {}
            except Exception:
                self.jobs = {}

    def _save(self) -> None:
        with self._lock:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump({"jobs": self.jobs}, f, indent=2)

    def add_job(self, user_id: str, name: str, prompt: str, interval_minutes: int = 60) -> Dict[str, Any]:
        jid = f"job_{uuid.uuid4().hex[:10]}"
        interval_sec = max(60, int(interval_minutes or 60) * 60)
        job = {
            "id": jid,
            "user_id": user_id,
            "name": str(name or "Scheduled Task").strip()[:80],
            "prompt": str(prompt or "").strip()[:1000],
            "interval_sec": interval_sec,
            "enabled": True,
            "last_run_ts": 0.0,
            "last_status": "pending",
            "last_reply": "",
            "run_count": 0,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        with self._lock:
            self.jobs[jid] = job
            self._save()
        return dict(job)

    def list_jobs(self, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self.jobs.values())
            if user_id:
                items = [j for j in items if j.get("user_id") == user_id]
            return [dict(j) for j in items]

    def delete_job(self, user_id: str, jid: str) -> bool:
        with self._lock:
            j = self.jobs.get(jid)
            if not j or j.get("user_id") != user_id:
                return False
            del self.jobs[jid]
            self._save()
            return True

    def run_due_once(self, executor_fn: Callable[[Dict[str, Any]], str], now_ts: Optional[float] = None) -> List[Dict[str, Any]]:
        now = float(now_ts if now_ts is not None else time.time())
        due: List[Dict[str, Any]] = []
        with self._lock:
            for j in self.jobs.values():
                if not j.get("enabled", True):
                    continue
                if now - float(j.get("last_run_ts", 0.0)) >= float(j.get("interval_sec", 3600)):
                    due.append(dict(j))
        ran: List[Dict[str, Any]] = []
        for job in due:
            jid = job["id"]
            try:
                reply = str(executor_fn(job) or "Done.")
                status = "ok"
            except Exception as exc:
                reply = str(exc)
                status = "error"
            with self._lock:
                cur = self.jobs.get(jid)
                if cur:
                    cur["last_run_ts"] = now
                    cur["last_status"] = status
                    cur["last_reply"] = reply[:500]
                    cur["run_count"] = int(cur.get("run_count", 0)) + 1
                    self._save()
                    ran.append(dict(cur))
        return ran

    def start(self, executor_fn: Callable[[Dict[str, Any]], str], poll_sec: float = 15.0) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_ev.clear()

        def _loop() -> None:
            while not self._stop_ev.is_set():
                try:
                    self.run_due_once(executor_fn)
                except Exception:
                    pass
                self._stop_ev.wait(max(5.0, float(poll_sec)))

        self._thread = threading.Thread(target=_loop, daemon=True, name="hina-scheduler")
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
