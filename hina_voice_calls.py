"""Two-Way Live Voice & Twilio Phone Call Engine for H.I.N.A AI Studio."""

from __future__ import annotations

import base64
import json
import os
import sqlite3
import time
import urllib.parse
import urllib.request
import uuid
import xml.sax.saxutils as xml_esc
from typing import Any, Callable, Dict, List


class HinaVoiceCallStore:
    """Manages bidirectional live browser/desktop calls and Twilio outbound/TwiML calls."""

    DEFAULT_SYSTEM = (
        "You are H.I.N.A, a crisp, friendly voice assistant on a live phone/voice call. "
        "Keep responses to 1-3 clear spoken sentences with zero markdown or bullet formatting."
    )

    def __init__(self, db_path: str = os.path.join("datasets", "hina_voice_calls.db")) -> None:
        self.db_path = os.path.abspath(db_path)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        with self._conn() as c:
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS call_sessions (
                    id TEXT PRIMARY KEY,
                    user_id TEXT DEFAULT '',
                    direction TEXT NOT NULL,
                    peer_label TEXT DEFAULT '',
                    status TEXT NOT NULL,
                    transcript_json TEXT DEFAULT '[]',
                    started_at REAL NOT NULL,
                    ended_at REAL DEFAULT 0
                )
                """
            )

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL;")
        return c

    def start_call(self, direction: str = "webrtc", peer_label: str = "Live Studio Call", user_id: str = "") -> Dict[str, Any]:
        cid = f"call_{uuid.uuid4().hex[:8]}"
        now = time.time()
        with self._conn() as c:
            c.execute(
                "INSERT INTO call_sessions (id, user_id, direction, peer_label, status, transcript_json, started_at) VALUES (?, ?, ?, ?, 'active', '[]', ?)",
                (cid, user_id, direction, peer_label, now),
            )
        return {"id": cid, "direction": direction, "peer_label": peer_label, "status": "active", "started_at": now}

    def process_turn(self, call_id: str, speech: str, reply_fn: Optional[Callable[[str], str]] = None) -> Dict[str, Any]:
        with self._conn() as c:
            row = c.execute("SELECT * FROM call_sessions WHERE id = ?", (call_id,)).fetchone()
        if not row:
            raise KeyError(f"Unknown call '{call_id}'")
        if row["status"] == "ended":
            raise RuntimeError(f"Call '{call_id}' already ended.")
        clean = " ".join((speech or "").strip().split())
        if not clean:
            return {"ok": False, "error": "Empty speech input"}
        tr = json.loads(row["transcript_json"] or "[]")
        ctx_prompt = "\n".join(f"{t['speaker']}: {t['text']}" for t in tr[-6:]) + f"\nCaller: {clean}"
        reply = reply_fn(ctx_prompt) if reply_fn else f"Got it: {clean}. How should I proceed?"
        now = time.time()
        tr.append({"speaker": "caller", "text": clean, "ts": now})
        tr.append({"speaker": "hina", "text": reply, "ts": now})
        with self._conn() as c:
            c.execute("UPDATE call_sessions SET transcript_json = ? WHERE id = ?", (json.dumps(tr, ensure_ascii=False), call_id))
        return {"ok": True, "call_id": call_id, "reply": reply, "transcript": tr}

    def end_call(self, call_id: str) -> Dict[str, Any]:
        now = time.time()
        with self._conn() as c:
            c.execute("UPDATE call_sessions SET status = 'ended', ended_at = ? WHERE id = ?", (now, call_id))
        return {"ok": True, "call_id": call_id, "status": "ended"}

    def list_calls(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM call_sessions ORDER BY started_at DESC LIMIT ?", (limit,)).fetchall()
        return [{**dict(r), "transcript": json.loads(r["transcript_json"] or "[]")} for r in rows]

    @staticmethod
    def build_twiml(spoken_text: str, action_url: str = "/api/v3/voice/twiml") -> str:
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            "<Response>\n"
            f'  <Gather input="speech" action="{xml_esc.escape(action_url)}" method="POST" speechTimeout="auto">\n'
            f'    <Say voice="Polly.Joanna-Neural">{xml_esc.escape(spoken_text)}</Say>\n'
            "  </Gather>\n"
            "</Response>"
        )

    def place_twilio_outbound(
        self,
        to_number: str,
        twiml_url: str,
        account_sid: str,
        auth_token: str,
        from_number: str,
        base_url: str = "https://api.twilio.com/2010-04-01",
    ) -> Dict[str, Any]:
        basic = base64.b64encode(f"{account_sid}:{auth_token}".encode("utf-8")).decode("ascii")
        data = urllib.parse.urlencode({"To": to_number, "From": from_number, "Url": twiml_url}).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/Accounts/{account_sid}/Calls.json",
            data=data,
            headers={"Authorization": f"Basic {basic}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        sess = self.start_call(direction="outbound", peer_label=to_number)
        return {"ok": True, "session": sess, "twilio_sid": info.get("sid", "")}
