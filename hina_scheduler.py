"""
H.I.N.A Cron & Timer Scheduler — Persistent Background Task Execution
======================================================================
DynamicalStudios Pvt Ltd

Supports 5-field cron expressions (`*/15 * * * *`, `0 9 * * *`), interval rules
(`every 10m`, `every 2h`), daily schedules (`daily 09:30`), and one-shot timers
(`in 5m`), waking a background daemon every 15s to run prompts & log results.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple


DEFAULT_CRON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hina_cron_jobs.json")


def _cron_field_matches(field: str, val: int, lo: int, hi: int) -> bool:
    for part in field.split(","):
        part = part.strip()
        if not part:
            continue
        step = 1
        if "/" in part:
            base, s_raw = part.split("/", 1)
            step = max(1, int(s_raw))
        else:
            base = part
        if base == "*":
            if (val - lo) % step == 0:
                return True
        elif "-" in base:
            a, b = base.split("-", 1)
            ai, bi = int(a), int(b)
            if ai <= val <= bi and (val - ai) % step == 0:
                return True
        else:
            if int(base) == val:
                return True
    return False


def cron_matches_dt(expr: str, dt: datetime) -> bool:
    """Return True if a standard 5-field cron expression matches `dt`."""
    parts = (expr or "").strip().split()
    if len(parts) != 5:
        return False
    m_f, h_f, dom_f, mon_f, dow_f = parts
    # Convert Python weekday (Mon=0..Sun=6) to standard cron (Sun=0..Sat=6)
    cron_dow = (dt.weekday() + 1) % 7
    try:
        return (
            _cron_field_matches(m_f, dt.minute, 0, 59)
            and _cron_field_matches(h_f, dt.hour, 0, 23)
            and _cron_field_matches(dom_f, dt.day, 1, 31)
            and _cron_field_matches(mon_f, dt.month, 1, 12)
            and _cron_field_matches(dow_f, cron_dow, 0, 6)
        )
    except Exception:
        return False


def parse_schedule_spec(spec: str, now_ts: Optional[float] = None) -> Tuple[bool, Dict[str, Any]]:
    """Parse cron, interval (`every 15m`), daily (`daily 09:00`), or one-shot (`in 5m`)."""
    raw = (spec or "").strip()
    low = raw.lower()
    ts = now_ts if now_ts is not None else time.time()

    m_in = re.fullmatch(r"in\s+(\d+)\s*(s|sec|secs|m|min|mins|h|hr|hrs)", low)
    if m_in:
        amt = max(5, int(m_in.group(1)))
        unit = m_in.group(2)[0]
        sec = amt * (3600 if unit == "h" else (60 if unit == "m" else 1))
        return True, {"kind": "once", "spec": raw, "next_run_ts": ts + sec, "interval_sec": 0, "max_runs": 1}

    m_ev = re.fullmatch(r"every\s+(\d+)\s*(s|sec|secs|m|min|mins|h|hr|hrs)", low)
    if m_ev:
        amt = max(1, int(m_ev.group(1)))
        unit = m_ev.group(2)[0]
        sec = max(30, amt * (3600 if unit == "h" else (60 if unit == "m" else 1)))
        return True, {"kind": "interval", "spec": raw, "interval_sec": sec, "next_run_ts": ts + sec, "max_runs": 0}

    m_daily = re.fullmatch(r"daily\s+(\d{1,2}):(\d{2})", low)
    if m_daily:
        hh, mm = int(m_daily.group(1)), int(m_daily.group(2))
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return True, {"kind": "cron", "spec": f"{mm} {hh} * * *", "interval_sec": 0, "max_runs": 0}
        return False, {"error": "Invalid HH:MM time for daily schedule"}

    parts = raw.split()
    if len(parts) == 5:
        try:
            # Quick syntax validation on current time
            cron_matches_dt(raw, datetime.fromtimestamp(ts))
            return True, {"kind": "cron", "spec": raw, "interval_sec": 0, "max_runs": 0}
        except Exception:
            pass
    return False, {"error": "Invalid schedule. Use 5-field cron ('*/15 * * * *'), 'every 30m', 'daily 09:00', or 'in 5m'."}


class HinaCronScheduler:
    """Thread-safe persistent background cron/timer runner."""

    def __init__(
        self,
        path: str = DEFAULT_CRON_PATH,
        runner_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
        start_daemon: bool = False,
    ) -> None:
        self.path = path
        self.runner_fn = runner_fn
        self._lock = threading.RLock()
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.load()
        if start_daemon:
            self.start()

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

    def save(self) -> None:
        with self._lock:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump({"jobs": self.jobs}, f, indent=2)

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_evt.clear()
            self._thread = threading.Thread(target=self._loop, name="HinaCronWorker", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()

    def add_job(self, name: str, schedule: str, prompt: str, owner_id: str = "local") -> Tuple[bool, Dict[str, Any]]:
        if not (prompt or "").strip():
            return False, {"error": "Missing automation prompt"}
        ok, parsed = parse_schedule_spec(schedule)
        if not ok:
            return False, parsed
        jid = "job_" + uuid.uuid4().hex[:10]
        rec: Dict[str, Any] = {
            "id": jid,
            "owner_id": owner_id,
            "name": (name or prompt[:36]).strip(),
            "schedule": schedule.strip(),
            "kind": parsed["kind"],
            "spec": parsed["spec"],
            "interval_sec": parsed.get("interval_sec", 0),
            "next_run_ts": parsed.get("next_run_ts", 0),
            "max_runs": parsed.get("max_runs", 0),
            "prompt": prompt.strip(),
            "enabled": True,
            "run_count": 0,
            "last_minute_key": "",
            "last_run": "",
            "last_reply": "",
            "last_status": "scheduled",
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        with self._lock:
            self.jobs[jid] = rec
            self.save()
        return True, dict(rec)

    def list_jobs(self, owner_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self.jobs.values())
            if owner_id is not None:
                items = [j for j in items if j.get("owner_id") == owner_id]
            items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
            return [dict(j) for j in items]

    def toggle_job(self, job_id: str, owner_id: Optional[str] = None) -> Tuple[bool, Optional[Dict[str, Any]]]:
        with self._lock:
            job = self.jobs.get(job_id)
            if not job or (owner_id is not None and job.get("owner_id") != owner_id):
                return False, None
            job["enabled"] = not bool(job.get("enabled", True))
            self.save()
            return True, dict(job)

    def delete_job(self, job_id: str, owner_id: Optional[str] = None) -> bool:
        with self._lock:
            job = self.jobs.get(job_id)
            if not job or (owner_id is not None and job.get("owner_id") != owner_id):
                return False
            self.jobs.pop(job_id, None)
            self.save()
            return True

    def tick(self, now_ts: Optional[float] = None) -> List[Dict[str, Any]]:
        """Check all enabled jobs once and execute any whose schedule is due."""
        ts = now_ts if now_ts is not None else time.time()
        dt = datetime.fromtimestamp(ts)
        min_key = dt.strftime("%Y-%m-%d %H:%M")
        due_jobs: List[Dict[str, Any]] = []

        with self._lock:
            for job in self.jobs.values():
                if not job.get("enabled", True):
                    continue
                kind = job.get("kind")
                is_due = False
                if kind == "once":
                    is_due = ts >= float(job.get("next_run_ts") or 0) and int(job.get("run_count") or 0) == 0
                elif kind == "interval":
                    is_due = ts >= float(job.get("next_run_ts") or 0)
                elif kind == "cron":
                    if job.get("last_minute_key") != min_key and cron_matches_dt(str(job.get("spec", "")), dt):
                        is_due = True
                if is_due:
                    job["last_minute_key"] = min_key
                    if kind == "interval":
                        job["next_run_ts"] = ts + max(30, int(job.get("interval_sec") or 60))
                    due_jobs.append(dict(job))

        executed: List[Dict[str, Any]] = []
        for job in due_jobs:
            reply_txt = ""
            status = "ok"
            try:
                if self.runner_fn is not None:
                    reply_txt = str(self.runner_fn(job) or "")
                else:
                    reply_txt = f"Executed scheduled task: {job['prompt']}"
            except Exception as exc:
                status = "error"
                reply_txt = str(exc)
            with self._lock:
                cur = self.jobs.get(job["id"])
                if cur:
                    cur["run_count"] = int(cur.get("run_count") or 0) + 1
                    cur["last_run"] = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
                    cur["last_reply"] = reply_txt[:600]
                    cur["last_status"] = status
                    if cur.get("max_runs") and cur["run_count"] >= int(cur["max_runs"]):
                        cur["enabled"] = False
                    self.save()
                    executed.append(dict(cur))
        return executed

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                self.tick()
            except Exception:
                pass
            self._stop_evt.wait(15.0)
