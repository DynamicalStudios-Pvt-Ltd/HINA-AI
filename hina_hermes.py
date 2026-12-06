"""
H.I.N.A Hermes-Class Core Engine: Memory, SQLite FTS5 Recall, Skill Playbooks,
SOUL.md Context, Process Manager, Todo Board & Tirith Security Guard
==============================================================================
DynamicalStudios Pvt Ltd
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_HERMES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hermes_store")

MEMORY_CHAR_CAP = 4000
USER_CHAR_CAP = 3000

_DANGEROUS_SHELL_PATTERNS = (
    r"\bformat\s+[a-z]:",
    r"\bdel\s+/[sqf]",
    r"\brd\s+/s",
    r"\brmdir\s+/s",
    r"remove-item\s+.*-recurse\s+[a-z]:\\",
    r"\bshutdown\b",
    r"\bbcdedit\b",
    r"\bdiskpart\b",
    r"\breg\s+delete\b",
    r"(?:curl|irm|iwr|wget)\b[^|\n]*\|\s*(?:iex|invoke-expression|sh|bash)",
    r"\bmkfs\b",
    r":\(\)\{\s*:\|\:&\s*\};:",
)


def check_command_safety(cmd: str) -> Tuple[bool, str]:
    """Tirith-inspired shell command safety guard returning (allowed, reason)."""
    raw = (cmd or "").strip()
    if not raw:
        return False, "Empty command."
    low = raw.lower()
    for pat in _DANGEROUS_SHELL_PATTERNS:
        if re.search(pat, low):
            return False, f"Tirith guardrail blocked high-risk command matching `{pat}`."
    return True, ""


class HinaHermesMemory:
    """Persistent bounded MEMORY.md & USER.md Markdown store + repo SOUL.md loader."""

    def __init__(self, root_dir: str = DEFAULT_HERMES_DIR) -> None:
        self.root_dir = root_dir
        self._lock = threading.RLock()
        os.makedirs(self.root_dir, exist_ok=True)
        self.memory_path = os.path.join(self.root_dir, "MEMORY.md")
        self.user_path = os.path.join(self.root_dir, "USER.md")
        self.soul_path = os.path.join(self.root_dir, "SOUL.md")
        self._ensure_defaults()

    def _ensure_defaults(self) -> None:
        with self._lock:
            if not os.path.isfile(self.memory_path):
                self._write_capped(
                    self.memory_path,
                    "# H.I.N.A Persistent Memory\n- Architecture: H.I.N.A AI Studio by DynamicalStudios Pvt Ltd.\n",
                    MEMORY_CHAR_CAP,
                )
            if not os.path.isfile(self.user_path):
                self._write_capped(
                    self.user_path,
                    "# User Profile & Preferences\n- Address user warmly and concisely.\n",
                    USER_CHAR_CAP,
                )

    @staticmethod
    def _write_capped(path: str, text: str, cap: int) -> str:
        clean = (text or "").strip()
        if len(clean) > cap:
            clean = clean[-cap:]
        with open(path, "w", encoding="utf-8") as f:
            f.write(clean + "\n")
        return clean

    def read_file(self, which: str = "MEMORY.md") -> str:
        name = os.path.basename((which or "MEMORY.md").strip()).upper()
        target = self.user_path if "USER" in name else (self.soul_path if "SOUL" in name else self.memory_path)
        with self._lock:
            if not os.path.isfile(target):
                return ""
            with open(target, "r", encoding="utf-8", errors="replace") as f:
                return f.read().strip()

    def update_file(self, which: str, action: str, content: str) -> str:
        name = os.path.basename((which or "MEMORY.md").strip()).upper()
        if "USER" in name:
            target, cap = self.user_path, USER_CHAR_CAP
        elif "SOUL" in name:
            target, cap = self.soul_path, MEMORY_CHAR_CAP
        else:
            target, cap = self.memory_path, MEMORY_CHAR_CAP
        act = (action or "append").strip().lower()
        body = (content or "").strip()
        with self._lock:
            cur = self.read_file(which)
            if act == "replace":
                saved = self._write_capped(target, body, cap)
            elif act == "clear":
                saved = self._write_capped(target, "", cap)
            else:
                line = f"- {body}" if body and not body.startswith(("-", "#", "*")) else body
                combined = f"{cur}\n{line}".strip() if cur else line
                saved = self._write_capped(target, combined, cap)
            return f"Updated {os.path.basename(target)} ({len(saved)}/{cap} chars)."

    @staticmethod
    def load_project_context(workspace_root: Optional[str]) -> str:
        """Auto-load SOUL.md / .hina/SOUL.md / AGENTS.md / .hina/context.md from an opened repo."""
        if not workspace_root or not os.path.isdir(workspace_root):
            return ""
        chunks: List[str] = []
        candidates = (
            os.path.join(workspace_root, ".hina", "SOUL.md"),
            os.path.join(workspace_root, ".hina", "context.md"),
            os.path.join(workspace_root, "SOUL.md"),
            os.path.join(workspace_root, "AGENTS.md"),
        )
        for p in candidates:
            if os.path.isfile(p):
                try:
                    with open(p, "r", encoding="utf-8", errors="replace") as f:
                        txt = f.read(1600).strip()
                    if txt:
                        rel = os.path.relpath(p, workspace_root)
                        chunks.append(f"[{rel}]\n{txt}")
                except Exception:
                    continue
        return "\n\n".join(chunks)[:2400]

    def build_prompt_context(self, workspace_root: Optional[str] = None) -> str:
        parts: List[str] = []
        mem = self.read_file("MEMORY.md")
        usr = self.read_file("USER.md")
        soul = self.read_file("SOUL.md")
        repo = self.load_project_context(workspace_root)
        if soul:
            parts.append(f"[SOUL.md]\n{soul[:1200]}")
        if mem:
            parts.append(f"[MEMORY.md]\n{mem[:1400]}")
        if usr:
            parts.append(f"[USER.md]\n{usr[:1000]}")
        if repo:
            parts.append(f"[Project Context]\n{repo}")
        return "\n\n".join(parts)


class HinaSessionFTS:
    """Built-in SQLite FTS5 cross-session keyword recall engine (no vector DB needed)."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path or os.path.join(DEFAULT_HERMES_DIR, "hina_sessions.db")
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS sessions_fts USING fts5(owner_id, session_id, title, role, content, created_at)"
                )
                conn.commit()
            finally:
                conn.close()

    def index_turn(self, owner_id: str, session_id: str, title: str, role: str, content: str, created_at: str = "") -> None:
        txt = (content or "").strip()
        if not txt:
            return
        ts_str = created_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT INTO sessions_fts (owner_id, session_id, title, role, content, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (owner_id or "local", session_id or "default", title or "Chat", role or "user", txt[:4000], ts_str),
                )
                conn.commit()
            finally:
                conn.close()

    def search(self, query: str, owner_id: Optional[str] = None, limit: int = 6) -> List[Dict[str, Any]]:
        tokens = [re.sub(r"[^a-zA-Z0-9_]", "", tok) for tok in (query or "").split()]
        tokens = [t for t in tokens if t]
        if not tokens:
            return []
        fts_query = " OR ".join(tokens[:8])
        with self._lock:
            conn = self._connect()
            try:
                if owner_id is not None:
                    rows = conn.execute(
                        "SELECT session_id, title, role, snippet(sessions_fts, 4, '[', ']', '...', 18), created_at "
                        "FROM sessions_fts WHERE sessions_fts MATCH ? AND owner_id = ? ORDER BY bm25(sessions_fts) LIMIT ?",
                        (fts_query, owner_id, max(1, min(20, int(limit)))),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT session_id, title, role, snippet(sessions_fts, 4, '[', ']', '...', 18), created_at "
                        "FROM sessions_fts WHERE sessions_fts MATCH ? ORDER BY bm25(sessions_fts) LIMIT ?",
                        (fts_query, max(1, min(20, int(limit)))),
                    ).fetchall()
                return [
                    {"session_id": r[0], "title": r[1], "role": r[2], "excerpt": r[3], "created_at": r[4]}
                    for r in rows
                ]
            except Exception:
                return []
            finally:
                conn.close()


class HinaSkillStore:
    """Autonomous SKILL.md playbook repository & lifecycle Curator (7/30/90-day rules)."""

    STARTER_SKILLS: Tuple[Dict[str, str], ...] = (
        {
            "name": "generate-fresh-ideas",
            "description": "Turns existing ideas or drafts into 5 fresh angles, hooks, and content directions.",
            "content": "When generating ideas on any topic:\n1. Produce 5 distinct directions (contrarian, practical tutorial, visual story, data-driven, and quick-win).\n2. Explain the audience hook for each.",
        },
        {
            "name": "match-my-writing-style",
            "description": "Always-on style guide that matches your preferred tone, rhythm, and conciseness.",
            "content": "Match the user's tone and USER.md preferences:\n1. Avoid generic corporate filler.\n2. Keep sentences direct, concrete, and formatted cleanly.",
        },
        {
            "name": "focus-my-energy",
            "description": "Matches tasks to your current energy level and cuts low-impact busywork.",
            "content": "When asked to plan or prioritize work:\n1. Group tasks into High Impact, Quick Wins (<15 min), and Defer/Drop.\n2. Recommend the single best next step right now.",
        },
        {
            "name": "get-more-perspectives",
            "description": "Convenes a virtual advisory panel (Engineer, Designer, Founder, Customer) on your idea.",
            "content": "Evaluate the user's proposal from 4 perspectives:\n1. Systems Engineer\n2. Product Designer\n3. Startup Founder\n4. First-Time User\nSynthesize one balanced decision.",
        },
        {
            "name": "prep-for-meetings",
            "description": "Scans notes, tasks, and open threads into a 1-page briefing and talking points.",
            "content": "Prepare a concise pre-meeting brief:\n1. Key Context & Decisions Needed\n2. Open Risks / Questions\n3. Recommended Opening Talking Points.",
        },
    )

    def __init__(self, skills_dir: Optional[str] = None, seed_starters: bool = False) -> None:
        self.skills_dir = skills_dir or os.path.join(DEFAULT_HERMES_DIR, "skills")
        self._lock = threading.RLock()
        os.makedirs(self.skills_dir, exist_ok=True)
        self._meta_path = os.path.join(self.skills_dir, "_registry.json")
        self._meta: Dict[str, Dict[str, Any]] = {}
        self._load_meta()
        if seed_starters:
            self.seed_starter_skills()

    def seed_starter_skills(self) -> None:
        with self._lock:
            changed = False
            for item in self.STARTER_SKILLS:
                slug = self._slug(item["name"])
                if slug not in self._meta:
                    rec = self.save_skill(item["name"], item["content"], description=item["description"], tags=["starter"])
                    rec["starter"] = True
                    rec["enabled"] = True
                    self._meta[slug] = rec
                    changed = True
            if changed:
                self._save_meta()

    def toggle_skill(self, name: str) -> Optional[Dict[str, Any]]:
        slug = self._slug(name)
        with self._lock:
            rec = self._meta.get(slug)
            if not rec:
                return None
            cur = bool(rec.get("enabled", True))
            rec["enabled"] = not cur
            rec["status"] = "active" if rec["enabled"] else "disabled"
            self._save_meta()
            return dict(rec)

    def _load_meta(self) -> None:
        with self._lock:
            if os.path.isfile(self._meta_path):
                try:
                    with open(self._meta_path, "r", encoding="utf-8") as f:
                        self._meta = json.load(f) or {}
                    return
                except Exception:
                    pass
            self._meta = {}

    def _save_meta(self) -> None:
        with self._lock:
            with open(self._meta_path, "w", encoding="utf-8") as f:
                json.dump(self._meta, f, indent=2)

    @staticmethod
    def _slug(name: str) -> str:
        s = re.sub(r"[^a-zA-Z0-9_\-]", "-", (name or "").strip().lower()).strip("-")
        return s[:48] or "skill"

    def save_skill(self, name: str, content: str, description: str = "", tags: Optional[List[str]] = None) -> Dict[str, Any]:
        slug = self._slug(name)
        sdir = os.path.join(self.skills_dir, slug)
        fpath = os.path.join(sdir, "SKILL.md")
        now_ts = time.time()
        with self._lock:
            os.makedirs(sdir, exist_ok=True)
            body = (content or "").strip()
            if not body.startswith("---"):
                tag_str = ", ".join(tags or ["workflow"])
                desc = (description or body.splitlines()[0] if body else slug)[:140]
                body = f"---\nname: {name.strip()}\ndescription: {desc}\ntags: [{tag_str}]\n---\n\n{body}"
            with open(fpath, "w", encoding="utf-8") as f:
                f.write(body + "\n")
            prev = self._meta.get(slug, {})
            rec = {
                "slug": slug,
                "name": name.strip() or slug,
                "description": (description or prev.get("description") or name).strip()[:140],
                "status": "active",
                "created_at": prev.get("created_at") or now_ts,
                "updated_at": now_ts,
                "last_used_at": now_ts,
                "use_count": int(prev.get("use_count", 0)) + 1,
                "path": fpath,
            }
            self._meta[slug] = rec
            self._save_meta()
            return dict(rec)

    def read_skill(self, name: str) -> Optional[str]:
        slug = self._slug(name)
        fpath = os.path.join(self.skills_dir, slug, "SKILL.md")
        with self._lock:
            if not os.path.isfile(fpath):
                return None
            if slug in self._meta:
                self._meta[slug]["last_used_at"] = time.time()
                self._meta[slug]["use_count"] = int(self._meta[slug].get("use_count", 0)) + 1
                self._save_meta()
            with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                return f.read()

    def list_skills(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(v) for v in self._meta.values()]

    def delete_skill(self, name: str) -> bool:
        slug = self._slug(name)
        with self._lock:
            removed = self._meta.pop(slug, None) is not None
            fpath = os.path.join(self.skills_dir, slug, "SKILL.md")
            if os.path.isfile(fpath):
                os.remove(fpath)
            if removed:
                self._save_meta()
            return removed

    def run_curator(self, now_ts: Optional[float] = None) -> Dict[str, Any]:
        """7-day active audit, 30-day stale marker, 90-day auto-archive maintenance cycle."""
        ts = now_ts if now_ts is not None else time.time()
        day = 86400.0
        reviewed, stale, archived = 0, 0, 0
        with self._lock:
            for slug, rec in self._meta.items():
                reviewed += 1
                age_days = (ts - float(rec.get("last_used_at") or rec.get("updated_at") or ts)) / day
                if age_days >= 90.0:
                    rec["status"] = "archived"
                    archived += 1
                elif age_days >= 30.0:
                    rec["status"] = "stale"
                    stale += 1
                else:
                    rec["status"] = "active"
            self._save_meta()
        return {"reviewed": reviewed, "stale": stale, "archived": archived, "active": reviewed - stale - archived}


class HinaTodoBoard:
    """Tracks multi-step agent checklists per owner/session."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._boards: Dict[str, List[Dict[str, Any]]] = {}

    def manage(self, action: str, owner_id: str = "local", items: Optional[List[Any]] = None, index: Optional[int] = None) -> List[Dict[str, Any]]:
        act = (action or "list").strip().lower()
        with self._lock:
            board = self._boards.setdefault(owner_id, [])
            if act == "set" and isinstance(items, list):
                board = []
                for it in items[:25]:
                    if isinstance(it, dict):
                        board.append({"title": str(it.get("title", "")).strip(), "status": str(it.get("status", "pending"))})
                    else:
                        board.append({"title": str(it).strip(), "status": "pending"})
                self._boards[owner_id] = [b for b in board if b["title"]]
            elif act == "toggle" and index is not None:
                if 0 <= int(index) < len(board):
                    cur = board[int(index)]["status"]
                    board[int(index)]["status"] = "done" if cur != "done" else "pending"
            elif act == "clear":
                self._boards[owner_id] = []
            return [dict(x) for x in self._boards.get(owner_id, [])]


class HinaProcessManager:
    """Manages long-running background workspace commands cleanly (process_manage)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._procs: Dict[str, Dict[str, Any]] = {}

    def start(self, command: str, cwd: str) -> Tuple[bool, str]:
        ok, err = check_command_safety(command)
        if not ok:
            return False, err
        pid = "proc_" + uuid.uuid4().hex[:8]
        proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-Command", command],
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        buf: List[str] = []

        def _reader() -> None:
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    with self._lock:
                        buf.append(line.rstrip("\r\n"))
                        if len(buf) > 200:
                            del buf[:-160]
            except Exception:
                pass
            finally:
                try:
                    if proc.stdout is not None:
                        proc.stdout.close()
                except Exception:
                    pass

        threading.Thread(target=_reader, daemon=True, name=f"HinaProc-{pid}").start()
        with self._lock:
            self._procs[pid] = {"proc": proc, "command": command, "lines": buf, "started_at": time.time()}
        return True, pid

    def status(self, pid: str) -> Dict[str, Any]:
        with self._lock:
            rec = self._procs.get(pid)
            if not rec:
                return {"error": f"Unknown process id: {pid}"}
            rc = rec["proc"].poll()
            return {
                "id": pid,
                "command": rec["command"],
                "running": rc is None,
                "returncode": rc,
                "tail": "\n".join(rec["lines"][-30:]),
            }

    def list_all(self) -> List[Dict[str, Any]]:
        with self._lock:
            pids = list(self._procs.keys())
        return [self.status(p) for p in pids]

    def kill(self, pid: str) -> bool:
        with self._lock:
            rec = self._procs.get(pid)
            if not rec:
                return False
            proc = rec["proc"]
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        return True
