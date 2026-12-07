"""
H.I.N.A v3.2 Desktop Workspace & PC Task App (DynamicalStudios Pvt Ltd)
=======================================================================
Standalone native desktop window (`pywebview 6.2`) giving the local owner
Antigravity-style workspace file exploration, multi-step autonomous coding,
local PowerShell terminal execution, RTX 3060 image generation, Zira female
voice, and optional Windows GUI/app control — completely separated from the
remote `safe_mode=True` public web server (`hina_server.py`).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import multiprocessing
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse


def _boot_log(msg: str) -> None:
    try:
        p = os.path.join(tempfile.gettempdir(), "hina_desktop_boot.log")
        with open(p, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
    except Exception:
        pass


if getattr(sys, "frozen", False):
    _frozen_data = os.path.join(os.path.expanduser("~"), ".hina_desktop")
    os.makedirs(_frozen_data, exist_ok=True)
    os.environ.setdefault("HINA_DATA_DIR", _frozen_data)
    _boot_log(f"Frozen boot started pid={os.getpid()} exe={sys.executable}")

from hina_agents import BUILTIN_AGENTS, HinaAgentOrchestrator
from hina_auth import default_user_settings
from hina_browser import HinaBrowserController
from hina_docs import DOCS_DIR, create_document
from hina_gateways import DEFAULT_GATEWAYS_PATH, HinaGatewayRegistry
from hina_hermes import DEFAULT_HERMES_DIR, HinaHermesMemory, HinaProcessManager, HinaSessionFTS, HinaSkillStore, HinaTodoBoard
from hina_jarvis import HinaJarvis, PRO_IMAGE_READY, PRO_LLM_READY, get_shared_pro_engine, _live_web_lookup
from hina_keys import PLAN_PRESETS
from hina_mcp import DEFAULT_MCP_PATH, HinaMcpRegistry
from hina_plugins import PLUGIN_CATALOG, _is_safe_public_url
from hina_policy import HinaPolicyEngine
from hina_providers import PROVIDER_META, list_models_for_client, mask_secret
from hina_scheduler import DEFAULT_CRON_PATH, HinaCronScheduler

try:
    from hina_tts import is_neural_tts_ready, synthesize_anime_wav
except Exception:  # pragma: no cover
    def is_neural_tts_ready() -> bool: return False
    def synthesize_anime_wav(*a, **kw): raise RuntimeError("TTS unavailable")

try:
    from hina_pro_engine import GENERATED_DIR
except Exception:  # pragma: no cover
    GENERATED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "generated_images")

try:
    import webview  # type: ignore
    WEBVIEW_AVAILABLE = True
except Exception:  # pragma: no cover
    webview = None
    WEBVIEW_AVAILABLE = False


BASE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
DEFAULT_WORKSPACE = os.path.dirname(os.path.abspath(sys.executable)) if getattr(sys, "frozen", False) else BASE_DIR
_DATA_DIR = os.environ.get("HINA_DATA_DIR", "").strip() or os.path.dirname(os.path.abspath(__file__))
STUDIO_HTML_PATH = os.path.join(BASE_DIR, "hina_studio.html")
DESKTOP_HTML_PATH = os.path.join(BASE_DIR, "hina_desktop.html")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
DESKTOP_KEYS_PATH = os.path.join(_DATA_DIR, "hina_desktop_keys.json")
DESKTOP_STATE_PATH = os.path.join(_DATA_DIR, "hina_desktop_state.json")


class HinaDesktopContext:
    """Thread-safe local desktop backend guarded by a per-launch secret token."""

    def __init__(
        self,
        workspace_root: Optional[str] = None,
        jarvis: Optional[HinaJarvis] = None,
        token: Optional[str] = None,
        enable_pro: Optional[bool] = None,
        data_dir: Optional[str] = None,
    ) -> None:
        self.workspace_root = os.path.abspath(workspace_root or BASE_DIR)
        self.data_dir = os.path.abspath(data_dir) if data_dir else _DATA_DIR
        self.keys_path = os.path.join(self.data_dir, "hina_desktop_keys.json")
        self.state_path = os.path.join(self.data_dir, "hina_desktop_state.json")
        hermes_dir = os.path.join(self.data_dir, "hermes_store") if data_dir else DEFAULT_HERMES_DIR
        mcp_path = os.path.join(self.data_dir, "hina_mcp_servers.json") if data_dir else DEFAULT_MCP_PATH
        cron_path = os.path.join(self.data_dir, "hina_cron_jobs.json") if data_dir else DEFAULT_CRON_PATH
        gw_path = os.path.join(self.data_dir, "hina_gateways.json") if data_dir else DEFAULT_GATEWAYS_PATH
        self.token = token or secrets.token_urlsafe(24)
        pro_flag = (PRO_LLM_READY and os.environ.get("HINA_PRO_ENGINE", "") != "0") if enable_pro is None else bool(enable_pro)
        _boot_log("ctx: HinaPolicyEngine")
        self.policy = HinaPolicyEngine()
        _boot_log("ctx: HinaJarvis")
        self.jarvis = jarvis or HinaJarvis(
            enable_voice=True,
            safe_mode=False,
            start_daemon=False,
            policy=self.policy,
            enable_pro=pro_flag,
        )
        self._lock = threading.RLock()
        self.jobs: Dict[str, Dict[str, Any]] = {}
        _boot_log("ctx: mcp/browser/scheduler")
        self.mcp_registry = HinaMcpRegistry(mcp_path, allow_stdio=True, allow_local_urls=True)
        self.browser_ctrl = HinaBrowserController(generated_dir=GENERATED_DIR, allow_local_urls=True)
        self.scheduler = HinaCronScheduler(cron_path, runner_fn=self._run_cron_job, start_daemon=False)
        _boot_log("ctx: hermes")
        self.hermes_mem = HinaHermesMemory(hermes_dir)
        self.session_fts = HinaSessionFTS(os.path.join(hermes_dir, "hina_sessions.db"))
        self.skill_store = HinaSkillStore(os.path.join(hermes_dir, "skills"), seed_starters=True)
        self.todo_board = HinaTodoBoard()
        self.process_mgr = HinaProcessManager()
        self.agents = HinaAgentOrchestrator()
        self.gateways = HinaGatewayRegistry(gw_path)
        self._state = self._load_state()
        _boot_log("ctx: done")

    def _default_desktop_state(self) -> Dict[str, Any]:
        return {
            "settings": default_user_settings(),
            "chats": {},
            "bots": [],
            "projects": [],
            "custom_agents": [],
            "agent_secrets": {},
            "plugin_secrets": {},
            "library": [],
        }

    def _load_state(self) -> Dict[str, Any]:
        st = self._default_desktop_state()
        if os.path.isfile(self.state_path):
            try:
                with open(self.state_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict):
                    st.update(raw)
            except Exception:
                pass
        return st

    def _save_state(self) -> None:
        with self._lock:
            os.makedirs(os.path.dirname(os.path.abspath(self.state_path)), exist_ok=True)
            with open(self.state_path, "w", encoding="utf-8") as f:
                json.dump(self._state, f, indent=2)

    def desktop_user_record(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "id": "local",
                "name": "Local Owner",
                "email": "desktop@local",
                "plan": "pro",
                "provider": "desktop",
                "api_key_prefix": "hina_desktop",
                "settings": dict(self._state.get("settings") or default_user_settings()),
                "plugin_secrets": dict(self._state.get("plugin_secrets") or {}),
                "bots": list(self._state.get("bots") or []),
                "projects": list(self._state.get("projects") or []),
            }

    def get_plugins_view(self) -> List[Dict[str, Any]]:
        with self._lock:
            ca = (self._state.get("settings") or default_user_settings()).get("connected_apps") or {}
            p_sec = self._state.get("plugin_secrets") or {}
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

    def update_desktop_settings(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            st = self._state.setdefault("settings", default_user_settings())
            for k, v in patch.items():
                if k == "provider_keys" and isinstance(v, dict):
                    self.save_keys(v)
                    continue
                if isinstance(v, dict) and isinstance(st.get(k), dict):
                    st[k].update(v)
                else:
                    st[k] = v
            self._save_state()
            return dict(st)

    def add_desktop_chat(self, chat_id: Optional[str], user_txt: str, reply_txt: str, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self._lock:
            chats = self._state.setdefault("chats", {})
            cid = chat_id if (chat_id and chat_id in chats) else f"c_{uuid.uuid4().hex[:8]}"
            rec = chats.setdefault(cid, {"id": cid, "title": (user_txt[:42] or "Desktop Chat"), "messages": [], "updated_at": time.strftime("%Y-%m-%d %H:%M")})
            rec["messages"].append({"role": "user", "text": user_txt})
            rec["messages"].append({"role": "hina", "text": reply_txt, **(meta or {})})
            rec["updated_at"] = time.strftime("%Y-%m-%d %H:%M")
            self._save_state()
            return dict(rec)

    def _run_cron_job(self, job: Dict[str, Any]) -> str:
        res = self.jarvis.handle(
            prompt=str(job.get("prompt", "")),
            speak=False,
            allow_shell=True,
            requested_model="hina-pro",
            workspace_root=self.workspace_root,
            allow_pc_control=True,
            provider_keys_map=self.load_keys(),
            mcp_registry=self.mcp_registry,
            scheduler=self.scheduler,
            browser_ctrl=self.browser_ctrl,
        )
        return str(res.get("reply", ""))

    def load_keys(self) -> Dict[str, str]:
        if not os.path.isfile(self.keys_path):
            return {}
        try:
            with open(self.keys_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def save_keys(self, patch: Dict[str, str]) -> Dict[str, str]:
        cur = self.load_keys()
        for k, v in patch.items():
            kl = str(k).strip().lower()
            if kl in PROVIDER_META:
                val = str(v or "").strip()
                if val:
                    cur[kl] = val
                else:
                    cur.pop(kl, None)
        os.makedirs(os.path.dirname(os.path.abspath(self.keys_path)), exist_ok=True)
        with open(self.keys_path, "w", encoding="utf-8") as f:
            json.dump(cur, f, indent=2)
        return cur

    def list_workspace_files(self, max_items: int = 120) -> List[Dict[str, str]]:
        out: List[Dict[str, str]] = []
        root = self.workspace_root
        skip = {"__pycache__", ".git", "node_modules", "hf_cache", ".venv", "generated_images", "tenants"}
        if not os.path.isdir(root):
            return out
        for name in sorted(os.listdir(root)):
            if name in skip:
                continue
            full = os.path.join(root, name)
            if os.path.isdir(full):
                out.append({"type": "dir", "path": name})
                try:
                    for sub in sorted(os.listdir(full))[:20]:
                        if sub in skip:
                            continue
                        sub_full = os.path.join(full, sub)
                        rel = os.path.join(name, sub)
                        out.append({"type": "dir" if os.path.isdir(sub_full) else "file", "path": rel})
                except Exception:
                    pass
            else:
                out.append({"type": "file", "path": name})
            if len(out) >= max_items:
                break
        return out[:max_items]

    def resolve_safe_file(self, rel_path: str) -> Tuple[Optional[str], Optional[str]]:
        root = os.path.abspath(self.workspace_root)
        target = os.path.abspath(os.path.join(root, (rel_path or "").strip()))
        try:
            if os.path.commonpath([root, target]) != root:
                return None, "Access denied outside active workspace."
        except ValueError:
            return None, "Invalid path."
        if not os.path.isfile(target):
            return None, f"File not found: {rel_path}"
        return target, None

    def start_task_job(
        self,
        prompt: str,
        model: str = "hina-pro",
        allow_shell: bool = True,
        allow_pc_control: bool = True,
        speak: bool = False,
    ) -> str:
        job_id = f"job_{uuid.uuid4().hex[:8]}"
        job_rec: Dict[str, Any] = {
            "id": job_id,
            "status": "running",
            "steps": [],
            "result": None,
            "error": None,
            "started_at": time.time(),
        }
        with self._lock:
            self.jobs[job_id] = job_rec
            if len(self.jobs) > 40:
                oldest = sorted(self.jobs.keys(), key=lambda k: self.jobs[k]["started_at"])[:-30]
                for k in oldest:
                    self.jobs.pop(k, None)

        def on_step(step_rec: Dict[str, Any]) -> None:
            with self._lock:
                job_rec["steps"].append(step_rec)

        def runner() -> None:
            try:
                res = self.jarvis.handle(
                    prompt=prompt,
                    speak=speak,
                    allow_shell=allow_shell,
                    requested_model=model,
                    workspace_root=self.workspace_root,
                    allow_pc_control=bool(allow_shell and allow_pc_control),
                    progress_cb=on_step,
                    provider_keys_map=self.load_keys(),
                    mcp_registry=self.mcp_registry,
                    scheduler=self.scheduler,
                    browser_ctrl=self.browser_ctrl,
                    hermes_mem=self.hermes_mem,
                    session_fts=self.session_fts,
                    skill_store=self.skill_store,
                    todo_board=self.todo_board,
                    process_mgr=self.process_mgr,
                )
                with self._lock:
                    job_rec["result"] = res
                    if not job_rec["steps"] and res.get("steps_log"):
                        job_rec["steps"] = list(res["steps_log"])
                    job_rec["status"] = "done"
            except Exception as exc:
                with self._lock:
                    job_rec["error"] = str(exc)
                    job_rec["status"] = "error"

        threading.Thread(target=runner, daemon=True, name=f"HinaDesktop-{job_id}").start()
        return job_id


def make_desktop_handler(ctx: HinaDesktopContext):
    class DesktopHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover
            return

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_token(self) -> bool:
            tok = str(self.headers.get("X-Desktop-Token", "")).strip()
            if tok != ctx.token:
                self._send_json(403, {"error": "Invalid or missing X-Desktop-Token"})
                return False
            return True

        def _read_json(self) -> Dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return {}
            if length <= 0 or length > 1_048_576:
                return {}
            try:
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                return data if isinstance(data, dict) else {}
            except Exception:
                return {}

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path == "/" or path == "/index.html":
                if os.path.exists(STUDIO_HTML_PATH):
                    with open(STUDIO_HTML_PATH, "r", encoding="utf-8") as f:
                        html = f.read()
                    boot_js = f"<script>window.__HINA_DESKTOP_TOKEN__={json.dumps(ctx.token)};window.__HINA_DESKTOP_MODE__=true;</script></head>"
                    html = html.replace("</head>", boot_js, 1)
                elif os.path.exists(DESKTOP_HTML_PATH):
                    with open(DESKTOP_HTML_PATH, "r", encoding="utf-8") as f:
                        html = f.read().replace("{{DESKTOP_TOKEN}}", ctx.token)
                else:
                    html = "<h1>Studio HTML missing</h1>"
                raw = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/legacy":
                html = open(DESKTOP_HTML_PATH, "r", encoding="utf-8").read().replace("{{DESKTOP_TOKEN}}", ctx.token) if os.path.exists(DESKTOP_HTML_PATH) else "<h1>Missing</h1>"
                raw = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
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
                mime_map = {"vrm": "model/gltf-binary", "glb": "model/gltf-binary", "png": "image/png", "jpg": "image/jpeg", "svg": "image/svg+xml", "webp": "image/webp"}
                fsize = os.path.getsize(fpath)
                self.send_response(200)
                self.send_header("Content-Type", mime_map.get(ext, "application/octet-stream"))
                self.send_header("Content-Length", str(fsize))
                self.end_headers()
                with open(fpath, "rb") as af:
                    while True:
                        chunk = af.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                return

            if path.startswith("/generated/"):
                fname = path[len("/generated/"):]
                if not re.fullmatch(r"[a-zA-Z0-9_\-]+\.png", fname):
                    self._send_json(400, {"error": "Invalid image filename"})
                    return
                fpath = os.path.join(GENERATED_DIR, fname)
                if not os.path.isfile(fpath):
                    self._send_json(404, {"error": "Image not found"})
                    return
                with open(fpath, "rb") as imgf:
                    raw = imgf.read()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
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

            if not self._check_token():
                return

            if path == "/desktop/state":
                pro = get_shared_pro_engine()
                pkm = ctx.load_keys()
                self._send_json(200, {
                    "workspace_root": ctx.workspace_root,
                    "files": ctx.list_workspace_files(),
                    "pro_llm_ready": PRO_LLM_READY,
                    "pro_image_ready": PRO_IMAGE_READY,
                    "pro_status": pro.status() if pro else None,
                    "model_stats": ctx.jarvis.brain.stats(),
                    "models": list_models_for_client(provider_keys_map=pkm),
                    "providers": PROVIDER_META,
                    "masked_keys": {k: mask_secret(v) for k, v in pkm.items() if v},
                    "mcp_servers": ctx.mcp_registry.list_public_servers(),
                    "cron_jobs": ctx.scheduler.list_jobs(owner_id="local"),
                })
                return

            if path == "/desktop/file":
                rel = (qs.get("path") or [""])[0]
                target, err = ctx.resolve_safe_file(rel)
                if err or not target:
                    self._send_json(400 if "outside" in (err or "") or "Invalid" in (err or "") else 404, {"error": err})
                    return
                with open(target, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read(64_000)
                self._send_json(200, {"path": rel, "content": content})
                return

            if path == "/desktop/job":
                jid = (qs.get("id") or [""])[0]
                with ctx._lock:
                    job = ctx.jobs.get(jid)
                if not job:
                    self._send_json(404, {"error": "Job not found"})
                    return
                self._send_json(200, job)
                return

            if path == "/api/auth/me":
                pkm = ctx.load_keys()
                u = ctx.desktop_user_record()
                st = u["settings"]
                st["provider_keys"] = {k: mask_secret(v) for k, v in pkm.items() if v}
                st["provider_keys_set"] = {k: bool(v) for k, v in pkm.items() if v}
                self._send_json(200, {
                    "user": u,
                    "usage": {"requests": 0, "quota_requests": 0, "tokens_used": 0},
                    "guest_usage": {"remaining": 9999, "limit": 9999},
                    "models": list_models_for_client(provider_keys_map=pkm),
                    "providers": PROVIDER_META,
                    "google_oauth_enabled": False,
                    "github_oauth_enabled": False,
                    "smtp_otp_enabled": False,
                    "stripe_enabled": False,
                    "guest_settings": st,
                })
                return

            if path == "/api/stats":
                out = ctx.jarvis.handle("/stats", speak=False, allow_shell=False)
                out.update({
                    "feedback": ctx.jarvis.memory.data.get("feedback", {}),
                    "evolved_rules": ctx.jarvis.memory.data.get("evolved_rules", []),
                    "safe_mode": False,
                    "plans": PLAN_PRESETS,
                    "pro_llm_ready": PRO_LLM_READY,
                    "pro_image_ready": PRO_IMAGE_READY,
                    "enable_pro": ctx.jarvis.enable_pro,
                })
                self._send_json(200, out)
                return

            if path == "/api/hina/thought":
                try:
                    idle_sec = float((qs.get("idle") or ["0"])[0])
                except Exception:
                    idle_sec = 0.0
                prefs = ctx.jarvis.memory.data.get("preferences", {})
                uname = str(prefs.get("address_user_as") or "boss")
                self._send_json(200, ctx.jarvis.autonomous_thought(idle_sec=idle_sec, user_name=uname))
                return

            if path == "/api/plugins":
                self._send_json(200, {"plugins": ctx.get_plugins_view()})
                return

            if path == "/api/agents":
                with ctx._lock:
                    custom_ag = list(ctx._state.get("custom_agents") or [])
                self._send_json(200, {"builtin": BUILTIN_AGENTS, "custom": custom_ag, "runs": ctx.agents.list_runs("local")})
                return

            if path == "/api/agents/run":
                rid = (qs.get("id") or [""])[0]
                run = ctx.agents.get_run(rid, user_id="local")
                self._send_json(200 if run else 404, {"run": run} if run else {"error": "Agent run not found"})
                return

            if path == "/api/chats":
                cid = (qs.get("id") or [""])[0]
                with ctx._lock:
                    chats = ctx._state.get("chats") or {}
                    if cid:
                        c = chats.get(cid)
                        self._send_json(200 if c else 404, {"chat": c} if c else {"error": "Chat not found"})
                        return
                    rows = sorted(chats.values(), key=lambda x: x.get("updated_at", ""), reverse=True)
                    self._send_json(200, {"chats": rows})
                return

            if path == "/api/bots":
                with ctx._lock:
                    self._send_json(200, {"bots": list(ctx._state.get("bots") or [])})
                return

            if path == "/api/projects":
                with ctx._lock:
                    self._send_json(200, {"projects": list(ctx._state.get("projects") or [])})
                return

            if path == "/api/library":
                items = []
                if os.path.isdir(GENERATED_DIR):
                    for fn in sorted(os.listdir(GENERATED_DIR), reverse=True)[:24]:
                        if fn.endswith(".png"):
                            items.append({"id": fn, "url": f"/generated/{fn}", "prompt": "Generated Studio Image"})
                self._send_json(200, {"items": items})
                return

            if path == "/api/mcp":
                self._send_json(200, {"servers": ctx.mcp_registry.list_public_servers()})
                return

            if path == "/api/cron":
                self._send_json(200, {"jobs": ctx.scheduler.list_jobs(owner_id="local")})
                return

            if path == "/api/hermes/memory":
                self._send_json(200, {
                    "memory_md": ctx.hermes_mem.read_file("MEMORY.md"),
                    "user_md": ctx.hermes_mem.read_file("USER.md"),
                    "soul_md": ctx.hermes_mem.read_file("SOUL.md"),
                    "skills": ctx.skill_store.list_skills(),
                    "todos": ctx.todo_board.manage("list", owner_id="local"),
                })
                return

            if path == "/api/hermes/recall":
                q_str = (qs.get("q") or [""])[0].strip()
                self._send_json(200, {"hits": ctx.session_fts.search(q_str, owner_id="local", limit=8)})
                return

            if path == "/api/gateways":
                self._send_json(200, {"gateways": ctx.gateways.list_gateways("local"), "logs": ctx.gateways.list_logs("local")})
                return

            if path in ("/api/plans", "/api/billing/orders", "/api/chats/deleted", "/api/chats/shared", "/api/storage"):
                self._send_json(200, {"plans": PLAN_PRESETS, "orders": [], "deleted": [], "shared": [], "used_bytes": 0, "used_mb": 0, "limit_gb": 1.0})
                return

            if path == "/api/hina/thought":
                self._send_json(200, {"thought": "H.I.N.A Desktop Engine online — Workspace, Agents, Voice & Hermes ready!", "mood": "happy"})
                return

            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

        def do_POST(self) -> None:
            if not self._check_token():
                return
            parsed = urlparse(self.path)
            path = parsed.path
            body = self._read_json()

            if path == "/desktop/workspace":
                next_dir = os.path.abspath(str(body.get("path", "")).strip())
                if not next_dir or not os.path.isdir(next_dir):
                    self._send_json(400, {"error": f"Directory does not exist: {next_dir}"})
                    return
                ctx.workspace_root = next_dir
                self._send_json(200, {"workspace_root": ctx.workspace_root, "files": ctx.list_workspace_files()})
                return

            if path == "/desktop/task":
                prompt = str(body.get("prompt", "")).strip()
                if not prompt:
                    self._send_json(400, {"error": "Missing prompt"})
                    return
                jid = ctx.start_task_job(
                    prompt=prompt,
                    model=str(body.get("model", "hina-pro")),
                    allow_shell=bool(body.get("allow_shell", True)),
                    allow_pc_control=bool(body.get("allow_pc_control", True)),
                    speak=bool(body.get("speak", False)),
                )
                self._send_json(202, {"job_id": jid})
                return

            if path == "/desktop/shell":
                cmd = str(body.get("command", "")).strip()
                if not cmd:
                    self._send_json(400, {"error": "Empty command"})
                    return
                low = cmd.lower()
                if any(b in low for b in ("format ", "del /s", "rd /s", "rmdir /s", "shutdown", "diskpart", "reg delete")):
                    self._send_json(400, {"error": f"Blocked destructive system command: {cmd}"})
                    return
                proc = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", cmd],
                    cwd=ctx.workspace_root,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                out = (proc.stdout or "") + (f"\n{proc.stderr}" if proc.stderr else "")
                self._send_json(200, {"returncode": proc.returncode, "output": out.strip() or f"(exit {proc.returncode})"})
                return

            if path == "/desktop/vscode":
                code_bin = shutil.which("code") or shutil.which("code.cmd") or "code"
                subprocess.Popen([code_bin, ctx.workspace_root])
                self._send_json(200, {"opened": True, "workspace_root": ctx.workspace_root})
                return

            if path == "/desktop/keys":
                patch = body.get("provider_keys") if isinstance(body.get("provider_keys"), dict) else body
                saved = ctx.save_keys(patch if isinstance(patch, dict) else {})
                self._send_json(200, {"models": list_models_for_client(provider_keys_map=saved), "masked_keys": {k: mask_secret(v) for k, v in saved.items() if v}})
                return

            if path == "/desktop/mcp":
                act = str(body.get("action", "add")).strip().lower()
                if act == "refresh":
                    ok_d, msg_d = ctx.mcp_registry.discover_tools(str(body.get("id", "")))
                    self._send_json(200 if ok_d else 400, {"ok": ok_d, "detail": msg_d, "mcp_servers": ctx.mcp_registry.list_public_servers()})
                    return
                ok_s, info = ctx.mcp_registry.add_server(
                    name=str(body.get("name", "")),
                    transport=str(body.get("transport", "http")),
                    url=str(body.get("url", "")),
                    command=str(body.get("command", "")),
                    args=body.get("args") if isinstance(body.get("args"), list) else [],
                )
                self._send_json(201 if ok_s else 400, {**info, "mcp_servers": ctx.mcp_registry.list_public_servers()})
                return

            if path == "/desktop/cron":
                act = str(body.get("action", "add")).strip().lower()
                if act == "toggle":
                    ok, rec = ctx.scheduler.toggle_job(str(body.get("id", "")), owner_id="local")
                    self._send_json(200 if ok else 404, {"job": rec, "cron_jobs": ctx.scheduler.list_jobs(owner_id="local")})
                    return
                ok, rec = ctx.scheduler.add_job(
                    name=str(body.get("name", "")),
                    schedule=str(body.get("schedule", "every 30m")),
                    prompt=str(body.get("prompt", "")),
                    owner_id="local",
                )
                self._send_json(201 if ok else 400, {"job": rec if ok else None, "error": None if ok else rec.get("error"), "cron_jobs": ctx.scheduler.list_jobs(owner_id="local")})
                return

            if path == "/api/chat":
                prompt = str(body.get("prompt", "")).strip()
                if not prompt:
                    self._send_json(400, {"error": "Missing prompt"})
                    return
                req_model = str(body.get("model", "")).strip() or None
                is_private = bool(body.get("private", False))
                chat_id = str(body.get("chat_id", "")).strip() or None
                allow_shell = bool(body.get("allow_shell", True))
                allow_pc = bool(body.get("allow_pc_control", True))
                pkm = ctx.load_keys()
                u = ctx.desktop_user_record()
                wants_agents = bool(body.get("agent_mode", False)) or ((req_model or "").lower() == "hina-agents")
                m_at = re.match(r"^@([a-zA-Z0-9_\-]+)\s+(.+)$", prompt, flags=re.DOTALL)
                m_cmd_ag = re.match(r"^/(agent|team|research)\s+(.+)$", prompt, flags=re.IGNORECASE | re.DOTALL)
                if wants_agents or m_at or m_cmd_ag:
                    target_ag = m_at.group(1) if m_at else ("researcher" if (m_cmd_ag and m_cmd_ag.group(1).lower() == "research") else None)
                    goal = (m_at.group(2) if m_at else (m_cmd_ag.group(2) if m_cmd_ag else prompt)).strip()
                    mission = ctx.agents.start_mission(
                        goal=goal, runner=ctx.jarvis, user_id="local", target_agent=target_ag,
                        custom_agents=list(ctx._state.get("custom_agents") or []), plugin_secrets=u["plugin_secrets"],
                        agent_secrets=dict(ctx._state.get("agent_secrets") or {}), web_lookup_fn=_live_web_lookup,
                        requested_model=None if req_model == "hina-agents" else req_model, async_run=False,
                    )
                    res = {"assistant": "Hina", "backend": mission.get("backend", "hina_agents:team"), "reply": mission.get("final_reply", ""), "docs": mission.get("docs", []), "images": mission.get("images", []), "agent_steps": mission.get("steps", [])}
                else:
                    attach_txt = str(body.get("attachment_text", "")).strip()
                    attach_name = str(body.get("attachment_name", "")).strip()[:80]
                    eff_prompt = f"[Attached File '{attach_name}':\n{attach_txt[:4500]}]\nUser request: {prompt}" if attach_txt else prompt
                    pers_mem = bool(body.get("personal_memory", True)) and not is_private
                    res = ctx.jarvis.handle(
                        eff_prompt, speak=False, allow_shell=allow_shell,
                        conversation_history=body.get("history"), requested_model=req_model,
                        workspace_root=ctx.workspace_root, allow_pc_control=bool(allow_shell and allow_pc),
                        plugin_secrets=u["plugin_secrets"], user_record=u,
                        provider_key=str(body.get("provider_key", "")), provider_keys_map=pkm,
                        mcp_registry=ctx.mcp_registry, scheduler=ctx.scheduler, browser_ctrl=ctx.browser_ctrl,
                        hermes_mem=ctx.hermes_mem if pers_mem else None, session_fts=ctx.session_fts,
                        skill_store=ctx.skill_store, todo_board=ctx.todo_board, process_mgr=ctx.process_mgr,
                        enable_hermes_memory=pers_mem,
                    )
                if not is_private:
                    saved = ctx.add_desktop_chat(chat_id, prompt, str(res.get("reply", "")), meta=res)
                    res["chat_id"] = saved["id"]
                    ctx.session_fts.index_turn("local", saved["id"], saved["title"], "user", prompt)
                    ctx.session_fts.index_turn("local", saved["id"], saved["title"], "hina", str(res.get("reply", "")))
                self._send_json(200, res)
                return

            if path == "/api/settings":
                st = ctx.update_desktop_settings(body)
                pkm = ctx.load_keys()
                self._send_json(200, {"settings": st, "models": list_models_for_client(provider_keys_map=pkm)})
                return

            if path == "/api/plugins/connect":
                pid = str(body.get("id", "")).strip().lower()
                conn = bool(body.get("connected", True))
                sec = body.get("secret")
                with ctx._lock:
                    ca = ctx._state.setdefault("settings", default_user_settings()).setdefault("connected_apps", {})
                    p_sec = ctx._state.setdefault("plugin_secrets", {})
                    if not conn:
                        p_sec.pop(pid, None)
                        ca[pid] = {"connected": False, "detail": ""}
                    else:
                        if sec is not None and str(sec).strip():
                            p_sec[pid] = str(sec).strip()
                        ca[pid] = {"connected": True, "detail": str(body.get("detail", "") or "Connected").strip()}
                    ctx._save_state()
                self._send_json(200, {"connected": conn, "plugins": ctx.get_plugins_view()})
                return

            if path == "/api/agents":
                name = str(body.get("name", "")).strip()[:40]
                if not name:
                    self._send_json(400, {"error": "Agent name is required."})
                    return
                with ctx._lock:
                    ag = {"id": f"ag_{uuid.uuid4().hex[:8]}", "name": name, "role": str(body.get("role", "Specialist")).strip(), "type": str(body.get("type", "internal")).strip(), "system_prompt": str(body.get("system_prompt", "")).strip(), "endpoint_url": str(body.get("endpoint_url", "")).strip(), "model": str(body.get("model", "")).strip()}
                    ctx._state.setdefault("custom_agents", []).append(ag)
                    if body.get("api_key"):
                        ctx._state.setdefault("agent_secrets", {})[ag["id"]] = str(body["api_key"]).strip()
                    ctx._save_state()
                    self._send_json(201, {"agents": list(ctx._state["custom_agents"])})
                return

            if path == "/api/agents/run":
                goal = str(body.get("goal", body.get("prompt", ""))).strip()
                if not goal:
                    self._send_json(400, {"error": "Missing goal."})
                    return
                mission = ctx.agents.start_mission(goal=goal, runner=ctx.jarvis, user_id="local", target_agent=str(body.get("agent_id", "")).strip() or None, custom_agents=list(ctx._state.get("custom_agents") or []), web_lookup_fn=_live_web_lookup, async_run=bool(body.get("async", False)))
                self._send_json(202 if body.get("async") else 200, {"run": mission})
                return

            if path in ("/api/bots", "/api/projects"):
                kind = "bots" if path == "/api/bots" else "projects"
                with ctx._lock:
                    arr = ctx._state.setdefault(kind, [])
                    rec = {"id": f"{kind[:1]}_{uuid.uuid4().hex[:8]}", "name": str(body.get("name", kind[:-1])).strip(), "system_prompt": str(body.get("system_prompt", "")).strip()}
                    arr.append(rec)
                    ctx._save_state()
                    self._send_json(201, {kind: list(arr)})
                return

            if path == "/api/mcp":
                act = str(body.get("action", "add")).strip().lower()
                if act == "refresh":
                    ok_d, msg_d = ctx.mcp_registry.discover_tools(str(body.get("id", "")))
                    self._send_json(200 if ok_d else 400, {"ok": ok_d, "detail": msg_d, "servers": ctx.mcp_registry.list_public_servers()})
                    return
                ok_s, info = ctx.mcp_registry.add_server(name=str(body.get("name", "")), transport=str(body.get("transport", "http")), url=str(body.get("url", "")), command=str(body.get("command", "")))
                self._send_json(201 if ok_s else 400, {**info, "servers": ctx.mcp_registry.list_public_servers()})
                return

            if path == "/api/cron":
                act = str(body.get("action", "add")).strip().lower()
                if act == "toggle":
                    ok, rec = ctx.scheduler.toggle_job(str(body.get("id", "")), owner_id="local")
                    self._send_json(200 if ok else 404, {"job": rec, "jobs": ctx.scheduler.list_jobs(owner_id="local")})
                    return
                ok, rec = ctx.scheduler.add_job(name=str(body.get("name", "")), schedule=str(body.get("schedule", "every 30m")), prompt=str(body.get("prompt", "")), owner_id="local")
                self._send_json(201 if ok else 400, {"job": rec, "jobs": ctx.scheduler.list_jobs(owner_id="local")})
                return

            if path == "/api/hermes/memory":
                act = str(body.get("action", "update")).strip().lower()
                if act == "curate":
                    self._send_json(200, {"curator": ctx.skill_store.run_curator(), "skills": ctx.skill_store.list_skills()})
                    return
                msg = ctx.hermes_mem.update_file(str(body.get("file", "MEMORY.md")), act, str(body.get("content", "")))
                self._send_json(200, {"message": msg, "memory_md": ctx.hermes_mem.read_file("MEMORY.md"), "user_md": ctx.hermes_mem.read_file("USER.md"), "soul_md": ctx.hermes_mem.read_file("SOUL.md")})
                return

            if path == "/api/hermes/skill":
                act = str(body.get("action", "save")).strip().lower()
                sname = str(body.get("name", "")).strip()
                if act == "toggle":
                    rec = ctx.skill_store.toggle_skill(sname)
                    self._send_json(200 if rec else 404, {"skill": rec, "skills": ctx.skill_store.list_skills()})
                    return
                rec = ctx.skill_store.save_skill(name=sname, content=str(body.get("content", "") or body.get("description", "")), description=str(body.get("description", "")))
                self._send_json(201, {"skill": rec, "skills": ctx.skill_store.list_skills()})
                return

            if path == "/api/gateways":
                gw = ctx.gateways.create_gateway(owner_id="local", name=str(body.get("name", "Webhook Bridge")), platform=str(body.get("platform", "webhook")), bot_token=str(body.get("bot_token", "")))
                self._send_json(201, {"gateway": gw, "gateways": ctx.gateways.list_gateways("local")})
                return

            if path == "/api/docs/create":
                info = create_document(fmt=str(body.get("format", "docx")), title=str(body.get("title", "H.I.N.A Document")), content=str(body.get("content", "")))
                self._send_json(201, info)
                return

            if path == "/api/feedback":
                ctx.jarvis.memory.record_feedback(str(body.get("kind", "positive")), str(body.get("note", "")))
                self._send_json(200, {"ok": True})
                return

            if path == "/api/tts":
                if not is_neural_tts_ready():
                    self._send_json(503, {"error": "Neural TTS unavailable", "fallback": "browser"})
                    return
                wav_bytes, _ = synthesize_anime_wav(str(body.get("text", "")), preset=str(body.get("voice") or "Anime Soft (H.I.N.A)"), speed_label=str(body.get("speed") or "Normal"))
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav_bytes)))
                self.end_headers()
                self.wfile.write(wav_bytes)
                return

            if path == "/api/stt":
                self._send_json(501, {"error": "Offline Whisper STT not installed", "fallback": "browser"})
                return

            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

        def do_DELETE(self) -> None:
            if not self._check_token():
                return
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            tid = (qs.get("id") or [""])[0]
            if parsed.path in ("/desktop/mcp", "/api/mcp"):
                ok = ctx.mcp_registry.remove_server(tid)
                self._send_json(200 if ok else 404, {"deleted": ok, "mcp_servers": ctx.mcp_registry.list_public_servers(), "servers": ctx.mcp_registry.list_public_servers()})
                return
            if parsed.path in ("/desktop/cron", "/api/cron"):
                ok = ctx.scheduler.delete_job(tid, owner_id="local")
                self._send_json(200 if ok else 404, {"deleted": ok, "cron_jobs": ctx.scheduler.list_jobs(owner_id="local"), "jobs": ctx.scheduler.list_jobs(owner_id="local")})
                return
            if parsed.path == "/api/chats":
                with ctx._lock:
                    ok = ctx._state.setdefault("chats", {}).pop(tid, None) is not None
                    if ok: ctx._save_state()
                self._send_json(200 if ok else 404, {"deleted": ok})
                return
            if parsed.path in ("/api/bots", "/api/projects"):
                kind = "bots" if parsed.path == "/api/bots" else "projects"
                with ctx._lock:
                    arr = ctx._state.setdefault(kind, [])
                    ctx._state[kind] = [x for x in arr if x.get("id") != tid]
                    ctx._save_state()
                self._send_json(200, {kind: list(ctx._state[kind])})
                return
            if parsed.path == "/api/agents":
                with ctx._lock:
                    arr = ctx._state.setdefault("custom_agents", [])
                    ctx._state["custom_agents"] = [x for x in arr if x.get("id") != tid]
                    ctx._save_state()
                self._send_json(200, {"agents": list(ctx._state["custom_agents"])})
                return
            if parsed.path == "/api/gateways":
                ok = ctx.gateways.delete_gateway(tid, owner_id="local")
                self._send_json(200 if ok else 404, {"deleted": ok, "gateways": ctx.gateways.list_gateways("local")})
                return
            if parsed.path == "/api/hermes/skill":
                ok = ctx.skill_store.delete_skill((qs.get("name") or [""])[0])
                self._send_json(200 if ok else 404, {"deleted": ok, "skills": ctx.skill_store.list_skills()})
                return
            self._send_json(404, {"error": f"Unknown DELETE endpoint: {parsed.path}"})

    return DesktopHandler


def create_desktop_server(
    port: int = 0,
    ctx: Optional[HinaDesktopContext] = None,
) -> Tuple[ThreadingHTTPServer, HinaDesktopContext]:
    """Start localhost-only desktop workspace server cleanly."""
    dctx = ctx or HinaDesktopContext()
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_desktop_handler(dctx))
    return srv, dctx


class DesktopBridge:
    """Native PyWebView JS API bridge for folder picker & floating transparent companion overlay."""

    def __init__(self, ctx: HinaDesktopContext, base_url: str = "") -> None:
        self.ctx = ctx
        self.base_url = base_url.rstrip("/")
        self.window: Any = None
        self.studio_window: Any = None
        self.companion_window: Any = None

    def pick_folder(self) -> Optional[str]:
        target_win = self.studio_window or self.window
        if not target_win or webview is None:
            return None
        res = target_win.create_file_dialog(webview.FOLDER_DIALOG, directory=self.ctx.workspace_root)
        if res and len(res) > 0 and os.path.isdir(res[0]):
            self.ctx.workspace_root = os.path.abspath(res[0])
            return self.ctx.workspace_root
        return None

    def open_companion(self) -> Dict[str, Any]:
        """Launch or focus transparent frameless always-on-top 3D companion window."""
        if webview is None or not self.base_url:
            return {"ok": False, "error": "PyWebView unavailable"}
        if self.companion_window is not None:
            try:
                self.companion_window.show()
                return {"ok": True, "reused": True}
            except Exception:
                self.companion_window = None
        comp_url = f"{self.base_url}/?companion=1"
        try:
            self.companion_window = webview.create_window(
                "H.I.N.A Companion",
                url=comp_url,
                js_api=self,
                width=430,
                height=590,
                min_size=(300, 380),
                frameless=True,
                transparent=True,
                on_top=True,
                easy_drag=False,
            )
            return {"ok": True, "transparent": True}
        except Exception:
            try:
                self.companion_window = webview.create_window(
                    "H.I.N.A Companion",
                    url=comp_url,
                    js_api=self,
                    width=430,
                    height=590,
                    min_size=(300, 380),
                    frameless=True,
                    on_top=True,
                )
                return {"ok": True, "transparent": False}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

    def open_studio(self) -> Dict[str, Any]:
        """Focus existing Studio IDE window or open one when launched directly in companion mode."""
        if webview is None or not self.base_url:
            return {"ok": False, "error": "PyWebView unavailable"}
        if self.studio_window is not None:
            try:
                self.studio_window.show()
                return {"ok": True, "reused": True}
            except Exception:
                self.studio_window = None
        try:
            self.studio_window = webview.create_window(
                "H.I.N.A Desktop Agent — DynamicalStudios Pvt Ltd",
                url=f"{self.base_url}/",
                js_api=self,
                width=1320,
                height=860,
                min_size=(960, 620),
            )
            if self.window is None:
                self.window = self.studio_window
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def close_companion(self) -> Dict[str, Any]:
        if self.companion_window is not None:
            try:
                self.companion_window.destroy()
            except Exception:
                pass
            self.companion_window = None
        return {"ok": True}


def main() -> None:
    _boot_log("main() entered")
    parser = argparse.ArgumentParser(description="H.I.N.A v3.7 Desktop Workspace & Living Companion App")
    parser.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE, help="Initial workspace folder path")
    parser.add_argument("--port", type=int, default=0, help="Local port (default random ephemeral)")
    parser.add_argument("--headless", action="store_true", help="Run server only without native window (print URL)")
    parser.add_argument("--companion", action="store_true", help="Start directly as transparent frameless desktop companion")
    args = parser.parse_args()

    _boot_log("Initializing HinaDesktopContext...")
    ctx = HinaDesktopContext(workspace_root=args.workspace)
    ctx.scheduler.start()
    srv, ctx = create_desktop_server(port=args.port, ctx=ctx)
    actual_port = srv.server_address[1]
    base_origin = f"http://127.0.0.1:{actual_port}"
    url = f"{base_origin}/?companion=1" if args.companion else f"{base_origin}/"
    threading.Thread(target=srv.serve_forever, daemon=True, name="HinaDesktopServer").start()
    _boot_log(f"HTTP server listening at {url} WEBVIEW_AVAILABLE={WEBVIEW_AVAILABLE}")

    if args.headless or not WEBVIEW_AVAILABLE:
        print(f"H.I.N.A Desktop Agent running at {url}", flush=True)
        if not args.headless and not WEBVIEW_AVAILABLE:
            _boot_log("PyWebView unavailable, opening default browser fallback")
            try:
                webbrowser.open(url)
            except Exception:
                pass
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
        finally:
            ctx.scheduler.stop()
            ctx.browser_ctrl.close()
            srv.shutdown()
            srv.server_close()
        return

    bridge = DesktopBridge(ctx, base_url=base_origin)
    _boot_log("Creating PyWebView window...")
    if args.companion:
        try:
            win = webview.create_window(
                "H.I.N.A Companion",
                url=url,
                js_api=bridge,
                width=430,
                height=590,
                min_size=(300, 380),
                frameless=True,
                transparent=True,
                on_top=True,
                easy_drag=False,
            )
        except Exception:
            win = webview.create_window(
                "H.I.N.A Companion",
                url=url,
                js_api=bridge,
                width=430,
                height=590,
                min_size=(300, 380),
                frameless=True,
                on_top=True,
            )
        bridge.companion_window = win
    else:
        win = webview.create_window(
            "H.I.N.A Desktop Agent — DynamicalStudios Pvt Ltd",
            url=url,
            js_api=bridge,
            width=1320,
            height=860,
            min_size=(960, 620),
        )
        bridge.studio_window = win
    bridge.window = win
    try:
        _boot_log("Calling webview.start()...")
        webview.start()
        _boot_log("webview.start() exited cleanly")
    except Exception as exc:
        _boot_log(f"webview.start() error: {exc!r} — opening browser fallback")
        try:
            webbrowser.open(url)
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
    finally:
        ctx.scheduler.stop()
        ctx.browser_ctrl.close()
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        main()
    except Exception:
        err = traceback.format_exc()
        _boot_log(f"FATAL STARTUP ERROR:\n{err}")
        try:
            ctypes.windll.user32.MessageBoxW(0, err[:1500], "H.I.N.A Desktop Startup Error", 0x10)
        except Exception:
            pass
