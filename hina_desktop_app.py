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

from hina_browser import HinaBrowserController
from hina_hermes import DEFAULT_HERMES_DIR, HinaHermesMemory, HinaProcessManager, HinaSessionFTS, HinaSkillStore, HinaTodoBoard
from hina_jarvis import HinaJarvis, PRO_IMAGE_READY, PRO_LLM_READY, get_shared_pro_engine
from hina_mcp import DEFAULT_MCP_PATH, HinaMcpRegistry
from hina_policy import HinaPolicyEngine
from hina_providers import PROVIDER_META, list_models_for_client, mask_secret
from hina_scheduler import DEFAULT_CRON_PATH, HinaCronScheduler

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
DESKTOP_HTML_PATH = os.path.join(BASE_DIR, "hina_desktop.html")
DESKTOP_KEYS_PATH = os.path.join(os.environ.get("HINA_DATA_DIR", "").strip() or os.path.dirname(os.path.abspath(__file__)), "hina_desktop_keys.json")


class HinaDesktopContext:
    """Thread-safe local desktop backend guarded by a per-launch secret token."""

    def __init__(
        self,
        workspace_root: Optional[str] = None,
        jarvis: Optional[HinaJarvis] = None,
        token: Optional[str] = None,
        enable_pro: Optional[bool] = None,
    ) -> None:
        self.workspace_root = os.path.abspath(workspace_root or BASE_DIR)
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
        self._lock = threading.Lock()
        self.jobs: Dict[str, Dict[str, Any]] = {}
        _boot_log("ctx: mcp/browser/scheduler")
        self.mcp_registry = HinaMcpRegistry(DEFAULT_MCP_PATH, allow_stdio=True, allow_local_urls=True)
        self.browser_ctrl = HinaBrowserController(generated_dir=GENERATED_DIR, allow_local_urls=True)
        self.scheduler = HinaCronScheduler(DEFAULT_CRON_PATH, runner_fn=self._run_cron_job, start_daemon=False)
        _boot_log("ctx: hermes")
        self.hermes_mem = HinaHermesMemory(DEFAULT_HERMES_DIR)
        self.session_fts = HinaSessionFTS(os.path.join(DEFAULT_HERMES_DIR, "hina_sessions.db"))
        self.skill_store = HinaSkillStore(os.path.join(DEFAULT_HERMES_DIR, "skills"))
        self.todo_board = HinaTodoBoard()
        self.process_mgr = HinaProcessManager()
        _boot_log("ctx: done")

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
        if not os.path.isfile(DESKTOP_KEYS_PATH):
            return {}
        try:
            with open(DESKTOP_KEYS_PATH, "r", encoding="utf-8") as f:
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
        os.makedirs(os.path.dirname(os.path.abspath(DESKTOP_KEYS_PATH)), exist_ok=True)
        with open(DESKTOP_KEYS_PATH, "w", encoding="utf-8") as f:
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
                if os.path.exists(DESKTOP_HTML_PATH):
                    with open(DESKTOP_HTML_PATH, "r", encoding="utf-8") as f:
                        html = f.read().replace("{{DESKTOP_TOKEN}}", ctx.token)
                else:
                    html = "<h1>hina_desktop.html missing</h1>"
                raw = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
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

            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

        def do_DELETE(self) -> None:
            if not self._check_token():
                return
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            tid = (qs.get("id") or [""])[0]
            if parsed.path == "/desktop/mcp":
                ok = ctx.mcp_registry.remove_server(tid)
                self._send_json(200 if ok else 404, {"deleted": ok, "mcp_servers": ctx.mcp_registry.list_public_servers()})
                return
            if parsed.path == "/desktop/cron":
                ok = ctx.scheduler.delete_job(tid, owner_id="local")
                self._send_json(200 if ok else 404, {"deleted": ok, "cron_jobs": ctx.scheduler.list_jobs(owner_id="local")})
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
    """Native PyWebView JS API bridge for Windows Folder Picker dialogs."""

    def __init__(self, ctx: HinaDesktopContext) -> None:
        self.ctx = ctx
        self.window: Any = None

    def pick_folder(self) -> Optional[str]:
        if not self.window or webview is None:
            return None
        res = self.window.create_file_dialog(webview.FOLDER_DIALOG, directory=self.ctx.workspace_root)
        if res and len(res) > 0 and os.path.isdir(res[0]):
            self.ctx.workspace_root = os.path.abspath(res[0])
            return self.ctx.workspace_root
        return None


def main() -> None:
    _boot_log("main() entered")
    parser = argparse.ArgumentParser(description="H.I.N.A v3.2 Desktop Workspace & PC Task App")
    parser.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE, help="Initial workspace folder path")
    parser.add_argument("--port", type=int, default=0, help="Local port (default random ephemeral)")
    parser.add_argument("--headless", action="store_true", help="Run server only without native window (print URL)")
    args = parser.parse_args()

    _boot_log("Initializing HinaDesktopContext...")
    ctx = HinaDesktopContext(workspace_root=args.workspace)
    ctx.scheduler.start()
    srv, ctx = create_desktop_server(port=args.port, ctx=ctx)
    actual_port = srv.server_address[1]
    url = f"http://127.0.0.1:{actual_port}/"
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

    bridge = DesktopBridge(ctx)
    _boot_log("Creating PyWebView window...")
    win = webview.create_window(
        "H.I.N.A Desktop Agent — DynamicalStudios Pvt Ltd",
        url=url,
        js_api=bridge,
        width=1320,
        height=860,
        min_size=(960, 620),
    )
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
