"""
H.I.N.A Browser Controller — Pure-Python CDP & Playwright DOM Automation
========================================================================
DynamicalStudios Pvt Ltd

Gives H.I.N.A Pro an interactive headless Chromium/Edge browser tool
(`goto`, `click`, `type`, `eval_js`, `screenshot`, `extract`, `close`)
with SSRF protections for public web servers and full local testing support
when explicitly enabled inside H.I.N.A Desktop.
"""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_GENERATED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "generated_images")


def is_safe_browser_url(url: str, allow_local_urls: bool = False) -> Tuple[bool, str]:
    """Validate URL scheme and guard internal/loopback targets unless allow_local_urls is True."""
    raw = (url or "").strip()
    if not raw.startswith(("http://", "https://")):
        return False, "Only http:// and https:// URLs are allowed."
    parsed = urllib.parse.urlparse(raw)
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "Missing hostname in URL."
    if allow_local_urls:
        return True, ""
    if host in ("localhost", "0.0.0.0", "metadata.google.internal") or host.endswith((".local", ".internal")):
        return False, f"Blocked private/internal host '{host}' in Web Studio browser."
    try:
        infos = socket.getaddrinfo(host, None)
        for item in infos:
            ip_str = item[4][0].split("%")[0]
            ip_obj = ipaddress.ip_address(ip_str)
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved or ip_obj.is_multicast:
                return False, f"Blocked private/loopback IP '{ip_str}' in Web Studio browser."
    except Exception:
        # Allow DNS failures to surface cleanly during navigation rather than blocking offline tests
        pass
    return True, ""


def find_browser_executable() -> Optional[str]:
    """Locate Microsoft Edge or Google Chrome executable on Windows/Linux/macOS."""
    candidates = [
        shutil.which("msedge"),
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


class _MiniCDPWebSocket:
    """Minimal synchronous RFC-6455 WebSocket client over localhost for Chrome DevTools Protocol."""

    def __init__(self, ws_url: str, timeout: float = 20.0) -> None:
        parsed = urllib.parse.urlparse(ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(handshake.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("CDP WebSocket handshake closed early")
            buf += chunk
        hdr_raw, self._extra = buf.split(b"\r\n\r\n", 1)
        status_line = hdr_raw.split(b"\r\n", 1)[0].decode("latin1")
        if "101" not in status_line:
            raise RuntimeError(f"CDP WebSocket upgrade failed: {status_line}")
        self._msg_id = 0

    def _recv_exact(self, n: int) -> bytes:
        out = bytearray()
        if self._extra:
            take = min(n, len(self._extra))
            out.extend(self._extra[:take])
            self._extra = self._extra[take:]
        while len(out) < n:
            chunk = self.sock.recv(n - len(out))
            if not chunk:
                raise RuntimeError("CDP WebSocket EOF")
            out.extend(chunk)
        return bytes(out)

    def _send_frame(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        header = bytearray([0x81])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _recv_frame(self) -> Tuple[int, bytes]:
        b1, b2 = self._recv_exact(2)
        opcode = b1 & 0x0F
        masked = bool(b2 & 0x80)
        length = b2 & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._recv_exact(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._recv_exact(8))[0]
        mask_key = self._recv_exact(4) if masked else b""
        data = self._recv_exact(length)
        if masked:
            data = bytes(b ^ mask_key[i % 4] for i, b in enumerate(data))
        return opcode, data

    def call(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._msg_id += 1
        cid = self._msg_id
        self._send_frame(json.dumps({"id": cid, "method": method, "params": params or {}}))
        while True:
            opcode, data = self._recv_frame()
            if opcode == 0x8:
                raise RuntimeError("CDP socket closed")
            if opcode == 0x9:
                continue
            if opcode in (0x1, 0x2):
                msg = json.loads(data.decode("utf-8", errors="replace"))
                if msg.get("id") == cid:
                    if "error" in msg:
                        raise RuntimeError(str(msg["error"].get("message", msg["error"])))
                    return msg.get("result") or {}

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


class HinaBrowserController:
    """Thread-safe interactive headless Edge/Chrome browser controller."""

    def __init__(self, generated_dir: str = DEFAULT_GENERATED_DIR, allow_local_urls: bool = False) -> None:
        self.generated_dir = generated_dir
        self.allow_local_urls = allow_local_urls
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[Any]] = None
        self._user_dir: Optional[str] = None
        self._ws: Optional[_MiniCDPWebSocket] = None
        self._last_url: str = ""

    def _ensure_started(self) -> _MiniCDPWebSocket:
        if self._ws is not None and self._proc is not None and self._proc.poll() is None:
            return self._ws
        self._close_unlocked()
        exe = find_browser_executable()
        if not exe:
            raise RuntimeError("No Chrome or Microsoft Edge executable found on this system.")
        user_dir = tempfile.mkdtemp(prefix="hina_cdp_")
        port_sock = socket.socket()
        port_sock.bind(("127.0.0.1", 0))
        debug_port = port_sock.getsockname()[1]
        port_sock.close()

        flags = [
            exe,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            f"--remote-debugging-port={debug_port}",
            f"--user-data-dir={user_dir}",
            "about:blank",
        ]
        self._user_dir = user_dir
        self._proc = subprocess.Popen(flags, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        ws_url = ""
        deadline = time.time() + 12.0
        while time.time() < deadline:
            if self._proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{debug_port}/json", timeout=1.5) as resp:
                    targets = json.loads(resp.read().decode("utf-8"))
                page_target = next((t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")), None)
                if page_target:
                    ws_url = page_target["webSocketDebuggerUrl"]
                    break
            except Exception:
                time.sleep(0.25)
        if not ws_url:
            self._close_unlocked()
            raise RuntimeError("Failed to attach to headless Edge/Chrome DevTools endpoint.")
        self._ws = _MiniCDPWebSocket(ws_url, timeout=20.0)
        self._ws.call("Page.enable")
        self._ws.call("Runtime.enable")
        return self._ws

    def _close_unlocked(self) -> None:
        if self._ws is not None:
            self._ws.close()
            self._ws = None
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._user_dir and os.path.isdir(self._user_dir):
            shutil.rmtree(self._user_dir, ignore_errors=True)
            self._user_dir = None

    def close(self) -> str:
        with self._lock:
            self._close_unlocked()
            self._last_url = ""
            return "Closed interactive browser session."

    def _eval(self, ws: _MiniCDPWebSocket, expr: str) -> Any:
        res = ws.call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        if "exceptionDetails" in res:
            raise RuntimeError(str(res["exceptionDetails"].get("text", "JS execution error")))
        return (res.get("result") or {}).get("value")

    def _page_snapshot(self, ws: _MiniCDPWebSocket) -> Dict[str, Any]:
        js = """(() => {
            const title = document.title || '';
            const url = location.href || '';
            const text = (document.body ? document.body.innerText : '').replace(/\\s+/g, ' ').trim().slice(0, 1800);
            const els = [];
            document.querySelectorAll('a,button,input,textarea,select').forEach((el, idx) => {
                if (els.length >= 20) return;
                const tag = el.tagName.toLowerCase();
                const id = el.id ? '#' + el.id : '';
                const txt = (el.innerText || el.value || el.placeholder || el.getAttribute('aria-label') || '').trim().slice(0, 48);
                els.push(`${tag}${id}${txt ? ': ' + txt : ''}`);
            });
            return { title, url, text, interactive: els };
        })()"""
        return self._eval(ws, js) or {}

    def run_action(
        self,
        action: str,
        url: str = "",
        selector: str = "",
        text: str = "",
        script: str = "",
        press_enter: bool = False,
        allow_eval: bool = False,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        act = (action or "goto").strip().lower()
        if act == "close":
            return self.close(), None

        with self._lock:
            ws = self._ensure_started()
            if act == "goto":
                ok, err = is_safe_browser_url(url, allow_local_urls=self.allow_local_urls)
                if not ok:
                    return f"Blocked URL: {err}", None
                ws.call("Page.navigate", {"url": url.strip()})
                time.sleep(1.5)
                self._last_url = url.strip()
                snap = self._page_snapshot(ws)
                return json.dumps(snap, ensure_ascii=False)[:3200], None

            if act == "extract":
                snap = self._page_snapshot(ws)
                return json.dumps(snap, ensure_ascii=False)[:3200], None

            if act == "click":
                sel = json.dumps(selector)
                js = f"""(() => {{
                    const el = document.querySelector({sel});
                    if (!el) return 'Element not found: ' + {sel};
                    el.scrollIntoView({{block: 'center'}});
                    el.click();
                    return 'Clicked ' + {sel};
                }})()"""
                out = self._eval(ws, js)
                time.sleep(0.8)
                snap = self._page_snapshot(ws)
                return json.dumps({"action": out, "page": snap}, ensure_ascii=False)[:3200], None

            if act == "type":
                sel = json.dumps(selector)
                val = json.dumps(text)
                enter_js = (
                    "el.form ? el.form.requestSubmit() : el.dispatchEvent(new KeyboardEvent('keydown', {key:'Enter', bubbles:true}));"
                    if press_enter else ""
                )
                js = f"""(() => {{
                    const el = document.querySelector({sel});
                    if (!el) return 'Input not found: ' + {sel};
                    el.focus();
                    const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
                    const desc = Object.getOwnPropertyDescriptor(proto, 'value');
                    if (desc && desc.set) desc.set.call(el, {val}); else el.value = {val};
                    el.dispatchEvent(new Event('input', {{bubbles: true}}));
                    el.dispatchEvent(new Event('change', {{bubbles: true}}));
                    {enter_js}
                    return 'Typed into ' + {sel};
                }})()"""
                out = self._eval(ws, js)
                time.sleep(0.6)
                snap = self._page_snapshot(ws)
                return json.dumps({"action": out, "page": snap}, ensure_ascii=False)[:3200], None

            if act == "screenshot":
                shot = ws.call("Page.captureScreenshot", {"format": "png"})
                raw = base64.b64decode(shot["data"])
                os.makedirs(self.generated_dir, exist_ok=True)
                fname = f"browser_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
                fpath = os.path.join(self.generated_dir, fname)
                with open(fpath, "wb") as bf:
                    bf.write(raw)
                info = {
                    "filename": fname,
                    "path": fpath,
                    "url": f"/generated/{fname}",
                    "prompt": f"Browser screenshot ({self._last_url or 'page'})",
                    "model": "hina_browser_cdp",
                }
                return f"Captured browser screenshot -> {info['url']}", info

            if act == "eval_js":
                if not allow_eval:
                    return "eval_js is only enabled in local Desktop mode.", None
                out = self._eval(ws, script or "document.title")
                return json.dumps({"result": out}, ensure_ascii=False, default=str)[:3000], None

            return f"Unknown browser_action '{act}'. Supported: goto, click, type, extract, screenshot, eval_js, close.", None
