"""
H.I.N.A MCP Client & Registry — Pure-Python JSON-RPC 2.0 MCP Bridge
====================================================================
DynamicalStudios Pvt Ltd

Connects H.I.N.A Pro to external Model Context Protocol (MCP) servers over:
- HTTP JSON-RPC 2.0 (`url`, guarded against SSRF unless allow_local=True)
- Stdio subprocesses (`command`, `args`, Desktop / local admin only)
"""

from __future__ import annotations

import ipaddress
import json
import os
import shutil
import socket
import subprocess
import threading
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_MCP_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hina_mcp_servers.json")


def _safe_mcp_url(url: str, allow_local: bool = False) -> Tuple[bool, str]:
    raw = (url or "").strip()
    if not raw.startswith(("https://", "http://")):
        return False, "MCP HTTP URL must start with https:// or http://"
    if not allow_local and raw.startswith("http://"):
        return False, "Public Web Studio MCP URLs must use https://"
    parsed = urllib.parse.urlparse(raw)
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "Missing hostname"
    if allow_local:
        return True, ""
    if host in ("localhost", "0.0.0.0", "metadata.google.internal") or host.endswith((".local", ".internal")):
        return False, f"Blocked private host '{host}'"
    try:
        for item in socket.getaddrinfo(host, None):
            ip_obj = ipaddress.ip_address(item[4][0].split("%")[0])
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved:
                return False, f"Blocked private/loopback IP '{ip_obj}'"
    except Exception:
        pass
    return True, ""


def _http_mcp_rpc(url: str, payload: Dict[str, Any], headers: Optional[Dict[str, str]] = None, timeout: float = 15.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json", **(headers or {})},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _stdio_mcp_session(command: str, args: List[str], env: Optional[Dict[str, str]], calls: List[Dict[str, Any]], timeout: float = 15.0) -> List[Dict[str, Any]]:
    exe = shutil.which(command) or command
    proc_env = dict(os.environ)
    if env:
        for k, v in env.items():
            proc_env[str(k)] = str(v)
    proc = subprocess.Popen(
        [exe] + [str(a) for a in args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=proc_env,
    )
    responses: List[Dict[str, Any]] = []
    try:
        init_req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "HINA-Studio", "version": "3.6"}},
        }
        init_notif = {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}
        lines = [json.dumps(init_req), json.dumps(init_notif)] + [json.dumps(c) for c in calls]
        stdout_data, _ = proc.communicate("\n".join(lines) + "\n", timeout=timeout)
        for line in stdout_data.splitlines():
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
                if "id" in obj:
                    responses.append(obj)
            except Exception:
                continue
    finally:
        if proc.poll() is None:
            proc.kill()
    return responses


class HinaMcpRegistry:
    """Thread-safe MCP server registry & JSON-RPC 2.0 tool executor."""

    def __init__(self, path: str = DEFAULT_MCP_PATH, allow_stdio: bool = False, allow_local_urls: bool = False) -> None:
        self.path = path
        self.allow_stdio = allow_stdio
        self.allow_local_urls = allow_local_urls
        self._lock = threading.RLock()
        self.servers: Dict[str, Dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        with self._lock:
            if not os.path.isfile(self.path):
                self.servers = {}
                return
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self.servers = raw.get("servers", {}) if isinstance(raw, dict) else {}
            except Exception:
                self.servers = {}

    def save(self) -> None:
        with self._lock:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump({"servers": self.servers}, f, indent=2)

    def add_server(
        self,
        name: str,
        transport: str = "http",
        url: str = "",
        command: str = "",
        args: Optional[List[str]] = None,
        headers: Optional[Dict[str, str]] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> Tuple[bool, Dict[str, Any]]:
        clean_id = "".join(c for c in (name or "").strip().lower() if c.isalnum() or c in ("_", "-"))
        if not clean_id:
            return False, {"error": "Invalid MCP server name"}
        tr = (transport or "http").strip().lower()
        if tr == "stdio":
            if not self.allow_stdio:
                return False, {"error": "Stdio MCP subprocesses require Desktop App or local admin mode."}
            if not (command or "").strip():
                return False, {"error": "Missing command for stdio MCP server"}
            entry: Dict[str, Any] = {
                "id": clean_id,
                "name": name.strip(),
                "transport": "stdio",
                "command": command.strip(),
                "args": [str(a) for a in (args or [])],
                "env": {str(k): str(v) for k, v in (env or {}).items()},
                "tools": [],
                "status": "configured",
            }
        else:
            ok_url, err = _safe_mcp_url(url, allow_local=self.allow_local_urls)
            if not ok_url:
                return False, {"error": err}
            entry = {
                "id": clean_id,
                "name": name.strip(),
                "transport": "http",
                "url": url.strip(),
                "headers": {str(k): str(v) for k, v in (headers or {}).items()},
                "tools": [],
                "status": "configured",
            }
        with self._lock:
            self.servers[clean_id] = entry
            self.save()
        ok_disc, disc = self.discover_tools(clean_id)
        return True, {"server": self.get_public_server(clean_id), "discovered": ok_disc, "detail": disc}

    def remove_server(self, server_id: str) -> bool:
        with self._lock:
            removed = self.servers.pop(server_id, None) is not None
            if removed:
                self.save()
            return removed

    def get_public_server(self, server_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            srv = self.servers.get(server_id)
            if not srv:
                return None
            pub = {k: v for k, v in srv.items() if k not in ("headers", "env")}
            pub["has_auth"] = bool(srv.get("headers") or srv.get("env"))
            return pub

    def list_public_servers(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [self.get_public_server(sid) for sid in sorted(self.servers.keys()) if self.get_public_server(sid)]

    def discover_tools(self, server_id: str) -> Tuple[bool, str]:
        with self._lock:
            srv = self.servers.get(server_id)
            if not srv:
                return False, "Server not found"
            srv = dict(srv)
        try:
            if srv["transport"] == "stdio":
                if not self.allow_stdio:
                    return False, "Stdio disabled"
                resps = _stdio_mcp_session(
                    srv["command"],
                    srv.get("args", []),
                    srv.get("env"),
                    [{"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}],
                )
                list_resp = next((r for r in resps if r.get("id") == 2), {})
            else:
                ok_u, err = _safe_mcp_url(srv["url"], allow_local=self.allow_local_urls)
                if not ok_u:
                    return False, err
                list_resp = _http_mcp_rpc(
                    srv["url"],
                    {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                    headers=srv.get("headers"),
                )
            if "error" in list_resp:
                raise RuntimeError(str(list_resp["error"]))
            tools = ((list_resp.get("result") or {}).get("tools") or [])
            clean_tools = [
                {"name": str(t.get("name", "")), "description": str(t.get("description", ""))[:160]}
                for t in tools if isinstance(t, dict) and t.get("name")
            ]
            with self._lock:
                if server_id in self.servers:
                    self.servers[server_id]["tools"] = clean_tools
                    self.servers[server_id]["status"] = f"ready ({len(clean_tools)} tools)"
                    self.save()
            return True, f"Loaded {len(clean_tools)} tools"
        except Exception as exc:
            with self._lock:
                if server_id in self.servers:
                    self.servers[server_id]["status"] = f"error: {str(exc)[:100]}"
                    self.save()
            return False, str(exc)

    def call_tool(self, server_id: str, tool_name: str, arguments: Optional[Dict[str, Any]] = None) -> str:
        with self._lock:
            srv = self.servers.get(server_id)
            if not srv:
                return f"Unknown MCP server '{server_id}'. Connected: {', '.join(self.servers.keys()) or 'none'}"
            srv = dict(srv)
        try:
            rpc_call = {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments or {}},
            }
            if srv["transport"] == "stdio":
                if not self.allow_stdio:
                    return "Stdio MCP servers are only runnable inside Desktop App / local admin."
                resps = _stdio_mcp_session(srv["command"], srv.get("args", []), srv.get("env"), [rpc_call])
                resp = next((r for r in resps if r.get("id") == 3), {})
            else:
                ok_u, err = _safe_mcp_url(srv["url"], allow_local=self.allow_local_urls)
                if not ok_u:
                    return f"Blocked MCP URL: {err}"
                resp = _http_mcp_rpc(srv["url"], rpc_call, headers=srv.get("headers"))
            if "error" in resp:
                return f"MCP error: {resp['error']}"
            res = resp.get("result") or {}
            content = res.get("content")
            if isinstance(content, list):
                parts = [str(c.get("text", c)) if isinstance(c, dict) else str(c) for c in content]
                return "\n".join(parts)[:3500] or json.dumps(res)[:3500]
            return json.dumps(res, ensure_ascii=False)[:3500]
        except Exception as exc:
            return f"MCP call failed ({server_id}.{tool_name}): {exc}"

    def describe_for_prompt(self) -> str:
        with self._lock:
            if not self.servers:
                return ""
            lines: List[str] = []
            for sid, srv in self.servers.items():
                tools = ", ".join(t["name"] for t in srv.get("tools", [])[:8]) or "undiscovered"
                lines.append(f"- {sid} ({srv.get('transport')}): {tools}")
            return "\n".join(lines)
