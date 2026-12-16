"""
H.I.N.A. CLI — Unified Command-Line Interface
=============================================
Subcommands:
  hina status [--url http://127.0.0.1:8787]
  hina chat "<prompt>" [--model auto] [--url http://127.0.0.1:8787]
  hina swarm "<goal1>" "<goal2>" ... [--url http://127.0.0.1:8787]
  hina serve [--host 127.0.0.1] [--port 8787]
  hina doctor
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional


DEFAULT_URL = os.environ.get("HINA_API_ORIGIN", "http://127.0.0.1:8787").rstrip("/")


def _http_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 30) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def cmd_status(args: argparse.Namespace) -> int:
    try:
        d = _http_json(f"{args.url.rstrip('/')}/api/system/diagnostics", timeout=10)
        print(json.dumps(d, indent=2))
        return 0
    except Exception as exc:
        print(f"H.I.N.A. server unreachable at {args.url}: {exc}", file=sys.stderr)
        return 1


def cmd_chat(args: argparse.Namespace) -> int:
    prompt = " ".join(args.prompt).strip()
    if not prompt:
        print(f"H.I.N.A. Interactive CLI (model: {args.model}). Type 'exit' to quit.")
        while True:
            try:
                line = input("You > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not line:
                continue
            if line.lower() in ("exit", "quit", "/exit", "/quit"):
                return 0
            try:
                d = _http_json(
                    f"{args.url.rstrip('/')}/api/chat",
                    {"prompt": line, "model": args.model, "private": False},
                    timeout=120,
                )
                print(f"H.I.N.A. > {d.get('reply') or d.get('error') or json.dumps(d)}\n")
            except Exception as exc:
                print(f"Error: {exc}", file=sys.stderr)
        return 0
    try:
        d = _http_json(
            f"{args.url.rstrip('/')}/api/chat",
            {"prompt": prompt, "model": args.model, "private": False},
            timeout=120,
        )
        print(d.get("reply") or d.get("error") or json.dumps(d))
        return 0
    except urllib.error.HTTPError as exc:
        print(exc.read().decode("utf-8", errors="replace"), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Chat error: {exc}", file=sys.stderr)
        return 1


def cmd_setup(_: argparse.Namespace) -> int:
    root = os.path.dirname(os.path.abspath(__file__))
    env_path = os.path.join(root, ".env")
    existing: Dict[str, str] = {}
    if os.path.isfile(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for ln in f:
                if "=" in ln and not ln.strip().startswith("#"):
                    k, v = ln.strip().split("=", 1)
                    existing[k.strip()] = v.strip()
    key = input("OpenRouter API key (leave blank to keep current / use local GPU): ").strip()
    if key:
        existing["OPENROUTER_API_KEY"] = key
    with open(env_path, "w", encoding="utf-8") as f:
        for k, v in existing.items():
            f.write(f"{k}={v}\n")
    print(f"Saved configuration to {env_path}. Run 'hina serve' to start.")
    return 0


def cmd_swarm(args: argparse.Namespace) -> int:
    goals = [g.strip() for g in args.goals if g.strip()]
    if not goals:
        print("Provide at least one goal: hina swarm \"Task 1\" \"Task 2\"", file=sys.stderr)
        return 2
    try:
        d = _http_json(f"{args.url.rstrip('/')}/api/agents/swarm", {"goals": goals, "model": args.model}, timeout=120)
        print(d.get("merged_reply") or json.dumps(d, indent=2))
        return 0 if d.get("status") == "completed" else 1
    except Exception as exc:
        print(f"Swarm error: {exc}", file=sys.stderr)
        return 1


def cmd_serve(args: argparse.Namespace) -> int:
    cmd = [sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "hina_server.py"), "--host", args.host, "--port", str(args.port)]
    return subprocess.call(cmd)


def cmd_doctor(_: argparse.Namespace) -> int:
    root = os.path.dirname(os.path.abspath(__file__))
    env_ok = os.path.isfile(os.path.join(root, ".env"))
    vrm_ok = os.path.isfile(os.path.join(root, "web", "public", "assets", "hina.vrm"))
    try:
        from hina_tts import is_neural_tts_ready
        tts_ok = bool(is_neural_tts_ready())
    except Exception:
        tts_ok = False
    print(json.dumps({
        "root": root,
        "python": sys.version.split()[0],
        "env_file": env_ok,
        "vrm_asset": vrm_ok,
        "neural_tts_ready": tts_ok,
    }, indent=2))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="hina", description="H.I.N.A. Studio & Autonomous Agent CLI")
    sub = parser.add_subparsers(dest="command")

    p_st = sub.add_parser("status", help="Check live H.I.N.A. backend diagnostics")
    p_st.add_argument("--url", default=DEFAULT_URL)
    p_st.set_defaults(func=cmd_status)

    p_ch = sub.add_parser("chat", help="Send a prompt or start an interactive CLI chat session")
    p_ch.add_argument("prompt", nargs="*", help="Prompt text (omit for interactive REPL)")
    p_ch.add_argument("--model", default="auto")
    p_ch.add_argument("--url", default=DEFAULT_URL)
    p_ch.set_defaults(func=cmd_chat)

    p_su = sub.add_parser("setup", help="Configure OpenRouter / local GPU keys in .env")
    p_su.set_defaults(func=cmd_setup)

    p_sw = sub.add_parser("swarm", help="Run parallel subagent goals")
    p_sw.add_argument("goals", nargs="+", help="One or more independent goals")
    p_sw.add_argument("--model", default="")
    p_sw.add_argument("--url", default=DEFAULT_URL)
    p_sw.set_defaults(func=cmd_swarm)

    p_sv = sub.add_parser("serve", help="Start the H.I.N.A. backend server")
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8787)
    p_sv.set_defaults(func=cmd_serve)

    p_dr = sub.add_parser("doctor", help="Check local environment, VRM asset, and neural TTS readiness")
    p_dr.set_defaults(func=cmd_doctor)

    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
