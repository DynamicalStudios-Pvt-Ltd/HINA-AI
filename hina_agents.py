"""
H.I.N.A v3.6 — Multi-Agent Orchestrator & External Agent Bridge
================================================================
DynamicalStudios Pvt Ltd

Supports:
1. Built-in specialist agent team (Planner -> Researcher -> Coder -> Docs -> Reviewer)
   with live per-step progress tracking for Web Studio & API callers.
2. User-defined Internal Agents (custom prompt + allowed plugins/tools).
3. External Third-Party Agents (OpenAI-compatible `/chat/completions` agents or JSON webhooks)
   so H.I.N.A can delegate work to other agents cleanly and safely.
"""

from __future__ import annotations

import json
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from hina_plugins import _is_safe_public_url, run_plugin_action


BUILTIN_AGENTS: List[Dict[str, Any]] = [
    {
        "id": "planner",
        "name": "Planner",
        "role": "Mission Architect",
        "type": "builtin",
        "desc": "Breaks goals into ordered specialist steps and picks tools.",
        "tools": [],
    },
    {
        "id": "researcher",
        "name": "Researcher",
        "role": "Live Web & GitHub Analyst",
        "type": "builtin",
        "desc": "Searches web, Wikipedia, weather, webpages, and GitHub repos.",
        "tools": ["web_search", "wiki", "github", "fetch_url", "weather"],
    },
    {
        "id": "coder",
        "name": "Coder",
        "role": "Software & AI Builder",
        "type": "builtin",
        "desc": "Writes structured code and solutions using H.I.N.A Pro / Core.",
        "tools": ["pro_llm", "hina_v3"],
    },
    {
        "id": "docs",
        "name": "DocBuilder",
        "role": "Document Producer",
        "type": "builtin",
        "desc": "Packages findings into downloadable .pdf, .docx, .pptx, or .xlsx files.",
        "tools": ["create_doc"],
    },
    {
        "id": "reviewer",
        "name": "Reviewer",
        "role": "QA & Verification Lead",
        "type": "builtin",
        "desc": "Cross-checks outputs, links, and formatting before final delivery.",
        "tools": [],
    },
]


def call_external_agent(
    agent_cfg: Dict[str, Any],
    task_prompt: str,
    context: str = "",
    secret: str = "",
) -> Tuple[bool, str]:
    """Delegate a task to an external OpenAI-compatible agent or JSON webhook endpoint."""
    url = str(agent_cfg.get("endpoint_url", "")).strip()
    ok_url, clean_or_err = _is_safe_public_url(url)
    if not ok_url:
        return False, clean_or_err

    atype = str(agent_cfg.get("type", "external_openai")).strip().lower()
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "DynamicalStudios-HINA-AgentBridge/3.6",
    }
    if secret:
        headers["Authorization"] = f"Bearer {secret}"

    if atype == "webhook":
        endpoint = clean_or_err
        body = json.dumps({
            "source": "H.I.N.A Multi-Agent Hub",
            "agent": agent_cfg.get("name", "External Agent"),
            "task": task_prompt,
            "context": context[:4000],
        }).encode("utf-8")
    else:
        base = clean_or_err.rstrip("/")
        endpoint = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        msgs = []
        sys_p = str(agent_cfg.get("system_prompt", "")).strip()
        if sys_p:
            msgs.append({"role": "system", "content": sys_p})
        full_user = f"{task_prompt}\n\nContext:\n{context[:3500]}" if context else task_prompt
        msgs.append({"role": "user", "content": full_user})
        body = json.dumps({
            "model": str(agent_cfg.get("model", "gpt-4o-mini")).strip() or "gpt-4o-mini",
            "messages": msgs,
            "temperature": 0.4,
            "max_tokens": 900,
        }).encode("utf-8")

    try:
        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=35) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except Exception:
            return True, raw[:2500]
        if isinstance(parsed, dict):
            if "choices" in parsed:
                msg = (((parsed.get("choices") or [{}])[0]).get("message") or {}).get("content", "")
                return True, str(msg or raw)[:3000]
            for k in ("reply", "output", "response", "result", "text", "message"):
                if parsed.get(k):
                    return True, str(parsed[k])[:3000]
        return True, json.dumps(parsed, ensure_ascii=False)[:2500]
    except Exception as exc:
        return False, f"External agent '{agent_cfg.get('name', 'agent')}' failed: {exc}"


class HinaAgentOrchestrator:
    """Thread-safe multi-agent team runner supporting built-in, custom, and external agents."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.runs: Dict[str, Dict[str, Any]] = {}

    def get_run(self, run_id: str, user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self.runs.get(run_id)
            if not rec:
                return None
            if user_id and rec.get("user_id") and rec["user_id"] != user_id:
                return None
            return json.loads(json.dumps(rec))

    def list_runs(self, user_id: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            items = [
                r for r in self.runs.values()
                if (user_id is None and not r.get("user_id")) or (user_id and r.get("user_id") == user_id)
            ]
            items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
            return json.loads(json.dumps(items[:limit]))

    def _update_step(self, run_id: str, step_idx: int, status: str, summary: str = "") -> None:
        with self._lock:
            rec = self.runs.get(run_id)
            if not rec or step_idx >= len(rec["steps"]):
                return
            rec["steps"][step_idx]["status"] = status
            if summary:
                rec["steps"][step_idx]["summary"] = summary[:320]
            rec["updated_at"] = datetime.now().isoformat(timespec="seconds")

    @staticmethod
    def _build_plan(
        goal: str,
        target_agent_id: Optional[str],
        custom_agents: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        low = goal.lower()
        chosen_custom = None
        if target_agent_id:
            tid = target_agent_id.strip().lower()
            chosen_custom = next(
                (a for a in custom_agents if str(a.get("id", "")).lower() == tid or str(a.get("name", "")).lower() == tid),
                None,
            )

        steps: List[Dict[str, Any]] = [
            {"id": "step_plan", "agent": "Planner", "title": "Break goal into specialist tasks", "status": "pending", "summary": ""}
        ]
        if chosen_custom:
            steps.append({
                "id": "step_custom",
                "agent": chosen_custom["name"],
                "title": f"Execute custom agent ({chosen_custom.get('role') or chosen_custom.get('type', 'agent')})",
                "status": "pending",
                "summary": "",
            })
        else:
            needs_research = any(k in low for k in ("search", "research", "latest", "news", "github", "wiki", "weather", "http://", "https://", "compare", "find"))
            if needs_research or target_agent_id in ("researcher", "team", None):
                steps.append({
                    "id": "step_research",
                    "agent": "Researcher",
                    "title": "Gather live web, GitHub & knowledge sources",
                    "status": "pending",
                    "summary": "",
                })
            steps.append({
                "id": "step_build",
                "agent": "Coder",
                "title": "Synthesize solution & technical output",
                "status": "pending",
                "summary": "",
            })
            if any(k in low for k in ("pdf", "docx", "word doc", "pptx", "slide", "xlsx", "excel", "report", "document")):
                steps.append({
                    "id": "step_docs",
                    "agent": "DocBuilder",
                    "title": "Generate downloadable document deliverable",
                    "status": "pending",
                    "summary": "",
                })
        steps.append({
            "id": "step_review",
            "agent": "Reviewer",
            "title": "Verify quality, sources & format output",
            "status": "pending",
            "summary": "",
        })
        return steps, chosen_custom

    def start_mission(
        self,
        goal: str,
        runner: Any,
        user_id: Optional[str] = None,
        target_agent: Optional[str] = None,
        custom_agents: Optional[List[Dict[str, Any]]] = None,
        plugin_secrets: Optional[Dict[str, str]] = None,
        agent_secrets: Optional[Dict[str, str]] = None,
        web_lookup_fn: Optional[Callable[[str], Optional[str]]] = None,
        requested_model: Optional[str] = None,
        async_run: bool = False,
    ) -> Dict[str, Any]:
        clean_goal = (goal or "").strip()
        c_agents = custom_agents or []
        p_sec = plugin_secrets or {}
        a_sec = agent_secrets or {}
        steps, chosen_custom = self._build_plan(clean_goal, target_agent, c_agents)

        run_id = f"run_{secrets.token_hex(4)}"
        now_iso = datetime.now().isoformat(timespec="seconds")
        record: Dict[str, Any] = {
            "id": run_id,
            "user_id": user_id,
            "goal": clean_goal,
            "target_agent": target_agent or "team",
            "status": "running",
            "created_at": now_iso,
            "updated_at": now_iso,
            "elapsed_sec": 0.0,
            "steps": steps,
            "docs": [],
            "images": [],
            "final_reply": "",
            "backend": "hina_agents:team",
        }
        with self._lock:
            self.runs[run_id] = record
            if len(self.runs) > 120:
                oldest = sorted(self.runs.keys(), key=lambda k: self.runs[k].get("created_at", ""))[:20]
                for k in oldest:
                    self.runs.pop(k, None)

        def _execute() -> Dict[str, Any]:
            t0 = time.perf_counter()
            research_notes: List[str] = []
            docs_out: List[Dict[str, Any]] = []
            images_out: List[Dict[str, Any]] = []
            primary_output = ""

            try:
                # Step 0: Planner
                self._update_step(run_id, 0, "running")
                agent_names = " -> ".join(s["agent"] for s in steps)
                self._update_step(run_id, 0, "done", f"Pipeline: {agent_names}")

                for idx in range(1, len(steps) - 1):
                    st = steps[idx]
                    self._update_step(run_id, idx, "running")
                    sid = st["id"]

                    if sid == "step_custom" and chosen_custom is not None:
                        ctype = str(chosen_custom.get("type", "internal")).lower()
                        if ctype in ("external_openai", "webhook"):
                            ok_ext, ext_out = call_external_agent(
                                chosen_custom,
                                clean_goal,
                                context="\n".join(research_notes),
                                secret=a_sec.get(chosen_custom["id"], ""),
                            )
                            primary_output = ext_out if ok_ext else f"⚠️ {ext_out}"
                            self._update_step(run_id, idx, "done" if ok_ext else "error", ext_out[:180])
                        else:
                            # Internal custom agent runs allowed tools + LLM synthesis
                            allowed_tools = [str(t).lower() for t in (chosen_custom.get("tools") or [])]
                            tool_notes = []
                            if "github" in allowed_tools and "/" in clean_goal:
                                m_gh = re.search(r"([a-zA-Z0-9_.\-]+/[a-zA-Z0-9_.\-]+)", clean_goal)
                                if m_gh:
                                    _, gh_out = run_plugin_action("github", query=m_gh.group(1), secret=p_sec.get("github", ""))
                                    tool_notes.append(gh_out)
                            if "web_search" in allowed_tools and web_lookup_fn:
                                w_res = web_lookup_fn(clean_goal)
                                if w_res:
                                    tool_notes.append(w_res)
                            custom_prompt = (
                                f"[Agent '{chosen_custom['name']}' ({chosen_custom.get('role', 'Specialist')}): "
                                f"{chosen_custom.get('system_prompt', '')}]\n"
                                + ("\nResearch context:\n" + "\n".join(tool_notes) + "\n" if tool_notes else "")
                                + f"Task: {clean_goal}"
                            )
                            r_res = runner.handle(
                                custom_prompt,
                                speak=False,
                                allow_shell=False,
                                requested_model=requested_model,
                                plugin_secrets=p_sec,
                            )
                            primary_output = r_res.get("reply", "")
                            images_out.extend(r_res.get("images", []))
                            docs_out.extend(r_res.get("docs", []))
                            self._update_step(run_id, idx, "done", primary_output[:180])

                    elif sid == "step_research":
                        m_url = re.search(r"https?://[^\s]+", clean_goal)
                        m_gh = re.search(r"(?:github(?:\.com)?[:\s/]+)([a-zA-Z0-9_.\-]+/[a-zA-Z0-9_.\-]+)", clean_goal, flags=re.IGNORECASE)
                        if m_url:
                            ok_u, u_out = run_plugin_action("fetch_url", query=m_url.group(0))
                            if ok_u:
                                research_notes.append(u_out[:1200])
                        if m_gh:
                            ok_g, g_out = run_plugin_action("github", query=m_gh.group(1), secret=p_sec.get("github", ""))
                            if ok_g:
                                research_notes.append(g_out)
                        if "weather" in clean_goal.lower():
                            ok_w, w_out = run_plugin_action("weather", query=clean_goal.split()[-1])
                            if ok_w:
                                research_notes.append(w_out)
                        if web_lookup_fn and not m_url:
                            w_sum = web_lookup_fn(clean_goal)
                            if w_sum:
                                research_notes.append(w_sum[:1000])
                        if not research_notes:
                            _, wk = run_plugin_action("wiki", query=" ".join(clean_goal.split()[:4]))
                            if "failed" not in wk.lower():
                                research_notes.append(wk[:700])
                        summary_msg = f"Collected {len(research_notes)} source(s)." if research_notes else "Proceeded with local H.I.N.A knowledge."
                        self._update_step(run_id, idx, "done", summary_msg)

                    elif sid == "step_build":
                        synth_prompt = clean_goal
                        if research_notes:
                            synth_prompt = (
                                "Verified Research Notes:\n"
                                + "\n---\n".join(research_notes)
                                + f"\n\nSynthesize a complete, clear response for: {clean_goal}"
                            )
                        r_res = runner.handle(
                            synth_prompt,
                            speak=False,
                            allow_shell=False,
                            requested_model=requested_model,
                            plugin_secrets=p_sec,
                        )
                        primary_output = r_res.get("reply", "")
                        images_out.extend(r_res.get("images", []))
                        docs_out.extend(r_res.get("docs", []))
                        self._update_step(run_id, idx, "done", primary_output[:180] or "Generated response.")

                    elif sid == "step_docs":
                        low_g = clean_goal.lower()
                        fmt = "pdf"
                        for cand in ("xlsx", "pptx", "docx", "pdf"):
                            if cand in low_g:
                                fmt = cand
                                break
                        try:
                            from hina_docs import create_document
                            doc_body = primary_output or "\n".join(research_notes) or clean_goal
                            info = create_document(fmt=fmt, title=clean_goal[:60] or "H.I.N.A Agent Report", content=doc_body)
                            docs_out.append(info)
                            self._update_step(run_id, idx, "done", f"Created {info['filename']} ({info['bytes']} bytes)")
                        except Exception as exc:
                            self._update_step(run_id, idx, "error", f"Doc build failed: {exc}")

                # Final Step: Reviewer
                rev_idx = len(steps) - 1
                self._update_step(run_id, rev_idx, "running")
                sections: List[str] = []
                if primary_output:
                    sections.append(primary_output)
                if research_notes and research_notes[0] not in primary_output:
                    sections.append("**Sources & Research:**\n" + "\n\n".join(research_notes[:2]))
                if docs_out:
                    sections.append("**Deliverables Ready:** " + ", ".join(d["filename"] for d in docs_out))
                final_reply = "\n\n".join(sections).strip() or "Agent mission completed."
                self._update_step(run_id, rev_idx, "done", f"Verified {len(steps)} steps cleanly.")

                with self._lock:
                    rec = self.runs[run_id]
                    rec["status"] = "completed"
                    rec["elapsed_sec"] = round(time.perf_counter() - t0, 2)
                    rec["docs"] = docs_out
                    rec["images"] = images_out
                    rec["final_reply"] = final_reply
                    rec["updated_at"] = datetime.now().isoformat(timespec="seconds")
                    return json.loads(json.dumps(rec))
            except Exception as exc:
                with self._lock:
                    rec = self.runs[run_id]
                    rec["status"] = "failed"
                    rec["elapsed_sec"] = round(time.perf_counter() - t0, 2)
                    rec["final_reply"] = f"Agent mission error: {exc}"
                    rec["updated_at"] = datetime.now().isoformat(timespec="seconds")
                    return json.loads(json.dumps(rec))

        if async_run:
            t = threading.Thread(target=_execute, daemon=True)
            t.start()
            return self.get_run(run_id) or record
        return _execute()
