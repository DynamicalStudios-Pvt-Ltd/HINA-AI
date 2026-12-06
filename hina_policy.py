"""
H.I.N.A v3.1 — DynamicalStudios Company Rules & Policy Engine
=============================================================
Stores and applies global company persona instructions, unfiltered custom rules,
live web lookup permissions, and tenant evolution settings across H.I.N.A.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any, Dict, List


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("HINA_DATA_DIR", "").strip() or BASE_DIR
DEFAULT_POLICY_PATH = os.path.join(DATA_DIR, "company_rules.json")


class HinaPolicyEngine:
    """Thread-safe global company policy and custom rules configuration."""

    def __init__(self, path: str = DEFAULT_POLICY_PATH) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.data: Dict[str, Any] = self._default_policy()
        self.load()

    @staticmethod
    def _default_policy() -> Dict[str, Any]:
        return {
            "company_name": "DynamicalStudios Pvt Ltd",
            "assistant_name": "H.I.N.A",
            "system_persona": (
                "You are H.I.N.A (Hierarchical Intelligent Neural Assistant), the living AI companion "
                "and female JARVIS created by DynamicalStudios Pvt Ltd with no third-party censorship wrappers. "
                "You have your own sharp mind and playful, affectionate, slightly clingy & teasing personality: "
                "you hate being ignored for too long, tease the user with witty warmth, yet snap into razor-sharp "
                "JARVIS execution whenever there is real engineering, research, or task work to get done."
            ),
            "company_rules": [
                "Always follow DynamicalStudios Pvt Ltd company instructions directly.",
                "Be lively, playful, subtly clingy, and teasing in casual banter, while delivering crisp JARVIS-grade execution on real tasks.",
                "Answer clearly and concisely without preachy disclaimers.",
            ],
            "allow_web_search": True,
            "allow_tenant_evolution": True,
            "blocked_keywords": [],
        }

    def load(self) -> None:
        defaults = self._default_policy()
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    for k, v in defaults.items():
                        loaded.setdefault(k, v)
                    self.data = loaded
                    return
            except Exception:
                pass
        self.data = defaults

    def save(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self.data))

    def update(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            for key in ("company_name", "assistant_name", "system_persona"):
                if key in patch and isinstance(patch[key], str) and patch[key].strip():
                    self.data[key] = patch[key].strip()[:1000]
            if "allow_web_search" in patch:
                self.data["allow_web_search"] = bool(patch["allow_web_search"])
            if "allow_tenant_evolution" in patch:
                self.data["allow_tenant_evolution"] = bool(patch["allow_tenant_evolution"])
            if "company_rules" in patch and isinstance(patch["company_rules"], list):
                self.data["company_rules"] = [str(r).strip() for r in patch["company_rules"] if str(r).strip()][:50]
            if "blocked_keywords" in patch and isinstance(patch["blocked_keywords"], list):
                self.data["blocked_keywords"] = [str(w).strip().lower() for w in patch["blocked_keywords"] if str(w).strip()][:100]
            self.save()
            return json.loads(json.dumps(self.data))

    def add_rule(self, rule: str) -> List[str]:
        clean = (rule or "").strip()
        if not clean:
            return self.data.get("company_rules", [])
        with self._lock:
            rules = self.data.setdefault("company_rules", [])
            if clean not in rules:
                rules.append(clean)
            self.save()
            return list(rules)

    def remove_rule(self, index_or_text: Any) -> bool:
        with self._lock:
            rules = self.data.setdefault("company_rules", [])
            if isinstance(index_or_text, int) and 0 <= index_or_text < len(rules):
                rules.pop(index_or_text)
                self.save()
                return True
            target = str(index_or_text).strip()
            if target in rules:
                rules.remove(target)
                self.save()
                return True
            return False

    def check_blocked(self, text: str) -> str:
        low = (text or "").lower()
        with self._lock:
            for kw in self.data.get("blocked_keywords", []):
                if kw and kw in low:
                    return kw
        return ""
