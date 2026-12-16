"""SQLite-backed HTTP & Playwright Headless Scraper Worker for H.I.N.A AI Studio."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sqlite3
import time
import urllib.parse
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

from lxml import html as lxml_html

_ANTIBOT_MARKERS = (
    "cf-turnstile",
    "g-recaptcha",
    "hcaptcha",
    "verify you are human",
    "just a moment...",
)
_TAG_ATTR_RE = re.compile(r"^([a-zA-Z0-9_-]*)(?:#([a-zA-Z0-9_-]+))?(?:\.([a-zA-Z0-9_.-]+))?(?:@([a-zA-Z0-9_-]+))?$")


def _rule_to_xpath_attr(rule: str) -> Tuple[str, Optional[str]]:
    raw = (rule or "").strip()
    if raw.startswith("xpath:"):
        xp = raw[6:].strip()
        if "/@" in xp:
            base, _, attr = xp.rpartition("/@")
            return base, attr
        return xp, None
    segs: List[str] = []
    attr_name: Optional[str] = None
    parts = raw.split()
    for i, seg in enumerate(parts):
        m = _TAG_ATTR_RE.match(seg)
        if not m:
            raise ValueError(f"Unsupported selector syntax: {rule}")
        tag, elem_id, classes, attr = m.groups()
        if i < len(parts) - 1 and attr:
            raise ValueError(f"Attribute @{attr} must be on the final segment: {rule}")
        if attr:
            attr_name = attr
        preds: List[str] = []
        if elem_id:
            preds.append(f"@id='{elem_id}'")
        if classes:
            for c in classes.split("."):
                if c:
                    preds.append(f"contains(concat(' ', normalize-space(@class), ' '), ' {c} ')")
        segs.append(f"//{tag or '*'}{('[' + ' and '.join(preds) + ']') if preds else ''}")
    return "".join(segs), attr_name


def extract_structured(html_text: str, fields: Dict[str, str], item_selector: str = "") -> List[Dict[str, Any]]:
    if not (html_text or "").strip():
        return []
    tree = lxml_html.fromstring(html_text)

    def _from_node(node: Any) -> Dict[str, Any]:
        row: Dict[str, Any] = {}
        for col, rule in fields.items():
            xp, attr = _rule_to_xpath_attr(str(rule))
            rel_xp = f".{xp}" if xp.startswith("//") else xp
            vals: List[str] = []
            for m in node.xpath(rel_xp):
                raw = m.get(attr, "") if (attr and hasattr(m, "get")) else (m if isinstance(m, str) else m.text_content())
                clean = " ".join(str(raw).split())
                if clean:
                    vals.append(clean)
            row[col] = vals[0] if len(vals) == 1 else (vals if vals else "")
        return row

    if item_selector.strip():
        ixp, _ = _rule_to_xpath_attr(item_selector)
        return [r for r in (_from_node(c) for c in tree.xpath(ixp)) if any(r.values())]
    one = _from_node(tree)
    return [one] if any(one.values()) else []


class HinaScraperStore:
    """Thread-safe SQLite WAL scrape job queue and deduplicated records store."""

    def __init__(self, db_path: str = os.path.join("datasets", "hina_scraper.db")) -> None:
        self.db_path = os.path.abspath(db_path)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL;")
        return c

    def _init_db(self) -> None:
        with self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS scrape_jobs (
                    id TEXT PRIMARY KEY,
                    user_id TEXT DEFAULT '',
                    name TEXT NOT NULL,
                    entry_url TEXT NOT NULL,
                    engine_mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    records_count INTEGER DEFAULT 0,
                    paused_reason TEXT DEFAULT '',
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS scrape_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    dedupe_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    UNIQUE(job_id, dedupe_hash)
                );
                """
            )

    def run_scrape(
        self,
        url: str,
        fields: Dict[str, str],
        item_selector: str = "",
        next_page_selector: str = "",
        engine_mode: str = "http_fetch",
        name: str = "Studio Scrape",
        user_id: str = "",
        max_pages: int = 5,
    ) -> Dict[str, Any]:
        jid = f"scr_{uuid.uuid4().hex[:8]}"
        now = time.time()
        with self._conn() as c:
            c.execute(
                "INSERT INTO scrape_jobs (id, user_id, name, entry_url, engine_mode, status, created_at) VALUES (?, ?, ?, ?, ?, 'running', ?)",
                (jid, user_id, name, url, engine_mode, now),
            )

        queue_urls = [url]
        visited = set()
        total_saved = 0
        paused_reason = ""
        status = "completed"

        while queue_urls and len(visited) < max_pages:
            cur_url = queue_urls.pop(0)
            if cur_url in visited:
                continue
            visited.add(cur_url)

            code, html_txt = self._fetch(cur_url, engine_mode)
            low = html_txt[:12000].lower()
            if code in (403, 429) and any(m in low for m in _ANTIBOT_MARKERS) or any(m in low for m in _ANTIBOT_MARKERS):
                status = "paused"
                paused_reason = f"Stopped at anti-bot/CAPTCHA gate (HTTP {code})."
                break
            if code >= 400:
                continue

            rows = extract_structured(html_txt, fields, item_selector=item_selector)
            with self._conn() as c:
                for rec in rows:
                    canon = json.dumps(rec, sort_keys=True, ensure_ascii=False)
                    dh = hashlib.sha256(canon.encode("utf-8")).hexdigest()
                    ins = c.execute(
                        "INSERT OR IGNORE INTO scrape_records (job_id, source_url, dedupe_hash, payload_json, created_at) VALUES (?, ?, ?, ?, ?)",
                        (jid, cur_url, dh, canon, time.time()),
                    )
                    total_saved += ins.rowcount

            if next_page_selector.strip():
                tree = lxml_html.fromstring(html_txt)
                nxp, nattr = _rule_to_xpath_attr(next_page_selector)
                for el in tree.xpath(nxp):
                    href = el.get(nattr or "href", "") if hasattr(el, "get") else ""
                    if href:
                        nxt = urllib.parse.urljoin(cur_url, href)
                        if nxt not in visited:
                            queue_urls.append(nxt)

        with self._conn() as c:
            c.execute(
                "UPDATE scrape_jobs SET status = ?, records_count = ?, paused_reason = ? WHERE id = ?",
                (status, total_saved, paused_reason, jid),
            )
            recs = [
                {"source_url": r["source_url"], **json.loads(r["payload_json"])}
                for r in c.execute("SELECT source_url, payload_json FROM scrape_records WHERE job_id = ? ORDER BY id ASC LIMIT 200", (jid,)).fetchall()
            ]
        return {"id": jid, "name": name, "status": status, "pages_fetched": len(visited), "records_saved": total_saved, "paused_reason": paused_reason, "records": recs}

    @staticmethod
    def _fetch(url: str, engine_mode: str) -> Tuple[int, str]:
        if engine_mode == "playwright_headless":
            try:
                from playwright.sync_api import sync_playwright
                with sync_playwright() as p:
                    b = p.chromium.launch(headless=True)
                    try:
                        pg = b.new_page(user_agent="HINA-Studio/3.6")
                        resp = pg.goto(url, wait_until="domcontentloaded", timeout=20000)
                        return (resp.status if resp else 200), pg.content()
                    finally:
                        b.close()
            except Exception:
                pass
        req = urllib.request.Request(url, headers={"User-Agent": "HINA-Studio/3.6"})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, r.read(1_500_000).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as he:
            return he.code, he.read(200_000).decode("utf-8", errors="replace")

    def list_jobs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM scrape_jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()]

    def get_records(self, job_id: str) -> List[Dict[str, Any]]:
        with self._conn() as c:
            return [
                {"source_url": r["source_url"], **json.loads(r["payload_json"])}
                for r in c.execute("SELECT source_url, payload_json FROM scrape_records WHERE job_id = ? ORDER BY id ASC LIMIT 500", (job_id,)).fetchall()
            ]
