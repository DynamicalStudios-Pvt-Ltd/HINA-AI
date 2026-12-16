"""
H.I.N.A Enterprise — Postgres, Redis & Per-Tenant Usage Metering
================================================================

Provides commercial-grade multi-tenant persistence, sliding-window rate
limiting, and token/cost metering with automatic local fallback:
- Postgres when `DATABASE_URL` is configured and `psycopg`/`psycopg2` is available
- SQLite WAL (`data/hina_enterprise.db`) otherwise
- Redis when `REDIS_URL` is configured and `redis` is available
- Thread-safe in-memory sliding window otherwise
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from collections import defaultdict, deque
from typing import Any, Deque, Dict, Optional, Tuple


PLAN_QUOTAS: Dict[str, Dict[str, int]] = {
    "free": {"monthly_token_limit": 250_000, "rpm_limit": 20},
    "starter": {"monthly_token_limit": 2_000_000, "rpm_limit": 60},
    "pro": {"monthly_token_limit": 5_000_000, "rpm_limit": 240},
    "enterprise": {"monthly_token_limit": 100_000_000, "rpm_limit": 1000},
}


class RedisQuotaLimiter:
    """Sliding-window per-tenant rate limiter backed by Redis or in-memory deque."""

    def __init__(self, redis_url: str = "") -> None:
        self.redis_url = (redis_url or os.environ.get("REDIS_URL", "")).strip()
        self._client: Optional[Any] = None
        self.backend = "memory"
        if self.redis_url:
            try:
                import redis  # type: ignore

                client = redis.Redis.from_url(self.redis_url, decode_responses=True, socket_connect_timeout=2)
                client.ping()
                self._client = client
                self.backend = "redis"
            except Exception:
                self._client = None
                self.backend = "memory"
        self._lock = threading.Lock()
        self._windows: Dict[str, Deque[float]] = defaultdict(deque)

    def check_and_consume(self, tenant_id: str, rpm_limit: int) -> Tuple[bool, int]:
        """Return (allowed, remaining_rpm) for the current 60-second window."""
        limit = max(1, int(rpm_limit))
        tid = (tenant_id or "default").strip() or "default"
        if self._client is not None:
            try:
                bucket = int(time.time() // 60)
                key = f"hina:rpm:{tid}:{bucket}"
                count = int(self._client.incr(key))
                if count == 1:
                    self._client.expire(key, 70)
                return count <= limit, max(0, limit - count)
            except Exception:
                pass

        now = time.time()
        with self._lock:
            q = self._windows[tid]
            while q and now - q[0] >= 60.0:
                q.popleft()
            if len(q) >= limit:
                return False, 0
            q.append(now)
            return True, max(0, limit - len(q))


class TenantMeteringService:
    """Commercial-grade per-tenant token metering, quota enforcement, and plan state."""

    def __init__(
        self,
        db_path: str,
        database_url: str = "",
        redis_url: str = "",
    ) -> None:
        self.db_path = db_path
        self.database_url = (database_url or os.environ.get("DATABASE_URL", "")).strip()
        self.backend = "sqlite"
        self._pg_mod: Optional[Any] = None
        self._lock = threading.Lock()
        self.limiter = RedisQuotaLimiter(redis_url=redis_url)

        if self.database_url.startswith(("postgres://", "postgresql://")):
            for mod_name in ("psycopg", "psycopg2"):
                try:
                    mod = __import__(mod_name)
                    conn = mod.connect(self.database_url)
                    conn.close()
                    self._pg_mod = mod
                    self.backend = "postgres"
                    break
                except Exception:
                    continue

        self._init_schema()

    def _connect(self) -> Any:
        if self.backend == "postgres" and self._pg_mod is not None:
            return self._pg_mod.connect(self.database_url)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _ph(self, count: int) -> str:
        token = "%s" if self.backend == "postgres" else "?"
        return ", ".join([token] * count)

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS tenant_quotas (
                        tenant_id TEXT PRIMARY KEY,
                        plan TEXT NOT NULL,
                        monthly_token_limit INTEGER NOT NULL,
                        rpm_limit INTEGER NOT NULL,
                        updated_at REAL NOT NULL
                    )
                    """
                )
                if self.backend == "postgres":
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS usage_ledger (
                            id SERIAL PRIMARY KEY,
                            tenant_id TEXT NOT NULL,
                            user_id TEXT NOT NULL,
                            provider TEXT NOT NULL,
                            model TEXT NOT NULL,
                            prompt_tokens INTEGER NOT NULL,
                            completion_tokens INTEGER NOT NULL,
                            cost_usd DOUBLE PRECISION NOT NULL,
                            created_at DOUBLE PRECISION NOT NULL
                        )
                        """
                    )
                else:
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS usage_ledger (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            tenant_id TEXT NOT NULL,
                            user_id TEXT NOT NULL,
                            provider TEXT NOT NULL,
                            model TEXT NOT NULL,
                            prompt_tokens INTEGER NOT NULL,
                            completion_tokens INTEGER NOT NULL,
                            cost_usd REAL NOT NULL,
                            created_at REAL NOT NULL
                        )
                        """
                    )
                conn.commit()
            finally:
                conn.close()

    def set_tenant_plan(self, tenant_id: str, plan: str) -> Dict[str, Any]:
        tid = (tenant_id or "default").strip() or "default"
        p = (plan or "free").strip().lower()
        cfg = PLAN_QUOTAS.get(p, PLAN_QUOTAS["free"])
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                if self.backend == "postgres":
                    cur.execute(
                        """
                        INSERT INTO tenant_quotas (tenant_id, plan, monthly_token_limit, rpm_limit, updated_at)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (tenant_id) DO UPDATE SET
                            plan = EXCLUDED.plan,
                            monthly_token_limit = EXCLUDED.monthly_token_limit,
                            rpm_limit = EXCLUDED.rpm_limit,
                            updated_at = EXCLUDED.updated_at
                        """,
                        (tid, p, cfg["monthly_token_limit"], cfg["rpm_limit"], now),
                    )
                else:
                    cur.execute(
                        """
                        INSERT INTO tenant_quotas (tenant_id, plan, monthly_token_limit, rpm_limit, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(tenant_id) DO UPDATE SET
                            plan = excluded.plan,
                            monthly_token_limit = excluded.monthly_token_limit,
                            rpm_limit = excluded.rpm_limit,
                            updated_at = excluded.updated_at
                        """,
                        (tid, p, cfg["monthly_token_limit"], cfg["rpm_limit"], now),
                    )
                conn.commit()
            finally:
                conn.close()
        return {"tenant_id": tid, "plan": p, **cfg}

    def record_usage(
        self,
        tenant_id: str,
        user_id: str,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float = 0.0,
    ) -> None:
        tid = (tenant_id or "default").strip() or "default"
        uid = (user_id or tid).strip() or tid
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    f"""
                    INSERT INTO usage_ledger
                    (tenant_id, user_id, provider, model, prompt_tokens, completion_tokens, cost_usd, created_at)
                    VALUES ({self._ph(8)})
                    """,
                    (
                        tid,
                        uid,
                        (provider or "local").strip(),
                        (model or "auto").strip(),
                        max(0, int(prompt_tokens)),
                        max(0, int(completion_tokens)),
                        float(cost_usd),
                        now,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

    def get_tenant_usage(self, tenant_id: str, default_plan: str = "free") -> Dict[str, Any]:
        tid = (tenant_id or "default").strip() or "default"
        since = time.time() - 30 * 86400
        ph = "%s" if self.backend == "postgres" else "?"
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute(
                    f"SELECT plan, monthly_token_limit, rpm_limit FROM tenant_quotas WHERE tenant_id = {ph}",
                    (tid,),
                )
                row = cur.fetchone()
                if row:
                    plan, tok_limit, rpm_limit = str(row[0]), int(row[1]), int(row[2])
                else:
                    plan = (default_plan or "free").strip().lower()
                    cfg = PLAN_QUOTAS.get(plan, PLAN_QUOTAS["free"])
                    tok_limit, rpm_limit = cfg["monthly_token_limit"], cfg["rpm_limit"]

                cur.execute(
                    f"""
                    SELECT
                        COALESCE(SUM(prompt_tokens + completion_tokens), 0),
                        COALESCE(SUM(cost_usd), 0.0),
                        COUNT(*)
                    FROM usage_ledger
                    WHERE tenant_id = {ph} AND created_at >= {ph}
                    """,
                    (tid, since),
                )
                agg = cur.fetchone() or (0, 0.0, 0)
            finally:
                conn.close()

        used_tokens = int(agg[0] or 0)
        total_cost = round(float(agg[1] or 0.0), 6)
        req_count = int(agg[2] or 0)
        return {
            "tenant_id": tid,
            "plan": plan,
            "monthly_tokens_used": used_tokens,
            "monthly_token_limit": tok_limit,
            "rpm_limit": rpm_limit,
            "total_cost_usd": total_cost,
            "requests_30d": req_count,
            "db_backend": self.backend,
            "cache_backend": self.limiter.backend,
        }

    def check_quota(self, tenant_id: str, default_plan: str = "free") -> Tuple[bool, str, Dict[str, Any]]:
        summary = self.get_tenant_usage(tenant_id, default_plan=default_plan)
        if summary["monthly_tokens_used"] >= summary["monthly_token_limit"]:
            return False, "Monthly token quota reached for current plan.", summary
        ok, remaining = self.limiter.check_and_consume(tenant_id, summary["rpm_limit"])
        summary["rpm_remaining"] = remaining
        if not ok:
            return False, f"Rate limit exceeded ({summary['rpm_limit']} requests/min).", summary
        return True, "", summary
