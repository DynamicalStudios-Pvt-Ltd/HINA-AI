"""Verification suite for H.I.N.A AI Studio v3.7 upgrades (OAuth PKCE + DPAPI, 72 Plugins, Scraper, Voice Calls)."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

from hina_jarvis import HinaJarvis
from hina_oauth import (
    build_github_pkce_url,
    build_google_pkce_url,
    build_microsoft_pkce_url,
    generate_pkce_pair,
    load_dpapi_oauth_token,
    save_dpapi_oauth_token,
)
from hina_plugins import PLUGIN_CATALOG, run_plugin_action
from hina_scraper import HinaScraperStore
from hina_server import create_server
from hina_voice_calls import HinaVoiceCallStore


class _MockWebHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/items":
            html = '<html><body><div class="row"><h2>Widget A</h2></div><div class="row"><h2>Widget B</h2></div></body></html>'
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(html.encode("utf-8"))
        elif self.path == "/bot/status":
            self.send_response(403)
            self.end_headers()
            self.wfile.write(b'<div class="cf-turnstile">Verify you are human</div>')
        else:
            self.send_response(404)
            self.end_headers()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HinaStudioUpgradesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mock_srv = HTTPServer(("127.0.0.1", 0), _MockWebHandler)
        cls.mock_port = cls.mock_srv.server_address[1]
        cls.mock_base = f"http://127.0.0.1:{cls.mock_port}"
        threading.Thread(target=cls.mock_srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.mock_srv.shutdown()
        cls.mock_srv.server_close()

    def test_oauth_pkce_urls_and_dpapi_vault(self) -> None:
        v, c = generate_pkce_pair()
        self.assertGreaterEqual(len(v), 40)
        g_url = build_google_pkce_url("g-client-id", "http://127.0.0.1:8787/api/auth/google/callback", "st1", c)
        gh_url = build_github_pkce_url("gh-client-id", "http://127.0.0.1:8787/api/auth/github/callback", "st2", c)
        ms_url = build_microsoft_pkce_url("ms-client-id", "http://127.0.0.1:8787/api/auth/microsoft/callback", "st3", c)
        self.assertIn("code_challenge_method=S256", g_url)
        self.assertIn("code_challenge_method=S256", gh_url)
        self.assertIn("code_challenge_method=S256", ms_url)

        with tempfile.TemporaryDirectory() as td:
            save_dpapi_oauth_token(td, "u_1", "google", {"access_token": "tok_sec", "refresh_token": "ref_sec"})
            loaded = load_dpapi_oauth_token(td, "u_1", "google")
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["refresh_token"], "ref_sec")

    def test_plugin_catalog_expanded_and_scraper_voice_end_to_end(self) -> None:
        self.assertGreaterEqual(len(PLUGIN_CATALOG), 70)
        ids = {p["id"] for p in PLUGIN_CATALOG}
        for req_id in ("gmail", "shopify", "github", "slack", "discord", "stripe", "razorpay", "twilio_voice", "notion", "hubspot"):
            self.assertIn(req_id, ids)

        ok, msg = run_plugin_action("shopify", secret="")
        self.assertFalse(ok)
        self.assertIn("Shopify", msg)

        with tempfile.TemporaryDirectory() as td:
            prev_g = os.environ.get("GOOGLE_CLIENT_ID")
            prev_m = os.environ.get("MICROSOFT_CLIENT_ID")
            prev_dd = os.environ.get("HINA_DATA_DIR")
            os.environ["GOOGLE_CLIENT_ID"] = "test-google-pkce-id"
            os.environ["MICROSOFT_CLIENT_ID"] = "test-ms-pkce-id"
            os.environ["HINA_DATA_DIR"] = td

            j = HinaJarvis(enable_voice=False, safe_mode=True, start_daemon=False, enable_pro=False)
            srv, ctx = create_server(host="127.0.0.1", port=0, jarvis=j)
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                base = f"http://127.0.0.1:{port}"
                me = json.loads(urllib.request.urlopen(f"{base}/api/auth/me", timeout=5).read().decode("utf-8"))
                self.assertTrue(me["google_oauth_enabled"])
                self.assertTrue(me["microsoft_oauth_enabled"])
                self.assertTrue(me["oauth_pkce"])

                # Verify 302 PKCE redirect (requires only CLIENT_ID, zero SECRET!)
                opener = urllib.request.build_opener(_NoRedirect())
                try:
                    opener.open(f"{base}/api/auth/google/start", timeout=5)
                except urllib.error.HTTPError as he:
                    self.assertEqual(he.code, 302)
                    self.assertIn("code_challenge_method=S256", he.headers.get("Location", ""))

                try:
                    opener.open(f"{base}/api/auth/microsoft/start", timeout=5)
                except urllib.error.HTTPError as he:
                    self.assertEqual(he.code, 302)
                    self.assertIn("login.microsoftonline.com", he.headers.get("Location", ""))

                plugs = json.loads(urllib.request.urlopen(f"{base}/api/plugins?q=shopify", timeout=5).read().decode("utf-8"))
                self.assertGreaterEqual(plugs["total_catalog"], 70)
                self.assertEqual(plugs["plugins"][0]["id"], "shopify")

                # Scraper route
                s_req = urllib.request.Request(
                    f"{base}/api/v3/scrape",
                    data=json.dumps({"url": f"{self.mock_base}/items", "item_selector": "div.row", "fields": {"title": "h2"}}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                s_res = json.loads(urllib.request.urlopen(s_req, timeout=8).read().decode("utf-8"))
                self.assertEqual(s_res["records_saved"], 2)

                # Anti-bot gate check
                b_req = urllib.request.Request(
                    f"{base}/api/v3/scrape",
                    data=json.dumps({"url": f"{self.mock_base}/bot/status", "fields": {"title": "h1"}}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                b_res = json.loads(urllib.request.urlopen(b_req, timeout=8).read().decode("utf-8"))
                self.assertEqual(b_res["status"], "paused")

                # Voice call start + TwiML
                v_req = urllib.request.Request(
                    f"{base}/api/v3/voice/start",
                    data=json.dumps({"direction": "webrtc", "peer_label": "Studio Call"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                v_res = json.loads(urllib.request.urlopen(v_req, timeout=5).read().decode("utf-8"))
                self.assertTrue(v_res["ok"])

                tw_req = urllib.request.Request(
                    f"{base}/api/v3/voice/twiml",
                    data=b"say=Hello+from+HINA+Studio",
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                    method="POST",
                )
                tw_xml = urllib.request.urlopen(tw_req, timeout=15).read().decode("utf-8")
                self.assertIn("<Gather", tw_xml)
                self.assertIn("<Say", tw_xml)

                # Razorpay webhook HMAC verification & plan upgrade
                import hmac, hashlib
                prev_rzp = os.environ.get("RAZORPAY_WEBHOOK_SECRET")
                os.environ["RAZORPAY_WEBHOOK_SECRET"] = "rzp_test_secret"
                try:
                    import time as _t
                    ok_su, u_rzp = ctx.accounts.signup(f"rzp_{int(_t.time()*1000)}@example.com", "secret123", name="Rzp")
                    self.assertTrue(ok_su)
                    payload = json.dumps({
                        "event": "payment.captured",
                        "payload": {"payment": {"entity": {"notes": {"user_id": u_rzp["id"], "plan": "pro"}}}},
                    }).encode("utf-8")
                    sig = hmac.new(b"rzp_test_secret", payload, hashlib.sha256).hexdigest()
                    r_req = urllib.request.Request(
                        f"{base}/api/billing/webhook",
                        data=payload,
                        headers={"Content-Type": "application/json", "X-Razorpay-Signature": sig},
                        method="POST",
                    )
                    r_res = json.loads(urllib.request.urlopen(r_req, timeout=5).read().decode("utf-8"))
                    self.assertTrue(r_res["received"])
                    self.assertEqual(r_res["provider"], "razorpay")
                    self.assertEqual(next(u for u in ctx.accounts.list_users_admin() if u["id"] == u_rzp["id"])["plan"], "pro")
                finally:
                    if prev_rzp is None:
                        os.environ.pop("RAZORPAY_WEBHOOK_SECRET", None)
                    else:
                        os.environ["RAZORPAY_WEBHOOK_SECRET"] = prev_rzp
            finally:
                srv.shutdown()
                srv.server_close()
                for k, v_old in (("GOOGLE_CLIENT_ID", prev_g), ("MICROSOFT_CLIENT_ID", prev_m), ("HINA_DATA_DIR", prev_dd)):
                    if v_old is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v_old

    def test_totp_2fa_and_portable_oauth_cipher(self) -> None:
        from hina_auth import HinaAccountManager, _totp_code
        from hina_oauth import _portable_decrypt, _portable_encrypt

        blob = _portable_encrypt(b'{"access_token":"abc123"}')
        self.assertTrue(blob.startswith(b"HINAENC1"))
        self.assertEqual(_portable_decrypt(blob), b'{"access_token":"abc123"}')

        with tempfile.TemporaryDirectory() as td:
            mgr = HinaAccountManager(os.path.join(td, "users.json"))
            ok_s, u = mgr.signup("alice@example.com", "secret123", name="Alice")
            self.assertTrue(ok_s)
            self.assertFalse(u["email_verified"])
            self.assertFalse(u["totp_enabled"])

            ok_t, tdata = mgr.setup_totp(u["id"])
            self.assertTrue(ok_t)
            self.assertIn("otpauth://totp/", tdata["otpauth_uri"])
            code = _totp_code(tdata["secret"])
            ok_e, _ = mgr.enable_totp(u["id"], code)
            self.assertTrue(ok_e)

            ok_l1, r1 = mgr.login("alice@example.com", "secret123")
            self.assertFalse(ok_l1)
            self.assertTrue(r1.get("totp_required"))

            ok_l2, r2 = mgr.login("alice@example.com", "secret123", totp_code=code)
            self.assertTrue(ok_l2)
            self.assertTrue(r2["totp_enabled"])

            ok_d, _ = mgr.disable_totp(u["id"], code)
            self.assertTrue(ok_d)

            self.assertEqual(u["role"], "owner")
            ok_r, u_adm = mgr.set_user_role(u["id"], "admin")
            self.assertTrue(ok_r)
            self.assertEqual(u_adm["role"], "admin")
            self.assertTrue(mgr.has_role(u["id"], "member"))
            mgr.record_audit("test.event", actor=u["id"], target_id=u["id"])
            self.assertEqual(len(mgr.list_audit_events()), 1)

            from hina_providers import register_custom_model, load_custom_models, remove_custom_model
            cpath = os.path.join(td, "custom_models.json")
            ent = register_custom_model("deepseek/deepseek-r1:free", name="DeepSeek R1 (SaaS)", provider="openrouter", path=cpath)
            self.assertEqual(ent["id"], "deepseek/deepseek-r1:free")
            self.assertEqual(len(load_custom_models(cpath)), 1)
            self.assertTrue(remove_custom_model("deepseek/deepseek-r1:free", path=cpath))
            self.assertEqual(len(load_custom_models(cpath)), 0)

    def test_enterprise_metering_and_rate_limits(self) -> None:
        from hina_enterprise import TenantMeteringService

        with tempfile.TemporaryDirectory() as td:
            svc = TenantMeteringService(os.path.join(td, "ent.db"))
            svc.set_tenant_plan("org_1", "pro")
            svc.record_usage("org_1", "u_1", "openrouter", "meta/muse-ember-1.1:free", 120, 380, cost_usd=0.0)
            ok, msg, summary = svc.check_quota("org_1")
            self.assertTrue(ok, msg)
            self.assertEqual(summary["plan"], "pro")
            self.assertEqual(summary["monthly_tokens_used"], 500)
            self.assertEqual(summary["requests_30d"], 1)
            self.assertEqual(summary["db_backend"], "sqlite")
            self.assertEqual(summary["cache_backend"], "memory")

    def test_agent_blueprint_reroute_and_model_assignment(self) -> None:
        from hina_agents import HinaAgentOrchestrator

        with tempfile.TemporaryDirectory() as td:
            orch = HinaAgentOrchestrator(blueprint_path=os.path.join(td, "bp.json"))
            saved = orch.save_blueprint([
                {"id": "coder", "enabled": True, "model": "hina-pro"},
                {"id": "reviewer", "enabled": True, "model": "openrouter/free"},
                {"id": "planner", "enabled": False, "model": ""},
            ])
            self.assertEqual(saved[0]["id"], "coder")
            steps, _ = orch._build_plan("Write a Python script", None, [])
            self.assertEqual([s["agent"] for s in steps], ["Coder", "Reviewer"])
            self.assertEqual(steps[0]["model"], "hina-pro")
            self.assertEqual(steps[1]["model"], "openrouter/free")

    def test_hermes_react_loop_skill_distillation_and_quota(self) -> None:
        from hina_agents import HinaAgentOrchestrator
        from hina_hermes import HinaHermesMemory, HinaSkillStore
        from hina_enterprise import TenantMeteringService

        class _MockRunner:
            def __init__(self) -> None:
                self.calls = 0

            def handle(self, prompt: str, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return {"reply": '<tool_call>{"tool": "wiki", "args": {"query": "Python"}}</tool_call>', "images": [], "docs": []}
                return {"reply": "Python is a high-level programming language used for AI and web services.", "images": [], "docs": []}

        with tempfile.TemporaryDirectory() as td:
            hm = HinaHermesMemory(os.path.join(td, "hermes"))
            sk = HinaSkillStore(os.path.join(td, "skills"), seed_starters=False)
            orch = HinaAgentOrchestrator(blueprint_path=os.path.join(td, "bp.json"))
            run = orch.start_mission("Explain Python cleanly", _MockRunner(), hermes_mem=hm, skill_store=sk)
            self.assertEqual(run["status"], "completed")
            self.assertIn("Python is a high-level", run["final_reply"])
            self.assertGreaterEqual(len(sk.list_skills()), 1)

            svc = TenantMeteringService(os.path.join(td, "ent.db"))
            svc.set_tenant_plan("org_cap", "free")
            svc.record_usage("org_cap", "u1", "local", "hina-v3", 250_000, 10)
            ok, msg, _ = svc.check_quota("org_cap")
            self.assertFalse(ok)
            self.assertIn("quota", msg.lower())

            swarm = orch.run_parallel_swarm(["Task A", "Task B"], _MockRunner())
            self.assertEqual(swarm["status"], "completed")
            self.assertEqual(swarm["workers"], 2)
            self.assertIn("Task A", swarm["merged_reply"])
            self.assertIn("Task B", swarm["merged_reply"])

    def test_phases_2_to_6_self_heal_scheduler_and_gateways(self) -> None:
        from hina_agents import HinaAgentOrchestrator
        from hina_gateways import HinaAutomationScheduler, HinaGatewayRegistry
        from hina_hermes import HinaSkillStore

        class _HealingRunner:
            def __init__(self) -> None:
                self.calls = 0

            def handle(self, prompt: str, **kwargs):
                self.calls += 1
                return {"reply": f"Patched attempt {self.calls}", "images": [], "docs": []}

        with tempfile.TemporaryDirectory() as td:
            orch = HinaAgentOrchestrator(blueprint_path=os.path.join(td, "bp.json"))
            sk = HinaSkillStore(os.path.join(td, "skills"), seed_starters=False)
            verify_calls = {"n": 0}

            def _verify():
                verify_calls["n"] += 1
                if verify_calls["n"] == 1:
                    return False, "AssertionError: expected 42"
                return True, "All tests passed"

            heal = orch.run_self_healing_loop("Fix math bug", _HealingRunner(), verify_fn=_verify, max_retries=3, skill_store=sk)
            self.assertEqual(heal["status"], "passed")
            self.assertEqual(heal["attempts"], 2)
            self.assertGreaterEqual(len(sk.list_skills()), 1)

            sched = HinaAutomationScheduler(os.path.join(td, "sched.json"))
            job = sched.add_job("u1", "Daily Check", "Summarize workspace", interval_minutes=1)
            self.assertEqual(len(sched.list_jobs("u1")), 1)
            ran = sched.run_due_once(lambda j: f"Ran {j['name']}", now_ts=1e12)
            self.assertEqual(len(ran), 1)
            self.assertEqual(ran[0]["last_status"], "ok")
            self.assertTrue(sched.delete_job("u1", job["id"]))
            self.assertEqual(len(sched.list_jobs("u1")), 0)

            reg = HinaGatewayRegistry(os.path.join(td, "gw.json"))
            gw = reg.create_gateway("u1", "TG Bot", platform="telegram", bot_token="123:ABC")
            self.assertIn("id", gw)
            st_start = reg.start_telegram_poller_daemon(gw["id"], lambda p: "ok", interval_sec=60.0)
            self.assertTrue(st_start["ok"])
            self.assertEqual(len(reg.get_daemon_status()), 1)
            st_stop = reg.stop_telegram_poller_daemon(gw["id"])
            self.assertEqual(st_stop["status"], "stopped")


if __name__ == "__main__":
    unittest.main(verbosity=2)
