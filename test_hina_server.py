"""
Automated tests for H.I.N.A v3.0 commercial API key tiers/quotas/expiry/top-up,
multi-tenant isolation, SSE streaming `/v1/chat/completions`, and Web Studio UI.
"""

import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from hina_auth import HinaAccountManager
from hina_docs import create_document, read_document
from hina_gateways import HinaGatewayRegistry
from hina_hermes import HinaSessionFTS, HinaSkillStore
from hina_jarvis import HinaJarvis, HinaTenantHub
from hina_keys import HinaKeyManager
from hina_mcp import HinaMcpRegistry
from hina_plugins import _is_safe_public_url
from hina_policy import HinaPolicyEngine
from hina_scheduler import HinaCronScheduler
from hina_server import create_server


def _http_json(url: str, method: str = "GET", body=None, headers=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestHinaServerAndKeys(unittest.TestCase):
    def test_commercial_key_tiers_quotas_topup_expiry_and_rpm(self):
        with tempfile.TemporaryDirectory() as tmp:
            kfile = os.path.join(tmp, "keys.json")
            mgr = HinaKeyManager(kfile)
            created = mgr.create_key(
                label="Starter Buyer",
                plan="starter",
                scopes=["chat"],
                rpm_limit=5,
                quota_requests=2,
                quota_tokens=500,
                customer_email="buyer@example.com",
            )
            raw_key = created["api_key"]
            self.assertTrue(raw_key.startswith("ds-hina-"))
            self.assertEqual(created["plan"], "starter")
            self.assertTrue(created["tenant_id"].startswith("tenant_"))

            # Plaintext key never written to disk
            with open(kfile, "r", encoding="utf-8") as f:
                self.assertNotIn(raw_key, f.read())

            ok1, _, _ = mgr.verify_key(raw_key, "chat")
            ok2, _, _ = mgr.verify_key(raw_key, "chat")
            ok3, _, msg3 = mgr.verify_key(raw_key, "chat")
            self.assertTrue(ok1)
            self.assertTrue(ok2)
            self.assertFalse(ok3)
            self.assertIn("quota exceeded", msg3.lower())

            # Topup adds capacity cleanly
            updated = mgr.topup_key(created["id"], extra_requests=2, extra_tokens=500, extend_days=10)
            self.assertEqual(updated["quota_requests"], 4)
            ok4, _, _ = mgr.verify_key(raw_key, "chat")
            self.assertTrue(ok4)

            # Scope & revocation check
            ok_admin, _, msg_admin = mgr.verify_key(raw_key, "admin")
            self.assertFalse(ok_admin)
            self.assertIn("scope", msg_admin.lower())
            self.assertTrue(mgr.revoke_key(created["id"]))
            self.assertFalse(mgr.verify_key(raw_key, "chat")[0])

            # Free tier auto-refresh check: never expires and resets quota after reset_at elapses
            free_k = mgr.create_key(label="Free User", plan="free", scopes=["chat"], quota_requests=1, customer_email="free@example.com")
            self.assertIsNone(free_k["expires_at"])
            self.assertEqual(free_k["auto_reset_days"], 1)
            self.assertTrue(mgr.verify_key(free_k["api_key"], "chat")[0])
            self.assertFalse(mgr.verify_key(free_k["api_key"], "chat")[0])
            mgr.records[-1]["reset_at"] = "2000-01-01T00:00:00"
            ok_rf, rec_rf, _ = mgr.verify_key(free_k["api_key"], "chat")
            self.assertTrue(ok_rf)
            self.assertEqual(rec_rf["requests"], 1)

    def test_studio_multitenant_isolation_sse_streaming_and_safe_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "ckpt.json")
            mem = os.path.join(tmp, "mem.json")
            keys_path = os.path.join(tmp, "keys.json")
            tenants_dir = os.path.join(tmp, "tenants")

            jarvis = HinaJarvis(
                ckpt_path=ckpt,
                memory_path=mem,
                enable_voice=False,
                start_daemon=False,
                safe_mode=True,
                use_base_ckpt=True,
            )
            keys = HinaKeyManager(keys_path)
            tenants = HinaTenantHub(tenants_root=tenants_dir, use_base_ckpt=True)
            srv, _ = create_server(host="127.0.0.1", port=0, jarvis=jarvis, keys=keys, tenants=tenants)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()

            try:
                base = f"http://127.0.0.1:{port}"

                # 1. Studio HTML page loads cleanly
                with urllib.request.urlopen(base + "/", timeout=5) as r:
                    html = r.read().decode("utf-8")
                    self.assertEqual(r.status, 200)
                    self.assertIn("H.I.N.A AI Studio", html)

                # 2. Mint two separate commercial customer keys (Tenant A and Tenant B)
                st_a, mk_a = _http_json(base + "/api/keys", method="POST", body={"label": "Buyer A", "plan": "free"})
                st_b, mk_b = _http_json(base + "/api/keys", method="POST", body={"label": "Buyer B", "plan": "pro"})
                self.assertEqual(st_a, 201)
                self.assertEqual(st_b, 201)
                self.assertNotEqual(mk_a["tenant_id"], mk_b["tenant_id"])

                auth_a = {"Authorization": f"Bearer {mk_a['api_key']}"}
                auth_b = {"Authorization": f"Bearer {mk_b['api_key']}"}

                # 3. Buyer A teaches private secret; Buyer B must NOT see it!
                st_ca, _ = _http_json(
                    base + "/v1/chat/completions",
                    method="POST",
                    headers=auth_a,
                    body={"model": "hina-v3", "messages": [{"role": "user", "content": "remember secret code is alpha987 and call me Alice"}]},
                )
                self.assertEqual(st_ca, 200)

                st_cb, comp_b = _http_json(
                    base + "/v1/chat/completions",
                    method="POST",
                    headers=auth_b,
                    body={"model": "hina-v3", "messages": [{"role": "user", "content": "what do you remember"}]},
                )
                self.assertEqual(st_cb, 200)
                b_text = comp_b["choices"][0]["message"]["content"]
                self.assertNotIn("alpha987", b_text)
                self.assertNotIn("Alice", b_text)

                # 4. SSE Streaming mode on /v1/chat/completions
                stream_req = urllib.request.Request(
                    base + "/v1/chat/completions",
                    data=json.dumps({"model": "hina-v3", "stream": True, "messages": [{"role": "user", "content": "Who are you?"}]}).encode("utf-8"),
                    headers={"Content-Type": "application/json", **auth_b},
                    method="POST",
                )
                with urllib.request.urlopen(stream_req, timeout=15) as sr:
                    self.assertEqual(sr.status, 200)
                    sse_body = sr.read().decode("utf-8")
                    self.assertIn("chat.completion.chunk", sse_body)
                    self.assertIn("data: [DONE]", sse_body)

                # 5. Safe mode blocks raw shell execution via API
                st_s, safe_res = _http_json(
                    base + "/v1/chat/completions",
                    method="POST",
                    headers=auth_b,
                    body={"model": "hina-v3", "messages": [{"role": "user", "content": "run in background whoami"}]},
                )
                self.assertEqual(st_s, 200)
                self.assertEqual(safe_res["hina_telemetry"]["backend"], "pc_task:blocked_safe_mode")

                # 6. Top-up endpoint & token usage metering verification
                st_t, tup = _http_json(
                    base + "/api/keys/topup",
                    method="POST",
                    body={"id": mk_a["id"], "extra_requests": 50},
                )
                self.assertEqual(st_t, 200)
                self.assertGreater(tup["updated"]["tokens_used"], 0)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_admin_secret_proxy_guard_policy_engine_and_multiturn(self):
        with tempfile.TemporaryDirectory() as tmp:
            pol = HinaPolicyEngine(os.path.join(tmp, "company_rules.json"))
            jarvis = HinaJarvis(
                ckpt_path=os.path.join(tmp, "ckpt.json"),
                memory_path=os.path.join(tmp, "mem.json"),
                enable_voice=False,
                start_daemon=False,
                safe_mode=True,
                use_base_ckpt=True,
                policy=pol,
            )
            keys = HinaKeyManager(os.path.join(tmp, "keys.json"))
            tenants = HinaTenantHub(tenants_root=os.path.join(tmp, "tenants"), use_base_ckpt=True, policy=pol)
            srv, _ = create_server(
                host="127.0.0.1",
                port=0,
                jarvis=jarvis,
                keys=keys,
                tenants=tenants,
                policy=pol,
                admin_secret="top-secret-admin-123",
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                # Admin routes MUST reject without X-Admin-Key when admin_secret is set
                st_no, _ = _http_json(base + "/api/keys")
                self.assertEqual(st_no, 403)
                st_pno, _ = _http_json(base + "/api/policy")
                self.assertEqual(st_pno, 403)

                adm = {"X-Admin-Key": "top-secret-admin-123"}
                st_pol_add, pol_res = _http_json(
                    base + "/api/policy",
                    method="POST",
                    headers=adm,
                    body={"add_rule": "Always cite DynamicalStudios docs first."},
                )
                self.assertEqual(st_pol_add, 200)
                self.assertIn("Always cite DynamicalStudios docs first.", pol_res["company_rules"])

                st_mk, mk = _http_json(base + "/api/keys", method="POST", headers=adm, body={"label": "Cloud Client"})
                self.assertEqual(st_mk, 201)

                # Multi-turn conversation passed via /v1/chat/completions
                auth = {"Authorization": f"Bearer {mk['api_key']}"}
                st_mt, mt = _http_json(
                    base + "/v1/chat/completions",
                    method="POST",
                    headers=auth,
                    body={
                        "model": "hina-v3",
                        "messages": [
                            {"role": "user", "content": "How does your brain work?"},
                            {"role": "assistant", "content": "Custom pure Python Transformer."},
                            {"role": "user", "content": "what did i just ask"},
                        ],
                    },
                )
                self.assertEqual(st_mt, 200)
                self.assertIn("brain", mt["choices"][0]["message"]["content"].lower())

                # Public plans & self-serve sandbox trial key minting + image route guards
                st_pl, plans_res = _http_json(base + "/api/plans")
                self.assertEqual(st_pl, 200)
                self.assertGreaterEqual(len(plans_res.get("plans", [])), 4)

                st_tr, tr_key = _http_json(
                    base + "/api/keys/trial",
                    method="POST",
                    body={"label": "GitHub Tester", "customer_email": "tester@example.com"},
                )
                self.assertEqual(st_tr, 201)
                self.assertTrue(tr_key["api_key"].startswith("ds-hina-"))
                self.assertEqual(tr_key["quota_requests"], 25)

                # Traversal & validation checks on /generated and /v1/images/generations
                st_trav, _ = _http_json(base + "/generated/..%2Fsecrets.png")
                self.assertEqual(st_trav, 400)
                st_img_bad, _ = _http_json(
                    base + "/v1/images/generations",
                    method="POST",
                    headers={"Authorization": f"Bearer {tr_key['api_key']}"},
                    body={"prompt": ""},
                )
                self.assertEqual(st_img_bad, 400)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_gmail_signup_login_private_chat_bots_projects_and_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            pol = HinaPolicyEngine(os.path.join(tmp, "company_rules.json"))
            jarvis = HinaJarvis(
                ckpt_path=os.path.join(tmp, "ckpt.json"),
                memory_path=os.path.join(tmp, "mem.json"),
                enable_voice=False,
                start_daemon=False,
                safe_mode=True,
                use_base_ckpt=True,
                policy=pol,
            )
            keys = HinaKeyManager(os.path.join(tmp, "keys.json"))
            tenants = HinaTenantHub(tenants_root=os.path.join(tmp, "tenants"), use_base_ckpt=True, policy=pol)
            accounts = HinaAccountManager(os.path.join(tmp, "users.json"))
            srv, _ = create_server(
                host="127.0.0.1",
                port=0,
                jarvis=jarvis,
                keys=keys,
                tenants=tenants,
                policy=pol,
                accounts=accounts,
            )
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                base = f"http://127.0.0.1:{port}"
                # 1. Signup with Gmail
                st_su, su = _http_json(
                    base + "/api/auth/signup",
                    method="POST",
                    body={"name": "Alex", "email": "alex.dev@gmail.com", "password": "secret123"},
                )
                self.assertEqual(st_su, 201)
                self.assertEqual(su["email"], "alex.dev@gmail.com")
                self.assertTrue(su["api_key"].startswith("ds-hina-"))
                sess_hdr = {"X-Session-Token": su["session_token"]}

                # Duplicate signup rejected
                st_dup, _ = _http_json(
                    base + "/api/auth/signup",
                    method="POST",
                    body={"name": "Alex2", "email": "alex.dev@gmail.com", "password": "secret123"},
                )
                self.assertEqual(st_dup, 400)

                # 2. Login check + settings update
                st_li, li = _http_json(
                    base + "/api/auth/login",
                    method="POST",
                    body={"email": "alex.dev@gmail.com", "password": "secret123"},
                )
                self.assertEqual(st_li, 200)
                sess_hdr = {"X-Session-Token": li["session_token"]}

                st_set, set_res = _http_json(
                    base + "/api/settings",
                    method="POST",
                    headers=sess_hdr,
                    body={"appearance": {"theme": "midnight"}, "customize": {"nickname": "Founder"}},
                )
                self.assertEqual(st_set, 200)
                self.assertEqual(set_res["settings"]["appearance"]["theme"], "midnight")

                # 3. Create Bot & Project + normal vs private chat persistence
                st_bot, bot_res = _http_json(
                    base + "/api/bots",
                    method="POST",
                    headers=sess_hdr,
                    body={"name": "Game Dev Bot", "system_prompt": "Keep answers game-focused."},
                )
                self.assertEqual(st_bot, 201)
                bot_id = bot_res["bots"][0]["id"]

                st_proj, proj_res = _http_json(
                    base + "/api/projects",
                    method="POST",
                    headers=sess_hdr,
                    body={"name": "Arena Prototype", "system_prompt": "Python backend."},
                )
                self.assertEqual(st_proj, 201)
                proj_id = proj_res["projects"][0]["id"]

                st_c1, c1 = _http_json(
                    base + "/api/chat",
                    method="POST",
                    headers=sess_hdr,
                    body={"prompt": "who is dynamicalstudios", "model": "hina-v3", "bot_id": bot_id, "project_id": proj_id},
                )
                self.assertEqual(st_c1, 200)
                self.assertTrue(c1.get("chat_id"))

                # Private chat MUST NOT be saved to chats history
                st_priv, c_priv = _http_json(
                    base + "/api/chat",
                    method="POST",
                    headers=sess_hdr,
                    body={"prompt": "what time is it", "model": "hina-v3", "private": True},
                )
                self.assertEqual(st_priv, 200)
                self.assertIsNone(c_priv.get("chat_id"))

                st_list, ch_list = _http_json(base + "/api/chats", headers=sess_hdr)
                self.assertEqual(st_list, 200)
                self.assertEqual(len(ch_list["chats"]), 1)
                saved_cid = ch_list["chats"][0]["id"]

                # 4. Share chat requires allow_link_sharing toggle -> share -> revoke
                st_sh_no, _ = _http_json(base + "/api/chats/share", method="POST", headers=sess_hdr, body={"id": saved_cid})
                self.assertEqual(st_sh_no, 400)
                _http_json(base + "/api/settings", method="POST", headers=sess_hdr, body={"data_controls": {"allow_link_sharing": True}})
                st_sh_ok, sh_res = _http_json(base + "/api/chats/share", method="POST", headers=sess_hdr, body={"id": saved_cid})
                self.assertEqual(st_sh_ok, 201)
                with urllib.request.urlopen(base + sh_res["url"], timeout=10) as sr:
                    self.assertEqual(sr.status, 200)
                    self.assertIn("DynamicalStudios", sr.read().decode("utf-8"))
                st_rev, _ = _http_json(base + f"/api/chats/shared?id={sh_res['id']}", method="DELETE", headers=sess_hdr)
                self.assertEqual(st_rev, 200)

                # 5. Soft delete chat -> deleted list -> restore chat -> storage & password change
                st_del, _ = _http_json(base + f"/api/chats?id={saved_cid}", method="DELETE", headers=sess_hdr)
                self.assertEqual(st_del, 200)
                st_trh, trh = _http_json(base + "/api/chats/deleted", headers=sess_hdr)
                self.assertEqual(st_trh, 200)
                self.assertEqual(len(trh["deleted"]), 1)
                st_res, _ = _http_json(base + "/api/chats/restore", method="POST", headers=sess_hdr, body={"id": saved_cid})
                self.assertEqual(st_res, 200)
                self.assertEqual(len(_http_json(base + "/api/chats", headers=sess_hdr)[1]["chats"]), 1)

                st_sto, sto = _http_json(base + "/api/storage")
                self.assertEqual(st_sto, 200)
                self.assertIn("used_mb", sto)

                st_pw, _ = _http_json(base + "/api/auth/password", method="POST", headers=sess_hdr, body={"old_password": "secret123", "new_password": "newsecret456"})
                self.assertEqual(st_pw, 200)
                st_li2, _ = _http_json(base + "/api/auth/login", method="POST", body={"email": "alex.dev@gmail.com", "password": "newsecret456"})
                self.assertEqual(st_li2, 200)

                # 6. Built-in Document Skills (docx, pdf, pptx, xlsx) roundtrip
                for fmt, body_txt in (
                    ("docx", "HINA Docx Report"),
                    ("pdf", "HINA Searchable PDF"),
                    ("pptx", "Slide One\nBullet point"),
                    ("xlsx", "Model,Engine\nHINA,RTX3060"),
                ):
                    dpath = os.path.join(tmp, f"out.{fmt}")
                    info = create_document(fmt=fmt, title="Skill Test", content=body_txt, out_path=dpath)
                    self.assertTrue(os.path.exists(info["path"]))
                    extracted = read_document(info["path"])
                    self.assertGreater(len(extracted), 5)

                # 7. Sign-in with ds-hina API Key (must NOT consume request quota), Email OTP, and GitHub OAuth gate
                api_mk = keys.create_key(label="KeyLogin", plan="starter", quota_requests=10, customer_email="keydev@gmail.com")
                st_ak, ak_res = _http_json(base + "/api/auth/apikey", method="POST", body={"api_key": api_mk["api_key"]})
                self.assertEqual(st_ak, 200)
                self.assertEqual(ak_res["email"], "keydev@gmail.com")
                # Confirm quota requests wasn't incremented by login
                key_meta = next(k for k in keys.list_keys() if k["id"] == api_mk["id"])
                self.assertEqual(key_meta["requests"], 0)

                sent_codes = {}
                ok_otp, _ = accounts.send_otp("otpuser@gmail.com", send_fn=lambda em, cd: sent_codes.setdefault(em, cd))
                self.assertTrue(ok_otp)
                st_ov, ov = _http_json(base + "/api/auth/otp/verify", method="POST", body={"email": "otpuser@gmail.com", "code": sent_codes["otpuser@gmail.com"]})
                self.assertEqual(st_ov, 200)
                self.assertEqual(ov["email"], "otpuser@gmail.com")

                st_gh, _ = _http_json(base + "/api/auth/github/start")
                self.assertEqual(st_gh, 501)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_password_reset_quota_key_rotation_billing_admin_and_legal_routes(self):
        with tempfile.TemporaryDirectory() as tmp:
            pol = HinaPolicyEngine(os.path.join(tmp, "company_rules.json"))
            jarvis = HinaJarvis(
                ckpt_path=os.path.join(tmp, "ckpt.json"),
                memory_path=os.path.join(tmp, "mem.json"),
                enable_voice=False,
                start_daemon=False,
                safe_mode=True,
                use_base_ckpt=True,
                policy=pol,
            )
            keys = HinaKeyManager(os.path.join(tmp, "keys.json"))
            tenants = HinaTenantHub(tenants_root=os.path.join(tmp, "tenants"), use_base_ckpt=True, policy=pol)
            accounts = HinaAccountManager(os.path.join(tmp, "users.json"))
            srv, ctx = create_server(
                host="127.0.0.1",
                port=0,
                jarvis=jarvis,
                keys=keys,
                tenants=tenants,
                policy=pol,
                admin_secret="admin-sec-999",
                accounts=accounts,
            )
            ctx.guest_daily_limit = 2
            ctx.mcp_registry = HinaMcpRegistry(os.path.join(tmp, "mcp.json"), allow_stdio=False, allow_local_urls=False)
            ctx.scheduler = HinaCronScheduler(os.path.join(tmp, "cron.json"), runner_fn=ctx._run_cron_job)
            ctx.hermes_root = os.path.join(tmp, "hermes")
            ctx.session_fts = HinaSessionFTS(os.path.join(ctx.hermes_root, "hina_sessions.db"))
            ctx.skill_store = HinaSkillStore(os.path.join(ctx.hermes_root, "skills"), seed_starters=True)
            ctx.gateways = HinaGatewayRegistry(os.path.join(tmp, "gateways.json"))
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                base = f"http://127.0.0.1:{port}"
                adm = {"X-Admin-Key": "admin-sec-999"}

                # Legal, SEO, PWA, Favicon & 3D VRM Avatar asset route (with traversal guard)
                for route, needle in (("/terms", "Terms of Service"), ("/privacy", "Privacy Policy"), ("/cookies", "Cookie Policy"), ("/robots.txt", "Allow: /"), ("/favicon.ico", "<svg"), ("/assets/favicon.svg", "<svg"), ("/manifest.webmanifest", "H.I.N.A AI Studio"), ("/sw.js", "addEventListener")):
                    with urllib.request.urlopen(base + route, timeout=5) as r:
                        self.assertEqual(r.status, 200)
                        self.assertIn(needle, r.read().decode("utf-8"))
                self.assertEqual(_http_json(base + "/assets/..%2F.env")[0], 400)
                with urllib.request.urlopen(base + "/assets/hina.vrm", timeout=10) as vr:
                    self.assertEqual(vr.status, 200)
                    self.assertEqual(vr.read(4), b"glTF")

                # Guest history isolation & proxy-header route guards (no global memory pollution)
                prox_hdr = {"X-Forwarded-For": "203.0.113.99"}
                st_gh, _ = _http_json(
                    base + "/api/chat",
                    method="POST",
                    headers=prox_hdr,
                    body={"prompt": "secret guest marker 777", "model": "hina-v3", "history": [{"role": "user", "content": "prior tab secret 888"}]},
                )
                self.assertEqual(st_gh, 200)
                shared_hist_txt = json.dumps(ctx.jarvis.memory.data.get("chat_history", []))
                self.assertNotIn("secret guest marker 777", shared_hist_txt)
                self.assertNotIn("prior tab secret 888", shared_hist_txt)
                self.assertEqual(_http_json(base + "/api/evolve", method="POST", headers=prox_hdr, body={})[0], 403)
                self.assertEqual(_http_json(base + "/api/feedback", method="POST", headers=prox_hdr, body={"kind": "correction", "rule": "x"})[0], 401)
                self.assertEqual(_http_json(base + "/api/preferences", method="POST", headers=prox_hdr, body={"address_user_as": "Intruder"})[0], 401)

                # TTS rate limit enforcement
                prev_tts_rl = ctx.tts_rate_limit
                ctx.tts_rate_limit = 1
                try:
                    self.assertTrue(ctx.check_tts_rate("198.51.100.7"))
                    self.assertFalse(ctx.check_tts_rate("198.51.100.7"))
                    st_tts_rl, _ = _http_json(base + "/api/tts", method="POST", headers={"X-Forwarded-For": "198.51.100.7"}, body={"text": "hi"})
                    self.assertEqual(st_tts_rl, 429)
                finally:
                    ctx.tts_rate_limit = prev_tts_rl

                # Guest daily limit blocks 3rd unauthenticated chat with 429
                self.assertEqual(_http_json(base + "/api/chat", method="POST", body={"prompt": "hi", "model": "hina-v3"})[0], 200)
                self.assertEqual(_http_json(base + "/api/chat", method="POST", body={"prompt": "hi again", "model": "hina-v3"})[0], 200)
                self.assertEqual(_http_json(base + "/api/chat", method="POST", body={"prompt": "blocked", "model": "hina-v3"})[0], 429)

                # Signup -> web chat consumes user's key quota & updates /api/auth/me usage
                st_su, su = _http_json(
                    base + "/api/auth/signup",
                    method="POST",
                    body={"name": "Sam", "email": "sam@gmail.com", "password": "oldpass123"},
                )
                self.assertEqual(st_su, 201)
                old_key = su["api_key"]
                sess_hdr = {"X-Session-Token": su["session_token"]}

                st_chat, chat_res = _http_json(base + "/api/chat", method="POST", headers=sess_hdr, body={"prompt": "hello hina", "model": "hina-v3"})
                self.assertEqual(st_chat, 200)
                self.assertEqual(chat_res["usage"]["requests"], 1)
                self.assertIn(chat_res.get("emotion"), ("happy", "teasing", "pout", "surprised", "focused", "relaxed"))

                st_thought, thought_res = _http_json(base + "/api/hina/thought?idle=120", headers=sess_hdr)
                self.assertEqual(st_thought, 200)
                self.assertIn("Sam", thought_res["thought"])
                self.assertIn(thought_res["emotion"], ("happy", "teasing", "pout", "surprised", "focused", "relaxed"))

                # Multi-provider model catalog, masked BYOK key persistence, cloud routing & uncensored mode
                st_mods, mods_res = _http_json(base + "/api/models", headers=sess_hdr)
                self.assertEqual(st_mods, 200)
                mod_ids = {m["id"] for m in mods_res["models"]}
                self.assertTrue({"hina-pro", "hina-v3", "hina-uncensored", "gemini-2.5-flash", "claude-sonnet-4-20250514", "gpt-4o-mini", "grok-3"}.issubset(mod_ids))

                st_setk, setk_res = _http_json(base + "/api/settings", method="POST", headers=sess_hdr, body={"provider_keys": {"gemini": "AIzaTESTKEY9876"}})
                self.assertEqual(st_setk, 200)
                self.assertEqual(setk_res["settings"]["provider_keys"]["gemini"], "AIza...9876")
                self.assertTrue(setk_res["settings"]["provider_keys_set"]["gemini"])
                gem_entry = next(m for m in setk_res["models"] if m["id"] == "gemini-2.5-flash")
                self.assertTrue(gem_entry["configured"])

                st_nocl, nocl_res = _http_json(base + "/api/chat", method="POST", headers=sess_hdr, body={"prompt": "hi claude", "model": "claude-sonnet-4-20250514"})
                self.assertEqual(st_nocl, 200)
                self.assertEqual(nocl_res.get("key_required"), "anthropic")

                from unittest.mock import patch
                with patch("hina_jarvis.call_provider_chat", return_value=("gemini:gemini-2.5-flash", "Mocked Gemini reply")):
                    st_gem, gem_res = _http_json(base + "/api/chat", method="POST", headers=sess_hdr, body={"prompt": "hi gemini", "model": "gemini-2.5-flash"})
                self.assertEqual(st_gem, 200)
                self.assertEqual(gem_res["backend"], "gemini:gemini-2.5-flash")
                self.assertIn("Mocked Gemini reply", gem_res["reply"])

                st_unc, unc_res = _http_json(base + "/api/chat", method="POST", headers=sess_hdr, body={"prompt": "hi uncensored", "model": "hina-uncensored"})
                self.assertEqual(st_unc, 200)
                self.assertIn("hina_uncensored", unc_res["backend"])

                st_me, me = _http_json(base + "/api/auth/me", headers=sess_hdr)
                self.assertEqual(st_me, 200)
                self.assertEqual(me["user"]["settings"]["provider_keys"]["gemini"], "AIza...9876")
                self.assertGreaterEqual(me["usage"]["requests"], 1)

                # Neural anime TTS endpoint + export & clear-all Data Controls
                from hina_tts import is_neural_tts_ready
                tts_req = urllib.request.Request(
                    base + "/api/tts",
                    data=json.dumps({"text": "Hello boss!", "voice": "Anime Soft (H.I.N.A)"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                if is_neural_tts_ready():
                    with urllib.request.urlopen(tts_req, timeout=15) as tr:
                        self.assertEqual(tr.status, 200)
                        self.assertEqual(tr.read(4), b"RIFF")

                st_exp, exp_res = _http_json(base + "/api/chats?export=1", headers=sess_hdr)
                self.assertEqual(st_exp, 200)
                self.assertGreaterEqual(len(exp_res["chats"]), 1)

                st_clr, clr_res = _http_json(base + "/api/chats?all=1", method="DELETE", headers=sess_hdr)
                self.assertEqual(st_clr, 200)
                self.assertGreaterEqual(clr_res["cleared"], 1)
                self.assertEqual(clr_res["chats"], [])

                # Rotate personal API key revokes old key and mints a working new key
                st_rot, rot = _http_json(base + "/api/auth/key/rotate", method="POST", headers=sess_hdr, body={})
                self.assertEqual(st_rot, 200)
                new_key = rot["api_key"]
                self.assertNotEqual(old_key, new_key)
                self.assertFalse(keys.verify_key(old_key, "chat", consume=False)[0])
                self.assertTrue(keys.verify_key(new_key, "chat", consume=False)[0])

                # Billing order + Founder Admin overview & 1-click user upgrade
                st_chk, chk = _http_json(base + "/api/billing/checkout", method="POST", headers=sess_hdr, body={"plan": "pro", "note": "UPI ref 123"})
                self.assertEqual(st_chk, 201)
                ord_id = chk["order"]["id"]

                st_ov, ov = _http_json(base + "/api/admin/overview", headers=adm)
                self.assertEqual(st_ov, 200)
                self.assertEqual(len(ov["users"]), 1)
                self.assertEqual(ov["orders"][0]["id"], ord_id)

                st_upg, upg = _http_json(
                    base + "/api/admin/upgrade-user",
                    method="POST",
                    headers=adm,
                    body={"user_id": su["id"], "plan": "pro", "order_id": ord_id},
                )
                self.assertEqual(st_upg, 200)
                self.assertEqual(upg["user"]["plan"], "pro")
                self.assertEqual(upg["key"]["quota_requests"], 50000)

                # HINA_FREE_LOCAL_ONLY=1 prevents free/guest users from spending external GPU credits on /imagine
                prev_fl = os.environ.get("HINA_FREE_LOCAL_ONLY")
                os.environ["HINA_FREE_LOCAL_ONLY"] = "1"
                try:
                    # Sam was just upgraded to Pro above, so /imagine is not blocked with 402; create free user Bob to verify 402 gate
                    st_b, su_b = _http_json(base + "/api/auth/signup", method="POST", body={"name": "Bob", "email": "bob@gmail.com", "password": "bobpass123"})
                    self.assertEqual(st_b, 201)
                    st_img_free, _ = _http_json(
                        base + "/api/chat",
                        method="POST",
                        headers={"X-Session-Token": su_b["session_token"]},
                        body={"prompt": "/imagine neon city", "model": "hina-pro"},
                    )
                    self.assertEqual(st_img_free, 402)
                finally:
                    if prev_fl is None:
                        os.environ.pop("HINA_FREE_LOCAL_ONLY", None)
                    else:
                        os.environ["HINA_FREE_LOCAL_ONLY"] = prev_fl

                # Forgot password OTP reset revokes old session & sets new password
                reset_box = {}
                ok_rst, _ = accounts.request_password_reset("sam@gmail.com", send_fn=lambda em, cd: reset_box.setdefault(em, cd))
                self.assertTrue(ok_rst)
                st_pr, pr = _http_json(
                    base + "/api/auth/password/reset",
                    method="POST",
                    body={"email": "sam@gmail.com", "code": reset_box["sam@gmail.com"], "new_password": "brandnew999"},
                )
                self.assertEqual(st_pr, 200)
                # Old session revoked on password reset
                self.assertIsNone(_http_json(base + "/api/auth/me", headers=sess_hdr)[1]["user"])
                # New password works
                self.assertEqual(_http_json(base + "/api/auth/login", method="POST", body={"email": "sam@gmail.com", "password": "brandnew999"})[0], 200)
                # Logout all clears session
                st_lo, lo = _http_json(base + "/api/auth/logout-all", method="POST", headers={"X-Session-Token": pr["session_token"]}, body={})
                self.assertEqual(st_lo, 200)
                self.assertGreaterEqual(lo["logged_out_sessions"], 1)

                # Plugins, masked secret storage, SSRF guard, /doc pdf skill, file upload, & custom /skill execution
                self.assertFalse(_is_safe_public_url("http://127.0.0.1:8787/secret")[0])
                self.assertFalse(_is_safe_public_url("http://localhost/admin")[0])
                self.assertTrue(_is_safe_public_url("https://example.com/page")[0])

                st_pl, pl_user = _http_json(base + "/api/auth/signup", method="POST", body={"name": "PlugDev", "email": "plug@gmail.com", "password": "plugpass123"})
                self.assertEqual(st_pl, 201)
                p_hdr = {"X-Session-Token": pl_user["session_token"]}

                st_pc, pc = _http_json(
                    base + "/api/plugins/connect",
                    method="POST",
                    headers=p_hdr,
                    body={"id": "notion", "connected": True, "secret": "ntn_super_secret_token_9876"},
                )
                self.assertEqual(st_pc, 200)
                self.assertTrue(pc["has_secret"])
                st_pg, pg = _http_json(base + "/api/plugins", headers=p_hdr)
                self.assertEqual(st_pg, 200)
                notion_row = next(p for p in pg["plugins"] if p["id"] == "notion")
                self.assertTrue(notion_row["connected"])
                self.assertNotIn("ntn_super_secret_token_9876", json.dumps(pg))

                # /doc pdf slash skill inside chat creates downloadable PDF
                st_doc_chat, doc_chat = _http_json(
                    base + "/api/chat",
                    method="POST",
                    headers=p_hdr,
                    body={"prompt": "/doc pdf Studio Brief | DynamicalStudios automated PDF", "model": "hina-v3"},
                )
                self.assertEqual(st_doc_chat, 200)
                self.assertEqual(len(doc_chat.get("docs", [])), 1)
                with urllib.request.urlopen(base + doc_chat["docs"][0]["url"], timeout=5) as dr:
                    self.assertEqual(dr.status, 200)
                    self.assertTrue(dr.read(4) == b"%PDF")

                # /api/docs/upload extracts text cleanly
                import base64
                b64 = base64.b64encode(b"Project note: release v3.5").decode("ascii")
                st_up, up_res = _http_json(base + "/api/docs/upload", method="POST", body={"filename": "notes.txt", "content_b64": b64})
                self.assertEqual(st_up, 200)
                self.assertIn("release v3.5", up_res["text"])

                # Custom personal skill + /skill execution
                _http_json(
                    base + "/api/settings",
                    method="POST",
                    headers=p_hdr,
                    body={"skills": [{"id": "sk_1", "name": "Standup", "trigger": "standup", "description": "Format 3 bullets", "prompt": "Summarize in 3 bullets"}]},
                )
                st_sk, sk_res = _http_json(
                    base + "/api/chat",
                    method="POST",
                    headers=p_hdr,
                    body={"prompt": "/skill Standup Finished plugins and auth", "model": "hina-v3"},
                )
                self.assertEqual(st_sk, 200)
                self.assertTrue(sk_res.get("reply"))

                # Multi-Agent Team, Custom/External Agent registration & @agent chat invocation
                st_agl, ag_list = _http_json(base + "/api/agents", headers=p_hdr)
                self.assertEqual(st_agl, 200)
                self.assertGreaterEqual(len(ag_list["builtin"]), 5)

                # Reject localhost SSRF for external agent, allow https endpoint & mask api_key
                self.assertEqual(
                    _http_json(
                        base + "/api/agents",
                        method="POST",
                        headers=p_hdr,
                        body={"name": "BadLocal", "type": "webhook", "endpoint_url": "http://127.0.0.1:8787/hook"},
                    )[0],
                    400,
                )
                st_ext, ext_res = _http_json(
                    base + "/api/agents",
                    method="POST",
                    headers=p_hdr,
                    body={
                        "name": "ExtCoach",
                        "role": "External Reviewer",
                        "type": "external_openai",
                        "endpoint_url": "https://api.example.com/v1",
                        "api_key": "sk-secret-agent-9999",
                    },
                )
                self.assertEqual(st_ext, 201)
                self.assertNotIn("sk-secret-agent-9999", json.dumps(ext_res))
                ext_id = ext_res["agents"][0]["id"]

                # Internal custom agent + synchronous multi-agent PDF mission
                st_int, int_res = _http_json(
                    base + "/api/agents",
                    method="POST",
                    headers=p_hdr,
                    body={"name": "CodeHelper", "type": "internal", "system_prompt": "Keep answers brief."},
                )
                self.assertEqual(st_int, 201)

                st_run, run_res = _http_json(
                    base + "/api/agents/run",
                    method="POST",
                    headers=p_hdr,
                    body={"goal": "Prepare a summary PDF report about DynamicalStudios", "async": False},
                )
                self.assertEqual(st_run, 200)
                self.assertEqual(run_res["run"]["status"], "completed")
                self.assertGreaterEqual(len(run_res["run"]["docs"]), 1)
                self.assertTrue(all(s["status"] == "done" for s in run_res["run"]["steps"]))

                # Cron scheduling API + MCP security guards
                self.assertEqual(_http_json(base + "/api/cron", headers=prox_hdr)[0], 401)
                st_cr_add, cr_add = _http_json(base + "/api/cron", method="POST", headers=p_hdr, body={"name": "Nightly Check", "schedule": "daily 09:00", "prompt": "hi"})
                self.assertEqual(st_cr_add, 201)
                cj_id = cr_add["job"]["id"]
                st_cr_tog, cr_tog = _http_json(base + "/api/cron", method="POST", headers=p_hdr, body={"action": "toggle", "id": cj_id})
                self.assertEqual(st_cr_tog, 200)
                self.assertFalse(cr_tog["job"]["enabled"])
                self.assertEqual(_http_json(base + f"/api/cron?id={cj_id}", method="DELETE", headers=p_hdr)[0], 200)
                # Public web blocks stdio MCP for normal users and loopback SSRF MCP URLs
                self.assertEqual(_http_json(base + "/api/mcp", method="POST", headers=p_hdr, body={"name": "bad", "transport": "stdio", "command": "cmd"})[0], 403)
                self.assertEqual(_http_json(base + "/api/mcp", method="POST", headers=p_hdr, body={"name": "ssrf", "transport": "http", "url": "http://127.0.0.1:8787/mcp"})[0], 400)

                # Chat /agent and @CodeHelper triggers return agent_steps
                st_cag, cag = _http_json(
                    base + "/api/chat",
                    method="POST",
                    headers=p_hdr,
                    body={"prompt": "@CodeHelper explain HINA architecture", "model": "hina-v3"},
                )
                self.assertEqual(st_cag, 200)
                self.assertGreaterEqual(len(cag.get("agent_steps", [])), 3)

                st_del_ag, del_ag = _http_json(base + f"/api/agents?id={ext_id}", method="DELETE", headers=p_hdr)
                self.assertEqual(st_del_ag, 200)
                self.assertTrue(all(a["id"] != ext_id for a in del_ag["agents"]))

                # Hermes Memory (MEMORY.md / USER.md / SOUL.md), FTS5 Recall, Skill Curator, Batch & Gateways
                st_hm_post, hm_post = _http_json(
                    base + "/api/hermes/memory", method="POST", headers=p_hdr,
                    body={"file": "MEMORY.md", "action": "append", "content": "Kubernetes cluster runs in ap-south-1"},
                )
                self.assertEqual(st_hm_post, 200)
                self.assertIn("ap-south-1", hm_post["memory_md"])
                ctx.skill_store.save_skill("api-check", "1. Hit /api/health", description="Health check skill")
                st_tog_sk, tog_sk = _http_json(base + "/api/hermes/skill", method="POST", headers=p_hdr, body={"action": "toggle", "name": "generate-fresh-ideas"})
                self.assertEqual(st_tog_sk, 200)
                self.assertFalse(tog_sk["skill"]["enabled"])
                st_cur, cur_res = _http_json(base + "/api/hermes/memory", method="POST", headers=p_hdr, body={"action": "curate"})
                self.assertEqual(st_cur, 200)
                self.assertGreaterEqual(cur_res["curator"]["reviewed"], 1)
                st_del_sk, del_sk = _http_json(base + "/api/hermes/skill?name=api-check", method="DELETE", headers=p_hdr)
                self.assertEqual(st_del_sk, 200)
                self.assertTrue(del_sk["deleted"])

                # Chat /model switch + FTS5 auto-indexing recall + batch endpoint
                st_mod, mod_res = _http_json(base + "/api/chat", method="POST", headers=p_hdr, body={"prompt": "/model gemini-2.5-flash"})
                self.assertEqual(st_mod, 200)
                self.assertEqual(mod_res.get("switched_model"), "gemini-2.5-flash")
                _http_json(base + "/api/chat", method="POST", headers=p_hdr, body={"prompt": "Remember Artemis launch telemetry check", "personal_memory": True})
                st_rec, rec_res = _http_json(base + "/api/hermes/recall?q=Artemis", headers=p_hdr)
                self.assertEqual(st_rec, 200)
                self.assertGreaterEqual(len(rec_res["hits"]), 1)

                st_bat, bat_res = _http_json(base + "/api/agents/batch", method="POST", headers=p_hdr, body={"prompts": ["Ping alpha", "Ping beta"]})
                self.assertEqual(st_bat, 200)
                self.assertEqual(bat_res["count"], 2)

                # Omnichannel Gateway creation, secret verification, inbound trigger & deletion
                st_gw, gw_res = _http_json(base + "/api/gateways", method="POST", headers=p_hdr, body={"name": "GitHub Hook", "platform": "github"})
                self.assertEqual(st_gw, 201)
                gid = gw_res["gateway"]["id"]
                gsec = gw_res["gateway"]["secret"]
                self.assertEqual(_http_json(base + f"/api/gateways/inbound/{gid}", method="POST", headers={"X-Hina-Hook-Secret": "wrong"}, body={"text": "push"})[0], 401)
                st_in, in_res = _http_json(base + f"/api/gateways/inbound/{gid}", method="POST", headers={"X-Hina-Hook-Secret": gsec}, body={"text": "Review PR #42"})
                self.assertEqual(st_in, 200)
                self.assertTrue(in_res["ok"])
                self.assertEqual(_http_json(base + f"/api/gateways?id={gid}", method="DELETE", headers=p_hdr)[0], 200)

                # Self-serve account deletion revokes session, revokes API key, and wipes tenant dir
                st_del_acc, del_acc = _http_json(base + "/api/auth/account", method="DELETE", headers=p_hdr)
                self.assertEqual(st_del_acc, 200)
                self.assertTrue(del_acc["deleted"])
                self.assertIsNone(_http_json(base + "/api/auth/me", headers=p_hdr)[1]["user"])
                self.assertFalse(keys.verify_key(pl_user["api_key"], "chat", consume=False)[0])
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
