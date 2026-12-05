"""
Automated tests for H.I.N.A v3.2 Desktop Workspace Agent, PC/Workspace tools,
path-scoping guardrails, and desktop HTTP token authentication.
"""

import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

from hina_desktop_app import HinaDesktopContext, create_desktop_server
from hina_jarvis import HinaJarvis
from hina_pro_engine import HinaProEngine


def _req(url: str, method: str = "GET", body=None, headers=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    r = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(r, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestHinaDesktopAndTools(unittest.TestCase):
    def test_workspace_tools_scoping_and_safe_mode_isolation(self):
        eng = HinaProEngine()
        with tempfile.TemporaryDirectory() as ws:
            # 1. Safe-mode rejects workspace writes & PC GUI control
            obs_block, _ = eng._run_tool(
                "write_file", {"path": "x.py", "content": "print(1)"},
                allow_shell=False, allow_web=False, web_lookup_fn=None, workspace_root=ws, allow_pc_control=False,
            )
            self.assertIn("Safe Mode", obs_block)

            obs_pc_block, _ = eng._run_tool(
                "desktop_gui", {"action": "screen_info"},
                allow_shell=True, allow_web=False, web_lookup_fn=None, workspace_root=ws, allow_pc_control=False,
            )
            self.assertIn("PC App & GUI Control", obs_pc_block)

            # 2. Traversal outside workspace MUST be rejected
            obs_esc, _ = eng._run_tool(
                "write_file", {"path": "../outside.txt", "content": "nope"},
                allow_shell=True, allow_web=False, web_lookup_fn=None, workspace_root=ws, allow_pc_control=False,
            )
            self.assertIn("outside active workspace", obs_esc)

            # 3. Full write -> read -> edit -> search -> run_python -> run_command cycle
            w_obs, _ = eng._run_tool(
                "write_file", {"path": "app.py", "content": "MSG = 'Hello V1'\nprint(MSG)\n"},
                allow_shell=True, allow_web=False, web_lookup_fn=None, workspace_root=ws,
            )
            self.assertIn("Wrote", w_obs)

            e_obs, _ = eng._run_tool(
                "edit_file", {"path": "app.py", "target": "Hello V1", "replacement": "Hello HINA"},
                allow_shell=True, allow_web=False, web_lookup_fn=None, workspace_root=ws,
            )
            self.assertIn("Edited", e_obs)

            r_obs, _ = eng._run_tool(
                "read_file", {"path": "app.py"},
                allow_shell=True, allow_web=False, web_lookup_fn=None, workspace_root=ws,
            )
            self.assertIn("Hello HINA", r_obs)

            s_obs, _ = eng._run_tool(
                "search_files", {"pattern": "Hello HINA", "path": "."},
                allow_shell=True, allow_web=False, web_lookup_fn=None, workspace_root=ws,
            )
            self.assertIn("app.py:1:", s_obs)

            py_obs, _ = eng._run_tool(
                "run_python", {"code": "import app"},
                allow_shell=True, allow_web=False, web_lookup_fn=None, workspace_root=ws,
            )
            self.assertIn("Hello HINA", py_obs)

            bad_cmd, _ = eng._run_tool(
                "run_command", {"command": "format c: /q"},
                allow_shell=True, allow_web=False, web_lookup_fn=None, workspace_root=ws,
            )
            self.assertIn("blocked", bad_cmd.lower())

            # 4. Parser handles <TOOL_CALL> and fenced JSON
            tc1 = eng._parse_tool_call('<TOOL_CALL>{"tool": "list_dir", "args": {"path": "."}}</TOOL_CALL>')
            self.assertEqual(tc1["tool"], "list_dir")
            tc2 = eng._parse_tool_call('```json\n{"tool": "calc", "args": {"expression": "2+2"}}\n```')
            self.assertEqual(tc2["tool"], "calc")

    def test_desktop_server_auth_workspace_file_and_shell(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = os.path.join(tmp, "project")
            os.makedirs(ws, exist_ok=True)
            with open(os.path.join(ws, "main.py"), "w", encoding="utf-8") as f:
                f.write("print('DynamicalStudios Desktop Ready')\n")

            jarvis = HinaJarvis(
                ckpt_path=os.path.join(tmp, "ckpt.json"),
                memory_path=os.path.join(tmp, "mem.json"),
                enable_voice=False,
                start_daemon=False,
                safe_mode=False,
                use_base_ckpt=True,
                enable_pro=False,
            )
            ctx = HinaDesktopContext(workspace_root=ws, jarvis=jarvis, token="desk-test-token", enable_pro=False)
            srv, _ = create_desktop_server(port=0, ctx=ctx)
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                base = f"http://127.0.0.1:{port}"
                st_unauth, _ = _req(base + "/desktop/state")
                self.assertEqual(st_unauth, 403)

                hdr = {"X-Desktop-Token": "desk-test-token"}
                st_ok, state = _req(base + "/desktop/state", headers=hdr)
                self.assertEqual(st_ok, 200)
                self.assertTrue(any(x["path"] == "main.py" for x in state["files"]))

                st_f, fdata = _req(base + "/desktop/file?path=main.py", headers=hdr)
                self.assertEqual(st_f, 200)
                self.assertIn("DynamicalStudios Desktop Ready", fdata["content"])

                st_esc, _ = _req(base + "/desktop/file?path=../ckpt.json", headers=hdr)
                self.assertEqual(st_esc, 400)

                st_sh, sh = _req(base + "/desktop/shell", method="POST", headers=hdr, body={"command": "python main.py"})
                self.assertEqual(st_sh, 200)
                self.assertIn("DynamicalStudios Desktop Ready", sh["output"])

                st_t, tj = _req(base + "/desktop/task", method="POST", headers=hdr, body={"prompt": "calculate 15 * 4", "model": "hina-v3"})
                self.assertEqual(st_t, 202)
                for _ in range(30):
                    st_j, job = _req(base + f"/desktop/job?id={tj['job_id']}", headers=hdr)
                    self.assertEqual(st_j, 200)
                    if job["status"] != "running":
                        break
                    time.sleep(0.1)
                self.assertEqual(job["status"], "done")
                self.assertIn("60", job["result"]["reply"])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_desktop_gui_screen_info_when_available(self):
        eng = HinaProEngine()
        obs, _ = eng._run_tool(
            "desktop_gui", {"action": "screen_info"},
            allow_shell=True, allow_web=False, web_lookup_fn=None, allow_pc_control=True,
        )
        if "unavailable" in obs.lower():
            self.skipTest("PyAutoGUI display unavailable")
        data = json.loads(obs)
        self.assertGreater(data["screen"][0], 100)
        self.assertGreater(data["screen"][1], 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
