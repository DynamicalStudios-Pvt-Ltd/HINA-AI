"""
Automated verification suite for Hina AI v3.0 (`hina_llm.py` and `hina_jarvis.py`).
Tests full gradient flow across stacked Transformer layers, weight-preserving
vocabulary expansion, v2->v3 checkpoint compatibility, preference molding, and PC tools.
"""

import copy
import json
import os
import tempfile
import unittest

from hina_llm import HinaAIAgent, MultiLayerTransformerLM, TORCH_AVAILABLE, WordTokenizer
from hina_jarvis import HinaJarvis, detect_female_voice_info


def _matrix_diff(a, b) -> float:
    return sum(abs(x - y) for r1, r2 in zip(a, b) for x, y in zip(r1, r2))


class TestHinaLLMAndJarvis(unittest.TestCase):
    def test_gradient_flow_all_layer0_weights_and_loss_drop(self):
        tok = WordTokenizer()
        docs = [
            "<USER> Who is Hina? <HINA> Hina is your female JARVIS assistant.",
            "<USER> What is Dynamical Studios? <HINA> Dynamical Studios builds AI systems.",
        ]
        tok.train(docs)
        lm = MultiLayerTransformerLM(
            vocab_size=len(tok.token_to_id), d_model=24, n_heads=2, n_layers=2, max_seq=32, seed=7
        )

        # Snapshot Layer 0 parameters BEFORE training
        blk0 = lm.blocks[0]
        wq0 = copy.deepcopy(blk0.wq)
        wk0 = copy.deepcopy(blk0.wk)
        wv0 = copy.deepcopy(blk0.wv)
        ff1_0 = copy.deepcopy(blk0.w_ff1)
        ff2_0 = copy.deepcopy(blk0.w_ff2)

        ids = tok.encode(docs[0], add_bos=True, add_eos=True)
        first_loss = lm.train_step(ids, lr=0.03)
        last_loss = first_loss
        for _ in range(18):
            for d in docs:
                last_loss = lm.train_step(tok.encode(d, add_bos=True, add_eos=True), lr=0.03)

        self.assertGreater(_matrix_diff(wq0, blk0.wq), 1e-5, "Layer 0 wq did not receive gradient updates")
        self.assertGreater(_matrix_diff(wk0, blk0.wk), 1e-5, "Layer 0 wk did not receive gradient updates")
        self.assertGreater(_matrix_diff(wv0, blk0.wv), 1e-5, "Layer 0 wv did not receive gradient updates")
        self.assertGreater(_matrix_diff(ff1_0, blk0.w_ff1), 1e-5, "Layer 0 w_ff1 did not receive gradient updates")
        self.assertGreater(_matrix_diff(ff2_0, blk0.w_ff2), 1e-5, "Layer 0 w_ff2 did not receive gradient updates")
        self.assertLess(last_loss, first_loss * 0.75, "Multi-step training failed to reduce cross-entropy loss")

    def test_resize_vocab_preserves_existing_weights(self):
        lm = MultiLayerTransformerLM(vocab_size=20, d_model=16, n_heads=2, n_layers=2, max_seq=24, seed=11)
        old_tok = copy.deepcopy(lm.tok_emb)
        old_wout = copy.deepcopy(lm.w_out)
        old_wq0 = copy.deepcopy(lm.blocks[0].wq)

        lm.resize_vocab(32)
        self.assertEqual(lm.vocab_size, 32)
        self.assertEqual(len(lm.tok_emb), 32)
        self.assertEqual(len(lm.w_out[0]), 32)
        self.assertEqual(lm.tok_emb[:20], old_tok)
        self.assertEqual(lm.blocks[0].wq, old_wq0)
        for d in range(lm.d_model):
            self.assertEqual(lm.w_out[d][:20], old_wout[d])

    def test_checkpoint_roundtrip_and_v2_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "ckpt.json")
            agent = HinaAIAgent(knowledge_base=["Hina builds tools cleanly.", "User prefers concise output."])
            steps_before = agent.training_steps
            tok_before = copy.deepcopy(agent.lm.tok_emb)
            agent.save_checkpoint(ckpt)

            reloaded = HinaAIAgent.load_checkpoint(ckpt)
            self.assertEqual(reloaded.training_steps, steps_before)
            self.assertEqual(reloaded.lm.vocab_size, agent.lm.vocab_size)
            self.assertEqual(reloaded.lm.tok_emb, tok_before)

            # Verify live v2 checkpoint (without "blocks") loads if present
            live_v2_ckpt = os.path.join(os.path.dirname(__file__), "hina_ckpt.json")
            if os.path.exists(live_v2_ckpt):
                v2_loaded = HinaAIAgent.load_checkpoint(live_v2_ckpt)
                self.assertGreaterEqual(v2_loaded.lm.n_layers, 1)
                self.assertGreater(v2_loaded.lm.vocab_size, 0)

    def test_self_evolution_preferences_persistence_and_pc_tools(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "ckpt.json")
            mem = os.path.join(tmp, "mem.json")

            hina = HinaJarvis(ckpt_path=ckpt, memory_path=mem, enable_voice=False, start_daemon=False)
            steps_initial = hina.brain.training_steps
            wq0_before = copy.deepcopy(hina.brain.lm.blocks[0].wq)

            # 1. Preference + name molding
            out1 = hina.handle("remember i prefer brief replies and call me Boss", speak=False)
            self.assertEqual(out1["gender"], "female")
            self.assertEqual(out1["preferences"]["verbosity"], "concise")
            self.assertEqual(out1["preferences"]["address_user_as"], "Boss")
            self.assertGreater(hina.brain.training_steps, steps_initial)
            # Incremental evolution must keep Layer 0 weights evolving, not zeroed
            self.assertGreater(_matrix_diff(wq0_before, hina.brain.lm.blocks[0].wq), 0.0)

            # 2. Correction & positive feedback
            out_corr = hina.handle("wrong, always verify target folders first", speak=False)
            self.assertIn("feedback:correction", out_corr["evolved"])
            out_good = hina.handle("/good", speak=False)
            self.assertIn("feedback:positive", out_good["evolved"])
            out_ev = hina.handle("/evolve", speak=False)
            self.assertEqual(out_ev["backend"], "command:evolve")

            # 3. Reload fresh instance from disk & verify persistence
            hina2 = HinaJarvis(ckpt_path=ckpt, memory_path=mem, enable_voice=False, start_daemon=False)
            self.assertEqual(hina2.memory.data["preferences"]["verbosity"], "concise")
            self.assertEqual(hina2.memory.data["preferences"]["address_user_as"], "Boss")
            self.assertGreaterEqual(hina2.memory.data["feedback"]["positive"], 1)
            self.assertGreaterEqual(hina2.memory.data["feedback"]["corrections"], 1)
            self.assertTrue(any("verify target folders" in r.lower() for r in hina2.memory.data["evolved_rules"]))

            # 4. Built-in PC tools
            t_res = hina2.handle("what time is it", speak=False)
            self.assertEqual(t_res["backend"], "pc_task:datetime")
            c_res = hina2.handle("calculate (12 + 8) * 3", speak=False)
            self.assertEqual(c_res["backend"], "pc_task:calc")
            self.assertIn("60", c_res["reply"])
            who_res = hina2.handle("who are you", speak=False)
            self.assertEqual(who_res["backend"], "pc_task:persona")
            self.assertIn("Boss", who_res["reply"])

            # 5. Train from temporary JSONL file via /train command
            ds_path = os.path.join(tmp, "train.jsonl")
            with open(ds_path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"prompt": "Who helps with Python builds?", "reply": "Hina assists cleanly."}) + "\n")
            tr_res = hina2.handle(f"/train {ds_path}", speak=False)
            self.assertEqual(tr_res["backend"], "command:train")
            self.assertIn("1 samples", tr_res["reply"])

            # 6. Multi-turn recall + BPE merges + BM25 unrelated query filtering
            hist_res = hina2.handle("what did i just ask", speak=False)
            self.assertIn("who are you", hist_res["reply"].lower())
            self.assertGreater(len(hina2.brain.tokenizer.bpe_merges), 0)
            self.assertEqual(hina2.brain.retrieve("photosynthetic chloroplast phosphorylation"), [])

    def test_zira_female_voice_lookup(self):
        info = detect_female_voice_info()
        if info is not None:
            self.assertIn("zira", info["name"].lower())

    def test_pytorch_cuda_gpu_training_resize_and_roundtrip(self):
        if not TORCH_AVAILABLE:
            self.skipTest("PyTorch not installed")
        with tempfile.TemporaryDirectory() as tmp:
            pt_path = os.path.join(tmp, "gpu_ckpt.pt")
            docs = [
                "<USER> Who is HINA? <HINA> H.I.N.A is DynamicalStudios Pvt Ltd's female JARVIS AI.",
                "<USER> What GPU runs HINA? <HINA> H.I.N.A trains and infers on your NVIDIA RTX 3060 CUDA GPU.",
            ]
            agent = HinaAIAgent(knowledge_base=docs, backend_engine="torch")
            stats = agent.stats()
            self.assertEqual(stats["engine"], "torch")
            self.assertGreater(stats["parameters"], 4_000_000)

            old_v = agent.lm.vocab_size
            old_w0 = agent.lm.tok_emb.weight[:old_v].detach().clone()
            loss_after = agent.evolve_step("<USER> Where is DynamicalStudios? <HINA> Built for custom enterprise AI.", epochs=8)
            self.assertGreater(agent.lm.vocab_size, old_v)
            self.assertLess(loss_after, 3.0)

            agent.save_checkpoint(pt_path)
            reloaded = HinaAIAgent.load_checkpoint(pt_path)
            self.assertEqual(reloaded.lm.vocab_size, agent.lm.vocab_size)
            self.assertEqual(reloaded.training_steps, agent.training_steps)
            res = reloaded.respond("Who is HINA?")
            self.assertIn("DynamicalStudios", res["reply"])

    def test_natural_image_prompt_routing(self):
        from hina_pro_engine import _looks_like_image_request

        self.assertEqual(_looks_like_image_request("generate me an burger image"), "burger")
        self.assertEqual(_looks_like_image_request("generate me an burger image!"), "burger")
        self.assertEqual(_looks_like_image_request("generate burger image please"), "burger")
        self.assertEqual(_looks_like_image_request("make a burger image with fries"), "burger with fries")
        self.assertEqual(_looks_like_image_request("create a cyberpunk studio logo"), "cyberpunk studio")
        self.assertEqual(_looks_like_image_request("[Bot 'Art']\nUser request: draw me a neon dragon wallpaper"), "neon dragon")
        self.assertIsNone(_looks_like_image_request("create a picture gallery html page"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
