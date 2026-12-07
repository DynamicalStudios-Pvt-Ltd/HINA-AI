"""
Continuous H.I.N.A Fine-Tuning Worker
=====================================
Incrementally fine-tunes H.I.N.A's custom GPU Transformer (`models/hina_base_v3_gpu.pt`),
runtime GPU checkpoint (`hina_ckpt_gpu.pt`), offline CPU model (`models/hina_base_v3.json`),
and Pro QLoRA adapter (`models/hina_coder_lora/`) across all datasets/ until stopped.

Create `.stop_finetune` or terminate process to stop cleanly after the current atomic save.
"""

from __future__ import annotations

import gc
import json
import os
import random
import signal
import sys
import time
from typing import List

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

from hina_jarvis import (
    DEFAULT_BASE_CKPT_PATH,
    DEFAULT_CKPT_PATH,
    DEFAULT_GPU_BASE_PATH,
    DEFAULT_GPU_CKPT_PATH,
    SEED_CORPUS,
)
from hina_llm import HinaAIAgent, TORCH_AVAILABLE, _load_corpus_file

try:
    import torch
except Exception:
    torch = None  # type: ignore

STOP_FLAG = os.path.join(BASE_DIR, ".stop_finetune")
METRICS_PATH = os.path.join(BASE_DIR, "finetune_metrics.json")

_RUNNING = True


def _handle_sig(signum, frame) -> None:
    global _RUNNING
    _RUNNING = False


signal.signal(signal.SIGINT, _handle_sig)
if hasattr(signal, "SIGTERM"):
    signal.signal(signal.SIGTERM, _handle_sig)


def load_all_training_samples() -> List[str]:
    """Load deduplicated samples from datasets/*.jsonl, SEED_CORPUS, and saved memory."""
    seen = set()
    samples: List[str] = []

    def _add(items: List[str]) -> None:
        for s in items:
            clean = " ".join(str(s or "").split())
            if len(clean) >= 6 and clean not in seen:
                seen.add(clean)
                samples.append(clean)

    _add(list(SEED_CORPUS))
    ds_dir = os.path.join(BASE_DIR, "datasets")
    if os.path.isdir(ds_dir):
        for fn in sorted(os.listdir(ds_dir)):
            if fn.endswith((".jsonl", ".txt")):
                _add(_load_corpus_file(os.path.join(ds_dir, fn)))

    mem_path = os.path.join(BASE_DIR, "hina_memory.json")
    if os.path.isfile(mem_path):
        try:
            with open(mem_path, "r", encoding="utf-8") as f:
                m = json.load(f) or {}
            _add([str(x) for x in (m.get("learned_facts") or [])])
            _add([str(x) for x in (m.get("evolved_rules") or [])])
            hist = m.get("chat_history") or []
            for i in range(len(hist) - 1):
                if hist[i].get("role") == "user" and hist[i + 1].get("role") == "hina":
                    _add([f"<USER> {hist[i]['text']} <HINA> {hist[i + 1]['text']}"])
        except Exception:
            pass
    return samples


def atomic_save(agent: HinaAIAgent, target_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
    if target_path.lower().endswith(".pt"):
        tmp_path = target_path[:-3] + ".tmp.pt"
    else:
        tmp_path = target_path + ".tmp.json"
    agent.save_checkpoint(tmp_path)
    os.replace(tmp_path, target_path)


def merge_knowledge(agent: HinaAIAgent, samples: List[str], cap: int = 420) -> None:
    existing = set(agent.knowledge_base)
    for s in samples:
        if s not in existing:
            agent.knowledge_base.append(s)
            existing.add(s)
    if len(agent.knowledge_base) > cap:
        agent.knowledge_base = agent.knowledge_base[:30] + agent.knowledge_base[-(cap - 30) :]


def load_or_init_agent(path: str, samples: List[str], engine: str) -> HinaAIAgent:
    if os.path.isfile(path):
        try:
            ag = HinaAIAgent.load_checkpoint(path)
            merge_knowledge(ag, samples)
            return ag
        except Exception:
            pass
    return HinaAIAgent(knowledge_base=list(samples[:120]), backend_engine=engine)


def main() -> None:
    if os.path.isfile(STOP_FLAG):
        try:
            os.remove(STOP_FLAG)
        except OSError:
            pass

    all_samples = load_all_training_samples()
    print(f"[FINETUNE] Loaded {len(all_samples)} unique chat & knowledge samples.", flush=True)

    gpu_agent = None
    if TORCH_AVAILABLE:
        gpu_agent = load_or_init_agent(DEFAULT_GPU_BASE_PATH, all_samples, "torch")
        print(
            f"[FINETUNE] GPU Transformer loaded: engine={gpu_agent.backend_engine} "
            f"device={gpu_agent.stats()['device']} vocab={gpu_agent.stats()['vocab_size']} steps={gpu_agent.training_steps}",
            flush=True,
        )

    cpu_agent = load_or_init_agent(DEFAULT_BASE_CKPT_PATH, all_samples, "pure_python")
    print(f"[FINETUNE] CPU/Offline Transformer loaded: vocab={cpu_agent.stats()['vocab_size']} steps={cpu_agent.training_steps}", flush=True)

    if "--reset-lora" in sys.argv:
        import shutil
        lora_dir = os.path.join(BASE_DIR, "models", "hina_coder_lora")
        if os.path.isdir(lora_dir):
            shutil.rmtree(lora_dir, ignore_errors=True)
            print("[FINETUNE] Cleared overfitted QLoRA adapter -> retraining balanced LoRA cleanly.", flush=True)

    round_idx = 0
    qlora_done = False
    max_qlora_rounds = 4
    while _RUNNING and not os.path.isfile(STOP_FLAG):
        round_idx += 1
        all_samples = load_all_training_samples()
        shuffled = list(all_samples)
        random.shuffle(shuffled)

        t0 = time.time()
        gpu_loss = None
        if gpu_agent is not None:
            merge_knowledge(gpu_agent, all_samples)
            # Smooth annealing between 1.2e-3 and 3e-4 across continuous cycles
            lr = 0.0012 if round_idx <= 3 else (0.0007 if round_idx <= 12 else 0.0003)
            gpu_loss = gpu_agent.fit(shuffled, epochs=2, lr=lr)
            atomic_save(gpu_agent, DEFAULT_GPU_BASE_PATH)
            atomic_save(gpu_agent, DEFAULT_GPU_CKPT_PATH)

        # Keep offline CPU / EXE model updated smoothly with a balanced slice
        merge_knowledge(cpu_agent, all_samples)
        cpu_slice = shuffled[:12]
        cpu_loss = cpu_agent.fit(cpu_slice, epochs=1, lr=0.008)
        atomic_save(cpu_agent, DEFAULT_BASE_CKPT_PATH)
        atomic_save(cpu_agent, DEFAULT_CKPT_PATH)

        qlora_info = {"status": "balanced_locked"}
        if not qlora_done:
            try:
                from hina_pro_engine import PRO_DEPS, PRO_LLM_READY, HinaProEngine
                if PRO_LLM_READY and PRO_DEPS.get("peft", False):
                    pro = HinaProEngine()
                    q_slice = shuffled[: min(80, len(shuffled))]
                    qlora_info = pro.train_lora(
                        q_slice,
                        epochs=1,
                        lr=3.5e-5,
                        max_length=320,
                        system_prompt="You are H.I.N.A by DynamicalStudios: direct, sharp, clean markdown code blocks when coding, uncensored under custom rules.",
                    )
                    avg_q = float(qlora_info.get("loss", 99.0)) if isinstance(qlora_info, dict) else 99.0
                    if round_idx >= max_qlora_rounds or avg_q <= 0.55:
                        qlora_done = True
                        print(f"[FINETUNE] QLoRA reached balanced target (loss={avg_q:.4f} at round {round_idx}) — locking adapter to prevent overfitting.", flush=True)
                    pro._release_gpu(keep="none")
                    del pro
                    gc.collect()
                    if torch is not None and torch.cuda.is_available():
                        torch.cuda.empty_cache()
            except Exception as exc:
                qlora_info = {"error": str(exc)}

        elapsed = round(time.time() - t0, 2)
        metrics = {
            "round": round_idx,
            "samples": len(all_samples),
            "gpu_loss": round(float(gpu_loss), 4) if gpu_loss is not None else None,
            "gpu_steps": gpu_agent.training_steps if gpu_agent else 0,
            "gpu_vocab": gpu_agent.stats()["vocab_size"] if gpu_agent else 0,
            "cpu_loss": round(float(cpu_loss), 4),
            "cpu_steps": cpu_agent.training_steps,
            "qlora": qlora_info,
            "elapsed_sec": elapsed,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(METRICS_PATH, "w", encoding="utf-8") as mf:
            json.dump(metrics, mf, indent=2)
        print(
            f"[Round {round_idx}] samples={len(all_samples)} | gpu_loss={metrics['gpu_loss']} "
            f"(steps={metrics['gpu_steps']}, vocab={metrics['gpu_vocab']}) | cpu_loss={metrics['cpu_loss']} "
            f"| qlora={qlora_info.get('loss', qlora_info.get('status')) if isinstance(qlora_info, dict) else None} ({elapsed}s)",
            flush=True,
        )

        # Short thermal pause between cycles, responsive to stop signal
        for _ in range(6):
            if not _RUNNING or os.path.isfile(STOP_FLAG):
                break
            time.sleep(0.25)

    print("[FINETUNE] Stop requested — saved all checkpoints cleanly. Exiting.", flush=True)


if __name__ == "__main__":
    main()
