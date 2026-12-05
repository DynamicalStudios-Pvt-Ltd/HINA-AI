# H.I.N.A v3.2 — DynamicalStudios Pvt Ltd

**H.I.N.A** (*Hierarchical Intelligent Neural Assistant*) is a self-hosted, multi-tenant **Coding + Image Generation + Agentic AI Platform** with commercial `ds-hina-...` API keys, custom Company Rules, Female Voice, and dual-speed neural engines — built for **DynamicalStudios Pvt Ltd** with zero paid external AI APIs.

---

## Key Capabilities

- **Pro RTX 3060 GPU Engine (`hina_pro_engine.py`, `hina-pro`)**:
  - **Complex Coding & Reasoning**: Runs `Qwen/Qwen2.5-Coder-1.5B-Instruct` (**Apache-2.0**, 4-bit NF4 CUDA / fp16) with multi-step tool calling (`calc`, `web_search`, `datetime`, `generate_image`, and `--allow-shell` workspace file/Python automation).
  - **Local Text-to-Image Generation (`/v1/images/generations` & `/imagine`)**: Runs `stable-diffusion-v1-5/stable-diffusion-v1-5` (**CreativeML Open RAIL-M**, fp16 with attention/VAE slicing) locally on GPU, serving PNGs cleanly at `/generated/<file>.png`.
  - **Smart 6 GB VRAM Switcher**: Automatically swaps LLM and Diffusion pipelines on CUDA so 6 GB laptop GPUs never run out of memory.
  - **QLoRA Fine-Tuning (`/qlora <file.jsonl>` / `--qlora`)**: Fine-tune custom DynamicalStudios LoRA adapters (`models/hina_coder_lora/`) directly on your RTX 3060.
- **Custom Built-From-Scratch Transformer (`hina_llm.py` + `hina_torch.py`, `hina-v3`)**:
  - Runs a **6-layer SwiGLU CUDA Transformer (~5.26M params)** with `RMSNorm`, fused causal attention, `AdamW`, subword BPE, and `resize_vocab` — plus a zero-dependency **pure-Python CPU fallback** for slim Docker/CPU servers.
- **Company Rules & Policy Engine (`hina_policy.py`)**: Edit H.I.N.A's global system persona, uncensored custom company rules, live web lookup toggle, and blocked keywords from the Studio UI or `/api/policy`.
- **Self-Serve Sandbox + Commercial API Keys (`hina_keys.py`, `HinaTenantHub`)**:
  - Visitors can mint a free 7-day Sandbox key (`POST /api/keys/trial` or the **Try & Buy** tab in Studio) to test `/v1/chat/completions` & `/v1/images/generations` immediately.
  - Admins manage `free`, `starter`, `pro`, and `enterprise` `ds-hina-...` keys with SHA-256 hashing, sliding RPM limits, request/token quotas, expiry, top-ups, and per-tenant isolated memory/checkpoints.

---

## Quick Start

### Option A: Pure-Python Core (Zero External Dependencies — Runs Anywhere)
```powershell
python hina_server.py
```

### Option B: Full Pro RTX 3060 GPU Stack (Complex Coding + Image Gen + QLoRA)
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-pro.txt
python hina_server.py
```

Open **http://127.0.0.1:8787/** for **H.I.N.A AI Studio** (**Chat**, **Try & Buy**, **Admin Keys**, **Rules**), launch the **Antigravity-Style Desktop Workspace & PC Task App** (`pywebview`):
```powershell
python hina_desktop_app.py
```
*(or double-click `Launch_HINA_Desktop.bat` for local workspace file editing, project terminal execution, RTX 3060 image assets, and Windows app/GUI automation while keeping public HTTP servers strictly sandboxed in Safe Mode)*, or run the interactive voice CLI:
```powershell
python hina_jarvis.py --interactive --pro
```

---

## Quick Test With Python OpenAI SDK & cURL

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="ds-hina-YOUR_KEY")
resp = client.chat.completions.create(
    model="hina-pro",
    messages=[{"role": "user", "content": "Write a thread-safe Python LRU cache."}],
)
print(resp.choices[0].message.content)
```

```powershell
curl http://127.0.0.1:8787/v1/images/generations `
  -H "Authorization: Bearer ds-hina-YOUR_KEY" `
  -H "Content-Type: application/json" `
  -d '{"prompt":"futuristic neon AI developer workstation","size":"512x512"}'
```

---

## Putting Your AI Online Safely

```powershell
$env:HINA_ADMIN_SECRET = "your-strong-random-admin-secret"
python hina_server.py --host 0.0.0.0 --port 8787
```

When bound publicly (`0.0.0.0`) or behind a reverse proxy (`CF-Connecting-IP` / `X-Forwarded-For`), `/api/keys*` and `/api/policy` automatically require `X-Admin-Key` or an `admin`-scoped Bearer key, while public users can test safely via **Try & Buy** (`POST /api/keys/trial`).

---

## Running Tests

```powershell
python -m unittest discover -v
```

Licensed under the [MIT License](LICENSE) — © 2026 DynamicalStudios Pvt Ltd. (Optional Pro base weights follow their respective Apache-2.0 / CreativeML Open RAIL-M licenses.)
