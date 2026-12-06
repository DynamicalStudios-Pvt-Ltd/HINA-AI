# H.I.N.A v3.5 — DynamicalStudios Pvt Ltd

**H.I.N.A** (*Hierarchical Intelligent Neural Assistant*) is a self-hosted, multi-tenant **Coding + Image Generation + 3D Companion + Voice + Multi-Provider AI Platform** with commercial `ds-hina-...` API keys, custom Company Rules, and dual-speed local engines — built by **DynamicalStudios Pvt Ltd**.

---

## Key Capabilities

- **Pro RTX 3060 GPU Engine (`hina_pro_engine.py`, `hina-pro` / `hina-uncensored`)**:
  - **Complex Coding & Reasoning**: Runs `Qwen/Qwen2.5-Coder-1.5B-Instruct` (**Apache-2.0**, 4-bit NF4 CUDA / fp16) with multi-step tool calling (`calc`, `web_search`, `datetime`, `generate_image`, `create_doc`, and `--allow-shell` workspace automation), plus an **Uncensored · Custom Rules** mode that obeys `company_rules.json` directly.
  - **Local Text-to-Image Generation (`/v1/images/generations` & `/imagine`)**: Runs `stable-diffusion-v1-5/stable-diffusion-v1-5` (**CreativeML Open RAIL-M**, fp16) locally on GPU.
  - **QLoRA Fine-Tuning (`/qlora <file.jsonl>` / `--qlora`)**: Train custom adapters (`models/hina_coder_lora/`) with assistant-only token masking on 6 GB VRAM.
- **Live 3D VRM Companion & Soft Anime Voice**:
  - Interactive **Free-Roam 3D Avatar (`assets/hina.vrm`)** powered by Three.js + `@pixiv/three-vrm` (`pointer-events: none` click-through overlay, emotions, lip-sync, S/M/L sizing, OrbitControls Dock mode).
  - **ChatGPT-style Live Voice Mode**: Silent by default until clicking the blue **Start Voice** waveform button; runs hands-free `SpeechRecognition` + chunked offline **Kokoro ONNX (`hina_tts.py`)** neural voice synthesis (`POST /api/tts`).
- **Multi-Provider Model Picker (`hina_providers.py`)**:
  - Route prompts seamlessly between local H.I.N.A models and hosted APIs (**Gemini**, **Claude**, **ChatGPT**, **Grok**, **OpenRouter**) using server `.env` keys or per-user masked BYOK keys in **Settings → Models & API Keys**.
- **Custom Built-From-Scratch Transformer (`hina_llm.py` + `hina_torch.py`, `hina-v3`)**:
  - **6-layer SwiGLU CUDA Transformer (~5.26M params)** with `RMSNorm`, causal attention, `AdamW`, subword BPE, and `resize_vocab` — plus a zero-dependency pure-Python CPU fallback.
- **Commercial Multi-Tenant API, Auth & Compliance**:
  - Email/PBKDF2 auth, Google/GitHub OAuth, 10-tab Settings modal, self-serve **Export JSON / Clear Chats / Delete Account**, `/terms` (15-section Terms & Conditions), `/privacy`, `/cookies`, and per-tenant isolation via `HinaTenantHub`.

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
