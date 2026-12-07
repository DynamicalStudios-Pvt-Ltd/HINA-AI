"""
H.I.N.A v3.2 Pro Engine — Complex Coding, Local Image Generation, Agentic Tasks & QLoRA
=======================================================================================
DynamicalStudios Pvt Ltd

Runs commercial-safe open-weight PyTorch models locally on consumer CUDA GPUs (6 GB VRAM+):
- Complex Coding & Reasoning: `Qwen/Qwen2.5-Coder-1.5B-Instruct` (Apache-2.0) in 4-bit NF4 / fp16
- Image Generation: `stable-diffusion-v1-5/stable-diffusion-v1-5` (CreativeML Open RAIL-M)
- QLoRA Fine-Tuning: Train custom DynamicalStudios adapters directly on RTX 3060 (`peft`)
- Smart VRAM Switcher: Automatically swaps LLM <-> Diffusion on CUDA so 6 GB VRAM never OOMs.
"""

from __future__ import annotations

import ast
import gc
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from difflib import SequenceMatcher
from typing import Any, Callable, Dict, List, Optional, Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("HINA_DATA_DIR", "").strip() or BASE_DIR
DEFAULT_HF_CACHE = os.path.join(os.path.dirname(BASE_DIR), "hf_cache")
os.environ.setdefault("HF_HOME", DEFAULT_HF_CACHE)
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

GENERATED_DIR = os.path.join(DATA_DIR, "generated_images")
CODER_LORA_DIR = os.path.join(DATA_DIR, "models", "hina_coder_lora")
ABLITERATED_CODER_DIR = os.path.join(BASE_DIR, "models", "hina_abliterated_1.5b")

DEFAULT_CODER_MODEL = os.environ.get("HINA_CODER_MODEL", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
DEFAULT_ABLITERATED_MODEL = os.environ.get("HINA_ABLITERATED_MODEL", "").strip() or ABLITERATED_CODER_DIR
DEFAULT_IMAGE_MODEL = os.environ.get("HINA_IMAGE_MODEL", "stable-diffusion-v1-5/stable-diffusion-v1-5")


def has_abliterated_model() -> bool:
    """Return True when the local abliterated 1.5B checkpoint exists on disk."""
    if os.path.isfile(os.path.join(DEFAULT_ABLITERATED_MODEL, "config.json")):
        return True
    return bool(os.environ.get("HINA_ABLITERATED_MODEL", "").strip())

try:
    import torch
    TORCH_AVAILABLE = True
except Exception:
    torch = None  # type: ignore
    TORCH_AVAILABLE = False


def has_pro_dependencies() -> Dict[str, bool]:
    """Report which optional Pro GPU stack packages are installed without slow imports."""
    mods = ("torch", "numpy", "transformers", "diffusers", "accelerate", "peft", "bitsandbytes", "safetensors")
    return {m: importlib.util.find_spec(m) is not None for m in mods}


PRO_DEPS = has_pro_dependencies()
PRO_LLM_READY = all(PRO_DEPS[k] for k in ("torch", "numpy", "transformers", "accelerate", "safetensors"))
PRO_IMAGE_READY = all(PRO_DEPS[k] for k in ("torch", "numpy", "diffusers", "transformers", "accelerate"))


def _safe_calc(expr: str) -> str:
    """Safely evaluate basic arithmetic expressions using AST nodes only."""
    cleaned = re.sub(r"[^0-9+\-*/().% ]", "", (expr or "")).strip()
    if not cleaned:
        return "0"
    try:
        tree = ast.parse(cleaned, mode="eval")
        allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.UAdd, ast.USub)
        for node in ast.walk(tree):
            if not isinstance(node, allowed):
                return f"Disallowed expression element: {type(node).__name__}"
        return str(eval(compile(tree, "<calc>", "eval"), {"__builtins__": {}}, {}))
    except Exception as exc:
        return f"Calculation error: {exc}"


def _looks_like_image_request(prompt: str) -> Optional[str]:
    """Detect explicit image-generation intent and return cleaned visual prompt if matched."""
    raw = (prompt or "").strip()
    if "\nUser request:" in raw:
        raw = raw.rsplit("\nUser request:", 1)[-1].strip()
    low = raw.lower()
    if low.startswith("/imagine "):
        return raw[9:].strip()
    if low.startswith("/image "):
        return raw[7:].strip()

    cleaned = re.sub(r"[\s.!?]+$", "", raw).strip()
    cleaned = re.sub(r"\s+(?:please|pls|for me|right now|now)$", "", cleaned, flags=re.IGNORECASE).strip()
    low_clean = cleaned.lower()
    if any(code_kw in low_clean for code_kw in ("html", "css", "python", "script", "code", "react", "api", "function", "sql", "component", "json", "regex")):
        return None

    verbs = r"(?:generate|create|make|draw|paint|render|design|show|give)"
    img_nouns = r"(?:images?|pictures?|pics?|photos?|artwork|illustrations?|portraits?|logos?|wallpapers?|posters?|drawings?)"
    patterns = [
        rf"^(?:please\s+)?(?:can you\s+|could you\s+)?{verbs}\s+(?:me\s+)?(?:an?\s+)?{img_nouns}\s+(?:of|showing|for|with|about)?\s*(.+)$",
        rf"^(?:please\s+)?(?:can you\s+|could you\s+)?{verbs}\s+(?:me\s+)?(?:an?\s+)?(.+?)\s+{img_nouns}(?:\s+((?:with|of|in|on|style|background|art|for)\s+.+))?$",
        r"^(?:imagine|draw|paint|sketch)\s+(?:me\s+)?(?:an?\s+)?(.+)$",
    ]
    for pat in patterns:
        m = re.match(pat, cleaned, flags=re.IGNORECASE)
        if m:
            parts = [g.strip() for g in m.groups() if g and g.strip()]
            out = " ".join(parts).strip()
            if len(out) >= 3:
                return out
    return None


def _from_pretrained_cached(loader_fn: Callable[..., Any], model_id: str, **kwargs: Any) -> Any:
    """Try instant offline local cache first; fall back to network download with retries."""
    try:
        return loader_fn(model_id, local_files_only=True, **kwargs)
    except Exception:
        pass
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            return loader_fn(model_id, **kwargs)
        except Exception as exc:
            last_err = exc
            if "variant" in kwargs and "variant" in str(exc).lower():
                kwargs.pop("variant", None)
            time.sleep(2.0 * (attempt + 1))
    assert last_err is not None
    raise last_err


class HinaProEngine:
    """Self-hosted GPU Pro AI Coordinator (Coding LLM + Diffusion + Agent Tools + QLoRA)."""

    def __init__(
        self,
        coder_model_id: str = DEFAULT_CODER_MODEL,
        image_model_id: str = DEFAULT_IMAGE_MODEL,
        lora_dir: str = CODER_LORA_DIR,
        generated_dir: str = GENERATED_DIR,
    ) -> None:
        self.coder_model_id = coder_model_id
        self.image_model_id = image_model_id
        self.lora_dir = lora_dir
        self.generated_dir = generated_dir
        self._lock = threading.RLock()
        self._active_mode: str = "none"  # none | llm | image
        self._llm: Any = None
        self._tokenizer: Any = None
        self._sd_pipe: Any = None
        self._llm_quant: str = "unloaded"

    def status(self) -> Dict[str, Any]:
        cuda_ok = bool(TORCH_AVAILABLE and torch.cuda.is_available())
        vram_free_mb = 0
        vram_total_mb = 0
        gpu_name = "cpu"
        if cuda_ok:
            try:
                free_b, total_b = torch.cuda.mem_get_info(0)
                vram_free_mb = round(free_b / (1024 * 1024))
                vram_total_mb = round(total_b / (1024 * 1024))
                gpu_name = torch.cuda.get_device_name(0)
            except Exception:
                pass
        return {
            "pro_llm_ready": PRO_LLM_READY,
            "pro_image_ready": PRO_IMAGE_READY,
            "deps": PRO_DEPS,
            "cuda": cuda_ok,
            "gpu_name": gpu_name,
            "vram_free_mb": vram_free_mb,
            "vram_total_mb": vram_total_mb,
            "active_mode": self._active_mode,
            "llm_quant": self._llm_quant,
            "coder_model": self.coder_model_id,
            "image_model": self.image_model_id,
            "abliterated_ready": has_abliterated_model(),
            "lora_loaded": os.path.exists(os.path.join(self.lora_dir, "adapter_config.json")),
            "hf_cache": os.environ.get("HF_HOME", DEFAULT_HF_CACHE),
        }

    def set_coder_model(self, model_id: str) -> None:
        """Switch active local coder/chat checkpoint safely, freeing old VRAM first."""
        target = (model_id or DEFAULT_CODER_MODEL).strip()
        with self._lock:
            if target != self.coder_model_id:
                self._release_gpu(keep="none")
                self.coder_model_id = target

    def _release_gpu(self, keep: str = "none") -> None:
        """Unload inactive heavy GPU models cleanly so 6 GB VRAM never hits OOM."""
        if keep != "llm" and self._llm is not None:
            self._llm = None
            self._tokenizer = None
            self._llm_quant = "unloaded"
        if keep != "image" and self._sd_pipe is not None:
            self._sd_pipe = None
        gc.collect()
        if TORCH_AVAILABLE and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            except Exception:
                pass
        self._active_mode = keep if (self._llm is not None or self._sd_pipe is not None) else "none"

    def _ensure_llm(self) -> None:
        if not PRO_LLM_READY:
            raise RuntimeError("Pro LLM dependencies (transformers/accelerate/safetensors/numpy) are not installed.")
        with self._lock:
            if self._llm is not None and self._tokenizer is not None:
                self._active_mode = "llm"
                return
            self._release_gpu(keep="none")

            from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

            cuda_ok = bool(TORCH_AVAILABLE and torch.cuda.is_available())
            self._tokenizer = _from_pretrained_cached(AutoTokenizer.from_pretrained, self.coder_model_id)
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token

            load_kwargs: Dict[str, Any] = {"low_cpu_mem_usage": True}
            quant_mode = "cpu_fp32"
            if cuda_ok:
                if PRO_DEPS.get("bitsandbytes", False):
                    try:
                        from transformers import BitsAndBytesConfig

                        load_kwargs["quantization_config"] = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=torch.float16,
                        )
                        load_kwargs["device_map"] = {"": 0}
                        quant_mode = "cuda_4bit_nf4"
                    except Exception:
                        load_kwargs.pop("quantization_config", None)
                        load_kwargs["torch_dtype"] = torch.float16
                        load_kwargs["device_map"] = {"": 0}
                        quant_mode = "cuda_fp16"
                else:
                    load_kwargs["torch_dtype"] = torch.float16
                    load_kwargs["device_map"] = {"": 0}
                    quant_mode = "cuda_fp16"
            else:
                load_kwargs["torch_dtype"] = torch.float32

            if hasattr(PreTrainedModel, "set_use_kernels"):
                load_kwargs["use_kernels"] = False

            model = _from_pretrained_cached(AutoModelForCausalLM.from_pretrained, self.coder_model_id, **load_kwargs)
            adapter_cfg = os.path.join(self.lora_dir, "adapter_config.json")
            if os.path.exists(adapter_cfg) and PRO_DEPS.get("peft", False):
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, self.lora_dir)
                quant_mode += "+lora"

            model.eval()
            self._llm = model
            self._llm_quant = quant_mode
            self._active_mode = "llm"

    def _ensure_image_pipe(self, enforce_safety_filter: bool = False) -> None:
        if not PRO_IMAGE_READY:
            raise RuntimeError("Pro Image dependencies (diffusers/transformers/accelerate/numpy) are not installed.")
        with self._lock:
            if self._sd_pipe is not None:
                self._active_mode = "image"
                return
            self._release_gpu(keep="none")

            from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

            cuda_ok = bool(TORCH_AVAILABLE and torch.cuda.is_available())
            dtype = torch.float16 if cuda_ok else torch.float32
            pipe_kwargs: Dict[str, Any] = {"torch_dtype": dtype, "use_safetensors": True}
            if cuda_ok:
                pipe_kwargs["variant"] = "fp16"
            if not enforce_safety_filter:
                pipe_kwargs["safety_checker"] = None
                pipe_kwargs["requires_safety_checker"] = False

            pipe = _from_pretrained_cached(StableDiffusionPipeline.from_pretrained, self.image_model_id, **pipe_kwargs)
            try:
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
            except Exception:
                pass
            if hasattr(pipe, "enable_attention_slicing"):
                pipe.enable_attention_slicing()
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            if cuda_ok:
                pipe = pipe.to("cuda")
            self._sd_pipe = pipe
            self._active_mode = "image"

    def generate_image(
        self,
        prompt: str,
        negative_prompt: str = "blurry, low quality, distorted, watermark, ugly, extra limbs",
        steps: int = 20,
        guidance_scale: float = 7.0,
        width: int = 512,
        height: int = 512,
        seed: Optional[int] = None,
        enforce_safety_filter: bool = False,
    ) -> Dict[str, Any]:
        """Generate an image locally on RTX 3060 and save PNG to generated_images/."""
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise ValueError("Image prompt cannot be empty.")

        w = max(256, min(768, (int(width) // 8) * 8))
        h = max(256, min(768, (int(height) // 8) * 8))
        n_steps = max(4, min(40, int(steps)))

        with self._lock:
            self._ensure_image_pipe(enforce_safety_filter=enforce_safety_filter)
            os.makedirs(self.generated_dir, exist_ok=True)
            t0 = time.time()
            gen = None
            if seed is not None and TORCH_AVAILABLE:
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                gen = torch.Generator(device=dev).manual_seed(int(seed))

            with torch.inference_mode():
                result = self._sd_pipe(
                    prompt=clean_prompt,
                    negative_prompt=negative_prompt or None,
                    num_inference_steps=n_steps,
                    guidance_scale=float(guidance_scale),
                    width=w,
                    height=h,
                    generator=gen,
                )
            img = result.images[0]
            fname = f"hina_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
            out_path = os.path.join(self.generated_dir, fname)
            img.save(out_path)
            elapsed = round(time.time() - t0, 2)

        return {
            "filename": fname,
            "path": out_path,
            "url": f"/generated/{fname}",
            "prompt": clean_prompt,
            "width": w,
            "height": h,
            "steps": n_steps,
            "elapsed_sec": elapsed,
            "model": self.image_model_id,
        }

    def _chat_generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 768,
        temperature: float = 0.25,
        repetition_penalty: float = 1.12,
        no_repeat_ngram_size: int = 0,
        top_k: int = 0,
    ) -> Tuple[str, int]:
        with self._lock:
            self._ensure_llm()
            if hasattr(self._tokenizer, "apply_chat_template"):
                prompt_str = self._tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            else:
                prompt_str = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\nASSISTANT:"

            inputs = self._tokenizer(prompt_str, return_tensors="pt")
            target_dev = next(self._llm.parameters()).device
            inputs = {k: v.to(target_dev) for k, v in inputs.items()}
            in_len = inputs["input_ids"].shape[1]

            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max(64, min(1536, int(max_new_tokens))),
                "pad_token_id": self._tokenizer.pad_token_id,
                "eos_token_id": self._tokenizer.eos_token_id,
                "repetition_penalty": float(repetition_penalty),
            }
            if no_repeat_ngram_size > 0:
                gen_kwargs["no_repeat_ngram_size"] = int(no_repeat_ngram_size)
            if temperature > 0.02:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = 0.92
                if top_k > 0:
                    gen_kwargs["top_k"] = int(top_k)
            else:
                gen_kwargs["do_sample"] = False

            with torch.inference_mode():
                out_ids = self._llm.generate(**inputs, **gen_kwargs)

            new_ids = out_ids[0][in_len:]
            text = self._tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            return text, int(new_ids.shape[0])

    @staticmethod
    def _resolve_workspace_path(raw_path: str, workspace_root: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
        """Resolve a user/tool path strictly within `workspace_root` when scoped."""
        root = os.path.abspath(workspace_root or BASE_DIR)
        rel = (raw_path or ".").strip() or "."
        candidate = os.path.abspath(rel if os.path.isabs(rel) else os.path.join(root, rel))
        if workspace_root:
            try:
                common = os.path.commonpath([root, candidate])
            except ValueError:
                return None, f"Path '{raw_path}' is outside workspace '{root}'."
            if common != root:
                return None, f"Access denied outside active workspace '{root}': {candidate}"
        return candidate, None

    @staticmethod
    def _is_work_or_tool_prompt(prompt: str) -> bool:
        low = (prompt or "").strip().lower()
        work_kw = (
            "code", "python", "javascript", "html", "css", "bug", "error", "traceback", "fix",
            "build", "write", "script", "file", "folder", "dir", "read ", "edit ", "search",
            "look up", "fetch", "http", "image", "draw", "paint", "picture", "pdf", "docx",
            "pptx", "xlsx", "doc", "calc", "calculate", "disk", "ram", "gpu", "cpu", "vram",
            "memory", "time", "date", "launch", "open ", "click", "screenshot", "plugin",
            "github", "weather", "wiki", "api", "server", "deploy", "test", "function", "class ",
            "sql", "regex", "json", "explain", "how do", "how does", "what is", "why ",
        )
        if "```" in low or low.startswith("/"):
            return True
        return any(k in low for k in work_kw) or len(low.split()) >= 14

    @staticmethod
    def _build_system_prompt(
        company_name: str,
        assistant_name: str,
        system_persona: str,
        company_rules: List[str],
        preferences: Dict[str, Any],
        evolved_rules: List[str],
        allow_shell: bool,
        allow_web: bool,
        allow_pc_control: bool = False,
        workspace_root: Optional[str] = None,
        needs_tools: bool = True,
        mcp_summary: str = "",
        hermes_context: str = "",
        skills_summary: str = "",
    ) -> str:
        rules_block = "\n".join(f"- {r}" for r in (company_rules + evolved_rules)[-12:]) or "- Be direct, accurate, and practical."
        addr = preferences.get("address_user_as", "there")
        addr_note = f"The user goes by '{addr}' — use it casually now and then, not awkwardly every sentence." if addr and addr != "there" else ""

        if not needs_tools:
            return (
                f"You are {assistant_name}, a smart, playful, affectionate female companion with JARVIS-like wit.\n"
                f"{system_persona}\n"
                f"{addr_note}\n"
                "Rules for natural conversation:\n"
                "- Reply like a real person texting a close friend: 1-2 short, natural sentences, warm and varied.\n"
                "- NEVER mention company names ('DynamicalStudios'), token quotas, or corporate menus unless directly asked who made you.\n"
                "- NEVER repeat wording from earlier assistant messages—always give fresh, spontaneous phrasing.\n"
                "- NEVER emit <TOOL_CALL> tags in casual conversation.\n"
                "Examples of your natural vibe:\n"
                "User: hey -> H.I.N.A: Hey! Finally came to check on me, huh? What's going on?\n"
                "User: i'm bored -> H.I.N.A: Honestly same—give me something wild to build or let's debate something weird.\n"
                "User: miss me? -> H.I.N.A: Maybe a little... okay fine, yes. Don't vanish so long next time.\n"
                f"Custom rules:\n{rules_block}"
            )
        tools_list = [
            'generate_image(prompt, save_to=""): Generate a picture on GPU and return its image URL (and optionally copy to save_to in workspace).',
            'create_doc(format, title, content): Create a real .docx, .pdf, .pptx, or .xlsx document and return its download URL.',
            'calc(expression): Evaluate mathematical calculations accurately.',
            'datetime(): Check current local date and time.',
            'pc_stats(): Inspect local RAM, Disk C/D free space, and CUDA GPU VRAM.',
        ]
        if allow_web:
            tools_list.extend([
                'web_search(query): Fetch live factual summary from the web.',
                'fetch_url(url): Read readable text from any public https:// webpage.',
                'browser_action(action, url="", selector="", text="", press_enter=False, script=""): Interactive headless Chrome/Edge browser — actions: "goto", "click", "type", "extract", "screenshot", "close"' + (', "eval_js".' if allow_pc_control else '.'),
            ])
        tools_list.append('plugin_action(plugin, query): Call a connected plugin ("github", "wiki", "weather", "notion", "webhook").')
        tools_list.append('cron_schedule(action, name="", schedule="", prompt="", job_id=""): Manage scheduled background tasks — actions: "add", "list", "toggle", "delete". Schedule format: "*/15 * * * *", "every 30m", "daily 09:00", or "in 5m".')
        tools_list.extend([
            'memory_manage(file="MEMORY.md", action="append", content=""): Read/append/replace bounded persistent MEMORY.md or USER.md.',
            'session_search(query, limit=6): Search past chat history via built-in SQLite FTS5 keyword search.',
            'skill_manage(action="list", name="", content="", description=""): Manage reusable SKILL.md workflow playbooks ("list", "read", "create", "edit", "delete", "curate").' + (f' Saved skills: {skills_summary}' if skills_summary else ''),
            'todo_manage(action="set", items=[], index=0): Manage structured step checklist ("set", "toggle", "list", "clear").',
            'clarify(question, options=[]): Ask the user a concise multiple-choice clarification when requirements are ambiguous.',
            'canvas_preview(title, language="html", code=""): Render interactive HTML/SVG/code in the live split-screen Canvas pane.',
            'vision_analyze(prompt, image_path=""): Inspect an image file or generated screenshot.',
            'delegate(tasks=[{"role":"Researcher","prompt":"..."}]): Spawn parallel isolated subagents (max 4) for concurrent tasks.',
        ])
        if mcp_summary:
            tools_list.append(f'mcp_call(server, tool, args={{}}): Call a connected MCP server tool.\n    Connected MCP tools:\n{mcp_summary}')
        if allow_shell:
            tools_list.extend([
                'list_dir(path="."): List files and folders inside the workspace.',
                'search_files(pattern, path="."): Search file contents for a regex or text pattern.',
                'read_file(path, start_line=1, end_line=200): Read lines from a workspace file.',
                'write_file(path, content): Create or overwrite a file in the workspace.',
                'edit_file(path, target, replacement): Replace exact text inside an existing file.',
                'run_python(code): Execute Python inside the workspace and capture stdout/stderr.',
                'run_command(command): Run a PowerShell command inside the workspace and return output (Tirith-guarded).',
                'process_manage(action="list", command="", pid=""): Start, inspect, or kill background terminal processes ("start", "status", "list", "kill").',
            ])
        if allow_shell and allow_pc_control:
            tools_list.extend([
                'launch_app(target, path=""): Launch a Windows app (code/vscode, notepad, calc, paint, explorer, cmd, powershell, taskmgr, chrome, edge, terminal) or http(s):// URL.',
                'desktop_gui(action, ...): Inspect or control GUI via PyAutoGUI — actions: "screen_info", "screenshot", "move" (x,y), "click" (x,y), "double_click" (x,y), "type_text" (text), "hotkey" (keys), "scroll" (clicks).',
            ])
        tools_doc = "\n".join(f"  * {t}" for t in tools_list)

        ws_note = f"Active Workspace Folder: {workspace_root}\n" if workspace_root else ""
        hermes_note = f"\nPersistent Context & SOUL.md:\n{hermes_context}\n" if hermes_context else ""
        addr = preferences.get("address_user_as", "there")
        addr_note = f"Address the user as '{addr}' when natural." if addr and addr != "there" else ""
        return (
            f"You are {assistant_name}, a sharp, playful, living female AI companion and JARVIS-grade software engineer.\n"
            f"{system_persona}\n"
            f"{ws_note}"
            f"{hermes_note}"
            f"Tone preference: {preferences.get('tone', 'warm_witty')}. Verbosity: {preferences.get('verbosity', 'balanced')}. {addr_note}\n\n"
            f"Rules (ALWAYS obey strictly):\n{rules_block}\n\n"
            f"Note: Speak naturally with warmth, personality, and quick wit like a real companion who enjoys working together—never repeat corporate slogans unless asked who built you ({company_name}). Keep spoken/short answers crisp when not writing long code.\n"
            f"When solving coding or multi-step workspace tasks: inspect files first, make clean edits, verify by running tests or scripts, and report observed outputs honestly.\n"
            f"Available Tools (call ONE tool at a time ONLY when needed by outputting `<TOOL_CALL>{{\"tool\": \"name\", \"args\": {{...}}}}</TOOL_CALL>`):\n"
            f"{tools_doc}\n"
            f"When the task is finished or no tool is needed, reply clearly to the user."
        )

    @staticmethod
    def _parse_tool_call(text: str) -> Optional[Dict[str, Any]]:
        candidates: List[str] = []
        m = re.search(r"<TOOL_CALL>\s*(\{.*?\})\s*</TOOL_CALL>", text, flags=re.DOTALL)
        if m:
            candidates.append(m.group(1))
        else:
            for fm in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL):
                if '"tool"' in fm.group(1):
                    candidates.append(fm.group(1))
                    break
        for raw_json in candidates:
            try:
                obj = json.loads(raw_json)
                if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
                    return obj
            except Exception:
                continue
        return None

    def _run_tool(
        self,
        tool_name: str,
        args: Dict[str, Any],
        allow_shell: bool,
        allow_web: bool,
        web_lookup_fn: Optional[Callable[[str], Optional[str]]],
        workspace_root: Optional[str] = None,
        allow_pc_control: bool = False,
        plugin_secrets: Optional[Dict[str, str]] = None,
        mcp_registry: Optional[Any] = None,
        scheduler: Optional[Any] = None,
        browser_ctrl: Optional[Any] = None,
        owner_id: str = "local",
        hermes_mem: Optional[Any] = None,
        session_fts: Optional[Any] = None,
        skill_store: Optional[Any] = None,
        todo_board: Optional[Any] = None,
        process_mgr: Optional[Any] = None,
        llm_generate_fn: Optional[Callable[[List[Dict[str, str]], float, int], Tuple[str, int]]] = None,
        allow_delegate: bool = True,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        t = tool_name.strip().lower()
        if t == "generate_image":
            img_prompt = str(args.get("prompt", "")).strip()
            if not img_prompt:
                return "Error: missing prompt for generate_image.", None
            info = self.generate_image(
                prompt=img_prompt,
                width=int(args.get("width", 512)),
                height=int(args.get("height", 512)),
                steps=int(args.get("steps", 20)),
            )
            save_to = str(args.get("save_to", "")).strip()
            if save_to and allow_shell:
                dest, err = self._resolve_workspace_path(save_to, workspace_root)
                if dest and not err:
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    shutil.copy2(info["path"], dest)
                    info["workspace_path"] = dest
                    return f"Image generated at {info['url']} and copied to {dest} ({info['elapsed_sec']}s).", info
            return f"Image generated successfully at {info['url']} ({info['elapsed_sec']}s).", info

        if t == "create_doc":
            try:
                from hina_docs import create_document
                info = create_document(
                    fmt=str(args.get("format", "docx")),
                    title=str(args.get("title", "H.I.N.A Document")),
                    content=str(args.get("content", "")),
                    rows=args.get("rows") if isinstance(args.get("rows"), list) else None,
                )
                return f"Created {info['format'].upper()} document ({info['bytes']} bytes) -> {info['url']}", {"_kind": "doc", **info}
            except Exception as exc:
                return f"Document creation error: {exc}", None

        if t == "fetch_url":
            if not allow_web:
                return "Web fetching is disabled by company policy.", None
            from hina_plugins import run_plugin_action
            _, out = run_plugin_action("fetch_url", query=str(args.get("url", args.get("query", ""))), web_lookup_fn=web_lookup_fn)
            return out, None

        if t == "plugin_action":
            from hina_plugins import run_plugin_action
            pname = str(args.get("plugin", "")).strip().lower()
            if pname in ("web_search", "fetch_url", "fetch") and not allow_web:
                return "Web plugins are disabled by company policy.", None
            sec = (plugin_secrets or {}).get(pname, "")
            _, out = run_plugin_action(
                pname,
                query=str(args.get("query", "")),
                action=str(args.get("action", "query")),
                secret=sec,
                web_lookup_fn=web_lookup_fn,
            )
            return out, None

        if t == "calc":
            return _safe_calc(str(args.get("expression", args.get("expr", "")))), None

        if t == "datetime":
            return datetime.now().strftime("%Y-%m-%d %H:%M:%S"), None

        if t == "pc_stats":
            parts: List[str] = []
            for drv in ("C:\\", "D:\\"):
                if os.path.exists(drv):
                    du = shutil.disk_usage(drv)
                    parts.append(f"Drive {drv[0]} free: {du.free / (1024 ** 3):.1f} GB")
            st = self.status()
            if st.get("cuda"):
                parts.append(f"GPU: {st.get('gpu_name')} ({st.get('vram_free_mb')}/{st.get('vram_total_mb')} MiB free)")
            return "; ".join(parts) or "Telemetry unavailable.", None

        if t == "web_search":
            if not allow_web or not web_lookup_fn:
                return "Live web search is disabled by company policy.", None
            res = web_lookup_fn(str(args.get("query", "")))
            return res or "No instant web result found.", None

        if t == "browser_action":
            if not allow_web and not allow_pc_control:
                return "Browser tool is disabled by policy.", None
            if browser_ctrl is None:
                from hina_browser import HinaBrowserController
                browser_ctrl = HinaBrowserController(generated_dir=self.generated_dir, allow_local_urls=bool(allow_shell and allow_pc_control))
            return browser_ctrl.run_action(
                action=str(args.get("action", "goto")),
                url=str(args.get("url", "")),
                selector=str(args.get("selector", "")),
                text=str(args.get("text", "")),
                script=str(args.get("script", "")),
                press_enter=bool(args.get("press_enter", False)),
                allow_eval=bool(allow_shell and allow_pc_control),
            )

        if t == "mcp_call":
            if mcp_registry is None:
                from hina_mcp import HinaMcpRegistry
                mcp_registry = HinaMcpRegistry(allow_stdio=bool(allow_shell and allow_pc_control), allow_local_urls=bool(allow_shell and allow_pc_control))
            return mcp_registry.call_tool(
                server_id=str(args.get("server", "")).strip().lower(),
                tool_name=str(args.get("tool", "")).strip(),
                arguments=args.get("args") if isinstance(args.get("args"), dict) else {},
            ), None

        if t == "cron_schedule":
            if scheduler is None:
                from hina_scheduler import HinaCronScheduler
                scheduler = HinaCronScheduler()
            act = str(args.get("action", "list")).strip().lower()
            if act == "add":
                ok, rec = scheduler.add_job(
                    name=str(args.get("name", "")),
                    schedule=str(args.get("schedule", "")),
                    prompt=str(args.get("prompt", "")),
                    owner_id=owner_id,
                )
                return json.dumps(rec, ensure_ascii=False), None
            if act == "toggle":
                ok, rec = scheduler.toggle_job(str(args.get("job_id", "")), owner_id=owner_id)
                return (json.dumps(rec, ensure_ascii=False) if ok else "Job not found"), None
            if act == "delete":
                ok = scheduler.delete_job(str(args.get("job_id", "")), owner_id=owner_id)
                return ("Deleted cron job." if ok else "Job not found."), None
            return json.dumps(scheduler.list_jobs(owner_id=owner_id), ensure_ascii=False)[:3000], None

        if t == "memory_manage":
            if hermes_mem is None:
                from hina_hermes import HinaHermesMemory
                hermes_mem = HinaHermesMemory()
            wfile = str(args.get("file", "MEMORY.md"))
            act = str(args.get("action", "read")).strip().lower()
            if act == "read":
                return hermes_mem.read_file(wfile) or "(empty)", None
            return hermes_mem.update_file(wfile, act, str(args.get("content", ""))), None

        if t == "session_search":
            if session_fts is None:
                from hina_hermes import HinaSessionFTS
                session_fts = HinaSessionFTS()
            hits = session_fts.search(str(args.get("query", "")), owner_id=owner_id, limit=int(args.get("limit", 6)))
            return (json.dumps(hits, ensure_ascii=False)[:3000] if hits else "No matching past session turns found."), None

        if t == "skill_manage":
            if skill_store is None:
                from hina_hermes import HinaSkillStore
                skill_store = HinaSkillStore()
            act = str(args.get("action", "list")).strip().lower()
            sname = str(args.get("name", "")).strip()
            if act == "list":
                return json.dumps(skill_store.list_skills(), ensure_ascii=False)[:3000], None
            if act == "read":
                body = skill_store.read_skill(sname)
                return (body[:3500] if body else f"Skill '{sname}' not found."), None
            if act in ("create", "edit"):
                rec = skill_store.save_skill(sname, str(args.get("content", "")), description=str(args.get("description", "")))
                return json.dumps(rec, ensure_ascii=False), None
            if act == "delete":
                return ("Deleted skill." if skill_store.delete_skill(sname) else "Skill not found."), None
            if act == "curate":
                return json.dumps(skill_store.run_curator(), ensure_ascii=False), None
            return f"Unknown skill_manage action: {act}", None

        if t == "todo_manage":
            if todo_board is None:
                from hina_hermes import HinaTodoBoard
                todo_board = HinaTodoBoard()
            board = todo_board.manage(
                action=str(args.get("action", "list")),
                owner_id=owner_id,
                items=args.get("items") if isinstance(args.get("items"), list) else None,
                index=args.get("index"),
            )
            return json.dumps(board, ensure_ascii=False), {"_kind": "todo", "items": board}

        if t == "clarify":
            q_txt = str(args.get("question", "")).strip()
            opts = [str(o).strip() for o in (args.get("options") or []) if str(o).strip()][:5]
            return f"Waiting for user clarification: {q_txt}", {"_kind": "clarify", "question": q_txt, "options": opts}

        if t == "canvas_preview":
            title_c = str(args.get("title", "H.I.N.A Live Canvas")).strip()
            lang_c = str(args.get("language", "html")).strip().lower()
            code_c = str(args.get("code", "")).strip()
            return f"Rendered live Canvas preview '{title_c}' ({len(code_c)} chars).", {"_kind": "canvas", "title": title_c, "language": lang_c, "code": code_c}

        if t == "vision_analyze":
            img_p = str(args.get("image_path", "")).strip()
            if img_p and allow_shell:
                resolved, err = self._resolve_workspace_path(img_p, workspace_root)
                if err or not resolved or not os.path.isfile(resolved):
                    return err or f"Image not found: {img_p}", None
                img_p = resolved
            elif img_p and not os.path.isfile(img_p):
                gen_cand = os.path.join(self.generated_dir, os.path.basename(img_p))
                img_p = gen_cand if os.path.isfile(gen_cand) else ""
            if not img_p or not os.path.isfile(img_p):
                return "Specify an existing image_path in workspace or generated_images/.", None
            try:
                from PIL import Image
                with Image.open(img_p) as im:
                    info = {"file": os.path.basename(img_p), "format": im.format, "size": [im.width, im.height], "mode": im.mode}
                return json.dumps(info), None
            except Exception as exc:
                return f"Could not inspect image: {exc}", None

        if t == "delegate":
            if not allow_delegate:
                return "Nested delegate disabled.", None
            tasks = args.get("tasks") if isinstance(args.get("tasks"), list) else []
            tasks = [tk for tk in tasks[:4] if isinstance(tk, dict) and str(tk.get("prompt", "")).strip()]
            if not tasks:
                return "Provide tasks list: [{'role': '...', 'prompt': '...'}].", None
            from concurrent.futures import ThreadPoolExecutor
            def _run_sub(sub_tk: Dict[str, Any]) -> Dict[str, Any]:
                role_s = str(sub_tk.get("role", "Subagent")).strip()
                pr_s = str(sub_tk.get("prompt", "")).strip()
                sub_res = self.run_task(
                    prompt=pr_s,
                    system_persona=f"Focused Subagent Role: {role_s}. Solve strictly your assigned slice concisely.",
                    allow_shell=allow_shell,
                    allow_web=allow_web,
                    web_lookup_fn=web_lookup_fn,
                    workspace_root=workspace_root,
                    allow_pc_control=False,
                    max_steps=5,
                    plugin_secrets=plugin_secrets,
                    llm_generate_fn=llm_generate_fn,
                    mcp_registry=mcp_registry,
                    scheduler=scheduler,
                    browser_ctrl=browser_ctrl,
                    owner_id=owner_id,
                    hermes_mem=hermes_mem,
                    session_fts=session_fts,
                    skill_store=skill_store,
                    allow_delegate=False,
                )
                return {"role": role_s, "reply": str(sub_res.get("reply", ""))[:1200], "steps": len(sub_res.get("steps_log", []))}
            with ThreadPoolExecutor(max_workers=min(4, len(tasks))) as pool:
                sub_outs = list(pool.map(_run_sub, tasks))
            return json.dumps(sub_outs, ensure_ascii=False)[:3500], None

        if not allow_shell:
            return f"Tool '{t}' requires local Workspace permission (disabled in remote Safe Mode).", None

        eff_cwd = os.path.abspath(workspace_root) if workspace_root else BASE_DIR

        if t == "list_dir":
            target, err = self._resolve_workspace_path(str(args.get("path", ".")), workspace_root)
            if err or target is None:
                return err or "Invalid path", None
            if not os.path.isdir(target):
                return f"Directory not found: {target}", None
            entries = []
            for name in sorted(os.listdir(target))[:120]:
                if name in ("__pycache__", ".git", "node_modules", "hf_cache", ".venv"):
                    continue
                full = os.path.join(target, name)
                entries.append(f"{name}/" if os.path.isdir(full) else name)
            return json.dumps(entries), None

        if t == "search_files":
            pattern = str(args.get("pattern", "")).strip()
            if not pattern:
                return "Error: missing search pattern.", None
            target, err = self._resolve_workspace_path(str(args.get("path", ".")), workspace_root)
            if err or target is None or not os.path.isdir(target):
                return err or f"Directory not found: {target}", None
            try:
                rx = re.compile(pattern, re.IGNORECASE)
            except re.error:
                rx = re.compile(re.escape(pattern), re.IGNORECASE)
            hits: List[str] = []
            scanned = 0
            for root_dir, dirs, files in os.walk(target):
                dirs[:] = [d for d in dirs if d not in ("__pycache__", ".git", "node_modules", "hf_cache", ".venv", "generated_images")]
                for fname in files:
                    if scanned >= 250 or len(hits) >= 40:
                        break
                    if not fname.endswith((".py", ".js", ".ts", ".html", ".css", ".json", ".jsonl", ".md", ".txt", ".yml", ".yaml", ".ps1", ".bat")):
                        continue
                    scanned += 1
                    fpath = os.path.join(root_dir, fname)
                    try:
                        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                            for lno, line in enumerate(f, 1):
                                if rx.search(line):
                                    relp = os.path.relpath(fpath, eff_cwd)
                                    hits.append(f"{relp}:{lno}: {line.strip()[:120]}")
                                    if len(hits) >= 40:
                                        break
                    except Exception:
                        pass
            return "\n".join(hits) if hits else f"No matches for '{pattern}'.", None

        if t == "read_file":
            target, err = self._resolve_workspace_path(str(args.get("path", "")), workspace_root)
            if err or target is None:
                return err or "Invalid path", None
            if not os.path.isfile(target):
                return f"File not found: {target}", None
            start_l = max(1, int(args.get("start_line", 1)))
            end_l = max(start_l, min(start_l + 249, int(args.get("end_line", start_l + 199))))
            with open(target, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            selected = [f"{i}: {ln.rstrip()}" for i, ln in enumerate(lines[start_l - 1 : end_l], start_l)]
            return ("\n".join(selected))[:8000] or "(empty file)", None

        if t == "write_file":
            target, err = self._resolve_workspace_path(str(args.get("path", "")), workspace_root)
            if err or target is None:
                return err or "Invalid path", None
            content = str(args.get("content", ""))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "w", encoding="utf-8") as f:
                f.write(content)
            return f"Wrote {len(content)} chars to {os.path.relpath(target, eff_cwd)}.", None

        if t == "edit_file":
            target, err = self._resolve_workspace_path(str(args.get("path", "")), workspace_root)
            if err or target is None:
                return err or "Invalid path", None
            if not os.path.isfile(target):
                return f"File not found: {target}", None
            find_txt = str(args.get("target", ""))
            rep_txt = str(args.get("replacement", ""))
            if not find_txt:
                return "Error: 'target' cannot be empty in edit_file.", None
            with open(target, "r", encoding="utf-8") as f:
                body = f.read()
            if find_txt not in body:
                return f"Target text not found in {os.path.relpath(target, eff_cwd)}.", None
            updated = body.replace(find_txt, rep_txt, 1)
            with open(target, "w", encoding="utf-8") as f:
                f.write(updated)
            return f"Edited {os.path.relpath(target, eff_cwd)} cleanly.", None

        if t == "run_python":
            code = str(args.get("code", ""))
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=eff_cwd,
                capture_output=True,
                text=True,
                timeout=25,
            )
            out = (proc.stdout or "") + (f"\nSTDERR:\n{proc.stderr}" if proc.stderr else "")
            return (out.strip() or f"Exited with code {proc.returncode}")[:4000], None

        if t == "run_command":
            cmd = str(args.get("command", args.get("cmd", ""))).strip()
            from hina_hermes import check_command_safety
            ok_cmd, guard_msg = check_command_safety(cmd)
            if not ok_cmd:
                return guard_msg, None
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", cmd],
                cwd=eff_cwd,
                capture_output=True,
                text=True,
                timeout=30,
            )
            out = (proc.stdout or "") + (f"\nSTDERR:\n{proc.stderr}" if proc.stderr else "")
            return f"[rc={proc.returncode}] {(out.strip() or '(no output)')[:4000]}", None

        if t == "process_manage":
            if process_mgr is None:
                from hina_hermes import HinaProcessManager
                process_mgr = HinaProcessManager()
            act = str(args.get("action", "list")).strip().lower()
            pid = str(args.get("pid", "")).strip()
            if act == "start":
                ok_p, res_p = process_mgr.start(str(args.get("command", "")), cwd=eff_cwd)
                return (f"Started background process id: {res_p}" if ok_p else res_p), None
            if act == "status":
                return json.dumps(process_mgr.status(pid), ensure_ascii=False), None
            if act == "kill":
                return ("Killed process." if process_mgr.kill(pid) else "Process not found."), None
            return json.dumps(process_mgr.list_all(), ensure_ascii=False)[:3000], None

        if t in ("launch_app", "desktop_gui"):
            if not allow_pc_control:
                return f"Tool '{t}' requires 'PC App & GUI Control' enabled in the local Desktop App.", None

        if t == "launch_app":
            target_app = str(args.get("target", args.get("app", ""))).strip()
            low_app = target_app.lower()
            app_path = str(args.get("path", "")).strip()
            code_bin = shutil.which("code") or shutil.which("code.cmd") or "code"
            edge_bin = shutil.which("msedge") or r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
            chrome_bin = shutil.which("chrome") or r"C:\Program Files\Google\Chrome\Application\chrome.exe"
            app_map = {
                "notepad": ["notepad.exe"],
                "calc": ["calc.exe"],
                "calculator": ["calc.exe"],
                "paint": ["mspaint.exe"],
                "explorer": ["explorer.exe"],
                "cmd": ["cmd.exe"],
                "powershell": ["powershell.exe"],
                "terminal": [shutil.which("wt") or "powershell.exe"],
                "wt": [shutil.which("wt") or "powershell.exe"],
                "taskmgr": ["taskmgr.exe"],
                "task manager": ["taskmgr.exe"],
                "edge": [edge_bin],
                "msedge": [edge_bin],
                "chrome": [chrome_bin],
                "code": [code_bin],
                "vscode": [code_bin],
                "vs code": [code_bin],
            }
            if low_app in app_map:
                cmd_args = list(app_map[low_app])
                if low_app in ("code", "vscode", "vs code", "explorer"):
                    open_target = app_path or workspace_root or ""
                    if open_target:
                        resolved_target, err = self._resolve_workspace_path(open_target, workspace_root)
                        if resolved_target and not err:
                            cmd_args.append(resolved_target)
                subprocess.Popen(cmd_args)
                return f"Launched application: {' '.join(cmd_args)}", None
            if target_app.startswith(("http://", "https://")):
                os.startfile(target_app)  # type: ignore[attr-defined]
                return f"Opened URL: {target_app}", None
            return f"Allowed apps: {', '.join(sorted(app_map))} or http(s):// URL.", None

        if t == "desktop_gui":
            try:
                import pyautogui  # type: ignore
                pyautogui.FAILSAFE = True
                pyautogui.PAUSE = 0.08
            except Exception as exc:
                return f"PyAutoGUI unavailable: {exc}", None

            act = str(args.get("action", "screen_info")).strip().lower()
            if act == "screen_info":
                sz = pyautogui.size()
                pos = pyautogui.position()
                win_title = ""
                try:
                    aw = pyautogui.getActiveWindow()
                    win_title = str(aw.title) if aw else ""
                except Exception:
                    pass
                return json.dumps({"screen": [sz.width, sz.height], "mouse": [pos.x, pos.y], "active_window": win_title}), None

            if act == "screenshot":
                os.makedirs(self.generated_dir, exist_ok=True)
                fname = f"desktop_{int(time.time())}_{uuid.uuid4().hex[:6]}.png"
                fpath = os.path.join(self.generated_dir, fname)
                shot = pyautogui.screenshot()
                shot.save(fpath)
                info = {
                    "filename": fname,
                    "path": fpath,
                    "url": f"/generated/{fname}",
                    "prompt": "Desktop screenshot",
                    "width": shot.width,
                    "height": shot.height,
                    "steps": 0,
                    "elapsed_sec": 0.0,
                    "model": "desktop_screenshot",
                }
                return f"Captured desktop screenshot ({shot.width}x{shot.height}) -> {info['url']}", info

            if act == "move":
                pyautogui.moveTo(int(args["x"]), int(args["y"]))
                return f"Moved mouse to ({args['x']}, {args['y']}).", None
            if act == "click":
                pyautogui.click(int(args["x"]), int(args["y"]))
                return f"Clicked at ({args['x']}, {args['y']}).", None
            if act == "double_click":
                pyautogui.doubleClick(int(args["x"]), int(args["y"]))
                return f"Double-clicked at ({args['x']}, {args['y']}).", None
            if act == "right_click":
                pyautogui.rightClick(int(args["x"]), int(args["y"]))
                return f"Right-clicked at ({args['x']}, {args['y']}).", None
            if act == "type_text":
                txt = str(args.get("text", ""))
                pyautogui.write(txt, interval=0.02)
                if bool(args.get("press_enter", False)):
                    pyautogui.press("enter")
                return f"Typed {len(txt)} characters.", None
            if act == "hotkey":
                keys = args.get("keys", [])
                if isinstance(keys, str):
                    keys = [k.strip() for k in keys.split("+") if k.strip()]
                pyautogui.hotkey(*[str(k) for k in keys])
                return f"Pressed hotkey: {'+'.join(str(k) for k in keys)}.", None
            if act == "scroll":
                clicks = int(args.get("clicks", 3))
                pyautogui.scroll(clicks)
                return f"Scrolled {clicks} clicks.", None
            return f"Unknown desktop_gui action: {act}", None

        return f"Unknown tool: {tool_name}", None

    def run_task(
        self,
        prompt: str,
        history: Optional[List[Dict[str, str]]] = None,
        company_name: str = "DynamicalStudios Pvt Ltd",
        assistant_name: str = "H.I.N.A",
        system_persona: str = "",
        company_rules: Optional[List[str]] = None,
        preferences: Optional[Dict[str, Any]] = None,
        evolved_rules: Optional[List[str]] = None,
        allow_shell: bool = False,
        allow_web: bool = True,
        web_lookup_fn: Optional[Callable[[str], Optional[str]]] = None,
        max_new_tokens: int = 900,
        workspace_root: Optional[str] = None,
        allow_pc_control: bool = False,
        max_steps: int = 10,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        plugin_secrets: Optional[Dict[str, str]] = None,
        llm_generate_fn: Optional[Callable[[List[Dict[str, str]], float, int], Tuple[str, int]]] = None,
        backend_label: Optional[str] = None,
        mcp_registry: Optional[Any] = None,
        scheduler: Optional[Any] = None,
        browser_ctrl: Optional[Any] = None,
        owner_id: str = "local",
        hermes_mem: Optional[Any] = None,
        session_fts: Optional[Any] = None,
        skill_store: Optional[Any] = None,
        todo_board: Optional[Any] = None,
        process_mgr: Optional[Any] = None,
        enable_hermes_memory: bool = True,
        allow_delegate: bool = True,
    ) -> Dict[str, Any]:
        """Handle complex coding, image generation, and multi-step workspace/PC tasks."""
        images: List[Dict[str, Any]] = []
        docs: List[Dict[str, Any]] = []
        tool_trace: List[str] = []
        steps_log: List[Dict[str, Any]] = []
        todo_items_out: List[Dict[str, Any]] = []
        canvas_out: Optional[Dict[str, Any]] = None
        clarify_out: Optional[Dict[str, Any]] = None

        # Fast-path explicit image generation requests directly to RTX 3060 Stable Diffusion
        img_req = _looks_like_image_request(prompt)
        if img_req and PRO_IMAGE_READY:
            info = self.generate_image(prompt=img_req)
            images.append(info)
            tool_trace.append(f"generate_image({img_req[:60]}) -> {info['url']}")
            steps_log.append({"step": 1, "tool": "generate_image", "args": {"prompt": img_req}, "result": info["url"]})
            return {
                "backend": f"hina_pro_diffusion:{self.image_model_id}",
                "reply": f"Generated your image for \"{img_req}\" in {info['elapsed_sec']}s -> {info['url']}",
                "images": images,
                "tool_trace": tool_trace,
                "steps_log": steps_log,
                "tokens_generated": 0,
            }

        needs_tools = self._is_work_or_tool_prompt(prompt) or bool(llm_generate_fn and (allow_shell or allow_pc_control or workspace_root))
        mcp_desc = mcp_registry.describe_for_prompt() if mcp_registry is not None else ""
        hermes_ctx = hermes_mem.build_prompt_context(workspace_root) if (enable_hermes_memory and hermes_mem is not None) else ""
        skills_sum = ", ".join(s["name"] for s in (skill_store.list_skills()[:8] if skill_store is not None else []))
        sys_msg = self._build_system_prompt(
            company_name=company_name,
            assistant_name=assistant_name,
            system_persona=system_persona,
            company_rules=company_rules or [],
            preferences=preferences or {},
            evolved_rules=evolved_rules or [],
            allow_shell=allow_shell,
            allow_web=allow_web,
            allow_pc_control=allow_pc_control,
            workspace_root=workspace_root,
            needs_tools=needs_tools,
            mcp_summary=mcp_desc,
            hermes_context=hermes_ctx,
            skills_summary=skills_sum,
        )
        msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_msg}]
        recent_assistant: List[str] = []
        clean_prompt_low = re.sub(r"[^a-z0-9]+", " ", prompt.lower()).strip()
        if history:
            for m in history[-8:]:
                role = "assistant" if m.get("role") in ("assistant", "hina") else "user"
                txt = str(m.get("content", m.get("text", ""))).strip()
                if not txt:
                    continue
                if role == "assistant":
                    recent_assistant.append(txt)
                # Prevent 1.5B in-context copying loops when short greetings/prompts repeat verbatim
                if not needs_tools and role == "user":
                    prev_low = re.sub(r"[^a-z0-9]+", " ", txt.lower()).strip()
                    if prev_low == clean_prompt_low and len(prev_low.split()) <= 3:
                        continue
                if not needs_tools and msgs[-1]["role"] == role:
                    continue
                msgs.append({"role": role, "content": txt})
            if not needs_tools and len(msgs) > 7:
                msgs = [msgs[0]] + msgs[-4:]
                if msgs[-1]["role"] == "user":
                    msgs.pop()
        if not needs_tools and recent_assistant and len(clean_prompt_low.split()) <= 4:
            msgs.append({"role": "user", "content": f"{prompt} (respond freshly without repeating your previous greetings)"})
        else:
            msgs.append({"role": "user", "content": prompt})

        def _is_too_similar(cand: str, prev_list: List[str]) -> bool:
            c_low = " ".join((cand or "").lower().split())
            if not c_low:
                return True
            c_head = c_low.split()[:5]
            for pr in prev_list[-6:]:
                p_low = " ".join((pr or "").lower().split())
                if not p_low:
                    continue
                p_words = p_low.split()
                if c_low == p_low or (len(c_head) >= 2 and c_head[:2] == p_words[:2]):
                    return True
                if SequenceMatcher(None, c_low, p_low).ratio() >= 0.58:
                    return True
            return False

        total_gen_tokens = 0
        final_reply = ""
        n_steps_limit = max(1, min(14, int(max_steps))) if needs_tools else 1
        chat_temp = 0.25 if needs_tools else 0.78
        gen_max = max_new_tokens if needs_tools else min(130, max_new_tokens)
        for step_idx in range(1, n_steps_limit + 1):
            if llm_generate_fn is not None:
                reply_txt, n_toks = llm_generate_fn(msgs, chat_temp, gen_max)
            else:
                reply_txt, n_toks = self._chat_generate(
                    msgs,
                    max_new_tokens=gen_max,
                    temperature=chat_temp,
                    repetition_penalty=1.18 if not needs_tools else 1.1,
                    no_repeat_ngram_size=3 if not needs_tools else 0,
                    top_k=45 if not needs_tools else 0,
                )
            total_gen_tokens += n_toks
            if llm_generate_fn is None and not needs_tools and _is_too_similar(reply_txt, recent_assistant):
                avoid_sample = "; ".join(r[:60] for r in recent_assistant[-3:])
                retry_msgs = [msgs[0], {"role": "user", "content": f"{prompt}\n(Important: Do NOT repeat these earlier replies: {avoid_sample}. Say something genuinely new and natural.)"}]
                reply_txt, n_toks2 = self._chat_generate(
                    retry_msgs,
                    max_new_tokens=gen_max,
                    temperature=0.92,
                    repetition_penalty=1.22,
                    no_repeat_ngram_size=3,
                    top_k=60,
                )
                total_gen_tokens += n_toks2
            tc = self._parse_tool_call(reply_txt) if needs_tools else None
            if tc is None:
                final_reply = reply_txt
                break

            t_name = str(tc.get("tool", ""))
            t_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
            obs, extra_info = self._run_tool(
                t_name,
                t_args,
                allow_shell=allow_shell,
                allow_web=allow_web,
                web_lookup_fn=web_lookup_fn,
                workspace_root=workspace_root,
                allow_pc_control=allow_pc_control,
                plugin_secrets=plugin_secrets,
                mcp_registry=mcp_registry,
                scheduler=scheduler,
                browser_ctrl=browser_ctrl,
                owner_id=owner_id,
                hermes_mem=hermes_mem,
                session_fts=session_fts,
                skill_store=skill_store,
                todo_board=todo_board,
                process_mgr=process_mgr,
                llm_generate_fn=llm_generate_fn,
                allow_delegate=allow_delegate,
            )
            if extra_info is not None:
                ek = extra_info.get("_kind")
                if ek == "doc":
                    docs.append({k: v for k, v in extra_info.items() if k != "_kind"})
                elif ek == "todo":
                    todo_items_out = list(extra_info.get("items") or [])
                elif ek == "canvas":
                    canvas_out = {k: v for k, v in extra_info.items() if k != "_kind"}
                elif ek == "clarify":
                    clarify_out = {k: v for k, v in extra_info.items() if k != "_kind"}
                else:
                    images.append(extra_info)
            tool_trace.append(f"{t_name} -> {obs[:120]}")
            step_rec = {"step": step_idx, "tool": t_name, "args": t_args, "result": obs[:500]}
            steps_log.append(step_rec)
            if progress_cb is not None:
                try:
                    progress_cb(step_rec)
                except Exception:
                    pass
            if clarify_out is not None:
                final_reply = clarify_out["question"]
                break
            msgs.append({"role": "assistant", "content": reply_txt})
            msgs.append({"role": "user", "content": f"<TOOL_RESULT tool=\"{t_name}\">{obs}</TOOL_RESULT>\nContinue completing the task, or provide the concise final answer if done."})
        else:
            final_reply = final_reply or "Task steps completed."

        return {
            "backend": backend_label or f"hina_pro_coder:{self.coder_model_id} ({self._llm_quant})",
            "reply": final_reply,
            "images": images,
            "docs": docs,
            "tool_trace": tool_trace,
            "steps_log": steps_log,
            "todo_items": todo_items_out,
            "canvas": canvas_out,
            "clarification": clarify_out,
            "tokens_generated": total_gen_tokens,
        }

    def train_lora(
        self,
        samples: List[str],
        epochs: int = 2,
        lr: float = 2e-4,
        max_length: int = 384,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Fine-tune H.I.N.A's Pro Coding LLM on custom DynamicalStudios Q&A/code data using QLoRA."""
        if not PRO_LLM_READY or not PRO_DEPS.get("peft", False):
            raise RuntimeError("QLoRA training requires torch, transformers, peft, accelerate, and bitsandbytes.")
        if not samples:
            return {"trained_samples": 0, "loss": 0.0, "lora_dir": self.lora_dir}

        with self._lock:
            self._release_gpu(keep="none")
            from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
            from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

            cuda_ok = bool(TORCH_AVAILABLE and torch.cuda.is_available())
            tokenizer = _from_pretrained_cached(AutoTokenizer.from_pretrained, self.coder_model_id)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            kwargs: Dict[str, Any] = {"low_cpu_mem_usage": True}
            if cuda_ok and PRO_DEPS.get("bitsandbytes", False):
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
                kwargs["device_map"] = {"": 0}
            elif cuda_ok:
                kwargs["torch_dtype"] = torch.float16
                kwargs["device_map"] = {"": 0}

            if hasattr(PreTrainedModel, "set_use_kernels"):
                kwargs["use_kernels"] = False

            base = _from_pretrained_cached(AutoModelForCausalLM.from_pretrained, self.coder_model_id, **kwargs)
            if cuda_ok and PRO_DEPS.get("bitsandbytes", False):
                base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)

            adapter_cfg = os.path.join(self.lora_dir, "adapter_config.json")
            if os.path.exists(adapter_cfg):
                model = PeftModel.from_pretrained(base, self.lora_dir, is_trainable=True)
            else:
                lcfg = LoraConfig(
                    r=16,
                    lora_alpha=32,
                    lora_dropout=0.05,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                )
                model = get_peft_model(base, lcfg)

            model.train()
            formatted: List[Tuple[torch.Tensor, int]] = []
            for raw in samples:
                if "<HINA>" in raw:
                    u_part, a_part = raw.split("<HINA>", 1)
                    u_clean = u_part.replace("<USER>", "").strip()
                    a_clean = a_part.strip()
                else:
                    u_clean = "Chat naturally as H.I.N.A."
                    a_clean = raw.strip()
                sys_tr = system_prompt or "You are H.I.N.A, a witty, warm, playfully teasing female companion. Reply naturally in 1-2 sentences."
                if hasattr(tokenizer, "apply_chat_template"):
                    pref_txt = tokenizer.apply_chat_template(
                        [{"role": "system", "content": sys_tr}, {"role": "user", "content": u_clean}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    txt = tokenizer.apply_chat_template(
                        [{"role": "system", "content": sys_tr}, {"role": "user", "content": u_clean}, {"role": "assistant", "content": a_clean}],
                        tokenize=False,
                    )
                else:
                    pref_txt = f"USER: {u_clean}\nASSISTANT:"
                    txt = f"{pref_txt} {a_clean}"
                pref_ids = tokenizer(pref_txt, truncation=True, max_length=max_length, return_tensors="pt")["input_ids"][0]
                ids = tokenizer(txt, truncation=True, max_length=max_length, return_tensors="pt")["input_ids"][0]
                if ids.numel() > pref_ids.numel() + 1:
                    formatted.append((ids, int(pref_ids.numel())))

            if not formatted:
                return {"trained_samples": 0, "loss": 0.0, "lora_dir": self.lora_dir}

            dev = next(model.parameters()).device
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=min(lr, 8e-5), weight_decay=0.01)
            last_loss = 0.0
            for _ep in range(max(1, epochs)):
                ep_total = 0.0
                for ids, pref_len in formatted:
                    inp = ids.unsqueeze(0).to(dev)
                    lbl = inp.clone()
                    lbl[:, :pref_len] = -100
                    out = model(input_ids=inp, labels=lbl)
                    loss = out.loss
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    ep_total += float(loss.detach().cpu().item())
                last_loss = ep_total / max(1, len(formatted))

            os.makedirs(self.lora_dir, exist_ok=True)
            model.save_pretrained(self.lora_dir)
            del model, base, opt
            self._release_gpu(keep="none")
            return {
                "trained_samples": len(formatted),
                "loss": round(last_loss, 4),
                "lora_dir": self.lora_dir,
            }
