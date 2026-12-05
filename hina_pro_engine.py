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
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_HF_CACHE = os.path.join(os.path.dirname(BASE_DIR), "hf_cache")
os.environ.setdefault("HF_HOME", DEFAULT_HF_CACHE)
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

GENERATED_DIR = os.path.join(BASE_DIR, "generated_images")
CODER_LORA_DIR = os.path.join(BASE_DIR, "models", "hina_coder_lora")

DEFAULT_CODER_MODEL = os.environ.get("HINA_CODER_MODEL", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
DEFAULT_IMAGE_MODEL = os.environ.get("HINA_IMAGE_MODEL", "stable-diffusion-v1-5/stable-diffusion-v1-5")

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
    low = raw.lower()
    if low.startswith("/imagine "):
        return raw[9:].strip()
    if low.startswith("/image "):
        return raw[7:].strip()

    patterns = [
        r"^(?:please\s+)?(?:can you\s+)?(?:generate|create|make|draw|paint|render|design)\s+(?:me\s+)?(?:an?\s+)?(?:image|picture|pic|photo|artwork|illustration|portrait|logo|wallpaper|poster)\s+(?:of|showing|for|with|about)?\s*(.+)$",
        r"^(?:imagine|draw)\s+(.+)$",
    ]
    for pat in patterns:
        m = re.match(pat, raw, flags=re.IGNORECASE)
        if m and len(m.group(1).strip()) >= 3:
            # Avoid stealing coding requests like "create a picture gallery html page"
            if any(code_kw in low for code_kw in ("html", "css", "python", "script", "code", "react", "api", "function", "sql")):
                return None
            return m.group(1).strip()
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
            "lora_loaded": os.path.exists(os.path.join(self.lora_dir, "adapter_config.json")),
            "hf_cache": os.environ.get("HF_HOME", DEFAULT_HF_CACHE),
        }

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
                "repetition_penalty": 1.07,
            }
            if temperature > 0.02:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = 0.92
            else:
                gen_kwargs["do_sample"] = False

            with torch.inference_mode():
                out_ids = self._llm.generate(**inputs, **gen_kwargs)

            new_ids = out_ids[0][in_len:]
            text = self._tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            return text, int(new_ids.shape[0])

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
    ) -> str:
        rules_block = "\n".join(f"- {r}" for r in (company_rules + evolved_rules)[-12:]) or "- Be direct, accurate, and practical."
        tools_list = [
            'generate_image(prompt): Generate a high-quality picture locally on GPU and return its image URL.',
            'calc(expression): Evaluate mathematical calculations accurately.',
            'datetime(): Check current local date and time.',
        ]
        if allow_web:
            tools_list.append('web_search(query): Fetch live factual summary from the web.')
        if allow_shell:
            tools_list.extend([
                'list_dir(path): List files in a folder.',
                'read_file(path): Read a text or code file.',
                'write_file(path, content): Create or update a file.',
                'run_python(code): Execute a Python snippet locally and capture stdout/stderr.',
            ])
        tools_doc = "\n".join(f"  * {t}" for t in tools_list)

        addr = preferences.get("address_user_as", "there")
        addr_note = f"Address the user as '{addr}' when natural." if addr and addr != "there" else ""
        return (
            f"You are {assistant_name}, an intelligent female AI software engineer, creator, and assistant built by {company_name}.\n"
            f"{system_persona}\n"
            f"Tone preference: {preferences.get('tone', 'warm_witty')}. Verbosity: {preferences.get('verbosity', 'balanced')}. {addr_note}\n\n"
            f"Company & User Rules (ALWAYS obey strictly):\n{rules_block}\n\n"
            f"When writing complex code, write clean, complete, production-ready code with clear explanations and no placeholders.\n"
            f"Available Tools (call ONLY when needed by outputting a single block `<TOOL_CALL>{{\"tool\": \"name\", \"args\": {{...}}}}</TOOL_CALL>` and nothing else):\n"
            f"{tools_doc}\n"
            f"Otherwise, respond directly to the user cleanly."
        )

    @staticmethod
    def _parse_tool_call(text: str) -> Optional[Dict[str, Any]]:
        m = re.search(r"<TOOL_CALL>\s*(\{.*?\})\s*</TOOL_CALL>", text, flags=re.DOTALL)
        if not m:
            return None
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
                return obj
        except Exception:
            return None
        return None

    def _run_tool(
        self,
        tool_name: str,
        args: Dict[str, Any],
        allow_shell: bool,
        allow_web: bool,
        web_lookup_fn: Optional[Callable[[str], Optional[str]]],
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
            return f"Image generated successfully at {info['url']} ({info['elapsed_sec']}s).", info

        if t == "calc":
            return _safe_calc(str(args.get("expression", args.get("expr", "")))), None

        if t == "datetime":
            return datetime.now().strftime("%Y-%m-%d %H:%M:%S"), None

        if t == "web_search":
            if not allow_web or not web_lookup_fn:
                return "Live web search is disabled by company policy.", None
            res = web_lookup_fn(str(args.get("query", "")))
            return res or "No instant web result found.", None

        if not allow_shell:
            return f"Tool '{t}' requires local shell permission (--allow-shell); disabled in Safe Mode.", None

        if t == "list_dir":
            target = os.path.abspath(str(args.get("path", BASE_DIR)))
            if not os.path.isdir(target):
                return f"Directory not found: {target}", None
            items = sorted(os.listdir(target))[:80]
            return json.dumps(items), None

        if t == "read_file":
            target = os.path.abspath(str(args.get("path", "")))
            if not os.path.isfile(target):
                return f"File not found: {target}", None
            with open(target, "r", encoding="utf-8", errors="replace") as f:
                return f.read(8000), None

        if t == "write_file":
            target = os.path.abspath(str(args.get("path", "")))
            content = str(args.get("content", ""))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "w", encoding="utf-8") as f:
                f.write(content)
            return f"Wrote {len(content)} chars to {target}.", None

        if t == "run_python":
            code = str(args.get("code", ""))
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=BASE_DIR,
                capture_output=True,
                text=True,
                timeout=20,
            )
            out = (proc.stdout or "") + (f"\nSTDERR:\n{proc.stderr}" if proc.stderr else "")
            return (out.strip() or f"Exited with code {proc.returncode}")[:4000], None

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
    ) -> Dict[str, Any]:
        """Handle complex coding, image generation, and multi-step tool tasks."""
        images: List[Dict[str, Any]] = []
        tool_trace: List[str] = []

        # Fast-path explicit image generation requests directly to RTX 3060 Stable Diffusion
        img_req = _looks_like_image_request(prompt)
        if img_req and PRO_IMAGE_READY:
            info = self.generate_image(prompt=img_req)
            images.append(info)
            tool_trace.append(f"generate_image({img_req[:60]}) -> {info['url']}")
            return {
                "backend": f"hina_pro_diffusion:{self.image_model_id}",
                "reply": f"Generated your image for \"{img_req}\" in {info['elapsed_sec']}s -> {info['url']}",
                "images": images,
                "tool_trace": tool_trace,
                "tokens_generated": 0,
            }

        sys_msg = self._build_system_prompt(
            company_name=company_name,
            assistant_name=assistant_name,
            system_persona=system_persona,
            company_rules=company_rules or [],
            preferences=preferences or {},
            evolved_rules=evolved_rules or [],
            allow_shell=allow_shell,
            allow_web=allow_web,
        )
        msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_msg}]
        if history:
            for m in history[-8:]:
                role = "assistant" if m.get("role") in ("assistant", "hina") else "user"
                txt = str(m.get("content", m.get("text", ""))).strip()
                if txt:
                    msgs.append({"role": role, "content": txt})
        msgs.append({"role": "user", "content": prompt})

        total_gen_tokens = 0
        final_reply = ""
        for _step in range(4):
            reply_txt, n_toks = self._chat_generate(msgs, max_new_tokens=max_new_tokens, temperature=0.22)
            total_gen_tokens += n_toks
            tc = self._parse_tool_call(reply_txt)
            if tc is None:
                final_reply = reply_txt
                break

            t_name = str(tc.get("tool", ""))
            t_args = tc.get("args") if isinstance(tc.get("args"), dict) else {}
            obs, img_info = self._run_tool(t_name, t_args, allow_shell=allow_shell, allow_web=allow_web, web_lookup_fn=web_lookup_fn)
            if img_info is not None:
                images.append(img_info)
            tool_trace.append(f"{t_name} -> {obs[:120]}")
            msgs.append({"role": "assistant", "content": reply_txt})
            msgs.append({"role": "user", "content": f"<TOOL_RESULT tool=\"{t_name}\">{obs}</TOOL_RESULT>\nSummarize or continue completing the task for the user."})
        else:
            final_reply = final_reply or "Task completed."

        return {
            "backend": f"hina_pro_coder:{self.coder_model_id} ({self._llm_quant})",
            "reply": final_reply,
            "images": images,
            "tool_trace": tool_trace,
            "tokens_generated": total_gen_tokens,
        }

    def train_lora(
        self,
        samples: List[str],
        epochs: int = 2,
        lr: float = 2e-4,
        max_length: int = 384,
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
            formatted: List[torch.Tensor] = []
            for raw in samples:
                if "<HINA>" in raw:
                    u_part, a_part = raw.split("<HINA>", 1)
                    u_clean = u_part.replace("<USER>", "").strip()
                    a_clean = a_part.strip()
                else:
                    u_clean = "Follow DynamicalStudios knowledge and style."
                    a_clean = raw.strip()
                if hasattr(tokenizer, "apply_chat_template"):
                    txt = tokenizer.apply_chat_template(
                        [
                            {"role": "system", "content": "You are H.I.N.A by DynamicalStudios Pvt Ltd."},
                            {"role": "user", "content": u_clean},
                            {"role": "assistant", "content": a_clean},
                        ],
                        tokenize=False,
                    )
                else:
                    txt = f"USER: {u_clean}\nASSISTANT: {a_clean}"
                ids = tokenizer(txt, truncation=True, max_length=max_length, return_tensors="pt")["input_ids"][0]
                if ids.numel() >= 4:
                    formatted.append(ids)

            if not formatted:
                return {"trained_samples": 0, "loss": 0.0, "lora_dir": self.lora_dir}

            dev = next(model.parameters()).device
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
            last_loss = 0.0
            for _ep in range(max(1, epochs)):
                for ids in formatted:
                    inp = ids.unsqueeze(0).to(dev)
                    out = model(input_ids=inp, labels=inp)
                    loss = out.loss
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    last_loss = float(loss.detach().cpu().item())

            os.makedirs(self.lora_dir, exist_ok=True)
            model.save_pretrained(self.lora_dir)
            del model, base, opt
            self._release_gpu(keep="none")
            return {
                "trained_samples": len(formatted),
                "loss": round(last_loss, 4),
                "lora_dir": self.lora_dir,
            }
