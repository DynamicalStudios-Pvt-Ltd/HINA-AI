"""
Build standalone Windows Desktop executable (`dist/HINA_Desktop_App.exe`)
for H.I.N.A Desktop Agent using PyInstaller.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def make_ico(out_ico: str) -> Optional[str]:
    try:
        from PIL import Image, ImageDraw
        img = Image.new("RGBA", (256, 256), (14, 14, 18, 255))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([16, 16, 240, 240], radius=56, fill=(24, 24, 34, 255), outline=(96, 165, 250, 255), width=8)
        draw.polygon([(128, 46), (186, 128), (128, 210), (70, 128)], outline=(124, 58, 237, 255), fill=(30, 27, 75, 255))
        draw.ellipse([104, 104, 152, 152], fill=(6, 182, 212, 255))
        img.save(out_ico, format="ICO", sizes=[(256, 256), (64, 64), (32, 32), (16, 16)])
        return out_ico
    except Exception:
        return None


def main() -> None:
    os.chdir(BASE_DIR)
    ico_path = os.path.join(BASE_DIR, "assets", "hina_app.ico")
    built_ico = make_ico(ico_path)
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--name",
        "HINA_Desktop_App",
        "--add-data",
        f"hina_studio.html{os.pathsep}.",
        "--add-data",
        f"hina_desktop.html{os.pathsep}.",
        "--add-data",
        f"assets{os.pathsep}assets",
        "--add-data",
        f"{os.path.join('models', 'hina_base_v3.json')}{os.pathsep}models",
        "--hidden-import",
        "hina_agents",
        "--hidden-import",
        "hina_auth",
        "--hidden-import",
        "hina_browser",
        "--hidden-import",
        "hina_docs",
        "--hidden-import",
        "hina_gateways",
        "--hidden-import",
        "hina_hermes",
        "--hidden-import",
        "hina_keys",
        "--hidden-import",
        "hina_mcp",
        "--hidden-import",
        "hina_plugins",
        "--hidden-import",
        "hina_pro_engine",
        "--hidden-import",
        "hina_providers",
        "--hidden-import",
        "hina_scheduler",
        "--hidden-import",
        "hina_tts",
    ]
    if built_ico:
        cmd.extend(["--icon", built_ico])
    for heavy_mod in (
        "torch", "torchvision", "torchaudio", "transformers", "diffusers",
        "bitsandbytes", "peft", "accelerate", "datasets", "huggingface_hub",
        "scipy", "matplotlib", "pandas", "cv2", "triton", "kokoro_onnx", "onnxruntime",
    ):
        cmd.extend(["--exclude-module", heavy_mod])
    cmd.append("hina_desktop_app.py")
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd)
    exe_out = os.path.join(BASE_DIR, "dist", "HINA_Desktop_App.exe")
    print(f"Built standalone Desktop App: {exe_out}")


if __name__ == "__main__":
    main()
