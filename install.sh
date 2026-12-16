#!/usr/bin/env bash
set -euo pipefail
TARGET_DIR="${HOME}/HINA-AI"
if [ ! -d "${TARGET_DIR}" ]; then
  git clone https://github.com/DynamicalStudios-Pvt-Ltd/HINA-AI.git "${TARGET_DIR}"
else
  git -C "${TARGET_DIR}" pull --ff-only
fi
cd "${TARGET_DIR}"
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
.venv/bin/pip install --upgrade pip wheel
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e . --no-build-isolation --no-deps
echo "H.I.N.A. CLI installed! Run: ${TARGET_DIR}/.venv/bin/hina doctor"
