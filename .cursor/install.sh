#!/usr/bin/env bash
# Idempotent environment bootstrap for AI_Vision_API.
# Installs system libraries, creates a Python virtualenv, and installs deps.
set -euo pipefail

cd "$(dirname "$0")/.."

# --- System packages ---
# python3-venv: required to create the virtualenv.
# libgl1 / libglib2.0-0t64: OpenCV (cv2) runtime shared libraries.
NEED_APT=0
dpkg -s python3.12-venv >/dev/null 2>&1 || NEED_APT=1
dpkg -s libgl1 >/dev/null 2>&1 || NEED_APT=1
if [ "$NEED_APT" = "1" ]; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq python3.12-venv libgl1 \
    || sudo apt-get install -y -qq python3-venv libgl1
  # glib runtime: package name differs across Ubuntu releases.
  sudo apt-get install -y -qq libglib2.0-0t64 \
    || sudo apt-get install -y -qq libglib2.0-0 || true
fi

# --- Python virtual environment ---
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

echo "AI_Vision_API environment ready."
