#!/usr/bin/env bash
# CreatorOS Interactive One-Shot Setup Script
# Copyright (c) 2026 Pushp — MIT License
#
# Installs dependencies & downloads AI models ONLY after asking your explicit permission.
# Safe to re-run at any time (skips already-installed tools/venvs/models).

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

ask_yes_no() {
  local prompt="$1"
  local reply=""
  read -r -p "$prompt [y/N]: " reply
  [[ "$reply" =~ ^[Yy]([Ee][Ss])?$ ]]
}

echo ""
echo "=========================================================="
echo "  CreatorOS Local Studio — Interactive Setup"
echo "  Copyright (c) 2026 Pushp (MIT License)"
echo "=========================================================="
echo ""

OS="$(uname -s)"
ARCH="$(uname -m)"
echo "Detected system: $OS ($ARCH)"
if [[ "$OS" != "Darwin" || "$ARCH" != "arm64" ]]; then
  echo "WARNING: CreatorOS MLX image generation is tuned for Apple Silicon macOS (arm64)."
  if ! ask_yes_no "Continue with limited setup anyway?"; then
    echo "Setup cancelled."
    exit 0
  fi
fi

# 1. Homebrew (macOS)
if [[ "$OS" == "Darwin" ]] && ! command -v brew >/dev/null 2>&1; then
  echo ""
  echo "Homebrew is not installed (needed for ffmpeg-full, espeak-ng, sox, uv)."
  if ask_yes_no "Permission to install Homebrew (may ask for your macOS password)?"; then
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
  else
    echo "Skipping Homebrew install. Install ffmpeg-full, espeak-ng, sox, and uv manually."
  fi
fi

# 2. System CLI tools via Homebrew
if [[ "$OS" == "Darwin" ]] && command -v brew >/dev/null 2>&1; then
  NEED_BREW=()
  [[ -x /opt/homebrew/opt/ffmpeg-full/bin/ffmpeg ]] || NEED_BREW+=("ffmpeg-full")
  command -v espeak-ng >/dev/null 2>&1 || NEED_BREW+=("espeak-ng")
  command -v sox >/dev/null 2>&1 || NEED_BREW+=("sox")
  command -v uv >/dev/null 2>&1 || NEED_BREW+=("uv")
  if [[ ${#NEED_BREW[@]} -gt 0 ]]; then
    echo ""
    echo "Missing system tools: ${NEED_BREW[*]}"
    if ask_yes_no "Permission to install via Homebrew (brew install ${NEED_BREW[*]})?"; then
      brew install "${NEED_BREW[@]}"
    else
      echo "Skipped system tool install."
    fi
  else
    echo "[OK] System tools (ffmpeg-full, espeak-ng, sox, uv) already installed."
  fi
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: 'uv' is required to create isolated Python 3.11 virtual environments."
  echo "Install it via: curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi

# 3. Isolated Python 3.11 Virtual Environments
echo ""
echo "CreatorOS uses isolated Python 3.11 virtual environments to prevent dependency conflicts."

if [[ ! -x "$ROOT_DIR/.venv-core/bin/python" ]]; then
  if ask_yes_no "Create .venv-core (FastAPI Studio, Whisper, FFmpeg orchestrator, ~250 MB)?"; then
    uv venv "$ROOT_DIR/.venv-core" --python 3.11
    uv pip install --python "$ROOT_DIR/.venv-core/bin/python" -r "$ROOT_DIR/requirements-core.lock"
  fi
else
  echo "[OK] .venv-core already exists."
fi

if [[ ! -x "$ROOT_DIR/.venv-kokoro/bin/python" ]]; then
  if ask_yes_no "Create .venv-kokoro (Kokoro-82M Apache 2.0 voice synthesis, ~950 MB)?"; then
    uv venv "$ROOT_DIR/.venv-kokoro" --python 3.11
    uv pip install --python "$ROOT_DIR/.venv-kokoro/bin/python" -r "$ROOT_DIR/requirements-kokoro.lock"
  fi
else
  echo "[OK] .venv-kokoro already exists."
fi

if [[ "$OS" == "Darwin" && "$ARCH" == "arm64" ]]; then
  if [[ ! -x "$ROOT_DIR/.venv-mflux/bin/python" ]]; then
    if ask_yes_no "Create .venv-mflux (Apple Silicon MLX image gen + 2.5D parallax, ~1.1 GB)?"; then
      uv venv "$ROOT_DIR/.venv-mflux" --python 3.11
      uv pip install --python "$ROOT_DIR/.venv-mflux/bin/python" -r "$ROOT_DIR/requirements-mflux.lock"
    fi
  else
    echo "[OK] .venv-mflux already exists."
  fi
fi

if [[ ! -x "$ROOT_DIR/.venv-qwen-tts/bin/python" ]]; then
  if ask_yes_no "Optional: create .venv-qwen-tts (Qwen3-TTS 0.6B alternative voice, ~1.3 GB)?"; then
    uv venv "$ROOT_DIR/.venv-qwen-tts" --python 3.11
    uv pip install --python "$ROOT_DIR/.venv-qwen-tts/bin/python" -r "$ROOT_DIR/requirements-qwen-tts.lock"
  fi
else
  echo "[OK] .venv-qwen-tts already exists."
fi

# 4. Optional Ollama for local prompt -> storyboard generation
echo ""
if ! command -v ollama >/dev/null 2>&1; then
  if [[ "$OS" == "Darwin" ]] && command -v brew >/dev/null 2>&1; then
    if ask_yes_no "Optional: install Ollama for local offline prompt-to-storyboard generation?"; then
      brew install ollama
    fi
  fi
fi
if command -v ollama >/dev/null 2>&1; then
  if ask_yes_no "Optional: pull 'qwen2.5-coder:7b' (~4.7 GB) into Ollama for automatic script generation?"; then
    ollama pull qwen2.5-coder:7b
  fi
fi

# 5. AI Model Downloads (explicit per-model permission + license notice!)
if [[ -x "$ROOT_DIR/.venv-mflux/bin/python" ]]; then
  echo ""
  echo "Select which local AI models to download (HF_HUB_DISABLE_XET=1 is enabled for reliable downloads):"

  if ask_yes_no "Download FLUX.2 Klein 4B q4 (4.62 GB | Apache 2.0 — COMMERCIAL SAFE, recommended default)?"; then
    HF_HUB_DISABLE_XET=1 "$ROOT_DIR/.venv-mflux/bin/python" -c \
      "from huggingface_hub import snapshot_download; snapshot_download('mflux-community/flux2-klein-4b-mflux-q4', max_workers=4)"
  fi

  if ask_yes_no "Download Anima-Turbo q4 (3.11 GB | CircleStone NC — NON-COMMERCIAL anime model)?"; then
    HF_HUB_DISABLE_XET=1 "$ROOT_DIR/.venv-mflux/bin/python" -c \
      "from huggingface_hub import snapshot_download; snapshot_download('mflux-community/anima-turbo-mflux-q4', max_workers=4)"
  fi

  if ask_yes_no "Optional: Download FLUX.1 Schnell q4 (8.9 GB | Apache 2.0 — legacy backup model)?"; then
    HF_HUB_DISABLE_XET=1 "$ROOT_DIR/.venv-mflux/bin/python" -c \
      "from huggingface_hub import snapshot_download; snapshot_download('mflux-community/flux-1-schnell-mflux-q4', max_workers=4)"
  fi

  if ask_yes_no "Download Depth-Anything-V2-Small (99 MB | Apache 2.0 — for 2.5D depth parallax)?"; then
    HF_HUB_DISABLE_XET=1 "$ROOT_DIR/.venv-mflux/bin/python" -c \
      "from huggingface_hub import snapshot_download; snapshot_download('depth-anything/Depth-Anything-V2-Small-hf', max_workers=4)"
  fi
fi

# 6. Permissions & folders
mkdir -p "$ROOT_DIR/assets/library" "$ROOT_DIR/assets/references" "$ROOT_DIR/output"
chmod +x "$ROOT_DIR/Start CreatorOS.command" "$ROOT_DIR/setup.sh"

# 7. Final health check
echo ""
if [[ -x "$ROOT_DIR/.venv-core/bin/python" ]]; then
  "$ROOT_DIR/.venv-core/bin/python" -m creatoros.check_models || true
fi

echo ""
echo "Setup complete! Launch CreatorOS Local Studio anytime with:"
echo "  ./Start CreatorOS.command"
echo "Or run directly in terminal:"
echo "  .venv-core/bin/python -m creatoros.studio_app"
echo "Then open http://127.0.0.1:7860"
echo ""
