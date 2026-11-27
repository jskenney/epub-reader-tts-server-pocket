#!/bin/sh
# Sets up the voice server on an Apple Silicon Mac, without Docker (README, "On a Mac").
#
#   1. Creates the Python environment mac/.venv (Pocket TTS on PyTorch, on the CPU; the studio; speech-to-text).
#   2. Downloads the English model (about 230 MB, once) into models/. Other languages are downloaded when first used.
#
# Needs: macOS 14 or later on Apple Silicon (8 GB is enough for Pocket; speech-to-text wants 16 GB), and uv and
# ffmpeg (brew install uv ffmpeg). For voice cloning, put HF_TOKEN=... in mac/settings.env first (README, "Set up").
# Safe to run again: it only redoes what is missing or out of date.
set -eu

cd "$(dirname "$0")"
ROOT=$(cd .. && pwd)
if [ -f settings.env ]; then
    set -a
    . ./settings.env
    set +a
fi

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
    echo "mac/setup.sh needs an Apple Silicon Mac (this machine: $(uname -s) $(uname -m))." >&2
    exit 1
fi
for tool in uv ffmpeg curl; do
    command -v "$tool" >/dev/null || { echo "$tool is missing: brew install uv ffmpeg" >&2; exit 1; }
done

echo "== Python environment (mac/.venv): Pocket TTS, the studio and speech-to-text"
[ -x .venv/bin/python ] || uv venv -q --python 3.12
# (PyPI's torch is the Mac build; pocket/requirements.txt pins the version.)
uv pip install -q --python .venv/bin/python -r "$ROOT/pocket/requirements.txt" \
    -r "$ROOT/studio/requirements.txt" -r "$ROOT/asr/requirements.txt"

echo "== Pocket's English model (models/; about 230 MB the first time)"
MODELS=${POCKET_MODELS_DIR:-$ROOT/models}
mkdir -p "$MODELS"
HF_HOME="$MODELS" POCKET_MODEL_EN="${POCKET_MODEL_EN:-english_2026-04}" .venv/bin/python -c '
import sys; sys.path.insert(0, sys.argv[1])
import app
name = app.MODELS["en"]
model = app.load_pocket(name)
print(f"Pocket TTS loaded ({name}), voice cloning " + ("on." if model.has_voice_cloning else
      "off: only catalog voices (set HF_TOKEN for cloning; README, Set up)."))' "$ROOT/pocket"

mkdir -p "$ROOT/tts-voices" "$ROOT/tts-sources" "$ROOT/asr-models" logs
echo
echo "Done. Start the server with: mac/start.sh   (or at every login: mac/install-service.sh)"
