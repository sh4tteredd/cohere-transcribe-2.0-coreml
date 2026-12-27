#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

FLUIDAUDIO_REPO="https://github.com/FluidInference/FluidAudio.git"
FLUIDAUDIO_DIR="$REPO_ROOT/vendor/FluidAudio"
MODELS_DIR="$REPO_ROOT/models/cohere-transcribe-2.0-nano-coreml"
BIN_DIR="$REPO_ROOT/bin"

VARIANT="q8"
SKIP_BUILD=0
SKIP_MODEL=0
UPDATE_REPO=0
FLUIDAUDIO_REF=""

usage() {
  cat <<'EOF'
Usage: ./scripts/setup.sh [options]

Clones FluidAudio, compiles fluidaudiocli in Release mode, and downloads
the compiled Core ML weights for Cohere Transcribe 2.0 Nano (ANE-optimized).

Options:
  --variant <q8|f16>       Model precision variant (default: q8)
  --fluidaudio-ref <ref>   Optional git branch/tag/commit for FluidAudio
  --update                 Pull latest FluidAudio changes if already cloned
  --skip-build             Skip cloning/building FluidAudio
  --skip-model             Skip downloading Core ML model files
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant)
      VARIANT="$2"
      shift 2
      ;;
    --fluidaudio-ref)
      FLUIDAUDIO_REF="$2"
      shift 2
      ;;
    --update)
      UPDATE_REPO=1
      shift
      ;;
    --skip-build)
      SKIP_BUILD=1
      shift
      ;;
    --skip-model)
      SKIP_MODEL=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown option '$1'" >&2
      usage
      exit 1
      ;;
  esac
done

# Prerequisite checks
for cmd in git python3 swift; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "Error: required tool '$cmd' is not installed." >&2
    exit 1
  fi
done

if [[ "$(uname -s)" != "Darwin" ]] || [[ "$(uname -m)" != "arm64" ]]; then
  echo "Warning: This setup targets Apple Silicon Macs (arm64 macOS) for ANE/Core ML." >&2
fi

mkdir -p "$REPO_ROOT/vendor" "$BIN_DIR"

if [[ "$SKIP_BUILD" -eq 0 ]]; then
  if [[ ! -d "$FLUIDAUDIO_DIR/.git" ]]; then
    echo "==> Cloning FluidAudio..."
    git clone --depth 1 "$FLUIDAUDIO_REPO" "$FLUIDAUDIO_DIR"
  elif [[ "$UPDATE_REPO" -eq 1 ]]; then
    echo "==> Updating FluidAudio..."
    git -C "$FLUIDAUDIO_DIR" pull --ff-only
  else
    echo "==> FluidAudio already cloned at $FLUIDAUDIO_DIR"
  fi

  if [[ -n "$FLUIDAUDIO_REF" ]]; then
    echo "==> Checking out FluidAudio ref: $FLUIDAUDIO_REF"
    git -C "$FLUIDAUDIO_DIR" fetch --depth 1 origin "$FLUIDAUDIO_REF"
    git -C "$FLUIDAUDIO_DIR" checkout FETCH_HEAD
  fi

  echo "==> Building fluidaudiocli in Release mode (this takes ~2-3 minutes on first run)..."
  swift build --package-path "$FLUIDAUDIO_DIR" -c release --product fluidaudiocli

  # Locate compiled binary across SwiftPM versions (Swift 6.4+ uses .build/out/Products/Release/)
  BUILT_BIN=""
  for candidate in \
    "$FLUIDAUDIO_DIR/.build/out/Products/Release/fluidaudiocli" \
    "$FLUIDAUDIO_DIR/.build/arm64-apple-macosx/release/fluidaudiocli" \
    "$FLUIDAUDIO_DIR/.build/release/fluidaudiocli"; do
    if [[ -x "$candidate" ]]; then
      BUILT_BIN="$candidate"
      break
    fi
  done

  if [[ -z "$BUILT_BIN" ]]; then
    BUILT_BIN="$(find "$FLUIDAUDIO_DIR/.build" -name fluidaudiocli -type f -perm +111 2>/dev/null | head -n 1 || true)"
  fi

  if [[ -z "$BUILT_BIN" || ! -x "$BUILT_BIN" ]]; then
    echo "Error: could not locate built fluidaudiocli binary under $FLUIDAUDIO_DIR/.build" >&2
    exit 1
  fi

  ln -sf "$BUILT_BIN" "$BIN_DIR/fluidaudiocli"
  echo "==> Linked $BIN_DIR/fluidaudiocli -> $BUILT_BIN"
fi

if [[ "$SKIP_MODEL" -eq 0 ]]; then
  echo "==> Downloading Core ML model ($VARIANT)..."
  python3 "$SCRIPT_DIR/download_model.py" --variant "$VARIANT" --output "$MODELS_DIR"
fi

chmod +x "$BIN_DIR/cohere-transcribe" "$REPO_ROOT/cohere_transcribe.py" "$SCRIPT_DIR/setup.sh" "$SCRIPT_DIR/download_model.py"

cat <<EOF

Setup complete!

Quick test:
  $BIN_DIR/cohere-transcribe /path/to/audio.wav
  python3 $REPO_ROOT/cohere_transcribe.py /path/to/audio.wav --json --timestamps

Optional: add to PATH for use anywhere:
  export PATH="$BIN_DIR:\$PATH"
EOF
