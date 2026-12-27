# cohere-transcribe-2.0-coreml

Minimal, reproducible setup to run **[Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)** locally on **Apple Silicon / Apple Neural Engine (ANE)** using Core ML and **[FluidAudio](https://github.com/FluidInference/FluidAudio)**.

Provides clean, script-friendly **Bash** and **Python** wrappers with zero Python dependencies.

## Requirements

- Apple Silicon Mac (`arm64`, macOS 14+)
- `git`, `python3`, and Swift toolchain (`xcode-select --install` or Xcode)

## Quick Start

```bash
git clone <your-repo-url> cohere-transcribe-2.0-coreml
cd cohere-transcribe-2.0-coreml
./scripts/setup.sh
```

`scripts/setup.sh` will:
1. Shallow-clone `FluidInference/FluidAudio` into `vendor/FluidAudio`
2. Compile `fluidaudiocli` in **Release** mode and symlink it to `bin/fluidaudiocli`
3. Download only the compiled Core ML `.mlmodelc` files (~510 MB for `q8`) from [`FluidInference/cohere-transcribe-2.0-nano-coreml`](https://huggingface.co/FluidInference/cohere-transcribe-2.0-nano-coreml):
   - `cohere_encoder_v3.mlmodelc` (per-channel INT8, ANE `x * x` fix + alignment states)
   - `cohere_cross_kv.mlmodelc` (precomputed cross-attention K/V)
   - `cohere_decoder_cache_external_v5_int8.mlmodelc` (72 MB INT8 cache-external decoder)
   - `cohere_alignment_head.mlmodelc` (FP32 CTC + word boundary heads)
   - `vocab.json` and `alignment_tokenizer.json`

Optional flags:

```bash
./scripts/setup.sh --variant f16          # Download full FP16 reference model
./scripts/setup.sh --update               # Pull latest FluidAudio & rebuild
./scripts/setup.sh --skip-model           # Rebuild CLI only
./scripts/setup.sh --skip-build           # Download model only
./scripts/setup.sh --fluidaudio-ref main  # Pin a specific FluidAudio branch/tag/commit
```

Or via `make`:

```bash
make setup       # Build + download q8 (default)
make setup-f16   # Build + download f16
make update      # Update FluidAudio & rebuild
make clean       # Remove vendor/, models/, and bin/fluidaudiocli
```

## Usage

### Bash

```bash
# Optional: add to PATH so `cohere-transcribe` works from anywhere
export PATH="$PWD/bin:$PATH"

# Basic transcription (clean stdout only — defaults: auto language, clean mode, ANE/ANE)
./bin/cohere-transcribe audio.wav

# Specific language & verbatim mode
./bin/cohere-transcribe audio.wav -l it -m verbatim

# Word-level timestamps ([start - end] word)
./bin/cohere-transcribe audio.wav --timestamps

# Skip alignment heads when you only need plain text (faster & lighter)
./bin/cohere-transcribe audio.wav --no-word-timestamps

# Long-form recordings (forwarded to fluidaudiocli)
./bin/cohere-transcribe meeting.wav -l it --no-word-timestamps --skip-silent --chunking pause:24 > transcript.txt
```

Supported languages: `en`, `fr`, `de`, `es`, `it`, `pt`, `nl`, `pl`, `el`, `ar`, `ja`, `zh`, `ko`, `vi`, or `auto`.

Environment variable overrides: `COHERE_LANGUAGE`, `COHERE_TRANSCRIPT_MODE`, `COHERE_MODEL_VARIANT` (`q8`/`f16`), `COHERE_MODEL_DIR`, `COHERE_ENCODER_UNITS`, `COHERE_DECODER_UNITS`, `COHERE_FLUIDAUDIO_BIN`.

### Python

As a CLI with JSON output:

```bash
python3 cohere_transcribe.py audio.wav --json --timestamps
python3 cohere_transcribe.py audio.wav -l en --no-word-timestamps
```

As a module:

```python
from cohere_transcribe import transcribe

res = transcribe("audio.wav", language="auto", mode="clean", timestamps=True)
print(res.text)
for w in res.words or []:
    print(f"{w.start:.2f} - {w.end:.2f}: {w.word}")
```

## Performance Notes (ANE)

- Measured on **Apple M1 (macOS 26.7.3)** with the default `q8` bundle (`ane` / `ane`):
  - **5.8 s clip (warm, with word timestamps):** `0.66 s` wall time (~8.8× RT end-to-end as a fresh subprocess)
  - **22 min 50 s Italian audio (`--no-word-timestamps --skip-silent --chunking pause:24`):** `34.4 s` (~40× RT)
- The very first run after setup compiles the Core ML graphs for ANE (cold start ~30 s); subsequent runs reuse macOS's compiled bundle cache.
- Keep `encoder-units` on `ane` on 8–16 GB Macs: routing the INT8 encoder to the GPU can expand weights in memory.

## Structure

```text
.
├── bin/cohere-transcribe     # Portable bash wrapper
├── cohere_transcribe.py      # Stdlib-only Python module & CLI
├── scripts/
│   ├── setup.sh              # Clone FluidAudio, build Release CLI, download model
│   └── download_model.py     # Compiled Core ML downloader from Hugging Face
├── Makefile
└── README.md
```

## Credits

- Model: [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (Apache-2.0)
- Core ML export: [`FluidInference/cohere-transcribe-2.0-nano-coreml`](https://huggingface.co/FluidInference/cohere-transcribe-2.0-nano-coreml) (Apache-2.0)
- Runtime SDK: [`FluidInference/FluidAudio`](https://github.com/FluidInference/FluidAudio)
