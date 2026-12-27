#!/usr/bin/env python3
"""Download compiled Core ML files for Cohere Transcribe 2.0 Nano (stdlib only)."""

from __future__ import annotations

import argparse
import json
import os
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_REPO = "FluidInference/cohere-transcribe-2.0-nano-coreml"

VARIANT_SPECS = {
    "q8": {
        "exact": {"q8/vocab.json", "q8/alignment_tokenizer.json"},
        "prefixes": (
            "q8/cohere_encoder_v3.mlmodelc/",
            "q8/cohere_cross_kv.mlmodelc/",
            "q8/cohere_decoder_cache_external_v5_int8.mlmodelc/",
            "q8/cohere_alignment_head.mlmodelc/",
        ),
    },
    "f16": {
        "exact": {"f16/vocab.json", "f16/alignment_tokenizer.json"},
        "prefixes": (
            "f16/cohere_encoder_v3.mlmodelc/",
            "f16/cohere_cross_kv.mlmodelc/",
            "f16/cohere_decoder_cache_external_v5.mlmodelc/",
            "f16/cohere_alignment_head.mlmodelc/",
        ),
    },
}


def download_model(repo: str, variant: str, output_dir: Path, workers: int = 6) -> None:
    spec = VARIANT_SPECS[variant]
    api_url = f"https://huggingface.co/api/models/{repo}"
    with urllib.request.urlopen(api_url) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    files = [
        entry["rfilename"]
        for entry in data.get("siblings", [])
        if entry["rfilename"] in spec["exact"]
        or entry["rfilename"].startswith(spec["prefixes"])
    ]
    if not files:
        raise RuntimeError(f"No matching files found for variant '{variant}' in {repo}")

    print(f"Downloading {len(files)} compiled files ({variant}) from {repo}...")

    def fetch(rel: str) -> None:
        dest = output_dir / rel
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  SKIP {rel} (already exists)")
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{repo}/resolve/main/{urllib.parse.quote(rel)}"
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, dest)
        print(f"  OK {rel} ({dest.stat().st_size / 1e6:.2f} MB)")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fetch, files))

    print(f"Model ready at: {output_dir / variant}")


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--variant", choices=tuple(VARIANT_SPECS), default="q8")
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "models" / "cohere-transcribe-2.0-nano-coreml",
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    download_model(args.repo, args.variant, args.output.expanduser().resolve(), args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
