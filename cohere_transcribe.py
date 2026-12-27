#!/usr/bin/env python3
"""Python wrapper for Cohere Transcribe 2.0 Nano via FluidAudio (Core ML / ANE)."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

DEFAULT_WRAPPER = Path(__file__).resolve().parent / "bin" / "cohere-transcribe"
TIMESTAMP_RE = re.compile(r"^\[\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\]\s*(.*)$")


@dataclass
class WordTiming:
    start: float
    end: float
    word: str


@dataclass
class TranscriptResult:
    text: str
    words: list[WordTiming] | None = None

    def to_dict(self) -> dict:
        data: dict = {"text": self.text}
        if self.words is not None:
            data["words"] = [asdict(w) for w in self.words]
        return data


def transcribe(
    audio_path: str | os.PathLike[str],
    *,
    language: str = "auto",
    mode: str = "clean",
    timestamps: bool = False,
    no_word_timestamps: bool = False,
    encoder_units: str = "ane",
    decoder_units: str = "ane",
    model_dir: Optional[str | os.PathLike[str]] = None,
    extra_args: Optional[list[str]] = None,
    wrapper_bin: str | os.PathLike[str] = DEFAULT_WRAPPER,
) -> TranscriptResult:
    """Transcribe an audio file using Cohere Transcribe 2.0 Nano on ANE.

    Parameters
    ----------
    audio_path:
        Path to audio file (WAV, M4A, MP3, etc. supported by AVFoundation).
    language:
        ISO code (en, it, fr, de, es, pt, nl, pl, el, ar, ja, zh, ko, vi) or "auto".
    mode:
        "clean" or "verbatim".
    timestamps:
        If True, parse and return word-level timings in ``result.words``.
    no_word_timestamps:
        If True (and ``timestamps`` is False), skip loading the alignment heads.
    encoder_units / decoder_units:
        "ane" (default, lowest memory), "all", "cpu-gpu", or "cpu-only".
    """
    audio = Path(audio_path).expanduser().resolve()
    if not audio.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio}")

    cmd = [
        str(wrapper_bin),
        str(audio),
        "--language",
        language,
        "--mode",
        mode,
        "--encoder-units",
        encoder_units,
        "--decoder-units",
        decoder_units,
    ]
    if model_dir is not None:
        cmd.extend(["--model-dir", str(Path(model_dir).expanduser().resolve())])
    if timestamps:
        cmd.append("--timestamps")
    elif no_word_timestamps:
        cmd.append("--no-word-timestamps")
    if extra_args:
        cmd.extend(extra_args)

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"cohere-transcribe failed (exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )

    lines = proc.stdout.splitlines()
    if not timestamps:
        return TranscriptResult(text="\n".join(lines).strip(), words=None)

    text_lines: list[str] = []
    words: list[WordTiming] = []
    in_words = False
    for line in lines:
        m = TIMESTAMP_RE.match(line)
        if m:
            in_words = True
            words.append(WordTiming(start=float(m.group(1)), end=float(m.group(2)), word=m.group(3)))
        elif not in_words:
            text_lines.append(line)

    return TranscriptResult(text="\n".join(text_lines).strip(), words=words)


def main() -> int:
    parser = argparse.ArgumentParser(description="Transcribe audio with Cohere Transcribe 2.0 Nano (ANE).")
    parser.add_argument("audio", help="Path to audio file")
    parser.add_argument("-l", "--language", default="auto", help="Language code or 'auto'")
    parser.add_argument("-m", "--mode", choices=("clean", "verbatim"), default="clean")
    parser.add_argument("-t", "--timestamps", action="store_true", help="Include word timestamps")
    parser.add_argument("--no-word-timestamps", action="store_true", help="Skip alignment heads")
    parser.add_argument("--encoder-units", default="ane")
    parser.add_argument("--decoder-units", default="ane")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--json", action="store_true", help="Output JSON instead of plain text")
    args = parser.parse_args()

    result = transcribe(
        args.audio,
        language=args.language,
        mode=args.mode,
        timestamps=args.timestamps,
        no_word_timestamps=args.no_word_timestamps,
        encoder_units=args.encoder_units,
        decoder_units=args.decoder_units,
        model_dir=args.model_dir,
    )
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(result.text)
        if result.words:
            for w in result.words:
                print(f"[{w.start:8.2f} - {w.end:8.2f}] {w.word}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
