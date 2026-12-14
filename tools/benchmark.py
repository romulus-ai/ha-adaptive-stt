#!/usr/bin/env python3
"""Process WAV files with every Adaptive STT preset and compare the results.

The tool runs without Home Assistant. It needs NumPy and, optionally,
Praat-Parselmouth. For every recording it writes one WAV file per preset and
reports the measured pitch and the processing time.

With --ha-url it also sends every variant to a speech-to-text engine of a
running Home Assistant instance and reports the recognized text, the latency
and, if a reference transcript exists, the word error rate. Reference
transcripts are text files next to the recordings: kitchen.wav and kitchen.txt.

Examples:
    python tools/benchmark.py recordings/*.wav -o processed

    export HA_TOKEN=...
    python tools/benchmark.py recordings/*.wav --ha-url http://homeassistant.local:8123
        --stt-engine stt.faster_whisper --language de --csv results.csv
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import csv
from dataclasses import asdict, dataclass, replace
import importlib
import json
import os
from pathlib import Path
import re
import sys
import time
import types
import urllib.error
import urllib.parse
import urllib.request
import wave

import numpy as np

_COMPONENT = (
    Path(__file__).resolve().parent.parent / "custom_components" / "adaptive_stt"
)
_PACKAGE = "adaptive_stt_standalone"

ORIGINAL = "original"

Transcriber = Callable[[bytes, int], tuple[str, float]]


def _load(module: str) -> types.ModuleType:
    """Import a module of the integration without importing Home Assistant."""
    if _PACKAGE not in sys.modules:
        package = types.ModuleType(_PACKAGE)
        package.__path__ = [str(_COMPONENT)]
        sys.modules[_PACKAGE] = package
    return importlib.import_module(f"{_PACKAGE}.{module}")


audio_processor = _load("audio_processor")
presets = _load("presets")


@dataclass(slots=True)
class Row:
    """Result of one variant of one recording."""

    file: str
    variant: str
    engine: str
    decision: str
    median_f0: float | None
    output_f0: float | None
    processing_ms: float
    output: str | None
    text: str | None = None
    stt_ms: float | None = None
    wer: float | None = None


def read_wav(path: Path) -> tuple[bytes, int]:
    """Read a 16-bit PCM WAV file as mono audio."""
    with wave.open(str(path), "rb") as wav_file:
        if wav_file.getsampwidth() != 2:
            raise ValueError("only 16-bit PCM is supported")
        channels = wav_file.getnchannels()
        sample_rate = wav_file.getframerate()
        frames = wav_file.readframes(wav_file.getnframes())

    if channels > 1:
        samples = np.frombuffer(frames, dtype="<i2").reshape(-1, channels)
        frames = samples.mean(axis=1).astype("<i2").tobytes()
    return frames, sample_rate


def write_wav(path: Path, pcm: bytes, sample_rate: int) -> None:
    """Write mono 16-bit PCM to a WAV file."""
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm)


def words(text: str) -> list[str]:
    """Split text into lower case words without punctuation."""
    return re.findall(r"\w+", text.lower())


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Return substitutions, deletions and insertions per reference word."""
    expected, actual = words(reference), words(hypothesis)
    if not expected:
        return 0.0 if not actual else 1.0

    previous = list(range(len(actual) + 1))
    for row, expected_word in enumerate(expected, start=1):
        current = [row]
        for column, actual_word in enumerate(actual, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (expected_word != actual_word),
                )
            )
        previous = current
    return previous[-1] / len(expected)


def home_assistant_transcriber(
    url: str, token: str, engine: str, language: str, timeout: float
) -> Transcriber:
    """Return a function that lets a Home Assistant engine transcribe audio."""
    endpoint = f"{url.rstrip('/')}/api/stt/{urllib.parse.quote(engine)}"

    def transcribe(pcm: bytes, sample_rate: int) -> tuple[str, float]:
        request = urllib.request.Request(
            endpoint,
            data=pcm,
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/octet-stream",
                "X-Speech-Content": (
                    f"format=wav; codec=pcm; sample_rate={sample_rate}; "
                    f"bit_rate=16; channel=1; language={language}"
                ),
            },
        )
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.load(response)
        elapsed = (time.perf_counter() - started) * 1000
        if body.get("result") != "success":
            raise RuntimeError("the engine reported an error")
        return body.get("text") or "", elapsed

    return transcribe


def benchmark_file(
    path: Path,
    output_dir: Path,
    preset_names: Sequence[str],
    engine: str,
    force: bool,
    transcribe: Transcriber | None,
) -> list[Row]:
    """Process one recording with every preset."""
    pcm, sample_rate = read_wav(path)
    reference_path = path.with_suffix(".txt")
    reference = (
        reference_path.read_text(encoding="utf-8") if reference_path.exists() else None
    )

    def measure(audio: bytes) -> float | None:
        samples = audio_processor.pcm16_to_float(audio)
        return audio_processor.analyze_f0(samples, sample_rate, engine=engine).median_f0

    original_f0 = measure(pcm)
    variants: list[tuple[Row, bytes]] = [
        (
            Row(
                file=path.name,
                variant=ORIGINAL,
                engine=audio_processor.resolve_engine(engine),
                decision="-",
                median_f0=original_f0,
                output_f0=original_f0,
                processing_ms=0.0,
                output=None,
            ),
            pcm,
        )
    ]

    for name in preset_names:
        settings = presets.PRESETS[name].processing
        if force:
            settings = replace(settings, mode=audio_processor.ProcessingMode.ALWAYS)
        result = audio_processor.AudioProcessor(settings, engine).process(
            pcm, sample_rate
        )
        output = None
        if result.processed:
            output_path = output_dir / f"{path.stem}_{name}.wav"
            write_wav(output_path, result.audio, sample_rate)
            output = str(output_path)
        variants.append(
            (
                Row(
                    file=path.name,
                    variant=name,
                    engine=result.engine,
                    decision=result.decision.value,
                    median_f0=original_f0,
                    output_f0=measure(result.audio)
                    if result.processed
                    else original_f0,
                    processing_ms=result.processing_seconds * 1000,
                    output=output,
                ),
                result.audio,
            )
        )

    if transcribe is not None:
        cache: dict[bytes, tuple[str, float]] = {}
        for row, audio in variants:
            # Presets that left the audio alone would only repeat the request.
            if audio not in cache:
                try:
                    cache[audio] = transcribe(audio, sample_rate)
                except (OSError, RuntimeError, ValueError) as err:
                    print(f"{path.name} ({row.variant}): {err}", file=sys.stderr)
                    continue
            row.text, row.stt_ms = cache[audio]
            if reference is not None:
                row.wer = word_error_rate(reference, row.text)

    return [row for row, _ in variants]


def _cell(value: object) -> str:
    """Format a value for the table."""
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.1f}"
    return str(value)


def print_table(rows: Sequence[Row], with_stt: bool) -> None:
    """Print the results and the averages per variant."""
    columns = ["file", "variant", "decision", "median_f0", "output_f0", "processing_ms"]
    if with_stt:
        columns += ["stt_ms", "wer", "text"]

    table = [columns] + [
        [
            f"{row.wer:.2f}"
            if column == "wer" and row.wer is not None
            else _cell(getattr(row, column))
            for column in columns
        ]
        for row in rows
    ]
    widths = [max(len(line[index]) for line in table) for index in range(len(columns))]
    for number, line in enumerate(table):
        print(
            "  ".join(
                cell.ljust(width) for cell, width in zip(line, widths, strict=True)
            ).rstrip()
        )
        if number == 0:
            print("  ".join("-" * width for width in widths))

    print()
    for variant in dict.fromkeys(row.variant for row in rows):
        selected = [row for row in rows if row.variant == variant]
        parts = [
            f"processed {sum(row.decision == 'processed' for row in selected)}"
            f"/{len(selected)}",
            f"processing {np.mean([row.processing_ms for row in selected]):.1f} ms",
        ]
        latencies = [row.stt_ms for row in selected if row.stt_ms is not None]
        if latencies:
            parts.append(f"speech-to-text {np.mean(latencies):.0f} ms")
        rates = [row.wer for row in selected if row.wer is not None]
        if rates:
            parts.append(f"word error rate {np.mean(rates):.2f}")
        print(f"{variant:<10} " + ", ".join(parts))


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("wav", nargs="+", type=Path, help="16-bit PCM WAV files")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("benchmark_output"),
        help="where processed audio is written (default: %(default)s)",
    )
    parser.add_argument(
        "--presets",
        nargs="+",
        choices=list(presets.PRESETS),
        default=list(presets.PRESETS),
        help="presets to run (default: all)",
    )
    parser.add_argument(
        "--engine",
        choices=audio_processor.ENGINES,
        default=audio_processor.ENGINE_AUTO,
        help="auto uses Praat-Parselmouth if it is installed (default: %(default)s)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="process every recording, also below the pitch threshold",
    )
    parser.add_argument("--csv", type=Path, help="also write the results to a CSV file")

    stt = parser.add_argument_group("speech-to-text comparison")
    stt.add_argument("--ha-url", help="URL of Home Assistant")
    stt.add_argument(
        "--ha-token",
        default=os.environ.get("HA_TOKEN"),
        help="long-lived access token (default: environment variable HA_TOKEN)",
    )
    stt.add_argument(
        "--stt-engine",
        help="entity ID of the engine to compare with, for example "
        "stt.faster_whisper. Use the backend, not an Adaptive STT entity",
    )
    stt.add_argument("--language", default="en", help="default: %(default)s")
    stt.add_argument(
        "--timeout", type=float, default=60.0, help="seconds (default: %(default)s)"
    )

    args = parser.parse_args(argv)
    if args.ha_url and not (args.ha_token and args.stt_engine):
        parser.error("--ha-url needs --stt-engine and a token")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmark."""
    args = parse_args(argv)
    try:
        audio_processor.resolve_engine(args.engine)
    except audio_processor.AudioProcessingError as err:
        print(err, file=sys.stderr)
        return 2

    transcribe = None
    if args.ha_url:
        transcribe = home_assistant_transcriber(
            args.ha_url, args.ha_token, args.stt_engine, args.language, args.timeout
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[Row] = []
    failed = False
    for path in args.wav:
        try:
            rows += benchmark_file(
                path, args.output_dir, args.presets, args.engine, args.force, transcribe
            )
        except (OSError, EOFError, ValueError, wave.Error) as err:
            print(f"{path}: {err}", file=sys.stderr)
            failed = True

    if rows:
        print_table(rows, transcribe is not None)
        if args.csv:
            with args.csv.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=list(asdict(rows[0])))
                writer.writeheader()
                writer.writerows(asdict(row) for row in rows)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
