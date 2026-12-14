"""Tests for the benchmark tool."""

from __future__ import annotations

from collections.abc import Generator
import csv
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import threading
from types import ModuleType
import wave

import pytest

from .signals import SAMPLE_RATE, padded, pcm, voice

TOOL = Path(__file__).parent.parent / "tools" / "benchmark.py"


@pytest.fixture(scope="module")
def benchmark() -> ModuleType:
    """Load the tool as a module."""
    spec = importlib.util.spec_from_file_location("adaptive_stt_benchmark", TOOL)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def recordings(tmp_path: Path) -> Path:
    """Create a child-like and an adult-like recording."""
    for name, f0 in (("child", 330.0), ("adult", 190.0)):
        with wave.open(str(tmp_path / f"{name}.wav"), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(SAMPLE_RATE)
            wav_file.writeframes(pcm(padded(voice(f0))))
    (tmp_path / "child.txt").write_text("Turn on the kitchen light.\n")
    return tmp_path


class _Engine(BaseHTTPRequestHandler):
    """Stand-in for the speech-to-text API of Home Assistant."""

    requests: list[dict[str, object]]

    def do_POST(self) -> None:
        """Answer a transcription request."""
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.requests.append(
            {
                "path": self.path,
                "token": self.headers["Authorization"],
                "content": self.headers["X-Speech-Content"],
                "size": len(body),
            }
        )
        # Pretend the engine only understands audio that was processed.
        text = (
            "turn on the kitchen"
            if len(self.requests) == 1
            else "Turn on the kitchen light"
        )
        payload = json.dumps({"text": text, "result": "success"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        """Keep the test output quiet."""


@pytest.fixture
def engine(socket_enabled: None) -> Generator[tuple[str, list[dict[str, object]]]]:
    """Run the stand-in engine on a local port."""
    _Engine.requests = []
    server = HTTPServer(("127.0.0.1", 0), _Engine)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", _Engine.requests
    server.shutdown()
    server.server_close()
    thread.join()


def test_runs_without_home_assistant(recordings: Path) -> None:
    script = (
        "import runpy, sys\n"
        "sys.modules['homeassistant'] = None\n"
        f"sys.argv = ['benchmark.py', {str(recordings / 'child.wav')!r}, "
        f"'-o', {str(recordings / 'out')!r}, '--engine', 'numpy']\n"
        f"runpy.run_path({str(TOOL)!r}, run_name='__main__')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert "balanced" in completed.stdout
    assert (recordings / "out" / "child_balanced.wav").exists()


def test_processes_every_preset(
    benchmark: ModuleType, recordings: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = recordings / "out"
    results = recordings / "results.csv"
    status = benchmark.main(
        [
            str(recordings / "child.wav"),
            str(recordings / "adult.wav"),
            "-o",
            str(output),
            "--engine",
            "numpy",
            "--csv",
            str(results),
        ]
    )

    assert status == 0
    # The adult voice is below the threshold of the presets and is left alone.
    assert sorted(path.name for path in output.iterdir()) == [
        "child_balanced.wav",
        "child_gentle.wav",
        "child_strong.wav",
    ]
    with wave.open(str(output / "child_strong.wav")) as wav_file:
        assert wav_file.getframerate() == SAMPLE_RATE
        assert wav_file.getnframes() == int(1.4 * SAMPLE_RATE)

    with results.open(newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert [(row["file"], row["variant"], row["decision"]) for row in rows] == [
        ("child.wav", "original", "-"),
        ("child.wav", "gentle", "processed"),
        ("child.wav", "balanced", "processed"),
        ("child.wav", "strong", "processed"),
        ("adult.wav", "original", "-"),
        ("adult.wav", "gentle", "below_threshold"),
        ("adult.wav", "balanced", "below_threshold"),
        ("adult.wav", "strong", "below_threshold"),
    ]
    child = {row["variant"]: row for row in rows if row["file"] == "child.wav"}
    assert float(child["original"]["output_f0"]) == pytest.approx(330.0, rel=0.02)
    for name, semitones in (("gentle", -2), ("balanced", -4), ("strong", -6)):
        assert float(child[name]["median_f0"]) == pytest.approx(330.0, rel=0.02)
        assert float(child[name]["output_f0"]) == pytest.approx(
            330.0 * 2 ** (semitones / 12), rel=0.02
        )
        assert float(child[name]["processing_ms"]) > 0
        assert child[name]["engine"] == "numpy"

    printed = capsys.readouterr().out
    assert "below_threshold" in printed
    assert "strong     processed 1/2" in printed


def test_force_processes_low_voices(benchmark: ModuleType, recordings: Path) -> None:
    output = recordings / "out"
    status = benchmark.main(
        [
            str(recordings / "adult.wav"),
            "-o",
            str(output),
            "--force",
            "--presets",
            "strong",
            "--engine",
            "numpy",
        ]
    )
    assert status == 0
    assert [path.name for path in output.iterdir()] == ["adult_strong.wav"]


def test_compares_recognition_quality_and_latency(
    benchmark: ModuleType,
    recordings: Path,
    engine: tuple[str, list[dict[str, object]]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    url, requests = engine
    results = recordings / "results.csv"
    status = benchmark.main(
        [
            str(recordings / "child.wav"),
            "-o",
            str(recordings / "out"),
            "--engine",
            "numpy",
            "--ha-url",
            url + "/",
            "--ha-token",
            "secret",
            "--stt-engine",
            "stt.faster_whisper",
            "--language",
            "de",
            "--csv",
            str(results),
        ]
    )

    assert status == 0
    assert len(requests) == 4
    assert {request["path"] for request in requests} == {"/api/stt/stt.faster_whisper"}
    assert {request["token"] for request in requests} == {"Bearer secret"}
    assert requests[0]["content"] == (
        "format=wav; codec=pcm; sample_rate=16000; bit_rate=16; channel=1; language=de"
    )
    assert {request["size"] for request in requests} == {int(1.4 * SAMPLE_RATE) * 2}

    with results.open(newline="") as csv_file:
        rows = {row["variant"]: row for row in csv.DictReader(csv_file)}
    assert rows["original"]["text"] == "turn on the kitchen"
    assert float(rows["original"]["wer"]) == pytest.approx(0.2)
    assert float(rows["balanced"]["wer"]) == 0.0
    assert all(float(row["stt_ms"]) > 0 for row in rows.values())

    printed = capsys.readouterr().out
    assert "word error rate 0.20" in printed
    assert "speech-to-text" in printed


def test_unchanged_audio_is_transcribed_once(
    benchmark: ModuleType,
    recordings: Path,
    engine: tuple[str, list[dict[str, object]]],
) -> None:
    url, requests = engine
    benchmark.main(
        [
            str(recordings / "adult.wav"),
            "-o",
            str(recordings / "out"),
            "--engine",
            "numpy",
            "--ha-url",
            url,
            "--ha-token",
            "secret",
            "--stt-engine",
            "stt.whisper",
        ]
    )
    assert len(requests) == 1


def test_unreadable_files_are_reported(
    benchmark: ModuleType, recordings: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    broken = recordings / "broken.wav"
    broken.write_bytes(b"not a wav file")
    status = benchmark.main(
        [str(broken), str(recordings / "child.wav"), "-o", str(recordings / "out")]
    )
    captured = capsys.readouterr()
    assert status == 1
    assert "broken.wav" in captured.err
    assert "child.wav" in captured.out


def test_stereo_is_mixed_down(benchmark: ModuleType, tmp_path: Path) -> None:
    mono = pcm(voice(330.0, 0.5))
    stereo = b"".join(mono[index : index + 2] * 2 for index in range(0, len(mono), 2))
    path = tmp_path / "stereo.wav"
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(stereo)
    assert benchmark.read_wav(path) == (mono, SAMPLE_RATE)


def test_speech_to_text_arguments_belong_together(benchmark: ModuleType) -> None:
    with pytest.raises(SystemExit):
        benchmark.parse_args(["a.wav", "--ha-url", "http://localhost:8123"])


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        ("Turn on the light.", "turn on the light", 0.0),
        ("turn on the light", "turn off the light", 0.25),
        ("turn on the light", "turn the light", 0.25),
        ("turn on the light", "please turn on the light", 0.25),
        ("turn on the light", "", 1.0),
        ("Schalte das Licht ein!", "schalte das licht ein", 0.0),
        ("", "", 0.0),
        ("", "anything", 1.0),
    ],
)
def test_word_error_rate(
    benchmark: ModuleType, reference: str, hypothesis: str, expected: float
) -> None:
    assert benchmark.word_error_rate(reference, hypothesis) == expected
