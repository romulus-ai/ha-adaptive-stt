"""Tests for the audio processing."""

from __future__ import annotations

from dataclasses import replace
import io
import math
import wave

import numpy as np
import pytest

from custom_components.adaptive_stt import audio_processor
from custom_components.adaptive_stt.audio_processor import (
    ENGINE_AUTO,
    ENGINE_NUMPY,
    ENGINE_PARSELMOUTH,
    AudioProcessingError,
    AudioProcessor,
    Decision,
    InvalidSettingsError,
    ProcessingMode,
    ProcessingSettings,
    analyze_f0,
    float_to_pcm16,
    join_wav,
    parselmouth_available,
    pcm16_to_float,
    resolve_engine,
    split_wav,
)

from .signals import SAMPLE_RATE, noise, padded, pcm, spectral_peak, voice, wav

ENGINES = [
    ENGINE_NUMPY,
    pytest.param(
        ENGINE_PARSELMOUTH,
        marks=pytest.mark.skipif(
            not parselmouth_available(), reason="Praat-Parselmouth is not installed"
        ),
    ),
]

BALANCED = ProcessingSettings(pitch_shift=-4.0, formant_ratio=0.85)
ALWAYS = ProcessingSettings(mode=ProcessingMode.ALWAYS)


@pytest.fixture(params=ENGINES)
def engine(request: pytest.FixtureRequest) -> str:
    """Run a test with every available engine."""
    return request.param


def median_f0(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """Measure the pitch of a result independently of the engine under test."""
    analysis = analyze_f0(samples, sample_rate, engine=ENGINE_NUMPY)
    assert analysis.median_f0 is not None
    return analysis.median_f0


def level_db(samples: np.ndarray) -> float:
    """Return the RMS level in dBFS."""
    return 20.0 * math.log10(float(np.sqrt(np.mean(samples**2))))


def component_db(samples: np.ndarray, frequency: float) -> float:
    """Return the level of one frequency component."""
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(samples.size)))
    frequencies = np.fft.rfftfreq(samples.size, 1.0 / SAMPLE_RATE)
    return 20.0 * math.log10(spectrum[np.argmin(np.abs(frequencies - frequency))])


def test_pcm_conversion_round_trip() -> None:
    samples = voice(200.0, 0.2)
    data = pcm(samples)
    assert len(data) == samples.size * 2
    assert float_to_pcm16(pcm16_to_float(data)) == data
    # A dangling byte of a broken stream is ignored.
    assert pcm16_to_float(data + b"\x01").size == samples.size


def test_float_to_pcm_clips() -> None:
    values = np.frombuffer(float_to_pcm16(np.array([2.0, -2.0])), dtype="<i2")
    assert values.tolist() == [32767, -32768]


def test_default_settings_are_valid() -> None:
    settings = ProcessingSettings()
    assert settings.issues() == []
    assert settings.issues(SAMPLE_RATE) == []
    assert not settings.changes_audio


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("f0_threshold", 99.0),
        ("f0_threshold", 501.0),
        ("f0_floor", 59.0),
        ("f0_floor", 251.0),
        ("f0_ceiling", 399.0),
        ("f0_ceiling", 1001.0),
        ("pitch_shift", -12.5),
        ("pitch_shift", 12.5),
        ("formant_ratio", 0.59),
        ("formant_ratio", 1.41),
        ("duration_factor", 0.74),
        ("duration_factor", 1.51),
        ("target_rms", -41.0),
        ("target_rms", -9.0),
        ("high_pass", 49.0),
        ("high_pass", 301.0),
        ("low_pass", 2999.0),
        ("low_pass", 7501.0),
        ("pitch_shift", math.nan),
    ],
)
def test_settings_out_of_range(field: str, value: float) -> None:
    settings = replace(ProcessingSettings(), **{field: value})
    issues = settings.issues()
    assert [(issue.field, issue.code) for issue in issues] == [(field, "out_of_range")]
    with pytest.raises(InvalidSettingsError) as error:
        settings.validate()
    assert error.value.issue == issues[0]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("f0_threshold", 100.0),
        ("f0_threshold", 500.0),
        ("f0_floor", 60.0),
        ("f0_ceiling", 1000.0),
        ("pitch_shift", -12.0),
        ("pitch_shift", 12.0),
        ("formant_ratio", 0.60),
        ("formant_ratio", 1.40),
        ("duration_factor", 0.75),
        ("duration_factor", 1.50),
        ("target_rms", -40.0),
        ("target_rms", -10.0),
        ("high_pass", 50.0),
        ("high_pass", 300.0),
        ("low_pass", 3000.0),
        ("low_pass", 7500.0),
    ],
)
def test_settings_limits_are_inclusive(field: str, value: float) -> None:
    settings = replace(ProcessingSettings(mode=ProcessingMode.ALWAYS), **{field: value})
    assert settings.issues(SAMPLE_RATE) == []


def test_threshold_must_be_inside_analysis_range() -> None:
    settings = ProcessingSettings(f0_threshold=450.0, f0_ceiling=400.0)
    assert [issue.code for issue in settings.issues()] == [
        "threshold_outside_analysis_range"
    ]
    settings = ProcessingSettings(f0_threshold=150.0, f0_floor=200.0)
    assert [issue.field for issue in settings.issues()] == ["f0_threshold"]
    # The threshold is not used in the other modes.
    assert replace(settings, mode=ProcessingMode.ALWAYS).issues() == []


@pytest.mark.parametrize(
    ("sample_rate", "valid"),
    [(8000, False), (11000, False), (16000, True), (48000, True)],
)
def test_low_pass_depends_on_sample_rate(sample_rate: int, valid: bool) -> None:
    settings = ProcessingSettings(low_pass=7500.0)
    assert settings.issues() == []
    assert settings.supports_sample_rate(sample_rate) is valid
    if not valid:
        (issue,) = settings.issues(sample_rate)
        assert (issue.field, issue.code) == (
            "low_pass",
            "low_pass_too_high_for_sample_rate",
        )


def test_low_pass_limit_follows_nyquist() -> None:
    assert ProcessingSettings(low_pass=3800.0).supports_sample_rate(8000)
    assert not ProcessingSettings(low_pass=3900.0).supports_sample_rate(8000)


def test_ceiling_depends_on_sample_rate() -> None:
    settings = ProcessingSettings(f0_ceiling=1000.0, f0_threshold=300.0)
    assert settings.supports_sample_rate(8000)
    (issue,) = settings.issues(3000)
    assert (issue.field, issue.code) == (
        "f0_ceiling",
        "ceiling_too_high_for_sample_rate",
    )


def test_processing_rejects_settings_the_sample_rate_can_not_carry() -> None:
    processor = AudioProcessor(replace(BALANCED, low_pass=7500.0), ENGINE_NUMPY)
    with pytest.raises(InvalidSettingsError):
        processor.process(pcm(voice(330.0, 1.0, 8000)), 8000)


def test_processor_rejects_invalid_settings() -> None:
    with pytest.raises(InvalidSettingsError):
        AudioProcessor(ProcessingSettings(formant_ratio=2.0))
    with pytest.raises(AudioProcessingError):
        AudioProcessor(ProcessingSettings(), engine="librosa")


def test_resolve_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_engine(ENGINE_NUMPY) == ENGINE_NUMPY
    with pytest.raises(AudioProcessingError):
        resolve_engine("unknown")

    monkeypatch.setattr(audio_processor, "_parselmouth", lambda: None)
    assert not parselmouth_available()
    assert resolve_engine(ENGINE_AUTO) == ENGINE_NUMPY
    assert AudioProcessor(BALANCED).engine == ENGINE_NUMPY
    with pytest.raises(AudioProcessingError):
        resolve_engine(ENGINE_PARSELMOUTH)

    monkeypatch.setattr(audio_processor, "_parselmouth", lambda: object())
    assert resolve_engine(ENGINE_AUTO) == ENGINE_PARSELMOUTH


@pytest.mark.parametrize("f0", [95.0, 140.0, 220.0, 330.0, 480.0])
def test_median_f0(engine: str, f0: float) -> None:
    analysis = analyze_f0(padded(voice(f0)), SAMPLE_RATE, engine=engine)
    assert analysis.median_f0 == pytest.approx(f0, rel=0.015)
    assert analysis.reliable
    assert analysis.voiced_seconds == pytest.approx(1.0, abs=0.1)
    assert 0.6 < analysis.voiced_fraction < 0.8
    assert analysis.mean_strength > 0.9


@pytest.mark.parametrize("sample_rate", [8000, 11000, 22000, 44100, 48000])
def test_median_f0_at_other_sample_rates(sample_rate: int) -> None:
    samples = voice(310.0, 0.6, sample_rate)
    analysis = analyze_f0(samples, sample_rate, engine=ENGINE_NUMPY)
    assert analysis.median_f0 == pytest.approx(310.0, rel=0.015)
    assert analysis.reliable


def test_analysis_respects_floor_and_ceiling() -> None:
    samples = voice(450.0)
    assert analyze_f0(samples, SAMPLE_RATE, 75.0, 600.0).median_f0 == pytest.approx(
        450.0, rel=0.015
    )
    # A voice above the ceiling can not be reported at its true pitch.
    analysis = analyze_f0(samples, SAMPLE_RATE, 75.0, 400.0, engine=ENGINE_NUMPY)
    assert analysis.median_f0 is None or analysis.median_f0 < 400.0


def test_noise_has_no_reliable_pitch(engine: str) -> None:
    analysis = analyze_f0(noise(), SAMPLE_RATE, engine=engine)
    assert not analysis.reliable


def test_silence_has_no_pitch(engine: str) -> None:
    analysis = analyze_f0(np.zeros(SAMPLE_RATE), SAMPLE_RATE, engine=engine)
    assert analysis.median_f0 is None
    assert analysis.voiced_seconds == 0.0
    assert not analysis.reliable


def test_short_voiced_part_is_not_reliable(engine: str) -> None:
    samples = padded(voice(330.0, 0.06), 0.5)
    assert not analyze_f0(samples, SAMPLE_RATE, engine=engine).reliable


def test_adaptive_processes_high_voice(engine: str) -> None:
    samples = padded(voice(330.0))
    original = pcm(samples)
    result = AudioProcessor(BALANCED, engine).process(original, SAMPLE_RATE)

    assert result.processed
    assert result.decision is Decision.PROCESSED
    assert result.engine == engine
    assert result.pitch_shift == -4.0
    assert result.formant_ratio == 0.85
    assert result.analysis is not None
    assert result.analysis.median_f0 == pytest.approx(330.0, rel=0.015)
    assert result.processing_seconds > 0

    # Same duration, so the audio metadata stays valid.
    assert len(result.audio) == len(original)
    assert result.audio != original
    expected = 330.0 * 2 ** (-4 / 12)
    assert median_f0(pcm16_to_float(result.audio)) == pytest.approx(expected, rel=0.015)


@pytest.mark.parametrize("semitones", [-6.0, -2.0, 3.0])
def test_pitch_shift_amount(engine: str, semitones: float) -> None:
    settings = replace(ALWAYS, pitch_shift=semitones)
    result = AudioProcessor(settings, engine).process(pcm(voice(300.0)), SAMPLE_RATE)
    expected = 300.0 * 2 ** (semitones / 12)
    assert median_f0(pcm16_to_float(result.audio)) == pytest.approx(expected, rel=0.015)


def test_adaptive_keeps_low_voice(engine: str) -> None:
    original = pcm(padded(voice(190.0)))
    result = AudioProcessor(BALANCED, engine).process(original, SAMPLE_RATE)

    assert not result.processed
    assert result.decision is Decision.BELOW_THRESHOLD
    assert result.audio is original
    assert result.pitch_shift == 0.0
    assert result.formant_ratio == 1.0
    assert result.analysis is not None
    assert result.analysis.median_f0 == pytest.approx(190.0, rel=0.015)


def test_adaptive_threshold_is_inclusive() -> None:
    samples = pcm(voice(300.0, vibrato=0.0))
    measured = median_f0(pcm16_to_float(samples))
    at_threshold = replace(BALANCED, f0_threshold=math.floor(measured))
    above = replace(BALANCED, f0_threshold=math.ceil(measured) + 1.0)
    assert (
        AudioProcessor(at_threshold, ENGINE_NUMPY)
        .process(samples, SAMPLE_RATE)
        .processed
    )
    assert (
        not AudioProcessor(above, ENGINE_NUMPY).process(samples, SAMPLE_RATE).processed
    )


def test_adaptive_keeps_audio_without_reliable_pitch(engine: str) -> None:
    original = pcm(noise())
    result = AudioProcessor(BALANCED, engine).process(original, SAMPLE_RATE)
    assert not result.processed
    assert result.decision is Decision.UNRELIABLE_F0
    assert result.audio is original


def test_always_processes_low_voice(engine: str) -> None:
    settings = replace(BALANCED, mode=ProcessingMode.ALWAYS)
    result = AudioProcessor(settings, engine).process(pcm(voice(150.0)), SAMPLE_RATE)
    assert result.processed
    expected = 150.0 * 2 ** (-4 / 12)
    assert median_f0(pcm16_to_float(result.audio)) == pytest.approx(expected, rel=0.015)


def test_always_processes_audio_without_pitch(engine: str) -> None:
    settings = replace(BALANCED, mode=ProcessingMode.ALWAYS)
    original = pcm(noise())
    result = AudioProcessor(settings, engine).process(original, SAMPLE_RATE)
    assert result.processed
    assert len(result.audio) == len(original)


def test_disabled_returns_audio_untouched(engine: str) -> None:
    settings = replace(BALANCED, mode=ProcessingMode.DISABLED)
    original = pcm(voice(330.0))
    result = AudioProcessor(settings, engine).process(original, SAMPLE_RATE)
    assert not result.processed
    assert result.decision is Decision.DISABLED
    assert result.audio is original
    assert result.analysis is None


def test_too_short_recording_is_kept(engine: str) -> None:
    original = pcm(voice(330.0, 0.05))
    result = AudioProcessor(BALANCED, engine).process(original, SAMPLE_RATE)
    assert result.decision is Decision.TOO_SHORT
    assert result.audio is original
    assert AudioProcessor(BALANCED, engine).process(b"", SAMPLE_RATE).audio == b""


def test_nothing_to_change_keeps_audio(engine: str) -> None:
    original = pcm(voice(330.0))
    result = AudioProcessor(ALWAYS, engine).process(original, SAMPLE_RATE)
    assert result.decision is Decision.NO_CHANGE
    assert result.audio is original


@pytest.mark.parametrize("ratio", [0.75, 0.85, 1.2])
def test_formant_shift_is_independent_of_pitch(engine: str, ratio: float) -> None:
    samples = voice(110.0, 1.2)
    before = spectral_peak(samples, 400.0, 1000.0)
    assert before == pytest.approx(700.0, rel=0.05)

    settings = replace(ALWAYS, formant_ratio=ratio)
    result = AudioProcessor(settings, engine).process(pcm(samples), SAMPLE_RATE)
    output = pcm16_to_float(result.audio)

    assert spectral_peak(output, 400.0, 1000.0) == pytest.approx(
        before * ratio, rel=0.05
    )
    assert median_f0(output) == pytest.approx(110.0, rel=0.015)
    assert output.size == samples.size


@pytest.mark.parametrize("semitones", [-4.0, 3.0])
def test_pitch_shift_keeps_formants(engine: str, semitones: float) -> None:
    samples = voice(110.0, 1.2)
    before = spectral_peak(samples, 400.0, 1000.0)

    settings = replace(ALWAYS, pitch_shift=semitones)
    result = AudioProcessor(settings, engine).process(pcm(samples), SAMPLE_RATE)
    output = pcm16_to_float(result.audio)

    assert spectral_peak(output, 400.0, 1000.0) == pytest.approx(before, rel=0.06)
    assert median_f0(output) == pytest.approx(110.0 * 2 ** (semitones / 12), rel=0.015)


@pytest.mark.parametrize("factor", [0.75, 1.25, 1.5])
def test_duration_factor_keeps_pitch(engine: str, factor: float) -> None:
    samples = voice(300.0)
    settings = replace(ALWAYS, duration_factor=factor)
    result = AudioProcessor(settings, engine).process(pcm(samples), SAMPLE_RATE)
    output = pcm16_to_float(result.audio)

    assert result.duration_factor == factor
    assert output.size == pytest.approx(samples.size * factor, rel=0.01)
    assert median_f0(output) == pytest.approx(300.0, rel=0.015)


def test_pitch_shift_does_not_change_duration(engine: str) -> None:
    samples = voice(300.0)
    for settings in (
        replace(ALWAYS, pitch_shift=-6.0),
        replace(ALWAYS, pitch_shift=-6.0, formant_ratio=0.75),
    ):
        result = AudioProcessor(settings, engine).process(pcm(samples), SAMPLE_RATE)
        assert len(result.audio) == samples.size * 2


@pytest.mark.parametrize("sample_rate", [8000, 22000, 48000])
def test_processing_at_other_sample_rates(sample_rate: int) -> None:
    samples = voice(320.0, 0.8, sample_rate)
    result = AudioProcessor(BALANCED, ENGINE_NUMPY).process(pcm(samples), sample_rate)
    assert result.processed
    assert len(result.audio) == samples.size * 2
    assert median_f0(pcm16_to_float(result.audio), sample_rate) == pytest.approx(
        320.0 * 2 ** (-4 / 12), rel=0.015
    )


def test_resynthesis_reproduces_the_input_when_nothing_changes() -> None:
    samples = padded(np.concatenate((voice(330.0, 0.5), noise(0.3), voice(250.0, 0.5))))
    track = audio_processor._track_f0_numpy(samples, SAMPLE_RATE, 75.0, 600.0)
    output = audio_processor._shift_numpy(
        samples, SAMPLE_RATE, track, ProcessingSettings()
    )
    np.testing.assert_allclose(output, samples, atol=1e-12)


def test_loudness_is_preserved(engine: str) -> None:
    samples = padded(voice(330.0))
    result = AudioProcessor(BALANCED, engine).process(pcm(samples), SAMPLE_RATE)
    output = pcm16_to_float(result.audio)
    assert level_db(output) == pytest.approx(level_db(samples), abs=0.3)


@pytest.mark.parametrize("target", [-35.0, -20.0])
def test_volume_normalization(engine: str, target: float) -> None:
    settings = replace(BALANCED, normalize_volume=True, target_rms=target)
    result = AudioProcessor(settings, engine).process(pcm(voice(330.0)), SAMPLE_RATE)
    assert level_db(pcm16_to_float(result.audio)) == pytest.approx(target, abs=0.3)


def test_volume_normalization_alone() -> None:
    settings = replace(ALWAYS, normalize_volume=True, target_rms=-30.0)
    samples = voice(200.0)
    result = AudioProcessor(settings, ENGINE_NUMPY).process(pcm(samples), SAMPLE_RATE)
    output = pcm16_to_float(result.audio)
    assert result.processed
    assert level_db(output) == pytest.approx(-30.0, abs=0.1)
    # Only the level changed.
    np.testing.assert_allclose(
        output / np.max(np.abs(output)), samples / np.max(np.abs(samples)), atol=1e-3
    )


def test_normalization_does_not_clip() -> None:
    # A single click needs far more headroom than its RMS level suggests.
    samples = np.zeros(SAMPLE_RATE)
    samples[::800] = 0.5
    settings = replace(ALWAYS, normalize_volume=True, target_rms=-10.0)
    result = AudioProcessor(settings, ENGINE_NUMPY).process(pcm(samples), SAMPLE_RATE)
    output = pcm16_to_float(result.audio)
    assert np.max(np.abs(output)) == pytest.approx(0.99, abs=0.001)


def test_normalization_leaves_silence_alone() -> None:
    settings = replace(ALWAYS, normalize_volume=True)
    silence = bytes(SAMPLE_RATE * 2)
    result = AudioProcessor(settings, ENGINE_NUMPY).process(silence, SAMPLE_RATE)
    assert result.audio == silence


def test_high_pass_filter() -> None:
    time = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    samples = voice(330.0) + 0.2 * np.sin(2 * np.pi * 60.0 * time)
    settings = replace(ALWAYS, high_pass=200.0)
    result = AudioProcessor(settings, ENGINE_NUMPY).process(pcm(samples), SAMPLE_RATE)
    output = pcm16_to_float(result.audio)

    assert result.processed
    assert output.size == samples.size
    assert component_db(output, 60.0) < component_db(samples, 60.0) - 30.0
    assert component_db(output, 660.0) == pytest.approx(
        component_db(samples, 660.0), abs=0.5
    )


def test_low_pass_filter() -> None:
    time = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    samples = voice(330.0) + 0.1 * np.sin(2 * np.pi * 6000.0 * time)
    settings = replace(ALWAYS, low_pass=3000.0)
    result = AudioProcessor(settings, ENGINE_NUMPY).process(pcm(samples), SAMPLE_RATE)
    output = pcm16_to_float(result.audio)

    assert component_db(output, 6000.0) < component_db(samples, 6000.0) - 20.0
    assert component_db(output, 660.0) == pytest.approx(
        component_db(samples, 660.0), abs=0.5
    )


def test_filters_only_apply_to_processed_audio() -> None:
    settings = replace(BALANCED, high_pass=200.0, low_pass=3000.0)
    original = pcm(voice(190.0))
    result = AudioProcessor(settings, ENGINE_NUMPY).process(original, SAMPLE_RATE)
    assert result.audio is original


def test_split_and_join_wav() -> None:
    samples = voice(300.0, 0.1)
    data = wav(samples)
    container = split_wav(data)

    assert container is not None
    assert container.is_pcm16_mono
    assert container.sample_rate == SAMPLE_RATE
    assert container.pcm == pcm(samples)
    assert container.trailer == data[-12:]
    assert join_wav(container, container.pcm) == data

    shorter = container.pcm[: len(container.pcm) // 2]
    joined = join_wav(container, shorter)
    assert int.from_bytes(joined[4:8], "little") == len(joined) - 8
    with wave.open(io.BytesIO(joined)) as wav_file:
        assert wav_file.getframerate() == SAMPLE_RATE
        assert wav_file.getnframes() == len(shorter) // 2
        assert wav_file.readframes(wav_file.getnframes()) == shorter


def test_split_wav_written_by_the_wave_module() -> None:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(44100)
        wav_file.writeframes(bytes(400))
    container = split_wav(buffer.getvalue())
    assert container is not None
    assert (container.channels, container.sample_rate) == (2, 44100)
    assert not container.is_pcm16_mono
    assert container.pcm == bytes(400)
    assert container.trailer == b""


def test_split_wav_with_streaming_header() -> None:
    data = bytearray(wav(voice(300.0, 0.1))[:-12])
    payload = len(data) - 44
    # Writers that do not know the length in advance leave the sizes empty.
    data[4:8] = (0).to_bytes(4, "little")
    data[40:44] = (0).to_bytes(4, "little")
    container = split_wav(bytes(data))
    assert container is not None
    assert len(container.pcm) == payload
    assert container.trailer == b""


def test_split_wav_without_header() -> None:
    assert split_wav(pcm(voice(300.0, 0.1))) is None
    assert split_wav(b"") is None


@pytest.mark.parametrize(
    "data",
    [
        b"RIFF\x00\x00\x00\x00WAVE",
        b"RIFF\x24\x00\x00\x00WAVEdata\x04\x00\x00\x00abcd",
        b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00",
    ],
)
def test_split_malformed_wav(data: bytes) -> None:
    with pytest.raises(AudioProcessingError):
        split_wav(data)
