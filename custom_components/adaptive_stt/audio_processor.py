"""Local audio preprocessing for Adaptive STT.

This module is independent of Home Assistant. It only needs NumPy. If
Praat-Parselmouth is importable it can be used as an alternative engine for the
pitch analysis and the pitch/formant manipulation.

The fundamental frequency (F0) is used purely as an acoustic decision
criterion. Nothing in here tries to identify a speaker, an age or a gender.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import functools
import importlib
import math
import struct
import threading
import time
from types import ModuleType
from typing import Final

import numpy as np

SAMPLE_WIDTH: Final = 2

F0_THRESHOLD_RANGE: Final = (100.0, 500.0)
F0_FLOOR_RANGE: Final = (60.0, 250.0)
F0_CEILING_RANGE: Final = (400.0, 1000.0)
PITCH_SHIFT_RANGE: Final = (-12.0, 12.0)
FORMANT_RATIO_RANGE: Final = (0.60, 1.40)
DURATION_FACTOR_RANGE: Final = (0.75, 1.50)
TARGET_RMS_RANGE: Final = (-40.0, -10.0)
HIGH_PASS_RANGE: Final = (50.0, 300.0)
LOW_PASS_RANGE: Final = (3000.0, 7500.0)

DEFAULT_F0_FLOOR: Final = 75.0
DEFAULT_F0_CEILING: Final = 600.0
DEFAULT_TARGET_RMS: Final = -20.0

ENGINE_AUTO: Final = "auto"
ENGINE_NUMPY: Final = "numpy"
ENGINE_PARSELMOUTH: Final = "parselmouth"
ENGINES: Final = (ENGINE_AUTO, ENGINE_NUMPY, ENGINE_PARSELMOUTH)

# A low-pass cutoff has to stay clear of the Nyquist frequency, and the pitch
# ceiling needs a few samples per period to be measurable.
_MAX_LOW_PASS_NYQUIST_FRACTION: Final = 0.95
_MIN_SAMPLES_PER_PERIOD: Final = 4.0

# Pitch detection (autocorrelation method after Boersma, 1993).
_VOICING_THRESHOLD: Final = 0.45
_SILENCE_THRESHOLD: Final = 0.03
_OCTAVE_COST: Final = 0.01
_PERIODS_PER_WINDOW: Final = 3.0
_MAX_HOP_SECONDS: Final = 0.010
_FRAME_BLOCK: Final = 256
_MIN_LAG_RATE: Final = 32000.0
_MIN_PITCH_BAND: Final = 1000.0
_PITCH_BAND_HARMONICS: Final = 3.0
_OCTAVE_JUMP_FACTOR: Final = 1.6

# When is a pitch measurement good enough to base a decision on.
MIN_VOICED_SECONDS: Final = 0.10
MIN_MEAN_STRENGTH: Final = 0.60
MAX_F0_SPREAD_SEMITONES: Final = 12.0

# Overlap-add resynthesis.
_UNVOICED_MARK_SECONDS: Final = 0.005
_MIN_MARK_CORRELATION: Final = 0.3
_DELAY_TAPS: Final = 16
_DELAY_PHASES: Final = 32
_RESAMPLE_PAD_SECONDS: Final = 0.02
_FILTER_PAD_SECONDS: Final = 0.05
_FILTER_ORDER: Final = 4
_PEAK_LIMIT: Final = 0.99
_SILENCE_RMS: Final = 1e-6

_PRAAT_LOCK = threading.Lock()


class AudioProcessingError(Exception):
    """Raised when audio can not be processed."""


class InvalidSettingsError(ValueError):
    """Raised when processing settings are not usable."""

    def __init__(self, issue: SettingsIssue) -> None:
        """Initialize the error."""
        super().__init__(issue.message)
        self.issue = issue


class ProcessingMode(StrEnum):
    """When the audio is modified."""

    DISABLED = "disabled"
    ALWAYS = "always"
    ADAPTIVE = "adaptive"


class Decision(StrEnum):
    """Why audio was, or was not, modified."""

    PROCESSED = "processed"
    DISABLED = "disabled"
    BELOW_THRESHOLD = "below_threshold"
    UNRELIABLE_F0 = "unreliable_f0"
    TOO_SHORT = "too_short"
    NO_CHANGE = "no_change"


@dataclass(frozen=True, slots=True)
class SettingsIssue:
    """A problem with one of the settings."""

    field: str
    code: str
    message: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ProcessingSettings:
    """Everything that controls the audio processing."""

    mode: ProcessingMode = ProcessingMode.ADAPTIVE
    f0_threshold: float = 260.0
    f0_floor: float = DEFAULT_F0_FLOOR
    f0_ceiling: float = DEFAULT_F0_CEILING
    pitch_shift: float = 0.0
    formant_ratio: float = 1.0
    duration_factor: float = 1.0
    normalize_volume: bool = False
    target_rms: float = DEFAULT_TARGET_RMS
    high_pass: float | None = None
    low_pass: float | None = None

    @property
    def pitch_ratio(self) -> float:
        """Return the frequency ratio of the pitch shift."""
        return semitones_to_ratio(self.pitch_shift)

    @property
    def changes_voice(self) -> bool:
        """Return if pitch, formants or duration are modified."""
        return (
            self.pitch_shift != 0.0
            or self.formant_ratio != 1.0
            or self.duration_factor != 1.0
        )

    @property
    def changes_audio(self) -> bool:
        """Return if processing can alter the audio at all."""
        return (
            self.changes_voice
            or self.normalize_volume
            or self.high_pass is not None
            or self.low_pass is not None
        )

    def issues(self, sample_rate: int | None = None) -> list[SettingsIssue]:
        """Return all problems, optionally for a specific sample rate."""
        found: list[SettingsIssue] = []

        def check(field: str, value: float, limits: tuple[float, float]) -> None:
            if not math.isfinite(value) or not limits[0] <= value <= limits[1]:
                found.append(
                    SettingsIssue(
                        field,
                        "out_of_range",
                        f"{field} must be between {limits[0]:g} and {limits[1]:g}",
                    )
                )

        check("f0_threshold", self.f0_threshold, F0_THRESHOLD_RANGE)
        check("f0_floor", self.f0_floor, F0_FLOOR_RANGE)
        check("f0_ceiling", self.f0_ceiling, F0_CEILING_RANGE)
        check("pitch_shift", self.pitch_shift, PITCH_SHIFT_RANGE)
        check("formant_ratio", self.formant_ratio, FORMANT_RATIO_RANGE)
        check("duration_factor", self.duration_factor, DURATION_FACTOR_RANGE)
        check("target_rms", self.target_rms, TARGET_RMS_RANGE)
        if self.high_pass is not None:
            check("high_pass", self.high_pass, HIGH_PASS_RANGE)
        if self.low_pass is not None:
            check("low_pass", self.low_pass, LOW_PASS_RANGE)
        if found:
            return found

        if self.mode is ProcessingMode.ADAPTIVE and not (
            self.f0_floor < self.f0_threshold < self.f0_ceiling
        ):
            found.append(
                SettingsIssue(
                    "f0_threshold",
                    "threshold_outside_analysis_range",
                    "f0_threshold must lie between f0_floor and f0_ceiling",
                )
            )

        if sample_rate is not None:
            nyquist = sample_rate / 2
            if self.f0_ceiling > sample_rate / _MIN_SAMPLES_PER_PERIOD:
                found.append(
                    SettingsIssue(
                        "f0_ceiling",
                        "ceiling_too_high_for_sample_rate",
                        f"f0_ceiling is too high for a sample rate of {sample_rate} Hz",
                    )
                )
            if (
                self.low_pass is not None
                and self.low_pass > nyquist * _MAX_LOW_PASS_NYQUIST_FRACTION
            ):
                found.append(
                    SettingsIssue(
                        "low_pass",
                        "low_pass_too_high_for_sample_rate",
                        f"low_pass is too high for a sample rate of {sample_rate} Hz",
                    )
                )
        return found

    def validate(self, sample_rate: int | None = None) -> None:
        """Raise InvalidSettingsError if the settings can not be used."""
        if found := self.issues(sample_rate):
            raise InvalidSettingsError(found[0])

    def supports_sample_rate(self, sample_rate: int) -> bool:
        """Return if audio with this sample rate can be processed."""
        return not self.issues(sample_rate)


@dataclass(frozen=True, slots=True)
class F0Analysis:
    """Summary of a pitch analysis."""

    median_f0: float | None
    voiced_seconds: float
    voiced_fraction: float
    mean_strength: float
    reliable: bool


@dataclass(frozen=True, slots=True)
class ProcessingResult:
    """Outcome of processing one recording."""

    audio: bytes
    processed: bool
    decision: Decision
    analysis: F0Analysis | None
    pitch_shift: float
    formant_ratio: float
    duration_factor: float
    engine: str
    processing_seconds: float


@dataclass(frozen=True, slots=True)
class WavContainer:
    """A RIFF/WAVE file split into its container and its samples."""

    header: bytes
    pcm: bytes
    trailer: bytes
    audio_format: int
    channels: int
    sample_rate: int
    sample_width: int

    @property
    def is_pcm16_mono(self) -> bool:
        """Return if the samples are 16-bit mono PCM."""
        return self.audio_format == 1 and self.channels == 1 and self.sample_width == 2


@dataclass(slots=True)
class _PitchTrack:
    """Frame-wise pitch measurement. A frequency of zero means unvoiced."""

    times: np.ndarray
    f0: np.ndarray
    strength: np.ndarray
    hop_seconds: float
    praat_pitch: object | None = None


def semitones_to_ratio(semitones: float) -> float:
    """Convert a pitch interval in semitones into a frequency ratio."""
    return 2.0 ** (semitones / 12.0)


def parselmouth_available() -> bool:
    """Return if Praat-Parselmouth can be imported."""
    return _parselmouth() is not None


def resolve_engine(engine: str = ENGINE_AUTO) -> str:
    """Return the concrete engine for a requested engine name."""
    if engine not in ENGINES:
        raise AudioProcessingError(f"Unknown engine: {engine}")
    if engine == ENGINE_AUTO:
        return ENGINE_PARSELMOUTH if parselmouth_available() else ENGINE_NUMPY
    if engine == ENGINE_PARSELMOUTH and not parselmouth_available():
        raise AudioProcessingError("Praat-Parselmouth is not installed")
    return engine


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    """Convert little endian 16-bit PCM into floats between -1 and 1."""
    usable = len(pcm) - (len(pcm) % SAMPLE_WIDTH)
    return np.frombuffer(pcm, dtype="<i2", count=usable // SAMPLE_WIDTH) / 32768.0


def float_to_pcm16(samples: np.ndarray) -> bytes:
    """Convert floats between -1 and 1 into little endian 16-bit PCM."""
    scaled = np.clip(np.rint(samples * 32768.0), -32768, 32767)
    return scaled.astype("<i2").tobytes()


def split_wav(data: bytes) -> WavContainer | None:
    """Split a RIFF/WAVE file. Return None if the data is headerless audio."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None

    audio_format = channels = sample_rate = sample_width = None
    position = 12
    while position + 8 <= len(data):
        chunk_id = data[position : position + 4]
        (chunk_size,) = struct.unpack_from("<I", data, position + 4)
        body = position + 8

        if chunk_id == b"fmt ":
            if chunk_size < 16 or body + 16 > len(data):
                break
            audio_format, channels, sample_rate, _, _, bits = struct.unpack_from(
                "<HHIIHH", data, body
            )
            if audio_format == 0xFFFE and chunk_size >= 26:
                (audio_format,) = struct.unpack_from("<H", data, body + 24)
            sample_width = bits // 8
        elif chunk_id == b"data":
            if audio_format is None:
                break
            remaining = len(data) - body
            # Streaming writers leave the size at zero or at the maximum.
            size = chunk_size if 0 < chunk_size <= remaining else remaining
            return WavContainer(
                header=data[:body],
                pcm=data[body : body + size],
                trailer=data[body + size :],
                audio_format=audio_format,
                channels=channels,
                sample_rate=sample_rate,
                sample_width=sample_width,
            )

        position = body + chunk_size + (chunk_size & 1)

    raise AudioProcessingError("Malformed WAV container")


def join_wav(container: WavContainer, pcm: bytes) -> bytes:
    """Put samples back into their container and update the size fields."""
    header = bytearray(container.header)
    struct.pack_into("<I", header, len(header) - 4, len(pcm))
    total = len(header) + len(pcm) + len(container.trailer)
    struct.pack_into("<I", header, 4, total - 8)
    return bytes(header) + pcm + container.trailer


def analyze_f0(
    samples: np.ndarray,
    sample_rate: int,
    floor: float = DEFAULT_F0_FLOOR,
    ceiling: float = DEFAULT_F0_CEILING,
    engine: str = ENGINE_AUTO,
) -> F0Analysis:
    """Measure the median fundamental frequency of the voiced parts."""
    track = _track_f0(samples, sample_rate, floor, ceiling, resolve_engine(engine))
    return _summarize(track)


class AudioProcessor:
    """Apply the configured processing to recordings."""

    def __init__(self, settings: ProcessingSettings, engine: str = ENGINE_AUTO) -> None:
        """Initialize the processor."""
        if engine not in ENGINES:
            raise AudioProcessingError(f"Unknown engine: {engine}")
        settings.validate()
        self.settings = settings
        self._requested_engine = engine
        self._engine: str | None = None

    @property
    def engine(self) -> str:
        """Return the engine in use. May import Parselmouth on first access."""
        if self._engine is None:
            self._engine = resolve_engine(self._requested_engine)
        return self._engine

    def process(self, pcm: bytes, sample_rate: int) -> ProcessingResult:
        """Process 16-bit mono PCM. Blocking, so do not call it in an event loop."""
        started = time.perf_counter()
        settings = self.settings
        engine = self.engine

        def unchanged(
            decision: Decision, analysis: F0Analysis | None = None
        ) -> ProcessingResult:
            return ProcessingResult(
                audio=pcm,
                processed=False,
                decision=decision,
                analysis=analysis,
                pitch_shift=0.0,
                formant_ratio=1.0,
                duration_factor=1.0,
                engine=engine,
                processing_seconds=time.perf_counter() - started,
            )

        if settings.mode is ProcessingMode.DISABLED:
            return unchanged(Decision.DISABLED)

        settings.validate(sample_rate)
        samples = pcm16_to_float(pcm)
        if samples.size < _window_length(sample_rate, settings.f0_floor) * 2:
            return unchanged(Decision.TOO_SHORT)

        track = _track_f0(
            samples, sample_rate, settings.f0_floor, settings.f0_ceiling, engine
        )
        analysis = _summarize(track)

        if settings.mode is ProcessingMode.ADAPTIVE:
            if not analysis.reliable or analysis.median_f0 is None:
                return unchanged(Decision.UNRELIABLE_F0, analysis)
            if analysis.median_f0 < settings.f0_threshold:
                return unchanged(Decision.BELOW_THRESHOLD, analysis)

        if not settings.changes_audio:
            return unchanged(Decision.NO_CHANGE, analysis)

        output = samples
        if settings.changes_voice:
            if engine == ENGINE_PARSELMOUTH:
                output = _shift_parselmouth(samples, sample_rate, track, settings)
            else:
                output = _shift_numpy(samples, sample_rate, track, settings)
            output = _match_rms(output, _rms(samples))

        if settings.high_pass is not None or settings.low_pass is not None:
            output = _filter(output, sample_rate, settings.high_pass, settings.low_pass)

        if settings.normalize_volume:
            output = _match_rms(output, 10.0 ** (settings.target_rms / 20.0))

        output = _limit_peak(output)
        if not np.all(np.isfinite(output)):
            raise AudioProcessingError("Processing produced invalid samples")

        return ProcessingResult(
            audio=float_to_pcm16(output),
            processed=True,
            decision=Decision.PROCESSED,
            analysis=analysis,
            pitch_shift=settings.pitch_shift,
            formant_ratio=settings.formant_ratio,
            duration_factor=settings.duration_factor,
            engine=engine,
            processing_seconds=time.perf_counter() - started,
        )


@functools.cache
def _parselmouth() -> ModuleType | None:
    """Import Parselmouth once and remember the outcome."""
    try:
        module = importlib.import_module("parselmouth")
        importlib.import_module("parselmouth.praat")
    except ImportError:
        return None
    return module


def _window_length(sample_rate: int, floor: float) -> int:
    """Return the analysis window in samples."""
    return round(_PERIODS_PER_WINDOW * sample_rate / floor)


def _rms(samples: np.ndarray) -> float:
    """Return the root mean square level."""
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples))))


def _match_rms(samples: np.ndarray, target: float) -> np.ndarray:
    """Scale samples to a level. Silence is left alone."""
    level = _rms(samples)
    if level < _SILENCE_RMS or target < _SILENCE_RMS:
        return samples
    return samples * (target / level)


def _limit_peak(samples: np.ndarray) -> np.ndarray:
    """Scale the signal down if it would clip."""
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > _PEAK_LIMIT:
        return samples * (_PEAK_LIMIT / peak)
    return samples


def _summarize(track: _PitchTrack) -> F0Analysis:
    """Condense a pitch track into the values a decision is based on."""
    voiced = track.f0 > 0
    count = int(np.count_nonzero(voiced))
    if count == 0:
        return F0Analysis(None, 0.0, 0.0, 0.0, False)

    values = track.f0[voiced]
    low, median, high = np.percentile(values, [25, 50, 75])
    voiced_seconds = count * track.hop_seconds
    mean_strength = float(np.mean(track.strength[voiced]))
    spread = 12.0 * math.log2(high / low)
    return F0Analysis(
        median_f0=float(median),
        voiced_seconds=voiced_seconds,
        voiced_fraction=count / track.f0.size,
        mean_strength=mean_strength,
        reliable=(
            voiced_seconds >= MIN_VOICED_SECONDS
            and mean_strength >= MIN_MEAN_STRENGTH
            and spread <= MAX_F0_SPREAD_SEMITONES
        ),
    )


def _track_f0(
    samples: np.ndarray, sample_rate: int, floor: float, ceiling: float, engine: str
) -> _PitchTrack:
    """Measure the pitch contour with the given engine."""
    if engine == ENGINE_PARSELMOUTH:
        return _track_f0_parselmouth(samples, sample_rate, floor, ceiling)
    return _track_f0_numpy(samples, sample_rate, floor, ceiling)


def _empty_track(hop_seconds: float) -> _PitchTrack:
    """Return a track without frames."""
    empty = np.zeros(0)
    return _PitchTrack(empty, empty, empty, hop_seconds)


def _track_f0_numpy(
    samples: np.ndarray, sample_rate: int, floor: float, ceiling: float
) -> _PitchTrack:
    """Autocorrelation pitch detection after Boersma (1993)."""
    window_length = _window_length(sample_rate, floor)
    hop = max(1, round(min(0.75 / floor, _MAX_HOP_SECONDS) * sample_rate))
    hop_seconds = hop / sample_rate
    if samples.size < window_length:
        return _empty_track(hop_seconds)

    centered = samples - np.mean(samples)
    global_peak = float(np.max(np.abs(centered)))
    frames = np.lib.stride_tricks.sliding_window_view(centered, window_length)[::hop]
    count = frames.shape[0]
    times = (np.arange(count) * hop + window_length / 2) / sample_rate
    f0 = np.zeros(count)
    strength = np.zeros(count)
    if global_peak < _SILENCE_RMS:
        return _PitchTrack(times, f0, strength, hop_seconds)

    fft_size = 1 << (window_length + math.ceil(sample_rate / floor) + 1).bit_length()
    window = np.hanning(window_length)

    # Only the lower harmonics are needed to find the period. Dropping the rest
    # and evaluating the autocorrelation on a finer grid keeps its peaks smooth
    # enough to compare a period with its multiples.
    fine_size = fft_size
    while sample_rate * fine_size / fft_size < _MIN_LAG_RATE:
        fine_size *= 2
    fine_rate = sample_rate * fine_size / fft_size
    frequencies = np.fft.rfftfreq(fft_size, 1.0 / sample_rate)
    cutoff = max(_MIN_PITCH_BAND, _PITCH_BAND_HARMONICS * ceiling)
    weight = 0.5 + 0.5 * np.cos(
        np.pi * np.clip((frequencies - cutoff) / (0.5 * cutoff), 0.0, 1.0)
    )

    lag_min = max(2, math.floor(fine_rate / ceiling))
    lag_max = math.ceil(fine_rate / floor)
    lags = np.arange(lag_min, lag_max + 1)
    octave_cost = _OCTAVE_COST * np.log2(floor * lags / fine_rate)
    silence_scale = _SILENCE_THRESHOLD / (1.0 + _VOICING_THRESHOLD)

    # Dividing by the autocorrelation of the window removes its tapering.
    window_power = np.abs(np.fft.rfft(window, fft_size)) ** 2
    window_ac = np.fft.irfft(window_power, fine_size)[: lag_max + 2]
    window_ac /= window_ac[0]

    for start in range(0, count, _FRAME_BLOCK):
        block = frames[start : start + _FRAME_BLOCK]
        block = block - np.mean(block, axis=1, keepdims=True)
        local_peak = np.max(np.abs(block), axis=1)

        spectrum = np.fft.rfft(block * window, fft_size, axis=1)
        power = (spectrum.real**2 + spectrum.imag**2) * weight
        ac = np.fft.irfft(power, fine_size, axis=1)[:, : lag_max + 2]
        energy = ac[:, 0]
        audible = energy > 1e-12
        ac = ac / np.where(audible, energy, 1.0)[:, None] / window_ac

        # Every local maximum is a candidate period. Parabolic interpolation
        # refines its lag and its height.
        before = ac[:, lag_min - 1 : lag_max]
        at = ac[:, lag_min : lag_max + 1]
        after = ac[:, lag_min + 1 : lag_max + 2]
        is_peak = (at > before) & (at >= after)
        curvature = np.where(is_peak, before - 2.0 * at + after, -1.0)
        offset = np.where(is_peak, 0.5 * (before - after) / curvature, 0.0)
        height = at - 0.25 * (before - after) * offset
        score = np.where(is_peak, height - octave_cost, -np.inf)

        best = np.argmax(score, axis=1)
        rows = np.arange(block.shape[0])
        found = is_peak[rows, best]
        peak_height = np.clip(height[rows, best], 0.0, 1.0)
        period = lags[best] + offset[rows, best]

        unvoiced = _VOICING_THRESHOLD + np.maximum(
            0.0, 2.0 - (local_peak / global_peak) / silence_scale
        )
        voiced = audible & found & (peak_height > unvoiced)

        stop = start + block.shape[0]
        f0[start:stop] = np.where(voiced, fine_rate / period, 0.0)
        strength[start:stop] = np.where(voiced, peak_height, 0.0)

    _fix_octave_jumps(f0)
    return _PitchTrack(times, f0, strength, hop_seconds)


def _fix_octave_jumps(f0: np.ndarray, radius: int = 5) -> None:
    """Move isolated octave errors back towards their neighbourhood, in place."""
    voiced = np.flatnonzero(f0 > 0)
    if voiced.size < 3:
        return
    values = f0[voiced]
    padded = np.pad(values, radius, mode="edge")
    local = np.median(
        np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1), axis=1
    )
    ratio = values / local
    values = np.where(ratio > _OCTAVE_JUMP_FACTOR, values / 2.0, values)
    values = np.where(ratio < 1.0 / _OCTAVE_JUMP_FACTOR, values * 2.0, values)
    f0[voiced] = values


def _track_f0_parselmouth(
    samples: np.ndarray, sample_rate: int, floor: float, ceiling: float
) -> _PitchTrack:
    """Pitch detection with Praat."""
    parselmouth = _parselmouth()
    if parselmouth is None:
        raise AudioProcessingError("Praat-Parselmouth is not installed")

    hop_seconds = 0.8 / floor
    with _PRAAT_LOCK:
        sound = parselmouth.Sound(samples, sampling_frequency=float(sample_rate))
        try:
            pitch = sound.to_pitch(
                time_step=hop_seconds, pitch_floor=floor, pitch_ceiling=ceiling
            )
        except parselmouth.PraatError:
            # Praat refuses recordings shorter than its analysis window.
            return _empty_track(hop_seconds)
        selected = pitch.selected_array
        return _PitchTrack(
            times=np.asarray(pitch.xs(), dtype=float),
            f0=np.nan_to_num(np.asarray(selected["frequency"], dtype=float)),
            strength=np.nan_to_num(np.asarray(selected["strength"], dtype=float)),
            hop_seconds=hop_seconds,
            praat_pitch=pitch,
        )


def _shift_parselmouth(
    samples: np.ndarray,
    sample_rate: int,
    track: _PitchTrack,
    settings: ProcessingSettings,
) -> np.ndarray:
    """Change pitch, formants and duration with Praat's overlap-add resynthesis."""
    parselmouth = _parselmouth()
    if parselmouth is None or track.praat_pitch is None:
        raise AudioProcessingError("Praat-Parselmouth is not available")

    voiced = track.f0[track.f0 > 0]
    if voiced.size == 0:
        # Without a pitch Praat can not resynthesize; only the spectrum and the
        # duration can be changed.
        return _shift_numpy(samples, sample_rate, track, settings)

    new_median = 0.0
    if settings.pitch_shift != 0.0:
        new_median = float(np.median(voiced)) * settings.pitch_ratio

    with _PRAAT_LOCK:
        sound = parselmouth.Sound(samples, sampling_frequency=float(sample_rate))
        try:
            changed = parselmouth.praat.call(
                [sound, track.praat_pitch],
                "Change gender",
                settings.formant_ratio,
                new_median,
                1.0,
                settings.duration_factor,
            )
        except parselmouth.PraatError as err:
            raise AudioProcessingError(f"Praat failed: {err}") from err
        return np.array(changed.values[0], dtype=float)


def _shift_numpy(
    samples: np.ndarray,
    sample_rate: int,
    track: _PitchTrack,
    settings: ProcessingSettings,
) -> np.ndarray:
    """Change pitch, formants and duration independently of each other.

    Resampling moves the whole spectrum, formants included, by the formant
    ratio. Pitch-synchronous overlap-add then sets pitch and duration to their
    targets without touching the spectral envelope again.
    """
    formant_ratio = settings.formant_ratio
    stretched = samples
    if formant_ratio != 1.0:
        stretched = _resample(samples, sample_rate, 1.0 / formant_ratio)

    # The effective ratio follows from the rounded length of the resampled signal.
    effective = samples.size / stretched.size
    centers, offsets, pitched = _pitch_marks(
        stretched, sample_rate, track.times / effective, track.f0 * effective
    )
    return _overlap_add(
        stretched,
        centers,
        offsets,
        pitched,
        pitch_scale=settings.pitch_ratio / effective,
        time_scale=settings.duration_factor * effective,
        length=max(1, round(samples.size * settings.duration_factor)),
    )


def _resample(samples: np.ndarray, sample_rate: int, factor: float) -> np.ndarray:
    """Band-limited resampling to `factor` times the original length."""
    pad = min(samples.size - 1, round(_RESAMPLE_PAD_SECONDS * sample_rate))
    padded = np.pad(samples, pad, mode="reflect") if pad > 0 else samples
    length = max(2, round(padded.size * factor))

    spectrum = np.fft.rfft(padded)
    bins = length // 2 + 1
    resized = np.zeros(bins, dtype=complex)
    keep = min(bins, spectrum.size)
    resized[:keep] = spectrum[:keep]
    result = np.fft.irfft(resized, length) * (length / padded.size)

    start = round(pad * factor)
    return result[start : start + max(1, round(samples.size * factor))]


def _filter(
    samples: np.ndarray,
    sample_rate: int,
    high_pass: float | None,
    low_pass: float | None,
) -> np.ndarray:
    """Zero-phase Butterworth-shaped filtering in the frequency domain."""
    pad = round(_FILTER_PAD_SECONDS * sample_rate)
    padded = np.pad(samples, pad)
    spectrum = np.fft.rfft(padded)
    frequencies = np.fft.rfftfreq(padded.size, 1.0 / sample_rate)
    gain = np.ones(frequencies.size)
    power = 2 * _FILTER_ORDER

    if high_pass is not None:
        gain[0] = 0.0
        gain[1:] /= np.sqrt(1.0 + (high_pass / frequencies[1:]) ** power)
    if low_pass is not None:
        gain /= np.sqrt(1.0 + (frequencies / low_pass) ** power)

    return np.fft.irfft(spectrum * gain, padded.size)[pad : pad + samples.size]


def _voiced_runs(f0: np.ndarray) -> list[tuple[int, int]]:
    """Return first and last frame index of every run of voiced frames."""
    voiced = np.concatenate(([False], f0 > 0, [False]))
    edges = np.flatnonzero(voiced[1:] != voiced[:-1])
    return [
        (int(first), int(last) - 1)
        for first, last in zip(edges[::2], edges[1::2], strict=True)
    ]


def _period_lag(
    signal: np.ndarray, center: int, period: float, direction: int
) -> float:
    """Measure the distance to the neighbouring period by cross-correlation.

    The result has sub-sample precision. Rounding it would turn into audible
    jitter once the periods are moved apart or together.
    """
    expected = direction * period
    half = max(1, round(period / 2))
    shortest = max(1, math.floor(0.8 * period))
    longest = max(shortest, math.ceil(1.25 * period))

    first = center + shortest if direction > 0 else center - longest
    last = first + longest - shortest
    if center - half < 0 or first - half < 0:
        return expected
    if center + half > signal.size or last + half > signal.size:
        return expected

    reference = signal[center - half : center + half]
    candidates = np.lib.stride_tricks.sliding_window_view(
        signal[first - half : last + half], 2 * half
    )
    energy = np.einsum("ij,ij->i", candidates, candidates) * float(
        reference @ reference
    )
    correlation = (candidates @ reference) / np.sqrt(np.maximum(energy, 1e-24))
    best = int(np.argmax(correlation))
    if correlation[best] < _MIN_MARK_CORRELATION:
        return expected

    offset = 0.0
    if 0 < best < correlation.size - 1:
        before, at, after = correlation[best - 1 : best + 2]
        curvature = before - 2.0 * at + after
        if curvature < 0:
            offset = 0.5 * (before - after) / curvature
    return first + best + offset - center


def _run_marks(
    signal: np.ndarray,
    sample_rate: int,
    centers: np.ndarray,
    f0: np.ndarray,
    half_hop: float,
) -> np.ndarray:
    """Place one mark per period in a run of voiced frames."""
    start = max(0, math.floor(centers[0] - half_hop))
    stop = min(signal.size - 1, math.ceil(centers[-1] + half_hop))
    if stop <= start:
        return np.zeros(0)

    def period_at(position: float) -> float:
        return sample_rate / float(np.interp(position, centers, f0))

    # Start at the strongest excursion in the middle and follow the periods
    # outwards in both directions.
    middle = (start + stop) / 2
    period = period_at(middle)
    low = max(start, math.floor(middle - period / 2))
    high = min(stop, math.ceil(middle + period / 2)) + 1
    anchor = float(low + int(np.argmax(np.abs(signal[low:high]))))

    marks = [anchor]
    for direction in (1, -1):
        mark = anchor
        while True:
            mark += _period_lag(signal, round(mark), period_at(mark), direction)
            if not start <= mark <= stop:
                break
            marks.append(mark)
    return np.sort(np.asarray(marks))


def _pitch_marks(
    signal: np.ndarray, sample_rate: int, times: np.ndarray, f0: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place one mark per glottal period in voiced parts, evenly spaced ones elsewhere.

    Returns the sample each mark is nearest to, how far the mark is away from
    that sample and, for every interval between two marks, whether it is one
    pitch period.
    """
    size = signal.size
    frame_centers = times * sample_rate
    half_hop = (
        (frame_centers[1] - frame_centers[0]) / 2 if frame_centers.size > 1 else 0.0
    )
    runs = [
        _run_marks(
            signal,
            sample_rate,
            frame_centers[first : last + 1],
            f0[first : last + 1],
            half_hop,
        )
        for first, last in _voiced_runs(f0)
    ]

    spacing = max(2, round(_UNVOICED_MARK_SECONDS * sample_rate))

    def fill(begin: int, end: int) -> np.ndarray:
        """Return evenly spaced marks strictly between two positions."""
        gaps = max(1, round((end - begin) / spacing))
        return np.rint(begin + (end - begin) * np.arange(1, gaps) / gaps)

    marks: list[np.ndarray] = [np.zeros(1)]
    pitched: list[np.ndarray] = []
    previous = 0
    for run in runs:
        run = run[np.rint(run) > previous]
        if run.size == 0:
            continue
        filler = fill(previous, round(run[0]))
        marks.extend((filler, run))
        pitched.append(np.zeros(filler.size + 1, dtype=bool))
        pitched.append(np.ones(run.size - 1, dtype=bool))
        previous = round(run[-1])

    if previous < size - 1:
        filler = fill(previous, size - 1)
        marks.extend((filler, np.array([size - 1.0])))
        pitched.append(np.zeros(filler.size + 1, dtype=bool))

    exact = np.concatenate(marks)
    centers = np.rint(exact).astype(np.int64)
    all_pitched = np.concatenate(pitched) if pitched else np.zeros(0, dtype=bool)
    return centers, exact - centers, all_pitched


@functools.cache
def _delay_kernels() -> np.ndarray:
    """Return windowed-sinc filters that delay by fractions of a sample."""
    taps = np.arange(_DELAY_TAPS) - (_DELAY_TAPS // 2 - 1)
    delays = np.arange(_DELAY_PHASES)[:, None] / _DELAY_PHASES
    distance = taps - delays
    window = 0.5 + 0.5 * np.cos(np.pi * np.clip(distance / (_DELAY_TAPS / 2), -1, 1))
    kernels = np.sinc(distance) * window
    return kernels / np.sum(kernels, axis=1, keepdims=True)


def _overlap_add(
    signal: np.ndarray,
    centers: np.ndarray,
    offsets: np.ndarray,
    pitched: np.ndarray,
    *,
    pitch_scale: float,
    time_scale: float,
    length: int,
) -> np.ndarray:
    """Pitch-synchronous overlap-add.

    Every grain spans from the previous to the next mark with a raised cosine
    on either side, so with both scales at one the input is reproduced exactly.
    """
    output = np.zeros(length)
    if centers.size < 2:
        return output

    last = centers.size - 1
    exact = centers + offsets
    lefts = np.diff(centers, prepend=centers[0])
    rights = np.diff(centers, append=centers[-1])
    kernels = _delay_kernels()
    lead = _DELAY_TAPS // 2 - 1
    rises: dict[int, np.ndarray] = {}
    falls: dict[int, np.ndarray] = {}

    def rise(size: int) -> np.ndarray:
        if (cached := rises.get(size)) is None:
            cached = rises[size] = 0.5 - 0.5 * np.cos(np.pi * np.arange(size) / size)
        return cached

    def fall(size: int) -> np.ndarray:
        if (cached := falls.get(size)) is None:
            cached = falls[size] = 0.5 + 0.5 * np.cos(np.pi * np.arange(size) / size)
        return cached

    def add(target: int, grain: np.ndarray) -> None:
        begin, end = max(target, 0), min(target + grain.size, length)
        if end > begin:
            output[begin:end] += grain[begin - target : end - target]

    position = float(exact[0]) * time_scale
    index = 0
    used = -1
    while position < length:
        source_position = position / time_scale
        while index < last and abs(exact[index + 1] - source_position) <= abs(
            exact[index] - source_position
        ):
            index += 1

        center = int(centers[index])
        left, right = int(lefts[index]), int(rights[index])
        is_pitched = index < last and bool(pitched[index])
        in_voiced = is_pitched or (index > 0 and bool(pitched[index - 1]))

        if index == used and not in_voiced and min(left, right) > 0:
            # A repeated grain of noise would sound tonal. Reversing it hides
            # the repetition.
            half = min(left, right)
            grain = signal[center - half : center + half][::-1] * np.concatenate(
                (rise(half), fall(half))
            )
            add(round(position) - half, grain)
        else:
            grain = signal[center - left : center + max(right, 1)] * np.concatenate(
                (rise(left), fall(max(right, 1)))
            )
            # The sample at `center` has to land on `target`.
            target = position - offsets[index] if in_voiced else round(position)
            whole = math.floor(target)
            phase = round((target - whole) * _DELAY_PHASES)
            if phase == _DELAY_PHASES:
                whole, phase = whole + 1, 0
            if phase:
                add(whole - left - lead, np.convolve(grain, kernels[phase]))
            else:
                add(whole - left, grain)
        used = index

        if index == last:
            break
        step = exact[index + 1] - exact[index]
        position += step / pitch_scale if is_pitched else step

    return output
