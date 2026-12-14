"""Synthetic audio for the tests."""

from __future__ import annotations

import numpy as np

from custom_components.adaptive_stt.audio_processor import float_to_pcm16

SAMPLE_RATE = 16000

# Centre frequency and bandwidth of the resonances of the synthetic voice.
FORMANTS = ((700.0, 130.0), (1220.0, 150.0), (2600.0, 200.0))


def voice(
    f0: float,
    seconds: float = 1.0,
    sample_rate: int = SAMPLE_RATE,
    *,
    formants: tuple[tuple[float, float], ...] = FORMANTS,
    vibrato: float = 0.02,
    level: float = 0.3,
) -> np.ndarray:
    """Return a vowel-like sound: harmonics of f0 shaped by fixed formants."""
    count = int(sample_rate * seconds)
    time = np.arange(count) / sample_rate
    contour = f0 * (1.0 + vibrato * np.sin(2.0 * np.pi * 4.0 * time))
    phase = 2.0 * np.pi * np.cumsum(contour) / sample_rate

    samples = np.zeros(count)
    harmonic = 1
    while harmonic * f0 * (1.0 + vibrato) < 0.45 * sample_rate:
        frequency = harmonic * contour
        gain = np.zeros(count)
        for centre, bandwidth in formants:
            gain += 1.0 / np.sqrt(1.0 + ((frequency - centre) / (bandwidth / 2)) ** 2)
        samples += gain / harmonic * np.cos(harmonic * phase)
        harmonic += 1

    fade = int(0.02 * sample_rate)
    samples[:fade] *= np.linspace(0.0, 1.0, fade)
    samples[-fade:] *= np.linspace(1.0, 0.0, fade)
    return level * samples / np.max(np.abs(samples))


def noise(
    seconds: float = 1.0, sample_rate: int = SAMPLE_RATE, level: float = 0.1
) -> np.ndarray:
    """Return white noise, which has no pitch."""
    generator = np.random.default_rng(1234)
    return level * generator.standard_normal(int(sample_rate * seconds)) / 3.0


def padded(samples: np.ndarray, seconds: float = 0.2) -> np.ndarray:
    """Surround a sound with silence, like a recording of a voice command."""
    silence = np.zeros(int(seconds * SAMPLE_RATE))
    return np.concatenate((silence, samples, silence))


def pcm(samples: np.ndarray) -> bytes:
    """Return samples as 16-bit PCM."""
    return float_to_pcm16(samples)


def wav(
    samples: np.ndarray, sample_rate: int = SAMPLE_RATE, channels: int = 1
) -> bytes:
    """Return samples as a WAV file with a trailing chunk after the audio."""
    data = pcm(samples)
    block = 2 * channels
    fmt = (
        b"fmt "
        + (16).to_bytes(4, "little")
        + (1).to_bytes(2, "little")
        + channels.to_bytes(2, "little")
        + sample_rate.to_bytes(4, "little")
        + (sample_rate * block).to_bytes(4, "little")
        + block.to_bytes(2, "little")
        + (16).to_bytes(2, "little")
    )
    trailer = b"LIST" + (4).to_bytes(4, "little") + b"INFO"
    body = b"WAVE" + fmt + b"data" + len(data).to_bytes(4, "little") + data + trailer
    return b"RIFF" + len(body).to_bytes(4, "little") + body


def spectral_peak(
    samples: np.ndarray, low: float, high: float, sample_rate: int = SAMPLE_RATE
) -> float:
    """Return the frequency of the strongest part of the smoothed spectrum.

    With a low pitch the harmonics are dense, so this finds a formant.
    """
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(samples.size))) ** 2
    frequencies = np.fft.rfftfreq(samples.size, 1.0 / sample_rate)
    width = int(300.0 / frequencies[1])
    kernel = np.hanning(width)
    smooth = np.convolve(spectrum, kernel / kernel.sum(), mode="same")
    band = (frequencies >= low) & (frequencies <= high)
    return float(frequencies[band][np.argmax(smooth[band])])
