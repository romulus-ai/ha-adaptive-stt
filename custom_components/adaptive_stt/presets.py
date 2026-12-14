"""Presets for Adaptive STT.

The presets are experimental starting points, not scientifically validated
optima. This module is independent of Home Assistant.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from .audio_processor import (
    DEFAULT_F0_CEILING,
    DEFAULT_F0_FLOOR,
    DEFAULT_TARGET_RMS,
    ProcessingMode,
    ProcessingSettings,
)
from .const import (
    CONF_DEBUG_RECORDING,
    CONF_DURATION_FACTOR,
    CONF_F0_CEILING,
    CONF_F0_FLOOR,
    CONF_F0_THRESHOLD,
    CONF_FALLBACK_TO_ORIGINAL,
    CONF_FORMANT_RATIO,
    CONF_HIGH_PASS,
    CONF_LOW_PASS,
    CONF_NORMALIZE_VOLUME,
    CONF_PITCH_SHIFT,
    CONF_PRESET,
    CONF_PROCESSING_MODE,
    CONF_TARGET_RMS,
)

PRESET_GENTLE: Final = "gentle"
PRESET_BALANCED: Final = "balanced"
PRESET_STRONG: Final = "strong"
PRESET_EXPERT: Final = "expert"

DEFAULT_PRESET: Final = PRESET_GENTLE
DEFAULT_F0_THRESHOLD: Final = 260.0


@dataclass(frozen=True, slots=True)
class Profile:
    """The complete behaviour of one Adaptive STT instance."""

    preset: str
    processing: ProcessingSettings
    fallback_to_original: bool = True
    debug_recording: bool = False


def _preset(name: str, pitch_shift: float, formant_ratio: float) -> Profile:
    """Build one of the built-in presets."""
    return Profile(
        preset=name,
        processing=ProcessingSettings(
            mode=ProcessingMode.ADAPTIVE,
            f0_threshold=DEFAULT_F0_THRESHOLD,
            f0_floor=DEFAULT_F0_FLOOR,
            f0_ceiling=DEFAULT_F0_CEILING,
            pitch_shift=pitch_shift,
            formant_ratio=formant_ratio,
            duration_factor=1.0,
            normalize_volume=False,
            target_rms=DEFAULT_TARGET_RMS,
            high_pass=None,
            low_pass=None,
        ),
        fallback_to_original=True,
        debug_recording=False,
    )


PRESETS: Final[dict[str, Profile]] = {
    PRESET_GENTLE: _preset(PRESET_GENTLE, -2.0, 0.95),
    PRESET_BALANCED: _preset(PRESET_BALANCED, -4.0, 0.85),
    PRESET_STRONG: _preset(PRESET_STRONG, -6.0, 0.75),
}


def profile_to_options(profile: Profile) -> dict[str, Any]:
    """Return the expert options that reproduce a profile."""
    processing = profile.processing
    options: dict[str, Any] = {
        CONF_PROCESSING_MODE: processing.mode.value,
        CONF_F0_THRESHOLD: processing.f0_threshold,
        CONF_F0_FLOOR: processing.f0_floor,
        CONF_F0_CEILING: processing.f0_ceiling,
        CONF_PITCH_SHIFT: processing.pitch_shift,
        CONF_FORMANT_RATIO: processing.formant_ratio,
        CONF_DURATION_FACTOR: processing.duration_factor,
        CONF_NORMALIZE_VOLUME: processing.normalize_volume,
        CONF_TARGET_RMS: processing.target_rms,
        CONF_FALLBACK_TO_ORIGINAL: profile.fallback_to_original,
        CONF_DEBUG_RECORDING: profile.debug_recording,
    }
    if processing.high_pass is not None:
        options[CONF_HIGH_PASS] = processing.high_pass
    if processing.low_pass is not None:
        options[CONF_LOW_PASS] = processing.low_pass
    return options


def profile_from_options(options: Mapping[str, Any]) -> Profile:
    """Build the profile stored in config entry options.

    Raises InvalidSettingsError or ValueError if the options are not usable.
    """
    preset = options.get(CONF_PRESET, DEFAULT_PRESET)
    if preset in PRESETS:
        return PRESETS[preset]
    if preset != PRESET_EXPERT:
        raise ValueError(f"Unknown preset: {preset}")

    defaults = profile_to_options(PRESETS[DEFAULT_PRESET])

    def number(key: str) -> float:
        return float(options.get(key, defaults[key]))

    def optional_number(key: str) -> float | None:
        value = options.get(key)
        return None if value is None else float(value)

    processing = ProcessingSettings(
        mode=ProcessingMode(options.get(CONF_PROCESSING_MODE, ProcessingMode.ADAPTIVE)),
        f0_threshold=number(CONF_F0_THRESHOLD),
        f0_floor=number(CONF_F0_FLOOR),
        f0_ceiling=number(CONF_F0_CEILING),
        pitch_shift=number(CONF_PITCH_SHIFT),
        formant_ratio=number(CONF_FORMANT_RATIO),
        duration_factor=number(CONF_DURATION_FACTOR),
        normalize_volume=bool(options.get(CONF_NORMALIZE_VOLUME, False)),
        target_rms=number(CONF_TARGET_RMS),
        high_pass=optional_number(CONF_HIGH_PASS),
        low_pass=optional_number(CONF_LOW_PASS),
    )
    processing.validate()
    return Profile(
        preset=PRESET_EXPERT,
        processing=processing,
        fallback_to_original=bool(options.get(CONF_FALLBACK_TO_ORIGINAL, True)),
        debug_recording=bool(options.get(CONF_DEBUG_RECORDING, False)),
    )
