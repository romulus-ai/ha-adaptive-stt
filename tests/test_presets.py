"""Tests for the presets."""

from __future__ import annotations

import pytest

from custom_components.adaptive_stt.audio_processor import (
    InvalidSettingsError,
    ProcessingMode,
    ProcessingSettings,
)
from custom_components.adaptive_stt.presets import (
    DEFAULT_PRESET,
    PRESET_EXPERT,
    PRESETS,
    Profile,
    profile_from_options,
    profile_to_options,
)


@pytest.mark.parametrize(
    ("name", "pitch_shift", "formant_ratio"),
    [("gentle", -2.0, 0.95), ("balanced", -4.0, 0.85), ("strong", -6.0, 0.75)],
)
def test_preset_values(name: str, pitch_shift: float, formant_ratio: float) -> None:
    profile = PRESETS[name]
    processing = profile.processing

    assert profile.preset == name
    assert processing.mode is ProcessingMode.ADAPTIVE
    assert processing.f0_threshold == 260.0
    assert processing.pitch_shift == pitch_shift
    assert processing.formant_ratio == formant_ratio
    assert processing.duration_factor == 1.0
    assert processing.normalize_volume is False
    assert processing.high_pass is None
    assert processing.low_pass is None
    assert profile.fallback_to_original is True
    assert profile.debug_recording is False
    assert processing.issues(16000) == []


def test_there_are_three_presets_and_gentle_is_the_default() -> None:
    assert list(PRESETS) == ["gentle", "balanced", "strong"]
    assert DEFAULT_PRESET == "gentle"
    assert profile_from_options({}) is PRESETS["gentle"]


@pytest.mark.parametrize("name", list(PRESETS))
def test_stored_preset_follows_its_definition(name: str) -> None:
    # Expert values that are still stored do not influence a preset.
    options = {"preset": name, "pitch_shift": 11.0, "debug_recording": True}
    assert profile_from_options(options) is PRESETS[name]


@pytest.mark.parametrize("name", list(PRESETS))
def test_preset_as_starting_point_for_expert_mode(name: str) -> None:
    options = profile_to_options(PRESETS[name])
    assert "high_pass" not in options
    assert "low_pass" not in options

    profile = profile_from_options({"preset": PRESET_EXPERT, **options})
    assert profile.preset == PRESET_EXPERT
    assert profile.processing == PRESETS[name].processing
    assert profile.fallback_to_original is True
    assert profile.debug_recording is False


def test_expert_options_round_trip() -> None:
    profile = Profile(
        preset=PRESET_EXPERT,
        processing=ProcessingSettings(
            mode=ProcessingMode.ALWAYS,
            f0_threshold=300.0,
            f0_floor=100.0,
            f0_ceiling=800.0,
            pitch_shift=3.5,
            formant_ratio=1.1,
            duration_factor=0.9,
            normalize_volume=True,
            target_rms=-25.0,
            high_pass=120.0,
            low_pass=5000.0,
        ),
        fallback_to_original=False,
        debug_recording=True,
    )
    options = profile_to_options(profile)
    assert options["high_pass"] == 120.0
    assert options["low_pass"] == 5000.0
    assert profile_from_options({"preset": PRESET_EXPERT, **options}) == profile


def test_expert_options_fall_back_to_defaults() -> None:
    profile = profile_from_options({"preset": PRESET_EXPERT, "pitch_shift": -3})
    gentle = PRESETS["gentle"].processing
    assert profile.processing.pitch_shift == -3.0
    assert profile.processing.formant_ratio == gentle.formant_ratio
    assert profile.processing.mode is ProcessingMode.ADAPTIVE
    assert profile.fallback_to_original is True
    assert profile.debug_recording is False


def test_invalid_options() -> None:
    with pytest.raises(ValueError, match="Unknown preset"):
        profile_from_options({"preset": "extreme"})
    with pytest.raises(InvalidSettingsError):
        profile_from_options({"preset": PRESET_EXPERT, "formant_ratio": 2.0})
    with pytest.raises(ValueError, match="sometimes"):
        profile_from_options({"preset": PRESET_EXPERT, "processing_mode": "sometimes"})
