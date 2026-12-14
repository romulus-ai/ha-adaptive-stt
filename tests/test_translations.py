"""Tests that keep the user interface texts consistent."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import pytest

from custom_components.adaptive_stt.audio_processor import Decision, ProcessingMode
from custom_components.adaptive_stt.config_flow import EXPERT_SCHEMA
from custom_components.adaptive_stt.const import (
    AUDIO_ORIGINAL,
    AUDIO_PROCESSED,
    DECISION_ERROR,
    DECISION_TOO_LONG,
    DECISION_UNSUPPORTED_FORMAT,
    EXPERT_BASE_CURRENT,
)
from custom_components.adaptive_stt.presets import PRESET_EXPERT, PRESETS
from custom_components.adaptive_stt.stt import _REQUEST_ATTRIBUTES

COMPONENT = Path(__file__).parent.parent / "custom_components" / "adaptive_stt"
LANGUAGES = ["en", "de"]


def load(name: str) -> dict[str, Any]:
    """Load a translation file."""
    return json.loads((COMPONENT / name).read_text(encoding="utf-8"))


def flatten(data: dict[str, Any], prefix: str = "") -> dict[str, str]:
    """Return all texts by their dotted key."""
    result: dict[str, str] = {}
    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            result.update(flatten(value, path))
        else:
            result[path] = value
    return result


def test_english_translation_matches_strings() -> None:
    assert load("translations/en.json") == load("strings.json")


def test_german_translation_is_complete() -> None:
    english = flatten(load("translations/en.json"))
    german = flatten(load("translations/de.json"))
    assert german.keys() == english.keys()
    for key, text in english.items():
        # Placeholders have to survive the translation.
        assert sorted(re.findall(r"{\w+}", german[key])) == sorted(
            re.findall(r"{\w+}", text)
        ), key


@pytest.mark.parametrize("language", LANGUAGES)
def test_config_and_options_flow_share_their_texts(language: str) -> None:
    data = load(f"translations/{language}.json")
    for step in ("expert_base", "expert"):
        assert data["config"]["step"][step] == data["options"]["step"][step]
    assert data["config"]["error"] == data["options"]["error"]
    assert data["config"]["abort"] == data["options"]["abort"]

    config_preview = data["config"]["step"]["preview"]
    options_preview = data["options"]["step"]["preview"]
    assert config_preview["description"] == options_preview["description"]
    assert set(config_preview["menu_options"]) == {
        "finish",
        "customize",
        "expert",
        "user",
    }
    assert set(options_preview["menu_options"]) == {
        "finish",
        "customize",
        "expert",
        "init",
    }


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_expert_field_is_described(language: str) -> None:
    step = load(f"translations/{language}.json")["config"]["step"]["expert"]
    fields = {str(key) for key in EXPERT_SCHEMA.schema}
    assert set(step["data"]) == fields
    assert set(step["data_description"]) == fields


@pytest.mark.parametrize("language", LANGUAGES)
def test_preview_uses_the_placeholders_the_flow_provides(language: str) -> None:
    description = load(f"translations/{language}.json")["config"]["step"]["preview"][
        "description"
    ]
    assert set(re.findall(r"{(\w+)}", description)) == {
        "chart",
        "voice_f0",
        "adapted_f0",
        "adult_limit",
        "adult_max",
    }


@pytest.mark.parametrize("language", LANGUAGES)
def test_selector_options_are_translated(language: str) -> None:
    selectors = load(f"translations/{language}.json")["selector"]
    assert list(selectors["preset"]["options"]) == [*PRESETS, PRESET_EXPERT]
    assert list(selectors["expert_base"]["options"]) == [EXPERT_BASE_CURRENT, *PRESETS]
    assert set(selectors["processing_mode"]["options"]) == {
        mode.value for mode in ProcessingMode
    }


@pytest.mark.parametrize("language", LANGUAGES)
def test_preset_labels_state_the_preset_values(language: str) -> None:
    labels = load(f"translations/{language}.json")["selector"]["preset"]["options"]
    for name, profile in PRESETS.items():
        label = labels[name].replace(",", ".")
        assert f"{profile.processing.pitch_shift:.0f} " in label
        assert f"{profile.processing.formant_ratio:.2f}" in label


@pytest.mark.parametrize("language", LANGUAGES)
def test_state_attributes_are_translated(language: str) -> None:
    attributes = load(f"translations/{language}.json")["entity"]["stt"]["adaptive_stt"][
        "state_attributes"
    ]
    assert set(attributes) == {"backend", "preset", *_REQUEST_ATTRIBUTES}
    assert set(attributes["preset"]["state"]) == {*PRESETS, PRESET_EXPERT}
    assert set(attributes["audio_used"]["state"]) == {AUDIO_ORIGINAL, AUDIO_PROCESSED}
    assert set(attributes["decision"]["state"]) == {
        *(decision.value for decision in Decision),
        DECISION_ERROR,
        DECISION_TOO_LONG,
        DECISION_UNSUPPORTED_FORMAT,
    }


def test_manifest() -> None:
    manifest = load("manifest.json")
    assert manifest["domain"] == "adaptive_stt"
    assert manifest["config_flow"] is True
    assert manifest["dependencies"] == ["stt"]
    # Parselmouth has no wheels for Home Assistant OS, so it must stay optional.
    assert manifest["requirements"] == ["numpy>=1.26.0"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", manifest["version"])
    assert list(manifest)[:2] == ["domain", "name"]
    assert list(manifest)[2:] == sorted(list(manifest)[2:])
