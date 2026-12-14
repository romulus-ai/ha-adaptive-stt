"""Tests for the config flow and the options flow."""

from __future__ import annotations

import base64
from typing import Any

import pytest

from custom_components.adaptive_stt.const import DOMAIN
from custom_components.adaptive_stt.presets import PRESETS, profile_to_options
from homeassistant.components import stt
from homeassistant.config_entries import SOURCE_USER, ConfigFlowResult
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType, InvalidData
from homeassistant.helpers import entity_registry as er

from .conftest import (
    BACKEND_ENTITY_ID,
    ENTITY_ID,
    LEGACY_DOMAIN,
    BackendBehavior,
    MockBackendEntity,
    backend_reference,
    setup_adaptive,
    setup_backend,
)
from .test_stt import HIGH_VOICE, transcribe

EXPERT_INPUT: dict[str, Any] = {
    "processing_mode": "adaptive",
    "f0_threshold": 240.0,
    "f0_floor": 80.0,
    "f0_ceiling": 700.0,
    "pitch_shift": -3.0,
    "formant_ratio": 0.9,
    "duration_factor": 1.1,
    "normalize_volume": True,
    "target_rms": -18.0,
    "high_pass": 80.0,
    "fallback_to_original": False,
    "debug_recording": False,
}


def suggested_values(result: ConfigFlowResult) -> dict[str, Any]:
    """Return the values a form is filled with."""
    return {
        str(marker): marker.description["suggested_value"]
        for marker in result["data_schema"].schema
        if marker.description and "suggested_value" in marker.description
    }


def defaults(result: ConfigFlowResult) -> dict[str, Any]:
    """Return the defaults of the required fields of a form."""
    return {
        str(marker): marker.default()
        for marker in result["data_schema"].schema
        if callable(getattr(marker, "default", None))
    }


def choices(result: ConfigFlowResult, field: str) -> list[str]:
    """Return the values a select field offers."""
    options = result["data_schema"].schema[field].config["options"]
    return [
        option["value"] if isinstance(option, dict) else option for option in options
    ]


def chart(result: ConfigFlowResult) -> str:
    """Return the SVG embedded in a preview."""
    markdown = result["description_placeholders"]["chart"]
    prefix = "![Voice ranges](data:image/svg+xml;base64,"
    assert markdown.startswith(prefix)
    assert markdown.endswith(")")
    return base64.b64decode(markdown[len(prefix) : -1]).decode()


async def start(hass: HomeAssistant, **user_input: Any) -> ConfigFlowResult:
    """Start a config flow and submit its first step."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"
    return await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {"name": "Kids", "backend": backend_reference(hass), **user_input},
    )


async def choose(
    hass: HomeAssistant, result: ConfigFlowResult, step: str, *, options: bool = False
) -> ConfigFlowResult:
    """Pick an entry of a menu."""
    assert result["type"] is FlowResultType.MENU
    assert step in result["menu_options"]
    manager = hass.config_entries.options if options else hass.config_entries.flow
    return await manager.async_configure(result["flow_id"], {"next_step_id": step})


@pytest.mark.usefixtures("backend")
async def test_preset_flow(hass: HomeAssistant) -> None:
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"
    assert defaults(result) == {
        "name": "Adaptive STT",
        "backend": backend_reference(hass),
        "preset": "gentle",
    }
    assert choices(result, "preset") == ["gentle", "balanced", "strong", "expert"]

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {"name": "Kids", "backend": backend_reference(hass), "preset": "balanced"},
    )
    assert result["type"] is FlowResultType.MENU
    assert result["step_id"] == "preview"
    assert result["menu_options"] == ["finish", "customize", "user"]
    placeholders = result["description_placeholders"]
    assert placeholders["voice_f0"] == "300"
    assert placeholders["adapted_f0"] == "238"
    assert placeholders["adult_limit"] == "321 Hz"
    assert placeholders["adult_max"] == "255"
    assert "Example voice: 300 Hz → 238 Hz" in chart(result)

    result = await choose(hass, result, "finish")
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == "Kids"
    assert result["data"] == {}
    assert result["options"] == {
        "backend": backend_reference(hass),
        "preset": "balanced",
    }
    await hass.async_block_till_done()

    entity = stt.async_get_speech_to_text_entity(hass, "stt.kids")
    assert entity is not None
    assert entity.supported_languages == ["de", "en"]
    assert hass.states.get("stt.kids").attributes["preset"] == "balanced"


# Legacy providers are set up together with the stt component, so first.
@pytest.mark.usefixtures("legacy_backend", "backend")
async def test_backend_choices(hass: HomeAssistant) -> None:
    await setup_adaptive(hass)
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )

    registry_id = er.async_get(hass).async_get(BACKEND_ENTITY_ID).id
    # Entities of this integration are not offered: a proxy never feeds a proxy.
    assert choices(result, "backend") == [registry_id, LEGACY_DOMAIN]
    labels = [
        option["label"]
        for option in result["data_schema"].schema["backend"].config["options"]
    ]
    assert labels == [f"Mock backend ({BACKEND_ENTITY_ID})", LEGACY_DOMAIN]


async def test_backend_without_unique_id(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    await setup_backend(hass, behavior, unique_id=None)
    result = await start(hass, backend=BACKEND_ENTITY_ID, preset="gentle")
    result = await choose(hass, result, "finish")
    assert result["options"]["backend"] == BACKEND_ENTITY_ID
    await hass.async_block_till_done()
    assert stt.async_get_speech_to_text_entity(hass, "stt.kids").available


async def test_no_backend_aborts(hass: HomeAssistant) -> None:
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "no_backends"


@pytest.mark.usefixtures("backend")
async def test_only_own_entities_aborts(hass: HomeAssistant) -> None:
    entry = await setup_adaptive(hass)
    backend_entry = hass.config_entries.async_entries("mock_backend")[0]
    assert await hass.config_entries.async_unload(backend_entry.entry_id)
    await hass.async_block_till_done()
    assert entry.state.recoverable

    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "no_backends"


@pytest.mark.usefixtures("backend")
async def test_expert_flow_starts_from_a_preset(hass: HomeAssistant) -> None:
    result = await start(hass, preset="expert")
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "expert_base"
    assert choices(result, "expert_base") == ["gentle", "balanced", "strong"]
    assert defaults(result) == {"expert_base": "gentle"}

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"expert_base": "strong"}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "expert"
    assert suggested_values(result) == profile_to_options(PRESETS["strong"])
    assert suggested_values(result) == {
        "processing_mode": "adaptive",
        "f0_threshold": 260.0,
        "f0_floor": 75.0,
        "f0_ceiling": 600.0,
        "pitch_shift": -6.0,
        "formant_ratio": 0.75,
        "duration_factor": 1.0,
        "normalize_volume": False,
        "target_rms": -20.0,
        "fallback_to_original": True,
        "debug_recording": False,
    }

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], EXPERT_INPUT
    )
    assert result["type"] is FlowResultType.MENU
    assert result["step_id"] == "preview"
    assert result["menu_options"] == ["finish", "expert", "user"]
    assert result["description_placeholders"]["adapted_f0"] == "252"

    result = await choose(hass, result, "finish")
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["options"] == {
        "backend": backend_reference(hass),
        "preset": "expert",
        **EXPERT_INPUT,
    }
    await hass.async_block_till_done()
    assert hass.states.get("stt.kids").attributes["preset"] == "expert"


@pytest.mark.usefixtures("backend")
async def test_expert_settings_can_be_revised(hass: HomeAssistant) -> None:
    result = await start(hass, preset="expert")
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"expert_base": "gentle"}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], EXPERT_INPUT
    )

    result = await choose(hass, result, "expert")
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "expert"
    assert suggested_values(result) == EXPERT_INPUT

    # An optional filter that is left empty is turned off again.
    revised = {key: value for key, value in EXPERT_INPUT.items() if key != "high_pass"}
    result = await hass.config_entries.flow.async_configure(result["flow_id"], revised)
    result = await choose(hass, result, "finish")
    assert "high_pass" not in result["options"]


@pytest.mark.usefixtures("backend")
async def test_slider_noise_is_rounded_away(hass: HomeAssistant) -> None:
    result = await start(hass, preset="expert")
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"expert_base": "gentle"}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {**EXPERT_INPUT, "formant_ratio": 0.8500000238418579}
    )
    result = await choose(hass, result, "finish")
    assert result["options"]["formant_ratio"] == 0.85


@pytest.mark.usefixtures("backend")
async def test_expert_mode_suggests_the_preset_that_was_chosen_before(
    hass: HomeAssistant,
) -> None:
    result = await start(hass, preset="strong")
    result = await choose(hass, result, "user")
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {"name": "Kids", "backend": backend_reference(hass), "preset": "expert"},
    )
    assert result["step_id"] == "expert_base"
    assert defaults(result) == {"expert_base": "strong"}


@pytest.mark.usefixtures("backend")
async def test_preset_can_be_customized(hass: HomeAssistant) -> None:
    result = await start(hass, preset="balanced")
    result = await choose(hass, result, "customize")
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "expert"
    values = suggested_values(result)
    assert values == profile_to_options(PRESETS["balanced"])

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {**values, "pitch_shift": -5.0}
    )
    assert result["menu_options"] == ["finish", "expert", "user"]
    result = await choose(hass, result, "finish")
    assert result["options"]["preset"] == "expert"
    assert result["options"]["pitch_shift"] == -5.0
    assert result["options"]["formant_ratio"] == 0.85


@pytest.mark.usefixtures("backend")
async def test_preview_leads_back_to_the_start(hass: HomeAssistant) -> None:
    result = await start(hass, preset="strong")
    result = await choose(hass, result, "user")
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "user"
    assert defaults(result) == {
        "name": "Kids",
        "backend": backend_reference(hass),
        "preset": "strong",
    }

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {"name": "Kids", "backend": backend_reference(hass), "preset": "gentle"},
    )
    result = await choose(hass, result, "finish")
    assert result["options"]["preset"] == "gentle"


@pytest.mark.parametrize(
    ("changes", "errors"),
    [
        (
            {"f0_threshold": 150.0, "f0_floor": 200.0},
            {"f0_threshold": "threshold_outside_analysis_range"},
        ),
        (
            {"f0_threshold": 450.0, "f0_ceiling": 400.0},
            {"f0_threshold": "threshold_outside_analysis_range"},
        ),
    ],
)
@pytest.mark.usefixtures("backend")
async def test_expert_validation(
    hass: HomeAssistant, changes: dict[str, Any], errors: dict[str, str]
) -> None:
    result = await start(hass, preset="expert")
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"expert_base": "gentle"}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {**EXPERT_INPUT, **changes}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "expert"
    assert result["errors"] == errors
    # What was entered is still there to be corrected.
    assert suggested_values(result) == {**EXPERT_INPUT, **changes}

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], EXPERT_INPUT
    )
    assert result["type"] is FlowResultType.MENU


@pytest.mark.usefixtures("backend")
async def test_filters_are_checked_against_the_backend(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    behavior.sample_rates = [stt.AudioSampleRates.SAMPLERATE_8000]
    result = await start(hass, preset="expert")
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"expert_base": "gentle"}
    )

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {**EXPERT_INPUT, "low_pass": 7500.0}
    )
    assert result["errors"] == {"low_pass": "low_pass_too_high_for_sample_rate"}

    # 16 kHz can carry the same cutoff.
    behavior.sample_rates.append(stt.AudioSampleRates.SAMPLERATE_16000)
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {**EXPERT_INPUT, "low_pass": 7500.0}
    )
    assert result["type"] is FlowResultType.MENU


@pytest.mark.usefixtures("backend")
async def test_disabled_mode_needs_no_compatible_sample_rate(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    behavior.sample_rates = [stt.AudioSampleRates.SAMPLERATE_8000]
    result = await start(hass, preset="expert")
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"expert_base": "gentle"}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {**EXPERT_INPUT, "processing_mode": "disabled", "low_pass": 7500.0},
    )
    assert result["type"] is FlowResultType.MENU
    assert result["description_placeholders"]["adapted_f0"] == "300"
    assert result["description_placeholders"]["adult_limit"] == "-"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("f0_threshold", 99.0),
        ("f0_floor", 251.0),
        ("f0_ceiling", 1001.0),
        ("pitch_shift", 12.5),
        ("formant_ratio", 0.5),
        ("duration_factor", 1.6),
        ("target_rms", -5.0),
        ("high_pass", 301.0),
        ("low_pass", 2999.0),
        ("processing_mode", "sometimes"),
    ],
)
@pytest.mark.usefixtures("backend")
async def test_expert_limits(hass: HomeAssistant, field: str, value: Any) -> None:
    result = await start(hass, preset="expert")
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"expert_base": "gentle"}
    )
    with pytest.raises(InvalidData) as error:
        await hass.config_entries.flow.async_configure(
            result["flow_id"], {**EXPERT_INPUT, field: value}
        )
    assert list(error.value.schema_errors) == [field]


@pytest.mark.usefixtures("backend")
async def test_several_instances_for_one_backend(hass: HomeAssistant) -> None:
    for name, preset in (("Gentle", "gentle"), ("Strong", "strong")):
        result = await start(hass, name=name, preset=preset)
        result = await choose(hass, result, "finish")
        assert result["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()

    assert len(hass.config_entries.async_entries(DOMAIN)) == 2
    assert hass.states.get("stt.gentle").attributes["preset"] == "gentle"
    assert hass.states.get("stt.strong").attributes["preset"] == "strong"


@pytest.mark.usefixtures("backend")
async def test_preview_is_localized(hass: HomeAssistant) -> None:
    hass.config.language = "de"
    result = await start(hass, preset="gentle")
    svg = chart(result)
    assert "Kinder" in svg
    assert "Beispielstimme: 300 Hz → 267 Hz" in svg


@pytest.mark.usefixtures("backend")
async def test_options_flow_changes_preset(hass: HomeAssistant) -> None:
    entry = await setup_adaptive(hass)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "init"
    assert defaults(result) == {
        "backend": backend_reference(hass),
        "preset": "balanced",
    }

    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"backend": backend_reference(hass), "preset": "strong"}
    )
    assert result["type"] is FlowResultType.MENU
    assert result["menu_options"] == ["finish", "customize", "init"]
    assert result["description_placeholders"]["adapted_f0"] == "212"

    result = await choose(hass, result, "finish", options=True)
    assert result["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()

    assert entry.options == {"backend": backend_reference(hass), "preset": "strong"}
    assert hass.states.get(ENTITY_ID).attributes["preset"] == "strong"


@pytest.mark.usefixtures("backend")
async def test_options_flow_changes_backend(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    entry = await setup_adaptive(hass)
    other = BackendBehavior()
    other.languages = ["fr"]

    platform = hass.data["entity_components"][stt.DOMAIN]
    second = MockBackendEntity(other, "second")
    second._attr_name = "Second backend"
    await platform.async_add_entities([second])
    await hass.async_block_till_done()
    reference = backend_reference(hass, "stt.second_backend")

    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert choices(result, "backend") == [backend_reference(hass), reference]
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"backend": reference, "preset": "balanced"}
    )
    await choose(hass, result, "finish", options=True)
    await hass.async_block_till_done()

    entity = stt.async_get_speech_to_text_entity(hass, ENTITY_ID)
    assert entity.supported_languages == ["fr"]
    assert hass.states.get(ENTITY_ID).attributes["backend"] == "stt.second_backend"


@pytest.mark.usefixtures("backend")
async def test_options_flow_continues_with_current_expert_values(
    hass: HomeAssistant,
) -> None:
    entry = await setup_adaptive(hass, preset="expert", **EXPERT_INPUT)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert defaults(result)["preset"] == "expert"

    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"backend": backend_reference(hass), "preset": "expert"}
    )
    assert result["step_id"] == "expert_base"
    assert choices(result, "expert_base") == [
        "current",
        "gentle",
        "balanced",
        "strong",
    ]
    assert defaults(result) == {"expert_base": "current"}

    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"expert_base": "current"}
    )
    assert result["step_id"] == "expert"
    assert suggested_values(result) == EXPERT_INPUT

    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {**EXPERT_INPUT, "pitch_shift": -7.0}
    )
    await choose(hass, result, "finish", options=True)
    await hass.async_block_till_done()
    assert entry.options["pitch_shift"] == -7.0
    assert entry.options["high_pass"] == 80.0


@pytest.mark.usefixtures("backend")
async def test_options_flow_can_restart_from_a_preset(hass: HomeAssistant) -> None:
    entry = await setup_adaptive(hass, preset="expert", **EXPERT_INPUT)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"backend": backend_reference(hass), "preset": "expert"}
    )
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"expert_base": "balanced"}
    )
    assert suggested_values(result) == profile_to_options(PRESETS["balanced"])


@pytest.mark.usefixtures("backend")
async def test_options_flow_keeps_expert_values_when_switching_to_a_preset(
    hass: HomeAssistant,
) -> None:
    entry = await setup_adaptive(hass, preset="expert", **EXPERT_INPUT)
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"backend": backend_reference(hass), "preset": "gentle"}
    )
    await choose(hass, result, "finish", options=True)
    await hass.async_block_till_done()

    # The preset is what counts, the expert values wait for the way back.
    assert entry.options["preset"] == "gentle"
    assert entry.runtime_data == PRESETS["gentle"]
    assert entry.options["pitch_shift"] == -3.0

    # On the way back the active preset is suggested, the old expert values
    # are still on offer.
    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"backend": backend_reference(hass), "preset": "expert"}
    )
    assert choices(result, "expert_base")[0] == "current"
    assert defaults(result) == {"expert_base": "gentle"}


async def test_options_flow_keeps_backend_that_is_not_loaded(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    backend_entry = await setup_backend(hass, behavior)
    reference = backend_reference(hass)
    entry = await setup_adaptive(hass)
    second = BackendBehavior()

    other = MockBackendEntity(second, None)
    other._attr_name = "Other"
    await hass.data["entity_components"][stt.DOMAIN].async_add_entities([other])
    assert await hass.config_entries.async_unload(backend_entry.entry_id)
    await hass.async_block_till_done()

    result = await hass.config_entries.options.async_init(entry.entry_id)
    assert choices(result, "backend") == [reference, "stt.other"]
    assert defaults(result)["backend"] == reference


@pytest.mark.usefixtures("backend")
async def test_options_preview_shows_the_measured_voice(hass: HomeAssistant) -> None:
    entry = await setup_adaptive(hass)
    await transcribe(hass, HIGH_VOICE)
    measured = hass.states.get(ENTITY_ID).attributes["median_f0"]

    result = await hass.config_entries.options.async_init(entry.entry_id)
    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {"backend": backend_reference(hass), "preset": "strong"}
    )
    placeholders = result["description_placeholders"]
    assert placeholders["voice_f0"] == f"{measured:.0f}"
    assert placeholders["adapted_f0"] == f"{measured * 2 ** (-6 / 12):.0f}"
    assert f"Last measured voice: {measured:.0f} Hz" in chart(result)
