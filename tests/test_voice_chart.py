"""Tests for the chart of voice ranges."""

from __future__ import annotations

import base64
from dataclasses import replace
import importlib.util
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from custom_components.adaptive_stt.audio_processor import (
    ProcessingMode,
    ProcessingSettings,
)
from custom_components.adaptive_stt.presets import PRESETS
from custom_components.adaptive_stt.voice_chart import (
    ADULT_F0_RANGE,
    GROUPS,
    LABELS,
    adapted_f0,
    adult_range_limit,
    is_adapted,
    render_svg,
    svg_data_uri,
)

BALANCED = PRESETS["balanced"].processing
SVG = "{http://www.w3.org/2000/svg}"


def texts(svg: str) -> list[str]:
    """Return every text of a chart."""
    return [node.text or "" for node in ET.fromstring(svg).iter(f"{SVG}text")]


def bars(svg: str, color: str) -> list[tuple[float, float]]:
    """Return left edge and width of the bars of one group, in drawing order."""
    return [
        (float(node.get("x")), float(node.get("width")))
        for node in ET.fromstring(svg).iter(f"{SVG}rect")
        if node.get("fill") == color
    ]


def test_adaptive_mode_only_moves_voices_above_the_threshold() -> None:
    assert not is_adapted(259.9, BALANCED)
    assert is_adapted(260.0, BALANCED)
    assert adapted_f0(200.0, BALANCED) == 200.0
    assert adapted_f0(300.0, BALANCED) == pytest.approx(238.1, abs=0.1)


def test_other_modes() -> None:
    always = replace(BALANCED, mode=ProcessingMode.ALWAYS)
    disabled = replace(BALANCED, mode=ProcessingMode.DISABLED)
    assert adapted_f0(120.0, always) == pytest.approx(95.2, abs=0.1)
    assert adapted_f0(300.0, disabled) == 300.0
    assert not is_adapted(300.0, disabled)


@pytest.mark.parametrize(
    ("preset", "limit"), [("gentle", 286.2), ("balanced", 321.3), ("strong", 360.6)]
)
def test_adult_range_limit_of_presets(preset: str, limit: float) -> None:
    settings = PRESETS[preset].processing
    assert adult_range_limit(settings) == pytest.approx(limit, abs=0.1)
    # A voice at the limit ends up exactly at the top of the adult range.
    assert adapted_f0(limit, settings) == pytest.approx(ADULT_F0_RANGE[1], abs=0.1)


def test_adult_range_limit_can_be_undefined() -> None:
    assert adult_range_limit(replace(BALANCED, pitch_shift=0.0)) is None
    assert adult_range_limit(replace(BALANCED, pitch_shift=4.0)) is None
    assert adult_range_limit(replace(BALANCED, mode=ProcessingMode.DISABLED)) is None
    # The threshold is so high that even the lowest processed voice stays above
    # the adult range.
    high = replace(BALANCED, f0_threshold=400.0, pitch_shift=-2.0)
    assert adult_range_limit(high) is None


@pytest.mark.parametrize("language", ["en", "de", "de-CH", "fr"])
@pytest.mark.parametrize("preset", list(PRESETS))
def test_chart_is_valid_svg(preset: str, language: str) -> None:
    svg = render_svg(PRESETS[preset].processing, language=language)
    root = ET.fromstring(svg)
    assert root.tag == f"{SVG}svg"
    assert root.get("viewBox") == f"0 0 {root.get('width')} {root.get('height')}"

    labels = LABELS["de" if language.startswith("de") else "en"]
    found = texts(svg)
    for key in ("pitch", "formants", "men", "women", "children", "adults"):
        assert labels[key] in found
    assert f"{labels['threshold']} 260 Hz" in found
    assert found.count(labels["without"]) == 2
    assert found.count(labels["with"]) == 2


def test_chart_shows_where_an_example_voice_ends_up() -> None:
    assert "Example voice: 300 Hz → 267 Hz" in texts(
        render_svg(PRESETS["gentle"].processing)
    )
    assert "Example voice: 300 Hz → 212 Hz" in texts(
        render_svg(PRESETS["strong"].processing)
    )
    measured = render_svg(BALANCED, measured_f0=341.6)
    assert "Last measured voice: 342 Hz → 271 Hz" in texts(measured)
    unchanged = render_svg(BALANCED, measured_f0=140.0)
    assert "Last measured voice: 140 Hz → 140 Hz" in texts(unchanged)


def test_chart_moves_only_the_voices_that_are_processed() -> None:
    svg = render_svg(BALANCED)
    men, women, children = (bars(svg, group.color) for group in GROUPS)

    # Four bars per group: pitch without and with adaptation, then formants.
    assert men[0] == men[1]
    assert women[0] == women[1]
    assert men[2] == men[3]
    assert women[2] == women[3]

    # Children are drawn twice in the adapted pitch row: the small part below
    # the threshold stays, the rest moves down.
    assert len(children) == 5
    assert children[2][0] < children[0][0]
    assert children[4][0] < children[3][0]


def test_chart_in_always_mode_moves_everything() -> None:
    svg = render_svg(replace(BALANCED, mode=ProcessingMode.ALWAYS))
    assert not any("260 Hz" in text for text in texts(svg))
    for group in GROUPS:
        pitch_before, pitch_after, formant_before, formant_after = bars(
            svg, group.color
        )
        assert pitch_after[0] < pitch_before[0]
        assert formant_after[0] < formant_before[0]


def test_chart_in_disabled_mode_moves_nothing() -> None:
    svg = render_svg(replace(BALANCED, mode=ProcessingMode.DISABLED))
    assert "Example voice: 300 Hz → 300 Hz" in texts(svg)
    for group in GROUPS:
        pitch_before, pitch_after, formant_before, formant_after = bars(
            svg, group.color
        )
        assert pitch_before == pitch_after
        assert formant_before == formant_after


@pytest.mark.parametrize(
    "settings",
    [
        ProcessingSettings(
            mode=ProcessingMode.ALWAYS, pitch_shift=-12, formant_ratio=0.6
        ),
        ProcessingSettings(
            mode=ProcessingMode.ALWAYS, pitch_shift=12, formant_ratio=1.4
        ),
        ProcessingSettings(f0_threshold=100, f0_floor=60, pitch_shift=-12),
        ProcessingSettings(f0_threshold=500, pitch_shift=12, formant_ratio=1.4),
    ],
)
def test_chart_keeps_extreme_settings_inside_the_drawing(
    settings: ProcessingSettings,
) -> None:
    svg = render_svg(settings, measured_f0=90.0)
    root = ET.fromstring(svg)
    width = float(root.get("width"))
    for group in GROUPS:
        for left, bar_width in bars(svg, group.color):
            assert left >= 0
            assert left + bar_width <= width


def test_data_uri_round_trip() -> None:
    svg = render_svg(BALANCED, language="de")
    uri = svg_data_uri(svg)
    prefix = "data:image/svg+xml;base64,"
    assert uri.startswith(prefix)
    assert base64.b64decode(uri[len(prefix) :]).decode() == svg
    # Nothing in it may end a Markdown image link early.
    assert not set(uri) & set(" ()\n")


def test_documentation_charts_are_up_to_date() -> None:
    tool = Path(__file__).parent.parent / "tools" / "render_charts.py"
    spec = importlib.util.spec_from_file_location("adaptive_stt_render_charts", tool)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    charts = module.render()
    assert [path.name for path in charts] == [
        "voice-ranges-gentle.svg",
        "voice-ranges-balanced.svg",
        "voice-ranges-strong.svg",
    ]
    for path, svg in charts.items():
        # Run tools/render_charts.py after changing a preset or the chart.
        assert path.read_text(encoding="utf-8") == svg, path.name
