"""Chart of where typical voices sit with and without adaptation.

The voice ranges are rough textbook values. They only help to judge what a
setting does and are never used to classify a speaker. This module is
independent of Home Assistant.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from html import escape
import math
from typing import Final

from .audio_processor import ProcessingMode, ProcessingSettings

# Typical speaking pitch of adults, from the lowest male to the highest female
# voices.
ADULT_F0_RANGE: Final = (85.0, 255.0)
ADULT_FORMANT_RANGE: Final = (93.0, 125.0)
EXAMPLE_F0: Final = 300.0

# The axes grow if a setting moves voices beyond these limits.
_F0_AXIS: Final = (70.0, 520.0)
_F0_TICKS: Final = (30, 40, 50, 75, 100, 150, 200, 250, 300, 400, 500, 650, 800)
_FORMANT_AXIS: Final = (80.0, 160.0)
_FORMANT_TICKS: Final = tuple(range(50, 220, 10))
_MIN_TICK_DISTANCE: Final = 34.0

_WIDTH: Final = 480
_MARGIN: Final = 12
_LANE_HEIGHT: Final = 13
_LANE_GAP: Final = 2
_LANES_HEIGHT: Final = 3 * _LANE_HEIGHT + 2 * _LANE_GAP
_ROW_GAP: Final = 28
_FONT: Final = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
_TEXT: Final = "#212121"
_MUTED: Final = "#616161"
_THRESHOLD: Final = "#C62828"


@dataclass(frozen=True, slots=True)
class VoiceGroup:
    """Typical range of a group of voices."""

    key: str
    f0: tuple[float, float]
    # Formant frequencies in percent of those of an adult male voice.
    formants: tuple[float, float]
    color: str
    lane: int


GROUPS: Final = (
    VoiceGroup("men", (85.0, 155.0), (93.0, 107.0), "#4477AA", 0),
    VoiceGroup("women", (165.0, 255.0), (110.0, 125.0), "#AA3377", 1),
    VoiceGroup("children", (250.0, 400.0), (125.0, 150.0), "#228833", 2),
)

LABELS: Final[dict[str, dict[str, str]]] = {
    "en": {
        "pitch": "Pitch (fundamental frequency in Hz)",
        "formants": "Formants (relative to an adult male voice)",
        "without": "Without adaptation",
        "with": "With adaptation",
        "men": "Men",
        "women": "Women",
        "children": "Children",
        "adults": "typical adult range",
        "threshold": "Threshold",
        "example": "Example voice",
        "measured": "Last measured voice",
    },
    "de": {
        "pitch": "Tonhöhe (Grundfrequenz in Hz)",
        "formants": "Formanten (relativ zu einer Männerstimme)",
        "without": "Ohne Adaption",
        "with": "Mit Adaption",
        "men": "Männer",
        "women": "Frauen",
        "children": "Kinder",
        "adults": "typischer Erwachsenenbereich",
        "threshold": "Schwelle",
        "example": "Beispielstimme",
        "measured": "Zuletzt gemessene Stimme",
    },
}


@dataclass(frozen=True, slots=True)
class _Segment:
    """A stretch of an axis covered by a group."""

    low: float
    high: float
    weight: float = 1.0


def is_adapted(f0: float, settings: ProcessingSettings) -> bool:
    """Return if a voice with this median pitch gets modified."""
    if settings.mode is ProcessingMode.DISABLED:
        return False
    if settings.mode is ProcessingMode.ALWAYS:
        return True
    return f0 >= settings.f0_threshold


def adapted_f0(f0: float, settings: ProcessingSettings) -> float:
    """Return the pitch a voice has after processing."""
    return f0 * settings.pitch_ratio if is_adapted(f0, settings) else f0


def adult_range_limit(settings: ProcessingSettings) -> float | None:
    """Return the highest pitch that still ends up in the adult range.

    None if the settings do not move voices downwards into that range.
    """
    if settings.mode is ProcessingMode.DISABLED or settings.pitch_ratio >= 1.0:
        return None
    limit = ADULT_F0_RANGE[1] / settings.pitch_ratio
    if settings.mode is ProcessingMode.ADAPTIVE and limit < settings.f0_threshold:
        return None
    return limit


def _f0_segments(
    interval: tuple[float, float], settings: ProcessingSettings
) -> list[_Segment]:
    """Return where a pitch range ends up."""
    low, high = interval
    ratio = settings.pitch_ratio
    if settings.mode is ProcessingMode.DISABLED:
        return [_Segment(low, high)]
    if settings.mode is ProcessingMode.ALWAYS:
        return [_Segment(low * ratio, high * ratio)]

    threshold = settings.f0_threshold
    segments = []
    if low < threshold:
        segments.append(_Segment(low, min(high, threshold)))
    if high > threshold:
        segments.append(_Segment(max(low, threshold) * ratio, high * ratio))
    return segments


def _formant_segments(
    group: VoiceGroup, settings: ProcessingSettings
) -> list[_Segment]:
    """Return where the formants of a group end up.

    Whether a voice is processed depends on its pitch, so a group can be
    affected partly.
    """
    low, high = group.f0
    if settings.mode is ProcessingMode.DISABLED:
        share = 0.0
    elif settings.mode is ProcessingMode.ALWAYS:
        share = 1.0
    else:
        threshold = min(max(settings.f0_threshold, low), high)
        share = math.log(high / threshold) / math.log(high / low)

    ratio = settings.formant_ratio
    segments = []
    if share < 0.75:
        segments.append(_Segment(*group.formants, weight=1.0 - share))
    if share > 0.25:
        segments.append(
            _Segment(group.formants[0] * ratio, group.formants[1] * ratio, share)
        )
    return segments


def _number(value: float) -> str:
    """Format a coordinate."""
    return f"{value:.1f}".rstrip("0").rstrip(".")


class _Canvas:
    """Collects SVG elements."""

    def __init__(self) -> None:
        """Initialize the canvas."""
        self.parts: list[str] = []

    def rect(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        fill: str,
        *,
        opacity: float = 1.0,
        radius: float = 0.0,
        stroke: str | None = None,
    ) -> None:
        """Draw a rectangle."""
        extra = f' stroke="{stroke}"' if stroke else ""
        self.parts.append(
            f'<rect x="{_number(x)}" y="{_number(y)}" width="{_number(width)}" '
            f'height="{_number(height)}" rx="{_number(radius)}" fill="{fill}" '
            f'fill-opacity="{opacity:.2f}"{extra}/>'
        )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str,
        *,
        width: float = 1.0,
        dash: str | None = None,
        marker: bool = False,
    ) -> None:
        """Draw a line."""
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        if marker:
            extra += ' marker-end="url(#arrow)"'
        self.parts.append(
            f'<line x1="{_number(x1)}" y1="{_number(y1)}" x2="{_number(x2)}" '
            f'y2="{_number(y2)}" stroke="{color}" stroke-width="{width}"{extra}/>'
        )

    def text(
        self,
        x: float,
        y: float,
        content: str,
        *,
        size: int = 12,
        color: str = _TEXT,
        anchor: str = "start",
        bold: bool = False,
    ) -> None:
        """Draw a line of text."""
        weight = ' font-weight="600"' if bold else ""
        self.parts.append(
            f'<text x="{_number(x)}" y="{_number(y)}" font-size="{size}" '
            f'fill="{color}" text-anchor="{anchor}"{weight}>{escape(content)}</text>'
        )

    def dot(self, x: float, y: float) -> None:
        """Draw a marker for a single voice."""
        self.parts.append(
            f'<circle cx="{_number(x)}" cy="{_number(y)}" r="4.5" fill="{_TEXT}" '
            'stroke="#FFFFFF" stroke-width="1.5"/>'
        )


class _Axis:
    """Maps values to horizontal positions."""

    def __init__(
        self,
        limits: tuple[float, float],
        ticks: tuple[int, ...],
        rows: list[list[tuple[VoiceGroup, list[_Segment]]]],
        *,
        logarithmic: bool,
    ) -> None:
        """Initialize the axis so that it covers all bars."""
        values = [
            value
            for row in rows
            for _, segments in row
            for segment in segments
            for value in (segment.low, segment.high)
        ]
        self.limits = (
            min(limits[0], min(values) * 0.96),
            max(limits[1], max(values) * 1.04),
        )
        self.logarithmic = logarithmic

        self.ticks: list[int] = []
        for tick in ticks:
            if not self.limits[0] <= tick <= self.limits[1]:
                continue
            if self.ticks and (
                self.position(tick) - self.position(self.ticks[-1]) < _MIN_TICK_DISTANCE
            ):
                continue
            self.ticks.append(tick)

    def position(self, value: float) -> float:
        """Return the horizontal position of a value, clamped to the plot."""
        low, high = self.limits
        value = min(max(value, low), high)
        if self.logarithmic:
            share = math.log(value / low) / math.log(high / low)
        else:
            share = (value - low) / (high - low)
        return _MARGIN + share * (_WIDTH - 2 * _MARGIN)


def _draw_lanes(
    canvas: _Canvas,
    axis: _Axis,
    top: float,
    bars: list[tuple[VoiceGroup, list[_Segment]]],
    labels: dict[str, str] | None,
    *,
    mirrored: bool,
) -> None:
    """Draw one lane per group of voices."""
    for group, segments in bars:
        lane = len(GROUPS) - 1 - group.lane if mirrored else group.lane
        y = top + lane * (_LANE_HEIGHT + _LANE_GAP)
        for segment in segments:
            left = axis.position(segment.low)
            width = max(2.0, axis.position(segment.high) - left)
            canvas.rect(
                left,
                y,
                width,
                _LANE_HEIGHT,
                group.color,
                opacity=0.3 + 0.7 * segment.weight,
                radius=3,
            )
            if labels is not None:
                canvas.text(
                    left + width / 2,
                    y + 10,
                    labels[group.key],
                    size=11,
                    color="#FFFFFF",
                    anchor="middle",
                    bold=True,
                )


def _draw_panel(
    canvas: _Canvas,
    axis: _Axis,
    top: float,
    *,
    title: str,
    labels: dict[str, str],
    tick_suffix: str,
    adults: tuple[float, float],
    without: list[tuple[VoiceGroup, list[_Segment]]],
    adapted: list[tuple[VoiceGroup, list[_Segment]]],
    threshold: float | None = None,
    caption_right: bool = False,
) -> tuple[float, float]:
    """Draw a panel. Return its bottom and the top of the gap between its rows.

    The second row is mirrored, so the children's lanes face each other.
    """
    canvas.text(_MARGIN, top + 13, title, size=13, bold=True)
    y = top + (32 if threshold is not None else 18)
    canvas.text(_MARGIN, y + 11, labels["without"], color=_MUTED)
    first = y + 15
    gap = first + _LANES_HEIGHT
    second = gap + _ROW_GAP
    axis_y = second + _LANES_HEIGHT + 6

    adult_left = axis.position(adults[0])
    adult_width = axis.position(adults[1]) - adult_left
    canvas.rect(
        adult_left, first - 3, adult_width, axis_y - first + 3, "#000000", opacity=0.07
    )
    _draw_lanes(canvas, axis, first, without, labels, mirrored=False)
    if caption_right:
        canvas.text(
            _WIDTH - _MARGIN, gap + 18, labels["with"], color=_MUTED, anchor="end"
        )
    else:
        canvas.text(_MARGIN, gap + 18, labels["with"], color=_MUTED)
    _draw_lanes(canvas, axis, second, adapted, None, mirrored=True)

    if threshold is not None:
        x = axis.position(threshold)
        canvas.line(x, top + 20, x, axis_y, _THRESHOLD, width=1.5, dash="4 3")
        anchor = "end" if x > _WIDTH - 130 else "start"
        canvas.text(
            x + (-5 if anchor == "end" else 5),
            top + 29,
            f"{labels['threshold']} {threshold:.0f} Hz",
            size=11,
            color=_THRESHOLD,
            anchor=anchor,
        )

    canvas.line(_MARGIN, axis_y, _WIDTH - _MARGIN, axis_y, _MUTED)
    for tick in axis.ticks:
        x = axis.position(tick)
        canvas.line(x, axis_y, x, axis_y + 4, _MUTED)
        # Labels at the very edge would be cut off.
        if _MARGIN + 14 <= x <= _WIDTH - _MARGIN - 14:
            canvas.text(
                x,
                axis_y + 16,
                f"{tick}{tick_suffix}",
                size=11,
                color=_MUTED,
                anchor="middle",
            )

    bracket = axis_y + 26
    adult_right = adult_left + adult_width
    canvas.line(adult_left, bracket, adult_right, bracket, _MUTED)
    canvas.line(adult_left, bracket - 3, adult_left, bracket + 3, _MUTED)
    canvas.line(adult_right, bracket - 3, adult_right, bracket + 3, _MUTED)
    canvas.text(
        adult_left + adult_width / 2,
        bracket + 14,
        labels["adults"],
        size=11,
        color=_MUTED,
        anchor="middle",
    )
    return bracket + 20, gap


def render_svg(
    settings: ProcessingSettings,
    *,
    language: str = "en",
    measured_f0: float | None = None,
) -> str:
    """Draw where voices sit before and after processing with these settings."""
    labels = LABELS.get(language.split("-")[0].lower(), LABELS["en"])
    canvas = _Canvas()

    # One voice as an example: where it is, and where it ends up.
    voice = measured_f0 if measured_f0 is not None else EXAMPLE_F0
    result = adapted_f0(voice, settings)

    without = [(group, [_Segment(*group.f0)]) for group in GROUPS]
    adapted = [(group, _f0_segments(group.f0, settings)) for group in GROUPS]
    f0_axis = _Axis(_F0_AXIS, _F0_TICKS, [without, adapted], logarithmic=True)
    pitch_bottom, gap = _draw_panel(
        canvas,
        f0_axis,
        10,
        title=labels["pitch"],
        labels=labels,
        tick_suffix="",
        adults=ADULT_F0_RANGE,
        without=without,
        adapted=adapted,
        threshold=(
            settings.f0_threshold if settings.mode is ProcessingMode.ADAPTIVE else None
        ),
        # Keep the caption clear of the example markers.
        caption_right=min(voice, result) < 160.0,
    )

    start = (f0_axis.position(voice), gap + 7)
    end = (f0_axis.position(result), gap + _ROW_GAP - 7)
    distance = math.hypot(end[0] - start[0], end[1] - start[1])
    reach = (distance - 7) / distance
    canvas.line(
        *start,
        start[0] + (end[0] - start[0]) * reach,
        start[1] + (end[1] - start[1]) * reach,
        _TEXT,
        width=1.5,
        marker=True,
    )
    canvas.dot(*start)
    canvas.dot(*end)
    canvas.dot(_MARGIN + 5, pitch_bottom + 6)
    caption = labels["measured" if measured_f0 is not None else "example"]
    canvas.text(
        _MARGIN + 15, pitch_bottom + 10, f"{caption}: {voice:.0f} Hz → {result:.0f} Hz"
    )

    without = [(group, [_Segment(*group.formants)]) for group in GROUPS]
    adapted = [(group, _formant_segments(group, settings)) for group in GROUPS]
    formant_bottom, _ = _draw_panel(
        canvas,
        _Axis(_FORMANT_AXIS, _FORMANT_TICKS, [without, adapted], logarithmic=False),
        pitch_bottom + 28,
        title=labels["formants"],
        labels=labels,
        tick_suffix=" %",
        adults=ADULT_FORMANT_RANGE,
        without=without,
        adapted=adapted,
    )

    height = _number(formant_bottom + 4)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_WIDTH}" height="{height}" '
        f'viewBox="0 0 {_WIDTH} {height}" font-family="{_FONT}">'
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M0 0L10 5L0 10z" fill="{_TEXT}"/></marker></defs>'
        f'<rect width="{_WIDTH}" height="{height}" rx="8" fill="#FFFFFF" '
        'stroke="#D0D0D0"/>' + "".join(canvas.parts) + "</svg>"
    )


def svg_data_uri(svg: str) -> str:
    """Encode an SVG document so it can be embedded as an image."""
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"
