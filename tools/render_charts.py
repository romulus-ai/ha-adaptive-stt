#!/usr/bin/env python3
"""Render the voice range chart of every preset for the documentation.

Run this after changing a preset or the chart, so the images in the README
keep showing what the integration really does:

    python tools/render_charts.py
"""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
import types

_ROOT = Path(__file__).resolve().parent.parent
_PACKAGE = "adaptive_stt_standalone"

OUTPUT = _ROOT / "docs" / "images"


def _load(module: str) -> types.ModuleType:
    """Import a module of the integration without importing Home Assistant."""
    if _PACKAGE not in sys.modules:
        package = types.ModuleType(_PACKAGE)
        package.__path__ = [str(_ROOT / "custom_components" / "adaptive_stt")]
        sys.modules[_PACKAGE] = package
    return importlib.import_module(f"{_PACKAGE}.{module}")


def render() -> dict[Path, str]:
    """Return the charts by the file they belong in."""
    presets = _load("presets")
    voice_chart = _load("voice_chart")
    return {
        OUTPUT / f"voice-ranges-{name}.svg": voice_chart.render_svg(profile.processing)
        + "\n"
        for name, profile in presets.PRESETS.items()
    }


def main() -> int:
    """Write the charts."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for path, svg in render().items():
        path.write_text(svg, encoding="utf-8")
        print(path.relative_to(_ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
