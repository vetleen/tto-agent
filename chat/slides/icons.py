"""Slide icons: the Lucide set (ISC; Feather-derived icons MIT), rendered with resvg.

The icon data is vendored in ``chat/slides/assets/lucide/icons.json`` (see the
``_download.py`` next to it): every icon's inner SVG markup on Lucide's 24×24
grid, its search tags, and the old names Lucide has renamed (``aliases``).
Lucide icons are pure strokes, so one definition gives any colour and any line
weight. Both render paths use :func:`render_icon_png`: the Pillow preview
pastes the PNG, and the .pptx build embeds it as a picture — so the preview and
the download look the same.

Names: any Lucide name (``flask-conical``; ``flask_conical`` works too), an old
Lucide name (``alert-triangle``), or one of the 35 names of the hand-drawn set
this module replaced (``trend_up``, ``people``, …) via :data:`LEGACY_ALIASES`.
"""

from __future__ import annotations

import difflib
import json
import re
from functools import lru_cache
from pathlib import Path

_DATA_FILE = Path(__file__).resolve().parent / "assets" / "lucide" / "icons.json"

# The previous hand-drawn icon names → their Lucide icon, so existing decks
# keep rendering (now in Lucide's line style).
LEGACY_ALIASES = {
    "arrow_down": "arrow-down",
    "arrow_left": "arrow-left",
    "arrow_right": "arrow-right",
    "arrow_up": "arrow-up",
    "bar_chart": "chart-column",
    "bolt": "zap",
    "building": "building",
    "calendar": "calendar",
    "cash": "banknote",
    "check": "check",
    "check_circle": "circle-check",
    "clock": "clock",
    "close": "x",
    "doc": "file-text",
    "flag": "flag",
    "gear": "settings",
    "globe": "globe",
    "image": "image",
    "info": "info",
    "lightbulb": "lightbulb",
    "location": "map-pin",
    "mail": "mail",
    "minus": "minus",
    "people": "users",
    "person": "user",
    "plus": "plus",
    "rocket": "rocket",
    "search": "search",
    "shield": "shield",
    "star": "star",
    "target": "target",
    "trend_down": "trending-down",
    "trend_up": "trending-up",
    "warning": "triangle-exclamation-point",
    "x": "x",
}

DEFAULT_STROKE = 2.0  # Lucide's own line weight, in 24-grid units


@lru_cache(maxsize=1)
def _data() -> dict:
    return json.loads(_DATA_FILE.read_text(encoding="utf-8"))


def _icons() -> dict:
    return _data()["icons"]


def _aliases() -> dict:
    return _data().get("aliases") or {}


def lucide_version() -> str:
    return _data().get("version", "")


def _lucide_names() -> list[str]:
    return sorted(_icons())


# Every current Lucide name (aliases and legacy names resolve too).
ICON_NAMES: list[str] = _lucide_names()


def resolve_icon_name(name: str | None) -> str | None:
    """The Lucide icon ``name`` refers to, or ``None`` when unknown. Accepts
    Lucide names in kebab or snake case, old Lucide names and legacy names."""
    if not isinstance(name, str) or not name.strip():
        return None
    raw = name.strip().lower()
    if raw in LEGACY_ALIASES:
        return LEGACY_ALIASES[raw]
    key = raw.replace("_", "-").replace(" ", "-")
    icons = _icons()
    if key in icons:
        return key
    return _aliases().get(key)


def _hex(color) -> str:
    if isinstance(color, str):
        c = color.strip().lstrip("#")
        return f"#{c[:6].upper()}" if len(c) >= 6 else "#000000"
    r, g, b = (int(v) for v in tuple(color)[:3])
    return f"#{r:02X}{g:02X}{b:02X}"


@lru_cache(maxsize=1024)
def _render(lucide_name: str, size_px: int, color_hex: str, stroke: float) -> bytes:
    import resvg_py

    inner = _icons()[lucide_name]["svg"]
    # viewBox padded by 1 unit on each side: with Lucide's own 1-unit margin,
    # the glyph sits ~8% in from the box edge (as the hand-drawn set did).
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size_px}" height="{size_px}" '
        f'viewBox="-1 -1 26 26" fill="none" stroke="{color_hex}" stroke-width="{stroke:g}" '
        f'stroke-linecap="round" stroke-linejoin="round">{inner}</svg>'
    )
    return bytes(resvg_py.svg_to_bytes(svg_string=svg, skip_system_fonts=True))


def render_icon_png(name, size_px, color, stroke: float | None = None) -> bytes | None:
    """Render icon ``name`` as a transparent ``size_px``-square PNG in ``color``
    (``(r, g, b)`` or ``#rrggbb``) with line weight ``stroke`` (24-grid units;
    default 2). ``None`` for an unknown name."""
    lucide_name = resolve_icon_name(name)
    if lucide_name is None:
        return None
    size = max(8, int(round(size_px)))
    weight = float(stroke) if stroke else DEFAULT_STROKE
    return _render(lucide_name, size, _hex(color), round(weight, 2))


def _words(text: str) -> list[str]:
    return [w for w in re.split(r"[^a-z0-9]+", (text or "").lower()) if w]


def search_icons(query: str, limit: int = 12) -> list[tuple[str, list[str]]]:
    """``[(name, tags)]`` for the icons best matching ``query``'s words: a word
    in the icon's name counts most, then a whole tag, then part of a tag."""
    words = _words(query)
    if not words:
        return []
    scored = []
    for name, entry in _icons().items():
        parts = name.split("-")
        tags = [t.lower() for t in entry.get("tags") or []]
        tag_words = {w for t in tags for w in _words(t)}
        score = 0.0
        for w in words:
            if w in parts:
                score += 3
            elif any(p.startswith(w) for p in parts):
                score += 2
            elif w in tag_words:
                score += 1.5
            elif any(w in t for t in tags):
                score += 0.5
        if score:
            if name == "-".join(words):
                score += 5
            scored.append((-score, len(name), name, entry.get("tags") or []))
    scored.sort()
    return [(name, tags) for _s, _l, name, tags in scored[:max(1, limit)]]


def suggest_icons(name: str, n: int = 5) -> list[str]:
    """Close current names for an unknown ``name`` (spelling, then meaning)."""
    key = (name or "").strip().lower().replace("_", "-").replace(" ", "-")
    pool = list(_icons()) + list(_aliases()) + list(LEGACY_ALIASES)
    out: list[str] = []
    for cand in difflib.get_close_matches(key, pool, n=n, cutoff=0.6):
        resolved = resolve_icon_name(cand)
        if resolved and resolved not in out:
            out.append(resolved)
    for cand, _tags in search_icons(key.replace("-", " "), limit=n):
        if cand not in out:
            out.append(cand)
    return out[:n]
