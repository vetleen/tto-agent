"""Theme data + CSS-like cascade resolution for slide decks.

A deck's colours, fonts and text styles come from a **base theme**
(:data:`WILFRED_BASE_THEME`) merged with the deck's own *sparse* ``theme``
overrides, then resolved per element via a cascade:

    theme text-style class  ->  element props  ->  paragraph props  ->  run props

with the nearest layer winning. This module is **pure Python** — no Django, no
python-pptx — so it unit-tests anywhere. Colour *names* and font *roles* are
turned into concrete pptx artefacts by the builder (:mod:`chat.slides.pptx_build`);
here we only own the data and the merge/resolve helpers.

Colour values anywhere in a deck are either a **theme colour name** (one of the
12 PowerPoint-native slots ``dk1/lt1/dk2/lt2/accent1..6/hlink/folHlink`` or a
semantic role ``success/warning/danger``) or a ``#RRGGBB`` hex literal. The 12
native slots resolve to *theme* colours (so they track the template's colour
scheme and appear in PowerPoint's picker); everything else resolves to an
explicit RGB.

Font values (in ``text_styles`` and per-run ``font``) are either a **role key**
(``headline/subhead/body/data``) resolved through ``theme["fonts"]`` or a literal
family name.
"""

from __future__ import annotations

import copy

# The 12 PowerPoint-native theme colour slots. These map to MSO_THEME_COLOR in
# the builder and therefore track the template's colour scheme + show in the
# PowerPoint colour picker. Names outside this set (semantic roles, hex) resolve
# to explicit RGB instead.
NATIVE_SLOTS = frozenset(
    {
        "dk1", "lt1", "dk2", "lt2",
        "accent1", "accent2", "accent3", "accent4", "accent5", "accent6",
        "hlink", "folHlink",
    }
)

FONT_ROLES = ("headline", "subhead", "body", "data")

# ---------------------------------------------------------------------------
# The base theme: Wilfred's "forest nocturne" brand as a LIGHT presentation
# palette (light background, deep-forest text, copper + emerald accents).
#
# Fonts use metric-compatible families (Caladea ~ Cambria serif, Carlito ~
# Calibri sans) — the committed .ttf faces under core/assets/fonts, which the
# Pillow preview renderer loads directly. Being Cambria/Calibri-metric keeps the
# preview close to how PowerPoint lays out the downloaded .pptx even if the
# viewer substitutes those faces. Swapping to the real brand faces = drop their
# .ttf in core/assets/fonts + update these four names.
# ---------------------------------------------------------------------------
WILFRED_BASE_THEME: dict = {
    "fonts": {
        "headline": "Caladea",
        "subhead": "Caladea",
        "body": "Carlito",
        "data": "Carlito",
    },
    "colors": {
        # 12 PowerPoint-native slots
        "dk1": "#12241B",       # deep forest — primary text
        "lt1": "#FBFAF6",       # warm off-white — slide background
        "dk2": "#1F3D30",       # forest green — headings/secondary dark
        "lt2": "#ECEFE9",       # pale sage — bands / soft fills
        "accent1": "#B87333",   # copper — primary accent
        "accent2": "#2E6B52",   # emerald
        "accent3": "#7FA891",   # sage
        "accent4": "#1C4A42",   # deep teal
        "accent5": "#D9A441",   # gold
        "accent6": "#A9552F",   # terracotta
        "hlink": "#2E6B52",
        "folHlink": "#7FA891",
        # semantic roles (resolve to explicit RGB)
        "success": "#3E7D5A",
        "warning": "#D9A441",
        "danger": "#B23A2E",
        # ordered ramp for future chart support (names or hex)
        "chart_ramp": ["accent1", "accent2", "accent4", "accent5", "accent3", "accent6"],
    },
    "text_styles": {
        "headline": {"font": "headline", "size": 34, "bold": True, "italic": False, "color": "dk2"},
        "subhead": {"font": "subhead", "size": 20, "bold": False, "italic": False, "color": "accent1"},
        "body": {"font": "body", "size": 14, "bold": False, "italic": False, "color": "dk1"},
        "data": {"font": "data", "size": 12, "bold": False, "italic": False, "color": "dk1"},
        "quote": {"font": "headline", "size": 20, "bold": False, "italic": True, "color": "dk2"},
        # dk2, not accent3: captions carry real content (sources, context lines)
        # and accent3 is a hairline colour — 1.9–3:1 on lt1 across the presets,
        # unreadable at 9–10pt. dk2 keeps small text at WCAG-ish contrast.
        "caption": {"font": "data", "size": 10, "bold": False, "italic": False, "color": "dk2"},
    },
    # Bullet glyphs: ``char`` marks top-level bullets (the org style can override
    # it); ``sub_chars`` marks nested levels 1, 2, … — the last entry repeats for
    # anything deeper. ‣ needs the Arimo/Arial symbol fallback (Carlito lacks it).
    "bullet": {"char": "‣", "sub_chars": ["–", "◦"]},
    "boxes": {
        "callout": {"shape": "rounded_rect", "fill": "accent1", "text_color": "lt1", "class": "body"},
        "panel": {"shape": "rect", "fill": "lt2", "text_color": "dk1", "class": "body"},
        # The takeaway / conclusion bar: a quiet full-width strip carrying the
        # slide's one-line "so what", placed just above the source line.
        "takeaway": {"shape": "rounded_rect", "fill": "lt2", "text_color": "dk1", "class": "body"},
        "pill": {"shape": "rounded_rect", "fill": "dk2", "text_color": "lt1", "class": "data"},
        "arrow_r": {"shape": "right_arrow", "fill": "accent2", "text_color": "lt1", "class": "data"},
        "arrow_l": {"shape": "left_arrow", "fill": "accent2", "text_color": "lt1", "class": "data"},
    },
    "table": {
        "header_fill": "dk2",
        "header_color": "lt1",
        "band_fill": "lt2",
        "grid_color": "accent3",
        "text_class": "data",
    },
    # Deck-wide rendering effects — a deck choice (set on ``content["theme"]``),
    # NOT part of any named theme, so a theme switch carries it over (see
    # keep_deck_effects). ``shape_shadow``: every shape gets the same drop shadow
    # in both the preview and the .pptx (true = SHAPE_SHADOW, or an object with
    # its own values — shape_shadow_spec); off = flat. ``corner_radius`` (pt,
    # optional): the deck's default rounded_rect corner (shape_corner_radius).
    "effects": {"shape_shadow": False},
    # Footer band — stamped by the builder on every non-skip_footer slide (never in
    # slide JSON). A theme's footer is a full-bleed band (FOOTER_BAND_H tall, at the
    # bottom of the slide) carrying three grid sections; see default_footer().
    # ``bg_color`` fills the whole band (""=none); ``text`` is the disclaimer used by
    # a section with content "text"; ``size``/``color`` style the section text.
    "footer": {
        "bg_color": "",
        "text": "",
        "size": 9,
        "color": "dk2",
        "sections": [
            {"colspan": 4, "align": "left", "content": "none"},
            {"colspan": 4, "align": "center", "content": "none"},
            {"colspan": 4, "align": "right", "content": "page"},
        ],
    },
}


# The drop shadow ``effects.shape_shadow: true`` turns on: blur radius and offset
# in points, the direction in degrees clockwise from the right (90 = straight
# down, PowerPoint's convention), black at this alpha. A deck may give its own
# values (see shape_shadow_spec). Both renderers read the resolved spec, so the
# preview's blurred silhouette and the .pptx ``<a:outerShdw>`` match.
SHAPE_SHADOW = {"blur_pt": 4.0, "dist_pt": 3.0, "angle": 90.0, "alpha": 0.35, "color": "000000"}
SHAPE_SHADOW_MAX_PT = 40.0  # blur and distance ceiling


def _effect_number(value, lo: float, hi: float) -> float | None:
    """A number clamped to ``lo..hi``, or ``None`` for anything that is not one
    (the deck's ``theme`` dict is not schema-validated)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        return None
    return float(max(lo, min(hi, value)))


def shape_shadow_spec(theme: dict) -> dict | None:
    """The deck's one shape shadow, or ``None`` when shapes are flat.

    ``effects.shape_shadow`` is ``true`` (the SHAPE_SHADOW defaults) or an object
    with any of ``blur`` / ``distance`` (pt, 0–40), ``angle`` (degrees clockwise
    from the right), ``opacity`` (0–1) and ``color`` (a theme colour name or
    #hex); a missing or unusable key keeps its default. Returns
    ``{blur_pt, dist_pt, angle, alpha, color}`` with ``color`` as ``RRGGBB``.
    """
    raw = (theme.get("effects") or {}).get("shape_shadow")
    if not raw:
        return None
    spec = dict(SHAPE_SHADOW)
    if not isinstance(raw, dict):
        return spec
    for key, src, hi in (("blur_pt", "blur", SHAPE_SHADOW_MAX_PT),
                         ("dist_pt", "distance", SHAPE_SHADOW_MAX_PT), ("alpha", "opacity", 1.0)):
        value = _effect_number(raw.get(src), 0.0, hi)
        if value is not None:
            spec[key] = value
    angle = _effect_number(raw.get("angle"), -3600.0, 3600.0)
    if angle is not None:
        spec["angle"] = angle % 360.0
    color = raw.get("color")
    if isinstance(color, str) and color:
        hexv = color if color.startswith("#") else (theme.get("colors") or {}).get(color)
        nh = _norm_hex(hexv) if isinstance(hexv, str) else None
        if nh:
            spec["color"] = nh
    return spec


# A rounded_rect's own text rectangle is inset from the box by this fraction of
# the corner radius on every side (OOXML roundRect: il = r × 29289/100000, i.e.
# 1 − cos 45°), so text clears the curve.
ROUND_RECT_TEXT_INSET = 0.29289


def shape_corner_radius(theme: dict, el: dict) -> float:
    """Corner radius (pt) of a ``rounded_rect``: the shape's own ``radius``, else
    the deck's ``effects.corner_radius``, else 14% of the short side capped at
    12pt (a subtle card corner on a big panel rather than a pill curve). Always
    at most half the short side — a pill, PowerPoint's own maximum. Both
    renderers take it from here so the download matches the preview.
    """
    short = max(0.0, float(min(el.get("w") or 0, el.get("h") or 0)))
    radius = None
    for value in (el.get("radius"), (theme.get("effects") or {}).get("corner_radius")):
        if _effect_number(value, 0.0, short / 2) is not None and value >= 0:
            radius = _effect_number(value, 0.0, short / 2)
            break
    if radius is None:
        radius = min(0.14 * short, 12.0)
    return radius


def keep_deck_effects(prev_theme: dict | None, override: dict) -> dict:
    """Carry a deck's ``effects`` block across a named-theme switch.

    Effects (shape_shadow) are a per-deck choice the model or user made, not a
    property of any named theme, so replacing ``content["theme"]`` with a theme's
    override must not silently reset them."""
    effects = (prev_theme or {}).get("effects")
    if not effects:
        return override
    out = dict(override)
    out["effects"] = copy.deepcopy(effects)
    return out


# ---------------------------------------------------------------------------
# Preset themes — colour palettes a user can pick from the slide panel. Each is
# a sparse override of WILFRED_BASE_THEME (colours only), so the structure/fonts/
# text styles stay consistent. "forest" is the base (empty override).
# ---------------------------------------------------------------------------
PRESET_THEMES: dict[str, dict] = {
    "forest": {"label": "Forest", "theme": {}},
    "slate": {"label": "Slate", "theme": {"colors": {
        "dk1": "#1E293B", "lt1": "#F8FAFC", "dk2": "#334155", "lt2": "#E7ECF2",
        "accent1": "#2563EB", "accent2": "#0EA5E9", "accent3": "#94A3B8",
        "accent4": "#1E3A8A", "accent5": "#F59E0B", "accent6": "#64748B",
        "success": "#16A34A", "warning": "#F59E0B", "danger": "#DC2626",
        "hlink": "#2563EB", "folHlink": "#0EA5E9",
        "chart_ramp": ["accent1", "accent2", "accent4", "accent5", "accent3", "accent6"],
    }}},
    "warm": {"label": "Warm sand", "theme": {"colors": {
        "dk1": "#3F2E24", "lt1": "#FBF7F0", "dk2": "#5C4433", "lt2": "#F0E6D8",
        "accent1": "#C2410C", "accent2": "#B45309", "accent3": "#D6BFA8",
        "accent4": "#78350F", "accent5": "#EAB308", "accent6": "#9A3412",
        "success": "#4D7C4E", "warning": "#EAB308", "danger": "#B91C1C",
        "hlink": "#C2410C", "folHlink": "#B45309",
        "chart_ramp": ["accent1", "accent2", "accent4", "accent5", "accent3", "accent6"],
    }}},
    "mono": {"label": "Monochrome", "theme": {"colors": {
        "dk1": "#1A1A1A", "lt1": "#FAFAFA", "dk2": "#2E2E2E", "lt2": "#ECECEC",
        "accent1": "#0D9488", "accent2": "#525252", "accent3": "#A3A3A3",
        "accent4": "#404040", "accent5": "#0F766E", "accent6": "#171717",
        "success": "#15803D", "warning": "#CA8A04", "danger": "#B91C1C",
        "hlink": "#0D9488", "folHlink": "#525252",
        "chart_ramp": ["accent1", "accent2", "accent4", "accent5", "accent3", "accent6"],
    }}},
    "ocean": {"label": "Ocean", "theme": {"colors": {
        "dk1": "#0F2A38", "lt1": "#F4FAFC", "dk2": "#164E5B", "lt2": "#DDEEF0",
        "accent1": "#0E7490", "accent2": "#0891B2", "accent3": "#7DD3D8",
        "accent4": "#155E63", "accent5": "#F0A81E", "accent6": "#2C6E7F",
        "success": "#0F766E", "warning": "#F0A81E", "danger": "#C2410C",
        "hlink": "#0E7490", "folHlink": "#0891B2",
        "chart_ramp": ["accent1", "accent2", "accent4", "accent5", "accent3", "accent6"],
    }}},
}


def preset_swatches() -> list[dict]:
    """``[{name, label, bg, text, accent}]`` for the theme-picker UI (resolved hex)."""
    out = []
    for name, spec in PRESET_THEMES.items():
        colors = _deep_merge(WILFRED_BASE_THEME, spec["theme"])["colors"]
        out.append({
            "name": name, "label": spec["label"],
            "bg": colors["lt1"], "dark": colors["dk2"], "accent": colors["accent1"],
        })
    return out


def preset_theme_override(name: str) -> dict | None:
    """The sparse ``theme`` override dict for a preset name (None if unknown)."""
    spec = PRESET_THEMES.get(name)
    return copy.deepcopy(spec["theme"]) if spec is not None else None


# ---------------------------------------------------------------------------
# Organization slide style — the slide sibling of the doc "styles" setting
# (core.styles). An org admin builds a full custom theme (Org settings → Slide
# styles): colours, fonts, typography sizes and table colours, seeded from one
# of the presets as a "Quick pick". It seeds the ``theme`` of every new deck
# authored in that org, so decks match the org's brand without the model having
# to choose. Stored on ``Organization.preferences["slide_theme"]``.
#
# Two stored shapes are supported:
#   * NEW (full custom): ``{"colors": {...}, "fonts": {...}, "typography": {...},
#     "tables": {...}}`` — what the settings form saves.
#   * OLD (preset only): ``{"name": <preset>}`` — kept for back-compat; expands
#     to that preset's fields.
# An org that never configured a style seeds nothing (decks inherit the base).
# ---------------------------------------------------------------------------
DEFAULT_SLIDE_THEME = "forest"

# Colour levers the org style exposes (each is a base-theme colour slot).
SLIDE_STYLE_COLOR_KEYS = (
    "lt1", "dk1", "dk2", "lt2",
    "accent1", "accent2", "accent3", "accent4", "accent5", "accent6",
    "success", "warning", "danger",
)

# Font roles the org can pick. Values MUST be a bundled family (a directory
# under ``core/assets/fonts``): the Pillow preview resolves a face by that
# directory name, so — unlike doc styles, which substitutes at export — a name
# outside the bundle would silently fall back to Carlito. SLIDE_FONT_FAMILIES is
# the allow-list; each is metric-compatible with a common proprietary face.
SLIDE_STYLE_FONT_KEYS = ("headline", "subhead", "body", "data")
SLIDE_FONT_FAMILIES = (
    ("Caladea", "Caladea — Cambria-style serif"),
    ("Tinos", "Tinos — Times-style serif"),
    ("Gelasio", "Gelasio — Georgia-style serif"),
    ("EBGaramond", "EB Garamond — serif"),
    ("Carlito", "Carlito — Calibri-style sans"),
    ("Arimo", "Arimo — Arial-style sans"),
    ("Cousine", "Cousine — Courier-style mono"),
)
_SLIDE_FONT_KEYS = frozenset(k for k, _ in SLIDE_FONT_FAMILIES)


def slide_font_allowed(name, org=None) -> bool:
    """True if ``name`` is a bundled slide font key or a family the ``org`` uploaded.

    Uploaded fonts live as ``FontAsset`` rows (the same store the doc/PDF side uses),
    so a font uploaded for canvas or slides is selectable in both. Lazy-imports Django
    so this module stays importable without it; only queries when ``org`` is given.
    """
    if not isinstance(name, str) or not name:
        return False
    if name in _SLIDE_FONT_KEYS:
        return True
    if org is None:
        return False
    try:
        from accounts.models import FontAsset
        from core.fonts import normalize_font_name

        return FontAsset.objects.filter(
            organization=org, source=FontAsset.SOURCE_UPLOAD,
            family_norm=normalize_font_name(name),
        ).exists()
    except Exception:  # noqa: BLE001 — a lookup failure must not block saving
        return False

# Typography sizes exposed: form key -> (text-style key, min pt, max pt).
SLIDE_STYLE_SIZE_KEYS = {
    "headline_size": ("headline", 18, 60),
    "subhead_size": ("subhead", 10, 40),
    "body_size": ("body", 8, 28),
}
SLIDE_BULLET_MAX = 4
# Optional line heights (a multiple of the font size): form key -> text-style
# key. A key is present in a theme's ``typography`` only when it is set; absent
# means the renderers' default spacing, so themes saved before these existed
# are unchanged.
SLIDE_STYLE_LINE_HEIGHT_KEYS = {
    "headline_line_height": "headline",
    "subhead_line_height": "subhead",
    "body_line_height": "body",
}

# Table colour levers (each maps straight onto a ``theme["table"]`` key).
SLIDE_STYLE_TABLE_KEYS = ("header_fill", "header_color", "band_fill", "grid_color")

# Presentation metadata for the settings form (key, label, group). Colocated
# with the keys so the two never drift; consumed by the org-settings template.
SLIDE_COLOR_FIELD_META = (
    ("lt1", "Background", "Core"),
    ("dk1", "Body text", "Core"),
    ("dk2", "Headings", "Core"),
    ("lt2", "Band / soft fill", "Core"),
    ("accent1", "Accent 1 (primary)", "Accents"),
    ("accent2", "Accent 2", "Accents"),
    ("accent3", "Accent 3", "Accents"),
    ("accent4", "Accent 4", "Accents"),
    ("accent5", "Accent 5", "Accents"),
    ("accent6", "Accent 6", "Accents"),
    ("success", "Success", "Semantic"),
    ("warning", "Warning", "Semantic"),
    ("danger", "Danger", "Semantic"),
)
SLIDE_FONT_FIELD_META = (
    ("headline", "Headline / titles"),
    ("subhead", "Subheads"),
    ("body", "Body text"),
    ("data", "Data / tables"),
)
SLIDE_SIZE_FIELD_META = (
    ("headline_size", "Headline size", 18, 60),
    ("subhead_size", "Subhead size", 10, 40),
    ("body_size", "Body size", 8, 28),
)
SLIDE_TABLE_FIELD_META = (
    ("header_fill", "Header fill"),
    ("header_color", "Header text"),
    ("band_fill", "Banded row fill"),
    ("grid_color", "Gridlines"),
)

# ---------------------------------------------------------------------------
# Footer (part of a theme). A theme's footer is a full-bleed band (fixed height,
# edge-to-edge to the bottom) with three sections laid left->right on the
# 12-column grid; each section spans ``colspan`` columns, aligns its content, and
# shows one of: nothing, the theme logo, the disclaimer text, or the page number.
# ---------------------------------------------------------------------------
FOOTER_CONTENTS = ("none", "logo", "text", "page")
FOOTER_ALIGNS = ("left", "center", "right")
FOOTER_SECTION_COUNT = 3
FOOTER_TEXT_MAX = 200
FOOTER_BAND_H = 28  # fixed band height in points (renderer constant, not user-set)
# Footer logo height in points (user-set, per theme). The default reproduces the
# historical look (band height minus symmetric padding); the logo is always
# vertically centred on the band.
FOOTER_LOGO_H_DEFAULT = 20
FOOTER_LOGO_H_MIN = 8
FOOTER_LOGO_H_MAX = 48

# Metadata for the theme-editor footer UI.
FOOTER_CONTENT_META = (
    ("none", "Empty"),
    ("logo", "Logo"),
    ("text", "Disclaimer text"),
    ("page", "Page number"),
)
FOOTER_ALIGN_META = (("left", "Left"), ("center", "Center"), ("right", "Right"))


def default_footer() -> dict:
    """The default footer — a single page-number section on the right, i.e. the
    historical "page number bottom-right, nothing else" look."""
    return {
        "bg_color": "",
        "text": "",
        "logo_height": FOOTER_LOGO_H_DEFAULT,
        "sections": [
            {"colspan": 4, "align": "left", "content": "none"},
            {"colspan": 4, "align": "center", "content": "none"},
            {"colspan": 4, "align": "right", "content": "page"},
        ],
    }


def clamp_footer_logo_height(value) -> int:
    """Coerce a footer logo height (points) to an int within the allowed range."""
    try:
        h = int(round(float(value)))
    except (TypeError, ValueError):
        h = FOOTER_LOGO_H_DEFAULT
    return max(FOOTER_LOGO_H_MIN, min(FOOTER_LOGO_H_MAX, h))


def footer_logo_box(logo_height, y0=None, band_h=None) -> tuple[int, float]:
    """``(height_pt, top_pt)`` for a footer logo, vertically centred on the band
    and clamped so it never spills past the slide's bottom edge. Shared by both
    renderers so the .pptx and preview place the logo identically."""
    band_h = FOOTER_BAND_H if band_h is None else band_h
    if y0 is None:
        y0 = 540 - band_h
    h = clamp_footer_logo_height(logo_height)
    top = y0 + (band_h - h) / 2.0          # centre on the band
    max_top = (y0 + band_h) - 2 - h        # keep 2pt clear of the slide bottom
    if top > max_top:
        top = max_top
    return h, top


def _hex_hash(value) -> str:
    """A stored/derived colour as ``#RRGGBB`` (fallback ``#000000``)."""
    nh = _norm_hex(value) if isinstance(value, str) else None
    return "#" + nh if nh else "#000000"


def _slot_hex(colors: dict, ref: str) -> str:
    """Resolve a table colour ref (slot name or #hex) to a concrete ``#RRGGBB``."""
    if isinstance(ref, str) and ref.startswith("#"):
        return _hex_hash(ref)
    return _hex_hash(colors.get(ref))


def slide_style_defaults() -> dict:
    """The full slide-style field set at base-theme values (form defaults)."""
    return _full_style_from_override({})


def _full_style_from_override(override: dict) -> dict:
    """Resolve a sparse theme ``override`` to the full org-style field set.

    Colours and table colours come out as concrete ``#RRGGBB`` (table slots are
    dereferenced), fonts as bundled family keys, sizes as ints. Used to expand a
    preset (or the base) into form fields.
    """
    theme = _deep_merge(WILFRED_BASE_THEME, override or {})
    colors = theme["colors"]
    base_fonts = WILFRED_BASE_THEME["fonts"]
    line_heights = {}
    for key, style_key in SLIDE_STYLE_LINE_HEIGHT_KEYS.items():
        value = clean_line_height(theme["text_styles"][style_key].get("line_height"))
        if value is not None:
            line_heights[key] = value
    return {
        "colors": {k: _hex_hash(colors.get(k)) for k in SLIDE_STYLE_COLOR_KEYS},
        "fonts": {
            k: (theme["fonts"].get(k) or base_fonts[k])
            for k in SLIDE_STYLE_FONT_KEYS
        },
        "typography": {
            "headline_size": int(theme["text_styles"]["headline"]["size"]),
            "subhead_size": int(theme["text_styles"]["subhead"]["size"]),
            "body_size": int(theme["text_styles"]["body"]["size"]),
            "bullet_char": theme["bullet"]["char"],
            **line_heights,
        },
        "tables": {k: _slot_hex(colors, theme["table"][k]) for k in SLIDE_STYLE_TABLE_KEYS},
    }


def _is_full_style(stored) -> bool:
    """True when a stored value is the NEW full-custom shape (not ``{"name":…}``)."""
    return isinstance(stored, dict) and any(
        k in stored for k in ("colors", "fonts", "typography", "tables")
    )


def get_org_slide_style(org) -> dict:
    """Resolve an org's full slide-style field set (colours/fonts/typography/tables).

    ``org`` may be ``None`` (no membership) → base defaults. Tolerant of malformed
    stored values (falls back to defaults / the base preset). This is what the
    settings form binds to; :func:`org_slide_theme_override` turns it into a deck
    theme override.
    """
    stored = (getattr(org, "preferences", None) or {}).get("slide_theme") if org is not None else None
    if _is_full_style(stored):
        clean, err = validate_org_slide_style(stored, allow_any_font=True)
        return clean if (clean and not err) else slide_style_defaults()
    # Old shape {"name": preset} or nothing — expand the preset into fields.
    name = stored.get("name") if isinstance(stored, dict) else None
    if name not in PRESET_THEMES:
        name = DEFAULT_SLIDE_THEME
    return _full_style_from_override(preset_theme_override(name))


def validate_org_slide_style(data, *, org=None, allow_any_font=False) -> tuple[dict | None, str | None]:
    """Validate a slide-style payload from the org settings endpoint.

    Returns ``(clean, None)`` — ``clean`` is the full field set
    (``colors``/``fonts``/``typography``/``tables``) — or ``(None, error)``. A
    bare ``{"name": <preset>}`` is accepted and expanded (back-compat / a raw
    quick-pick save).

    Fonts must be a bundled key or one of ``org``'s uploaded families (see
    :func:`slide_font_allowed`). ``allow_any_font`` skips that gate for READ-path
    re-validation of already-stored themes, so a theme never vanishes because its
    font was later removed from the allow-list.
    """
    if not isinstance(data, dict):
        return None, "Invalid slide style payload."

    # Quick path: a bare preset name expands to that preset's fields.
    if not _is_full_style(data):
        name = data.get("name", DEFAULT_SLIDE_THEME)
        if not isinstance(name, str) or name not in PRESET_THEMES:
            return None, "Choose one of the available slide themes."
        return _full_style_from_override(preset_theme_override(name)), None

    defaults = slide_style_defaults()
    clean: dict = {"colors": {}, "fonts": {}, "typography": {}, "tables": {}}

    colors_in = data.get("colors") or {}
    if not isinstance(colors_in, dict):
        return None, "Invalid colours."
    for key in SLIDE_STYLE_COLOR_KEYS:
        val = colors_in.get(key, defaults["colors"][key])
        nh = _norm_hex(val) if isinstance(val, str) else None
        if not nh:
            return None, "Colours must be hex like #2563EB."
        clean["colors"][key] = "#" + nh

    fonts_in = data.get("fonts") or {}
    if not isinstance(fonts_in, dict):
        return None, "Invalid fonts."
    for key in SLIDE_STYLE_FONT_KEYS:
        val = fonts_in.get(key, defaults["fonts"][key])
        if not isinstance(val, str) or not val:
            val = defaults["fonts"][key]
        elif not allow_any_font and not slide_font_allowed(val, org):
            return None, "Pick a slide font from the list."
        clean["fonts"][key] = val

    typo_in = data.get("typography") or {}
    if not isinstance(typo_in, dict):
        return None, "Invalid typography."
    for size_key, (_style, lo, hi) in SLIDE_STYLE_SIZE_KEYS.items():
        val = typo_in.get(size_key, defaults["typography"][size_key])
        try:
            iv = int(val)
        except (TypeError, ValueError):
            return None, f"{size_key.replace('_', ' ').title()} must be a number."
        if not (lo <= iv <= hi):
            return None, f"{size_key.replace('_', ' ').title()} must be between {lo} and {hi}."
        clean["typography"][size_key] = iv
    bullet = typo_in.get("bullet_char", defaults["typography"]["bullet_char"])
    if not isinstance(bullet, str) or not bullet.strip():
        bullet = defaults["typography"]["bullet_char"]
    clean["typography"]["bullet_char"] = bullet.strip()[:SLIDE_BULLET_MAX]
    for lh_key in SLIDE_STYLE_LINE_HEIGHT_KEYS:
        val = typo_in.get(lh_key)
        if val is None or (isinstance(val, str) and not val.strip()):
            continue  # blank = not set
        label = lh_key.replace("_", " ").capitalize()
        try:
            fv = round(float(val), 2)
        except (TypeError, ValueError):
            return None, f"{label} must be a number."
        if isinstance(val, bool) or clean_line_height(fv) is None:
            return None, f"{label} must be between {LINE_HEIGHT_MIN} and {LINE_HEIGHT_MAX:g}."
        clean["typography"][lh_key] = fv

    tables_in = data.get("tables") or {}
    if not isinstance(tables_in, dict):
        return None, "Invalid table colours."
    for key in SLIDE_STYLE_TABLE_KEYS:
        val = tables_in.get(key, defaults["tables"][key])
        nh = _norm_hex(val) if isinstance(val, str) else None
        if not nh:
            return None, "Table colours must be hex like #1F3D30."
        clean["tables"][key] = "#" + nh

    return clean, None


def _style_to_override(style: dict) -> dict:
    """Turn a full org-style field set into a sparse deck ``theme`` override."""
    text_styles = {
        "headline": {"size": style["typography"]["headline_size"]},
        "subhead": {"size": style["typography"]["subhead_size"]},
        "body": {"size": style["typography"]["body_size"]},
    }
    for key, style_key in SLIDE_STYLE_LINE_HEIGHT_KEYS.items():
        value = clean_line_height(style["typography"].get(key))
        if value is not None:
            text_styles[style_key]["line_height"] = value
    return {
        "colors": dict(style["colors"]),
        "fonts": dict(style["fonts"]),
        "text_styles": text_styles,
        "bullet": {"char": style["typography"]["bullet_char"]},
        "table": dict(style["tables"]),
    }


def org_slide_theme_override(org) -> dict:
    """The sparse deck ``theme`` override for an org's configured slide style.

    Empty dict when the org never configured a style (or there's no org) — callers
    seed a new deck's ``theme`` with this only when it's non-empty, so unconfigured
    orgs leave decks on the base theme.
    """
    stored = (getattr(org, "preferences", None) or {}).get("slide_theme") if org is not None else None
    if _is_full_style(stored):
        clean, err = validate_org_slide_style(stored, allow_any_font=True)
        return _style_to_override(clean) if (clean and not err) else {}
    # Old shape {"name": preset} — resolve via the preset (forest → empty).
    name = stored.get("name") if isinstance(stored, dict) else None
    if name not in PRESET_THEMES:
        name = DEFAULT_SLIDE_THEME
    return preset_theme_override(name) or {}


def preset_style_fields() -> dict:
    """``{preset_name: full-field-set}`` — the quick-pick populators for the form."""
    return {name: _full_style_from_override(spec["theme"]) for name, spec in PRESET_THEMES.items()}


def org_slide_theme_swatch(org) -> dict:
    """``{bg, dark, accent}`` for the org theme's swatch in the in-deck picker."""
    colors = get_org_slide_style(org)["colors"]
    return {"bg": colors["lt1"], "dark": colors["dk2"], "accent": colors["accent1"]}


# ---------------------------------------------------------------------------
# User custom slide themes — a user can save their own palettes (from the slide
# panel's theme picker) and reuse them across decks. Stored on
# ``UserSettings.preferences["slide_themes"]`` as a list of entries:
#   {"id": "c<hex>", "label": str, "base": <preset>, "colors": {accent1,dk2,lt1}}
# A custom theme = a base preset with three brand colours overridden (accent,
# heading/dark, background); everything else inherits the base so decks stay
# coherent. Ids are namespaced ("c…") so they can't collide with preset names.
# ---------------------------------------------------------------------------
import re as _re  # noqa: E402 — local alias, keep the module header clean
import uuid as _uuid  # noqa: E402

MAX_USER_SLIDE_THEMES = 12
# The brand levers a custom theme exposes -> the native slot each maps to.
CUSTOM_THEME_COLOR_KEYS = ("accent1", "dk2", "lt1")
_CUSTOM_HEX_RE = _re.compile(r"^#[0-9A-Fa-f]{6}$")
_CUSTOM_LABEL_MAX = 40


def validate_custom_slide_theme(data) -> tuple[dict | None, str | None]:
    """Validate a user's custom-theme payload (label + base preset + 3 colours).

    Returns ``(clean, None)`` — clean has ``label``/``base``/``colors`` but no
    ``id`` (the caller assigns one) — or ``(None, error_message)``.
    """
    if not isinstance(data, dict):
        return None, "Invalid theme payload."
    label = data.get("label")
    if not isinstance(label, str) or not label.strip():
        return None, "Give the theme a name."
    label = label.strip()[:_CUSTOM_LABEL_MAX]

    base = data.get("base", DEFAULT_SLIDE_THEME)
    if not isinstance(base, str) or base not in PRESET_THEMES:
        return None, "Pick a base theme."

    colors_in = data.get("colors")
    if not isinstance(colors_in, dict):
        return None, "Choose the theme colours."
    colors = {}
    for key in CUSTOM_THEME_COLOR_KEYS:
        val = colors_in.get(key)
        if not isinstance(val, str) or not _CUSTOM_HEX_RE.match(val.strip()):
            return None, "Colours must be hex like #2563EB."
        colors[key] = val.strip().upper()

    return {"label": label, "base": base, "colors": colors}, None


def user_slide_themes(user) -> list[dict]:
    """The user's saved custom themes (sanitised list, never raises)."""
    prefs = _user_prefs(user)
    raw = prefs.get("slide_themes") if isinstance(prefs, dict) else None
    if not isinstance(raw, list):
        return []
    out = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        clean, err = validate_custom_slide_theme(entry)
        if err or not isinstance(entry.get("id"), str):
            continue
        clean["id"] = entry["id"]
        out.append(clean)
    return out


def _user_prefs(user) -> dict:
    """Read a user's stored preferences dict (best-effort, no raise)."""
    try:
        from accounts.models import UserSettings

        us = UserSettings.objects.filter(user=user).first()
        return (us.preferences or {}) if us else {}
    except Exception:  # noqa: BLE001
        return {}


def new_custom_theme_id() -> str:
    """A fresh id for a custom theme, namespaced so it can't be a preset name."""
    return "c" + _uuid.uuid4().hex[:10]


def custom_theme_override(entry: dict) -> dict:
    """The sparse deck ``theme`` override for a stored custom-theme entry."""
    base = preset_theme_override(entry.get("base")) or {}
    return _deep_merge(base, {"colors": dict(entry.get("colors") or {})})


def _swatch_from_override(override: dict) -> dict:
    """Resolve an override's bg/dark/accent hexes for a picker swatch."""
    colors = _deep_merge(WILFRED_BASE_THEME, override)["colors"]
    return {"bg": colors["lt1"], "dark": colors["dk2"], "accent": colors["accent1"]}


def user_slide_theme_swatches(user) -> list[dict]:
    """``[{id,label,bg,dark,accent}]`` for the user's custom themes (picker UI)."""
    out = []
    for entry in user_slide_themes(user):
        sw = _swatch_from_override(custom_theme_override(entry))
        out.append({"id": entry["id"], "label": entry["label"], **sw})
    return out


def resolve_named_slide_theme(name: str, user=None) -> dict | None:
    """Resolve a theme *name* to its sparse override — a preset, or (with a
    ``user``) one of that user's saved custom themes. ``None`` if unknown."""
    preset = preset_theme_override(name)
    if preset is not None:
        return preset
    if user is not None:
        for entry in user_slide_themes(user):
            if entry["id"] == name:
                return custom_theme_override(entry)
    return None


# ---------------------------------------------------------------------------
# Themes v2 — first-class NAMED themes (colours + fonts + typography + tables +
# footer + a per-theme logo) at org and user scope. The built-ins are the
# PRESET_THEMES palettes (Forest/Slate/Warm sand/Monochrome/Ocean) expanded to
# full theme objects; Forest is the base/default.
# Org themes live on ``Organization.preferences["slide_themes"]`` (list) with
# ``["slide_theme_default"]``; user themes on ``UserSettings.preferences`` under
# the same keys. Old shapes (org single ``slide_theme``, colour-only user themes,
# removed presets) are upgraded to full themes at READ time — no data migration.
# ---------------------------------------------------------------------------
def new_slide_theme_id() -> str:
    """A fresh id for a v2 theme, namespaced so it can't collide with a preset name."""
    return "t" + _uuid.uuid4().hex[:10]


def _is_full_theme_entry(e) -> bool:
    """True for a v2 full theme (has all four style groups) vs. a legacy shape."""
    return isinstance(e, dict) and all(k in e for k in ("colors", "fonts", "typography", "tables"))


def slide_theme_defaults() -> dict:
    """The built-in Forest theme as a full v2 theme object (id ``forest``)."""
    style = slide_style_defaults()
    return {
        "id": "forest",
        "label": "Forest",
        "colors": style["colors"],
        "fonts": style["fonts"],
        "typography": style["typography"],
        "tables": style["tables"],
        "footer": default_footer(),
        "logo_ext": "",
    }


def builtin_slide_themes() -> list[dict]:
    """All built-in themes — each PRESET_THEMES palette as a full v2 theme object.

    Ids are the preset names (``forest``/``slate``/``warm``/``mono``/``ocean``),
    stable across releases so stored defaults and deck ``_theme_id`` provenance
    keep resolving.
    """
    out = []
    for name, spec in PRESET_THEMES.items():
        style = _full_style_from_override(spec["theme"])
        out.append({
            "id": name,
            "label": spec["label"],
            "colors": style["colors"],
            "fonts": style["fonts"],
            "typography": style["typography"],
            "tables": style["tables"],
            "footer": default_footer(),
            "logo_ext": "",
        })
    return out


def _validate_footer(data) -> tuple[dict | None, str | None]:
    """Validate a theme footer block; ``None`` -> the default footer."""
    if data is None:
        return default_footer(), None
    if not isinstance(data, dict):
        return None, "Invalid footer."
    bg = data.get("bg_color", "") or ""
    if bg:
        if bg in SLIDE_STYLE_COLOR_KEYS:
            pass  # a theme colour slot
        elif isinstance(bg, str) and _norm_hex(bg):
            bg = "#" + _norm_hex(bg)
        else:
            return None, "Footer background must be a theme colour or a hex value."
    text = data.get("text", "") or ""
    if not isinstance(text, str):
        return None, "Invalid footer text."
    text = text[:FOOTER_TEXT_MAX]
    logo_height = clamp_footer_logo_height(data.get("logo_height"))
    secs_in = data.get("sections")
    if secs_in is None:
        return {"bg_color": bg, "text": text, "logo_height": logo_height, "sections": default_footer()["sections"]}, None
    if not isinstance(secs_in, list) or len(secs_in) != FOOTER_SECTION_COUNT:
        return None, f"Footer needs exactly {FOOTER_SECTION_COUNT} sections."
    secs = []
    for s in secs_in:
        if not isinstance(s, dict):
            return None, "Invalid footer section."
        try:
            colspan = int(s.get("colspan", 4))
        except (TypeError, ValueError):
            return None, "Footer colspan must be a number."
        colspan = max(1, min(12, colspan))
        align = s.get("align", "left")
        if align not in FOOTER_ALIGNS:
            return None, "Invalid footer alignment."
        content = s.get("content", "none")
        if content not in FOOTER_CONTENTS:
            return None, "Invalid footer content."
        secs.append({"colspan": colspan, "align": align, "content": content})
    return {"bg_color": bg, "text": text, "logo_height": logo_height, "sections": secs}, None


def validate_slide_theme(data, *, org=None, allow_any_font=False) -> tuple[dict | None, str | None]:
    """Validate a full v2 theme payload (label + style groups + footer + logo_ext).

    Returns ``(clean, None)`` with NO ``id`` (the caller assigns/preserves it), or
    ``(None, error)``. Style groups reuse :func:`validate_org_slide_style`, so
    missing colour/font/size/table values fall back to Forest defaults. ``org`` /
    ``allow_any_font`` are forwarded to the font gate (see there).
    """
    if not isinstance(data, dict):
        return None, "Invalid theme payload."
    label = data.get("label")
    if not isinstance(label, str) or not label.strip():
        return None, "Give the theme a name."
    label = label.strip()[:_CUSTOM_LABEL_MAX]

    style, err = validate_org_slide_style({
        "colors": data.get("colors"),
        "fonts": data.get("fonts"),
        "typography": data.get("typography"),
        "tables": data.get("tables"),
    }, org=org, allow_any_font=allow_any_font)
    if err:
        return None, err

    footer, err = _validate_footer(data.get("footer"))
    if err:
        return None, err

    logo_ext = data.get("logo_ext")
    logo_ext = logo_ext if logo_ext in ("png", "jpg", "jpeg", "webp") else ""

    return {
        "label": label,
        "colors": style["colors"],
        "fonts": style["fonts"],
        "typography": style["typography"],
        "tables": style["tables"],
        "footer": footer,
        "logo_ext": logo_ext,
    }, None


def theme_to_deck_override(theme: dict) -> dict:
    """The deck ``content["theme"]`` override for a full theme object.

    Carries the style groups (via :func:`_style_to_override`), the ``footer`` block,
    and ``_theme_*`` provenance so the active theme is known and its logo resolvable.
    """
    ov = _style_to_override({
        "colors": theme["colors"],
        "fonts": theme["fonts"],
        "typography": theme["typography"],
        "tables": theme["tables"],
    })
    ov["footer"] = copy.deepcopy(theme.get("footer") or default_footer())
    ov["_theme_id"] = theme.get("id") or ""
    ov["_theme_label"] = theme.get("label") or ""
    ov["_theme_logo_ext"] = theme.get("logo_ext") or ""
    return ov


def _upgrade_legacy_theme(entry) -> dict | None:
    """Coerce any stored theme entry (v2 full, old colour-only, or synthesized) to
    a validated full v2 theme, preserving its id. ``None`` if unusable."""
    if not isinstance(entry, dict):
        return None
    if _is_full_theme_entry(entry):
        clean, err = validate_slide_theme(entry, allow_any_font=True)
        if err:
            return None
        clean["id"] = entry.get("id") or new_slide_theme_id()
        return clean
    # Old colour-only user theme {label, base, colours}.
    if "colors" in entry or "base" in entry:
        fields = _full_style_from_override(custom_theme_override(entry))
        clean = {
            "label": (entry.get("label") or "Custom")[:_CUSTOM_LABEL_MAX],
            **fields,
            "footer": default_footer(),
            "logo_ext": "",
        }
        clean["id"] = entry.get("id") or new_slide_theme_id()
        return clean
    return None


def org_slide_themes(org) -> list[dict]:
    """An org's full v2 themes (upgrading legacy shapes at read time)."""
    prefs = (getattr(org, "preferences", None) or {}) if org is not None else {}
    raw = prefs.get("slide_themes")
    if isinstance(raw, list) and raw:
        out = [t for t in (_upgrade_legacy_theme(e) for e in raw) if t]
        if out:
            return out
    # Back-compat: synthesize one org theme from the old single ``slide_theme``.
    if prefs.get("slide_theme") is not None:
        fields = get_org_slide_style(org)
        return [{
            "id": "org-legacy", "label": "Organization theme",
            **fields, "footer": default_footer(), "logo_ext": "",
        }]
    return []


def user_full_slide_themes(user) -> list[dict]:
    """A user's full v2 themes (upgrading legacy colour-only entries at read time)."""
    prefs = _user_prefs(user)
    raw = prefs.get("slide_themes") if isinstance(prefs, dict) else None
    if not isinstance(raw, list):
        return []
    return [t for t in (_upgrade_legacy_theme(e) for e in raw) if t]


def _org_default_theme_id(org) -> str:
    prefs = (getattr(org, "preferences", None) or {}) if org is not None else {}
    val = prefs.get("slide_theme_default")
    return val if isinstance(val, str) else ""


def _user_default_theme_id(user) -> str:
    val = _user_prefs(user).get("slide_theme_default")
    return val if isinstance(val, str) else ""


def list_available_themes(user=None, org=None) -> list[dict]:
    """Built-in themes + org themes + the user's themes — each a full object with ``scope``."""
    out = [dict(t, scope="builtin") for t in builtin_slide_themes()]
    out += [dict(t, scope="org") for t in org_slide_themes(org)]
    out += [dict(t, scope="user") for t in user_full_slide_themes(user)]
    return out


def resolve_theme_by_id(theme_id: str, user=None, org=None) -> dict | None:
    """The full theme object for ``theme_id`` across builtin/org/user scope, or None."""
    if not theme_id:
        return None
    for t in list_available_themes(user, org):
        if t.get("id") == theme_id:
            return t
    return None


def default_theme_for(user=None, org=None) -> dict:
    """The theme a NEW deck should use: user default -> org default -> the org's
    first theme (covers a legacy org that configured a single style) -> Forest."""
    for cand in (_user_default_theme_id(user), _org_default_theme_id(org)):
        if cand:
            t = resolve_theme_by_id(cand, user, org)
            if t:
                return t
    org_themes = org_slide_themes(org)
    if org_themes:
        return dict(org_themes[0], scope="org")
    return dict(slide_theme_defaults(), scope="builtin")


def theme_swatch(theme: dict) -> dict:
    """``{bg, dark, accent}`` hexes for a theme's picker swatch."""
    colors = (theme or {}).get("colors") or {}
    return {
        "bg": _hex_hash(colors.get("lt1")),
        "dark": _hex_hash(colors.get("dk2")),
        "accent": _hex_hash(colors.get("accent1")),
    }


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` onto a copy of ``base``.

    Nested dicts merge key-by-key; lists and scalars in ``override`` replace the
    corresponding value wholesale (so a deck can swap the whole ``chart_ramp``).
    """
    out = copy.deepcopy(base)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def resolve_theme(deck: dict) -> dict:
    """Return the effective theme for ``deck`` (base merged with deck overrides)."""
    return _deep_merge(WILFRED_BASE_THEME, (deck or {}).get("theme") or {})


def font_family(theme: dict, font_ref: str | None) -> str:
    """Resolve a font role key (headline/subhead/body/data) or literal name."""
    if not font_ref:
        return theme["fonts"]["body"]
    return theme["fonts"].get(font_ref, font_ref)


def bullet_char_for_level(theme: dict, level: int) -> str:
    """The bullet glyph for a paragraph nesting ``level`` (0 = top level).

    Level 0 uses ``bullet.char`` (the org-configurable glyph); deeper levels walk
    ``bullet.sub_chars``, repeating its last entry — so level 3+ reuses the
    level-2 glyph rather than inventing ever-deeper markers.
    """
    spec = (theme.get("bullet") or {})
    if level <= 0:
        return spec.get("char") or "•"
    subs = spec.get("sub_chars") or []
    if not subs:
        return spec.get("char") or "•"
    return subs[min(level - 1, len(subs) - 1)] or "•"


def base_text_style(theme: dict, cls: str | None) -> dict:
    """The theme defaults for a text class (falls back to ``body``)."""
    styles = theme["text_styles"]
    return dict(styles.get(cls or "body", styles["body"]))


def merge_run(base_style: dict, run: dict) -> dict:
    """Apply a run's short-key overrides onto a resolved base text style.

    ``run`` keys: ``font`` (role/literal), ``size``, ``b`` (bold), ``i``
    (italic), ``u`` (underline), ``color``. Absent keys inherit from base.
    """
    out = dict(base_style)
    if run.get("font"):
        out["font"] = run["font"]
    if run.get("size"):
        out["size"] = run["size"]
    if "b" in run and run["b"] is not None:
        out["bold"] = bool(run["b"])
    if "i" in run and run["i"] is not None:
        out["italic"] = bool(run["i"])
    if "u" in run and run["u"] is not None:
        out["underline"] = bool(run["u"])
    if run.get("color"):
        out["color"] = run["color"]
    return out


LINE_HEIGHT_MIN = 0.5
LINE_HEIGHT_MAX = 3.0


def clean_line_height(value) -> float | None:
    """A usable line height (a multiple of the font size) or ``None``.

    The deck's ``theme`` dict is not schema-validated, so a class value can be
    anything; a value that is not a number in range counts as "not set".
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not (LINE_HEIGHT_MIN <= value <= LINE_HEIGHT_MAX):
        return None
    return float(value)


def resolve_line_height(theme: dict, cls: str | None, para: dict) -> float | None:
    """The line height that applies to ``para``: its own ``line_height``, else
    its text class's (``text_styles.<class>.line_height``), else ``None`` — the
    renderer's own default spacing."""
    own = clean_line_height((para or {}).get("line_height"))
    if own is not None:
        return own
    return clean_line_height(base_text_style(theme, cls).get("line_height"))


def paragraph_line_pitch(theme: dict, cls: str | None, para: dict) -> float | None:
    """Distance between baselines for ``para`` in points, or ``None`` when no
    line height is set.

    Line height × the paragraph's largest run size, one value for every line:
    PowerPoint's exact spacing is per paragraph, and the preview and the
    ``.pptx`` both take their pitch from here so they cannot drift apart.
    """
    line_height = resolve_line_height(theme, cls, para)
    if line_height is None:
        return None
    base = base_text_style(theme, cls)
    sizes = [merge_run(base, run).get("size") or 14 for run in (para or {}).get("runs") or []]
    return line_height * float(max(sizes) if sizes else (base.get("size") or 14))


def _norm_hex(raw: str) -> str | None:
    """Normalise a hex colour to 6 upper-case digits, expanding 3-digit shorthand.
    Returns None for anything that isn't valid hex — so a bad literal degrades to
    'no colour' instead of crashing python-pptx's strict ``RGBColor.from_string``."""
    h = raw.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) == 6:
        try:
            int(h, 16)
        except ValueError:
            return None
        return h.upper()
    return None


def resolve_color(theme: dict, value: str | None) -> tuple[str, str] | None:
    """Resolve a colour value to ``("theme", slot)`` or ``("rgb", "RRGGBB")``.

    * ``None``/empty -> ``None`` (no colour set).
    * ``#RGB``/``#RRGGBB`` -> ``("rgb", "RRGGBB")`` (shorthand expanded, validated).
    * a native slot name -> ``("theme", slot)`` (the builder maps to
      MSO_THEME_COLOR so it tracks the template scheme + shows in the picker).
    * a semantic/other name present in ``theme["colors"]`` -> ``("rgb", hex)``.
    * anything unresolvable (incl. malformed hex) -> ``None``.
    """
    if not value:
        return None
    if value.startswith("#"):
        nh = _norm_hex(value)
        return ("rgb", nh) if nh else None
    if value in NATIVE_SLOTS:
        return ("theme", value)
    hexv = theme["colors"].get(value)
    if isinstance(hexv, str) and hexv.startswith("#"):
        nh = _norm_hex(hexv)
        return ("rgb", nh) if nh else None
    return None
