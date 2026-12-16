"""Resolve a deck theme's fonts to concrete faces (bytes) for the renderers.

The slide renderers (:mod:`chat.slides.pillow_render`, :mod:`chat.slides.pptx_build`)
are deliberately Django-free. This module is the Django-aware seam that resolves each
family a theme uses — bundled *or* org-uploaded — to font faces via :mod:`core.fonts`,
so the Pillow preview can rasterise an uploaded brand font and the ``.pptx`` builder can
embed it. A font uploaded for canvas/PDF or for slides resolves identically (same
``FontAsset`` store), so it is reusable across both.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Font roles a theme carries (mirrors chat.slides.theme.FONT_ROLES).
FONT_ROLES = ("headline", "subhead", "body", "data")


def theme_font_families(theme: dict) -> list[str]:
    """Distinct family names the theme's four font roles resolve to (order-stable)."""
    fonts = (theme or {}).get("fonts") or {}
    seen: set[str] = set()
    out: list[str] = []
    for role in FONT_ROLES:
        fam = fonts.get(role)
        if isinstance(fam, str) and fam and fam not in seen:
            seen.add(fam)
            out.append(fam)
    return out


# Upper bound on distinct families one deck resolves (each first-time Google family
# costs up to four downloads). Theme roles come first, so they always fit.
DECK_MAX_FONT_FAMILIES = 12


def _collect_font_refs(node, out: list) -> None:
    """Every string ``"font"`` value anywhere under ``node`` (dicts and lists)."""
    if isinstance(node, dict):
        for key, val in node.items():
            if key == "font" and isinstance(val, str):
                out.append(val)
            elif isinstance(val, (dict, list)):
                _collect_font_refs(val, out)
    elif isinstance(node, list):
        for item in node:
            _collect_font_refs(item, out)


def deck_font_families(theme: dict, deck: dict | None = None) -> list[str]:
    """Distinct families a deck uses: the theme's roles, literal fonts in its text
    styles, and every ``font`` set on the deck's slides (a role key such as
    ``"headline"`` maps to that role's family). Order-stable, capped at
    :data:`DECK_MAX_FONT_FAMILIES`."""
    fonts = (theme or {}).get("fonts") or {}
    refs: list = list(theme_font_families(theme))
    for style in ((theme or {}).get("text_styles") or {}).values():
        if isinstance(style, dict) and isinstance(style.get("font"), str):
            refs.append(style["font"])
    _collect_font_refs((deck or {}).get("slides") or [], refs)

    seen: set[str] = set()
    out: list[str] = []
    for ref in refs:
        fam = ref.strip() if isinstance(ref, str) else ""
        fam = fonts.get(fam, fam) if fam else ""
        if not isinstance(fam, str) or not fam or fam in seen:
            continue
        seen.add(fam)
        out.append(fam)
        if len(out) >= DECK_MAX_FONT_FAMILIES:
            break
    return out


def font_substitution_notes(bundle: dict | None) -> list[str]:
    """The notes for families that resolved to a stand-in (``visual``/``fallback``)."""
    return [
        rec["note"]
        for rec in (bundle or {}).values()
        if rec.get("fidelity") in ("visual", "fallback") and rec.get("note")
    ]


def is_bundled_family(name: str) -> bool:
    """True if ``name`` is a font we ship on disk (so the ``.pptx`` needn't embed it)."""
    try:
        from core.fonts import _BUNDLED_BY_NAME, normalize_font_name

        return normalize_font_name(name) in _BUNDLED_BY_NAME
    except Exception:  # noqa: BLE001
        return False


def resolve_deck_font_faces(theme: dict, org=None, *, deck: dict | None = None) -> dict:
    """Resolve every family the ``theme`` (and, given ``deck``, its slides) uses to a
    record the renderers consume.

    ``{family: {"name": actual, "bundled": bool, "faces": [core.fonts.FontFace, …],
    "fidelity": str, "note": str}}``.
    Each face carries raw ``data`` bytes + ``weight``/``style``/``fmt``. Never raises —
    a family that fails to resolve is simply omitted (the renderer then falls back to
    its bundled-on-disk lookup). Returns an empty dict when the theme has no fonts.
    """
    from core.fonts import resolve_font

    out: dict[str, dict] = {}
    for fam in deck_font_families(theme, deck):
        try:
            res = resolve_font(fam, org=org)
        except Exception:  # noqa: BLE001
            logger.warning("slide font resolve failed for %r", fam, exc_info=True)
            continue
        if not res.faces:
            continue
        out[fam] = {
            "name": res.actual or fam,
            "bundled": is_bundled_family(fam),
            "faces": list(res.faces),
            "fidelity": res.fidelity,
            "note": res.note,
        }
    return out
