"""Tests for chat.slides.schema and chat.slides.theme (pure, no DB)."""

from __future__ import annotations

import copy
import json

from django.test import SimpleTestCase

from chat.slides import schema, theme


def _valid_deck():
    return {
        "version": 1,
        "size": {"w": 960, "h": 540},
        "slides": [
            {
                "id": "s1",
                "name": "Title",
                "skip_footer": True,
                "elements": [
                    {
                        "id": "e1", "type": "text", "x": 60, "y": 200, "w": 840, "h": 120,
                        "class": "headline",
                        "paragraphs": [{"align": "center", "runs": [{"t": "Hello"}]}],
                    }
                ],
            },
            {
                "id": "s2", "name": "Body",
                "elements": [
                    {"id": "e1", "type": "table", "x": 40, "y": 80, "w": 880, "h": 300,
                     "rows": [[{"t": "A"}, {"t": "B"}], [{"t": "1"}, {"t": "2"}]]},
                    {"id": "e2", "type": "line", "x1": 40, "y1": 400, "x2": 920, "y2": 400,
                     "arrow": "end"},
                ],
            },
        ],
    }


class ClassifySlidePayloadTests(SimpleTestCase):
    def test_full_deck(self):
        self.assertEqual(schema.classify_slide_payload(_valid_deck()), ("deck", []))

    def test_single_slide(self):
        slide = _valid_deck()["slides"][0]
        self.assertEqual(schema.classify_slide_payload(slide), ("slide", []))

    def test_slide_with_bad_id_still_a_slide(self):
        # The slide-level id is dropped before insert, so it never blocks loading.
        slide = dict(_valid_deck()["slides"][0], id="NOT VALID!")
        self.assertEqual(schema.classify_slide_payload(slide)[0], "slide")

    def test_slide_does_not_mutate_input(self):
        slide = _valid_deck()["slides"][0]
        schema.classify_slide_payload(slide)
        self.assertEqual(slide["id"], "s1")

    def test_invalid_slide_issue_paths_are_slide_relative(self):
        slide = copy.deepcopy(_valid_deck()["slides"][0])
        del slide["elements"][0]["x"]
        kind, issues = schema.classify_slide_payload(slide)
        self.assertIsNone(kind)
        self.assertTrue(issues)
        self.assertTrue(all(not i["path"].startswith("slides.") for i in issues))

    def test_invalid_deck(self):
        deck = _valid_deck()
        deck["slides"][0]["elements"][0]["type"] = "nope"
        kind, issues = schema.classify_slide_payload(deck)
        self.assertIsNone(kind)
        self.assertTrue(issues)

    def test_empty_deck_rejected(self):
        kind, issues = schema.classify_slide_payload({"version": 1, "slides": []})
        self.assertIsNone(kind)
        self.assertEqual(issues[0]["path"], "slides")

    def test_neither(self):
        for payload in ({"foo": 1}, {}, [], "text", 3, None):
            with self.subTest(payload=payload):
                kind, issues = schema.classify_slide_payload(payload)
                self.assertIsNone(kind)
                self.assertTrue(issues)


class ValidateDeckTests(SimpleTestCase):
    def test_valid(self):
        self.assertEqual(schema.validate_deck(_valid_deck()), [])

    def test_not_an_object(self):
        self.assertTrue(schema.validate_deck([]))

    def test_missing_geometry(self):
        deck = {"slides": [{"elements": [{"type": "text", "x": 1, "y": 1, "w": 1}]}]}
        issues = schema.validate_deck(deck)
        self.assertTrue(any("h" in i["path"] for i in issues))

    def test_unknown_element_type(self):
        deck = {"slides": [{"elements": [{"type": "widget", "x": 1, "y": 1, "w": 1, "h": 1}]}]}
        self.assertTrue(schema.validate_deck(deck))

    def test_shape_vocabulary_is_closed(self):
        """Only shapes BOTH renderers draw faithfully validate; pptx-only presets
        (cloud, callout, …) are rejected so the preview never lies. Aliases
        older decks may carry still pass."""
        def deck_with(shape):
            return {"slides": [{"elements": [
                {"type": "shape", "x": 1, "y": 1, "w": 10, "h": 10, "shape": shape}]}]}

        for name in schema.SHAPE_NAMES + schema.SHAPE_ALIASES:
            self.assertEqual(schema.validate_deck(deck_with(name)), [], name)
        for bad in ("cloud", "callout", "lightning", "smiley", "blob"):
            issues = schema.validate_deck(deck_with(bad))
            self.assertTrue(issues, bad)
            self.assertIn("shape", issues[0]["path"])

    def test_keep_deck_effects_across_theme_switch(self):
        prev = {"colors": {"accent1": "#000000"}, "effects": {"shape_shadow": True}}
        override = {"colors": {"accent1": "#123456"}, "_theme_id": "slate"}
        out = theme.keep_deck_effects(prev, override)
        self.assertEqual(out["effects"], {"shape_shadow": True})
        self.assertEqual(out["_theme_id"], "slate")
        self.assertNotIn("effects", override)  # input untouched
        self.assertIs(theme.keep_deck_effects(None, override), override)
        # The base theme is flat; a deck override switches the shadow on.
        self.assertFalse(theme.resolve_theme({})["effects"]["shape_shadow"])
        self.assertTrue(theme.resolve_theme({"theme": prev})["effects"]["shape_shadow"])

    def test_slide_comment_is_valid(self):
        # ``comment`` is the layout seeds' authoring-note channel — it must
        # survive validation (unlike arbitrary unknown keys).
        deck = _valid_deck()
        deck["slides"][0]["comment"] = "Swap the bg for a photo."
        self.assertEqual(schema.validate_deck(deck), [])

    def test_unknown_top_level_key_forbidden(self):
        deck = _valid_deck()
        deck["bogus"] = 1
        self.assertTrue(schema.validate_deck(deck))

    def test_duplicate_slide_ids(self):
        deck = {"slides": [{"id": "s1"}, {"id": "s1"}]}
        issues = schema.validate_deck(deck)
        self.assertTrue(any("Duplicate slide id" in i["message"] for i in issues))

    def test_bad_id_format(self):
        deck = {"slides": [{"id": "S1 bad"}]}
        issues = schema.validate_deck(deck)
        self.assertTrue(any("Invalid id" in i["message"] for i in issues))

    def test_too_many_slides(self):
        deck = {"slides": [{} for _ in range(schema.MAX_SLIDES_PER_DECK + 1)]}
        issues = schema.validate_deck(deck)
        self.assertTrue(any("Too many slides" in i["message"] for i in issues))

    def test_sixty_slides_allowed(self):
        self.assertEqual(schema.MAX_SLIDES_PER_DECK, 60)
        deck = {"slides": [{} for _ in range(60)]}
        self.assertEqual(schema.validate_deck(deck), [])

    def test_layout_field_is_a_valid_slide_field(self):
        from chat.slides.layouts import LAYOUT_IDS, get_layout

        seed = get_layout("two_col")
        self.assertEqual(seed["layout"], "two_col")
        self.assertEqual(schema.validate_deck({"slides": [seed]}), [])
        # Every premade layout still validates with its id recorded.
        for lid in LAYOUT_IDS:
            self.assertEqual(schema.validate_deck({"slides": [get_layout(lid)]}), [], lid)

    def test_table_span_rejected(self):
        deck = {"slides": [{"elements": [
            {"type": "table", "x": 1, "y": 1, "w": 1, "h": 1, "rows": [[{"t": "a", "span": 2}]]},
        ]}]}
        self.assertTrue(schema.validate_deck(deck))

    def test_valid_chart(self):
        deck = {"version": 1, "slides": [{"elements": [
            {"type": "chart", "x": 1, "y": 1, "w": 400, "h": 300, "chart": "column",
             "categories": ["A", "B"], "series": [{"name": "S", "values": [1.0, 2.0]}]},
        ]}]}
        self.assertEqual(schema.validate_deck(deck), [])

    def test_chart_needs_a_series(self):
        deck = {"version": 1, "slides": [{"elements": [
            {"type": "chart", "x": 1, "y": 1, "w": 400, "h": 300, "chart": "pie", "series": []},
        ]}]}
        issues = schema.validate_deck(deck)
        self.assertTrue(any("at least one series" in i["message"] for i in issues))

    def test_chart_too_many_series(self):
        deck = {"version": 1, "slides": [{"elements": [
            {"type": "chart", "x": 1, "y": 1, "w": 400, "h": 300, "chart": "column",
             "series": [{"name": str(i), "values": [1]} for i in range(schema.MAX_CHART_SERIES + 1)]},
        ]}]}
        issues = schema.validate_deck(deck)
        self.assertTrue(any("Too many chart series" in i["message"] for i in issues))

    def test_valid_scatter_and_bubble(self):
        deck = {"version": 1, "slides": [{"elements": [
            {"type": "chart", "x": 1, "y": 1, "w": 400, "h": 300, "chart": "scatter",
             "series": [{"name": "A", "points": [[3, 120], [5, 90, 10]]}]},
        ]}]}
        self.assertEqual(schema.validate_deck(deck), [])

    def test_scatter_bad_point_rejected(self):
        deck = {"version": 1, "slides": [{"elements": [
            {"type": "chart", "x": 1, "y": 1, "w": 400, "h": 300, "chart": "scatter",
             "series": [{"name": "A", "points": [[3]]}]},  # needs [x, y]
        ]}]}
        issues = schema.validate_deck(deck)
        self.assertTrue(any("scatter point" in i["message"] for i in issues))

    def test_histogram_bins_out_of_range_rejected(self):
        deck = {"version": 1, "slides": [{"elements": [
            {"type": "chart", "x": 1, "y": 1, "w": 400, "h": 300, "chart": "histogram",
             "bins": 200, "series": [{"values": [1, 2, 3]}]},
        ]}]}
        issues = schema.validate_deck(deck)
        self.assertTrue(any("bins must be" in i["message"] for i in issues))

    def test_valid_bullet(self):
        deck = {"version": 1, "slides": [{"elements": [
            {"type": "chart", "x": 1, "y": 1, "w": 400, "h": 300, "chart": "bullet",
             "categories": ["Rev", "NPS"], "series": [{"values": [72, 58]}],
             "targets": [80, 60], "bands": [40, 70, 100]},
        ]}]}
        self.assertEqual(schema.validate_deck(deck), [])

    def test_zero_or_negative_dimension_rejected(self):
        deck = {"version": 1, "slides": [{"elements": [
            {"type": "shape", "x": 1, "y": 1, "w": 0, "h": 50, "shape": "rect"},
        ]}]}
        self.assertTrue(any("must be positive" in i["message"] for i in schema.validate_deck(deck)))

    def test_zero_deck_size_rejected(self):
        deck = {"version": 1, "size": {"w": 0, "h": 540}, "slides": []}
        self.assertTrue(any("size must be positive" in i["message"] for i in schema.validate_deck(deck)))

    def test_valid_curved_line(self):
        deck = {"version": 1, "slides": [{"elements": [
            {"type": "line", "x1": 40, "y1": 40, "x2": 300, "y2": 40, "curve": 0.25, "arrow": "end"},
        ]}]}
        self.assertEqual(schema.validate_deck(deck), [])

    def test_curve_out_of_range_rejected(self):
        deck = {"version": 1, "slides": [{"elements": [
            {"type": "line", "x1": 40, "y1": 40, "x2": 300, "y2": 40, "curve": 5.0},
        ]}]}
        self.assertTrue(schema.validate_deck(deck))

    def test_valid_network(self):
        deck = {"version": 1, "slides": [{"elements": [
            {"type": "network", "x": 100, "y": 100, "w": 400, "h": 300,
             "nodes": [{"x": 0, "y": 0, "label": "A"}, {"x": 100, "y": 100, "label": "B"}],
             "edges": [{"a": 0, "b": 1}]},
        ]}]}
        self.assertEqual(schema.validate_deck(deck), [])

    def test_network_edge_index_out_of_range(self):
        deck = {"version": 1, "slides": [{"elements": [
            {"type": "network", "x": 1, "y": 1, "w": 400, "h": 300,
             "nodes": [{"x": 0, "y": 0}], "edges": [{"a": 0, "b": 5}]},
        ]}]}
        issues = schema.validate_deck(deck)
        self.assertTrue(any("node index outside" in i["message"] for i in issues))

    def test_network_too_many_nodes(self):
        deck = {"version": 1, "slides": [{"elements": [
            {"type": "network", "x": 1, "y": 1, "w": 400, "h": 300,
             "nodes": [{"x": i, "y": i} for i in range(schema.MAX_NETWORK_NODES + 1)], "edges": []},
        ]}]}
        issues = schema.validate_deck(deck)
        self.assertTrue(any("Too many network nodes" in i["message"] for i in issues))


class MintAndHashTests(SimpleTestCase):
    def test_mint_fills_missing_ids(self):
        deck = {"slides": [{"elements": [{"type": "text", "x": 1, "y": 1, "w": 1, "h": 1}]}, {}]}
        schema.mint_ids(deck)
        self.assertEqual([s["id"] for s in deck["slides"]], ["s1", "s2"])
        self.assertEqual(deck["slides"][0]["elements"][0]["id"], "e1")

    def test_mint_preserves_and_avoids_collision(self):
        deck = {"slides": [{"id": "s2"}, {}]}
        schema.mint_ids(deck)
        ids = [s["id"] for s in deck["slides"]]
        self.assertIn("s2", ids)
        self.assertEqual(len(set(ids)), 2)

    def test_mint_ignores_non_dict_entries(self):
        """WILFRED-81: a malformed deck (a slide/element as a bare string) must not
        crash id-minting — real dict entries still get ids."""
        deck = {"slides": ["oops not a dict", {"elements": ["nope", {"type": "text"}]}]}
        schema.mint_ids(deck)  # must not raise
        self.assertTrue(deck["slides"][1]["id"])
        self.assertTrue(deck["slides"][1]["elements"][1]["id"])

    def test_canonical_determinism_under_key_shuffle(self):
        deck = _valid_deck()
        shuffled = json.loads(json.dumps(deck))
        shuffled = {k: shuffled[k] for k in sorted(shuffled, reverse=True)}
        self.assertEqual(
            schema.canonical_deck_text(deck), schema.canonical_deck_text(shuffled)
        )

    def test_hash_ignores_total_slide_count(self):
        deck = _valid_deck()
        grown = copy.deepcopy(deck)
        grown["slides"].append({"id": "s3"})
        # Nothing draws the total, so appending a slide changes no existing hash.
        self.assertEqual(schema.slide_hashes(deck), {k: v for k, v in schema.slide_hashes(grown).items() if k != "s3"})

    def test_hash_keys_position_only_when_a_page_number_is_drawn(self):
        deck = _valid_deck()  # the default theme stamps the page number on the right
        shifted = copy.deepcopy(deck)
        shifted["slides"].insert(0, {"id": "s0"})
        # s1 skips the footer: its pixels don't depend on position.
        self.assertEqual(schema.slide_hashes(deck)["s1"], schema.slide_hashes(shifted)["s1"])
        # s2 carries the page number: moving it re-renders it.
        self.assertNotEqual(schema.slide_hashes(deck)["s2"], schema.slide_hashes(shifted)["s2"])

    def test_hash_ignores_position_without_a_page_number_section(self):
        deck = _valid_deck()
        deck["theme"] = {"footer": {"sections": [
            {"colspan": 4, "align": "left", "content": "logo"},
            {"colspan": 4, "align": "center", "content": "text"},
            {"colspan": 4, "align": "right", "content": "none"},
        ]}}
        shifted = copy.deepcopy(deck)
        shifted["slides"].insert(0, {"id": "s0"})
        self.assertEqual(schema.slide_hashes(deck)["s2"], schema.slide_hashes(shifted)["s2"])

    def test_changed_slide_ids(self):
        deck = _valid_deck()
        edited = copy.deepcopy(deck)
        edited["slides"][1]["elements"][0]["rows"][0][0]["t"] = "CHANGED"
        self.assertEqual(schema.changed_slide_ids(deck, edited), ["s2"])

    def test_deck_char_limit(self):
        deck = _valid_deck()
        deck["slides"][0]["name"] = "x" * (schema.DECK_MAX_CHARS + 10)
        issues = schema.validate_deck(deck)
        self.assertTrue(any("too large" in i["message"] for i in issues))

    def test_deck_char_limit_message_names_the_real_size_and_rule(self):
        deck = _valid_deck()
        deck["slides"][0]["name"] = "x" * (schema.DECK_MAX_CHARS + 10)
        size = len(schema.canonical_deck_text(deck))
        msg = next(i["message"] for i in schema.validate_deck(deck) if "too large" in i["message"])
        self.assertIn(f"{size:,} chars", msg)
        self.assertIn(f"{schema.DECK_MAX_CHARS:,} limit", msg)
        self.assertIn("canonical JSON as slides_read shows it", msg)

    def test_deck_between_old_and_new_limit_validates(self):
        deck = _valid_deck()
        deck["slides"][0]["name"] = "x" * 300_000
        size = len(schema.canonical_deck_text(deck))
        self.assertTrue(240_000 < size <= schema.DECK_MAX_CHARS)
        issues = schema.validate_deck(deck)
        self.assertFalse(any("too large" in i["message"] for i in issues))


class ThemeTests(SimpleTestCase):
    def test_override_merges(self):
        t = theme.resolve_theme({"theme": {"colors": {"accent1": "#111111"}}})
        self.assertEqual(t["colors"]["accent1"], "#111111")
        self.assertEqual(t["colors"]["dk1"], theme.WILFRED_BASE_THEME["colors"]["dk1"])

    def test_color_resolution(self):
        t = theme.resolve_theme({})
        self.assertEqual(theme.resolve_color(t, "accent2"), ("theme", "accent2"))
        self.assertEqual(theme.resolve_color(t, "#abcdef"), ("rgb", "ABCDEF"))
        self.assertEqual(theme.resolve_color(t, "success")[0], "rgb")
        self.assertIsNone(theme.resolve_color(t, None))
        self.assertIsNone(theme.resolve_color(t, "nonexistent"))

    def test_font_role_and_literal(self):
        t = theme.resolve_theme({})
        self.assertEqual(theme.font_family(t, "headline"), t["fonts"]["headline"])
        self.assertEqual(theme.font_family(t, "Arial"), "Arial")

    def test_run_cascade(self):
        t = theme.resolve_theme({})
        base = theme.base_text_style(t, "headline")
        merged = theme.merge_run(base, {"b": False, "size": 40, "color": "accent1"})
        self.assertFalse(merged["bold"])
        self.assertEqual(merged["size"], 40)
        self.assertEqual(merged["color"], "accent1")

    def test_preset_swatches_shape_and_hex(self):
        swatches = theme.preset_swatches()
        self.assertGreaterEqual(len(swatches), 3)
        names = {s["name"] for s in swatches}
        self.assertIn("forest", names)  # base theme is a preset
        for s in swatches:
            self.assertEqual(set(s), {"name", "label", "bg", "dark", "accent"})
            for key in ("bg", "dark", "accent"):
                self.assertRegex(s[key], r"^#[0-9A-Fa-f]{6}$", f"{s['name']}.{key}")

    def test_preset_swatches_are_distinct(self):
        # Each preset must present a visually different background so the picker
        # swatches don't all look identical.
        bgs = [s["bg"] for s in theme.preset_swatches()]
        self.assertEqual(len(bgs), len(set(bgs)))

    def test_preset_theme_override_resolves(self):
        # forest is the base -> empty override; a named preset -> a colours dict
        # that actually changes the resolved accent.
        self.assertEqual(theme.preset_theme_override("forest"), {})
        override = theme.preset_theme_override("slate")
        self.assertIn("colors", override)
        merged = theme.resolve_theme({"theme": override})
        self.assertNotEqual(
            merged["colors"]["accent1"],
            theme.WILFRED_BASE_THEME["colors"]["accent1"],
        )

    def test_preset_theme_override_unknown_is_none(self):
        self.assertIsNone(theme.preset_theme_override("does-not-exist"))
        self.assertIsNone(theme.preset_theme_override(""))

    def test_preset_override_is_a_copy(self):
        # Mutating a returned override must not corrupt PRESET_THEMES.
        override = theme.preset_theme_override("ocean")
        override["colors"]["accent1"] = "#000000"
        self.assertNotEqual(
            theme.preset_theme_override("ocean")["colors"]["accent1"], "#000000"
        )


class _Org:
    """Minimal stand-in for an Organization (only .preferences is read)."""
    def __init__(self, preferences=None):
        self.preferences = preferences


class OrgSlideStyleTests(SimpleTestCase):
    def _base_colors(self):
        return {k: theme.WILFRED_BASE_THEME["colors"][k] for k in theme.SLIDE_STYLE_COLOR_KEYS}

    def test_default_when_unset_or_none_org(self):
        # Unset / None org resolves to the full base field set.
        for org in (None, _Org(), _Org({})):
            style = theme.get_org_slide_style(org)
            self.assertEqual(set(style), {"colors", "fonts", "typography", "tables"})
            self.assertEqual(style["colors"]["accent1"], theme.WILFRED_BASE_THEME["colors"]["accent1"])
            self.assertEqual(style["fonts"]["headline"], "Caladea")

    def test_reads_stored_preset_backcompat(self):
        # Old {"name": preset} shape still expands to that preset's fields.
        org = _Org({"slide_theme": {"name": "ocean"}})
        style = theme.get_org_slide_style(org)
        self.assertEqual(style["colors"]["accent1"], "#0E7490")

    def test_reads_stored_full_style(self):
        colors = self._base_colors()
        colors["accent1"] = "#123456"
        stored = {
            "colors": colors,
            "fonts": {"headline": "Tinos", "subhead": "Caladea", "body": "Arimo", "data": "Carlito"},
            "typography": {"headline_size": 40, "subhead_size": 20, "body_size": 14, "bullet_char": "•"},
            "tables": {"header_fill": "#111111", "header_color": "#FFFFFF",
                       "band_fill": "#EEEEEE", "grid_color": "#999999"},
        }
        style = theme.get_org_slide_style(_Org({"slide_theme": stored}))
        self.assertEqual(style["colors"]["accent1"], "#123456")
        self.assertEqual(style["fonts"]["headline"], "Tinos")
        self.assertEqual(style["typography"]["headline_size"], 40)
        self.assertEqual(style["tables"]["header_fill"], "#111111")

    def test_malformed_stored_value_falls_back(self):
        # Old-shape junk falls back to forest; new-shape junk to base defaults.
        for bad in ({"slide_theme": {"name": "bogus"}}, {"slide_theme": "slate"},
                    {"slide_theme": {"nope": 1}}):
            style = theme.get_org_slide_style(_Org(bad))
            self.assertEqual(style["colors"]["accent1"], theme.WILFRED_BASE_THEME["colors"]["accent1"])

    def test_validate_accepts_bare_preset(self):
        clean, err = theme.validate_org_slide_style({"name": "warm"})
        self.assertIsNone(err)
        self.assertEqual(set(clean), {"colors", "fonts", "typography", "tables"})
        self.assertEqual(clean["colors"]["accent1"], "#C2410C")

    def test_validate_accepts_full_style(self):
        style = theme.slide_style_defaults()
        clean, err = theme.validate_org_slide_style(style)
        self.assertIsNone(err)
        self.assertEqual(clean["fonts"]["body"], "Carlito")

    def test_validate_rejects_bad_values(self):
        base = theme.slide_style_defaults()
        bad_font = {**base, "fonts": {**base["fonts"], "body": "Comic Sans"}}
        bad_hex = {**base, "colors": {**base["colors"], "accent1": "not-a-hex"}}
        bad_size = {**base, "typography": {**base["typography"], "headline_size": 500}}
        for bad in (bad_font, bad_hex, bad_size, [], "slate", {"name": "nope"}):
            clean, err = theme.validate_org_slide_style(bad)
            self.assertIsNone(clean)
            self.assertTrue(err)

    def test_override_empty_for_unset_and_populated_for_configured(self):
        # No stored style (or forest preset) => empty override => decks stay on base.
        self.assertEqual(theme.org_slide_theme_override(_Org({"slide_theme": {"name": "forest"}})), {})
        self.assertEqual(theme.org_slide_theme_override(None), {})
        # Old-shape preset => sparse colour override.
        old = theme.org_slide_theme_override(_Org({"slide_theme": {"name": "slate"}}))
        self.assertIn("colors", old)
        # New full-shape style => full override with fonts + typography + table.
        style = theme.slide_style_defaults()
        style["fonts"]["headline"] = "Tinos"
        override = theme.org_slide_theme_override(_Org({"slide_theme": style}))
        self.assertEqual(override["fonts"]["headline"], "Tinos")
        self.assertIn("text_styles", override)
        self.assertIn("bullet", override)

    def test_preset_style_fields_cover_all_presets(self):
        fields = theme.preset_style_fields()
        self.assertEqual(set(fields), set(theme.PRESET_THEMES))
        self.assertEqual(fields["ocean"]["colors"]["accent1"], "#0E7490")

    def test_org_swatch(self):
        sw = theme.org_slide_theme_swatch(_Org({"slide_theme": {"name": "ocean"}}))
        self.assertEqual(sw["accent"], "#0E7490")


class ElementLimitTests(SimpleTestCase):
    def test_dense_exhibit_under_cap_validates(self):
        # A dense matrix/exhibit needs many small elements; the cap is generous.
        n = schema.MAX_ELEMENTS_PER_SLIDE
        self.assertGreaterEqual(n, 40)
        els = [{"type": "text", "x": 10, "y": 5 * i, "w": 80, "h": 12, "class": "data",
                "paragraphs": [{"runs": [{"t": str(i)}]}]} for i in range(n)]
        deck = {"version": 1, "size": {"w": 960, "h": 540}, "slides": [{"elements": els}]}
        schema.mint_ids(deck)
        self.assertEqual(schema.validate_deck(deck), [])
        # one over the cap is rejected
        deck["slides"][0]["elements"].append(
            {"type": "text", "x": 1, "y": 1, "w": 10, "h": 10, "class": "data",
             "paragraphs": [{"runs": [{"t": "x"}]}]})
        self.assertTrue(any("Too many elements" in i["message"] for i in schema.validate_deck(deck)))


class ImagePlaceholderCaptionTests(SimpleTestCase):
    def test_captions(self):
        from chat.slides.schema import image_placeholder_caption as cap
        self.assertEqual(cap(""), "Add an image")
        self.assertEqual(cap("[[image:demo-mockup]]"), "Demo mockup")
        self.assertEqual(cap("[[image:product_screenshot]]"), "Product screenshot")
        self.assertEqual(cap("[[image:team photo]]"), "Team photo")
        # a real-but-missing UUID asset stays an error message
        self.assertEqual(
            cap("[[image:11111111-1111-1111-1111-111111111111]]"), "Image unavailable"
        )
        # a UUID token that carries a |label must NOT leak the humanised id
        self.assertEqual(
            cap("[[image:11111111-1111-1111-1111-111111111111|NTNU logo]]"),
            "Image unavailable",
        )
        # a reserved-slug token with a label humanises just the slug
        self.assertEqual(cap("[[image:demo-mockup|A caption]]"), "Demo mockup")


class CustomSlideThemeUnitTests(SimpleTestCase):
    def _valid(self, **over):
        data = {"label": "Acme", "base": "slate",
                "colors": {"accent1": "#123456", "dk2": "#223344", "lt1": "#FFFFFF"}}
        data.update(over)
        return data

    def test_validate_ok_and_strips_id(self):
        clean, err = theme.validate_custom_slide_theme(self._valid())
        self.assertIsNone(err)
        self.assertEqual(clean["label"], "Acme")
        self.assertEqual(clean["base"], "slate")
        self.assertEqual(clean["colors"]["accent1"], "#123456")
        self.assertNotIn("id", clean)  # the caller assigns the id

    def test_validate_uppercases_hex(self):
        clean, _ = theme.validate_custom_slide_theme(
            self._valid(colors={"accent1": "#abcdef", "dk2": "#111111", "lt1": "#ffffff"})
        )
        self.assertEqual(clean["colors"]["accent1"], "#ABCDEF")

    def test_validate_rejects_bad_inputs(self):
        for bad in (
            self._valid(label="  "),               # blank name
            self._valid(base="rainbow"),           # unknown base
            self._valid(colors={"accent1": "#123456", "dk2": "#223344"}),  # missing lt1
            self._valid(colors={"accent1": "red", "dk2": "#223344", "lt1": "#FFFFFF"}),  # not hex
            "nope", [],
        ):
            clean, err = theme.validate_custom_slide_theme(bad)
            self.assertIsNone(clean)
            self.assertTrue(err)

    def test_custom_override_merges_over_base(self):
        entry = {"base": "slate", "colors": {"accent1": "#010203", "dk2": "#040506", "lt1": "#070809"}}
        override = theme.custom_theme_override(entry)
        # base slate colours are present, but the three overrides win
        self.assertEqual(override["colors"]["accent1"], "#010203")
        self.assertEqual(override["colors"]["dk2"], "#040506")
        self.assertEqual(override["colors"]["lt1"], "#070809")
        self.assertEqual(override["colors"]["accent2"],
                         theme.PRESET_THEMES["slate"]["theme"]["colors"]["accent2"])

    def test_resolve_named_theme_preset_paths(self):
        self.assertIsNotNone(theme.resolve_named_slide_theme("slate"))
        self.assertEqual(theme.resolve_named_slide_theme("forest"), {})
        self.assertIsNone(theme.resolve_named_slide_theme("cdeadbeef00", user=None))

    def test_new_id_is_namespaced(self):
        tid = theme.new_custom_theme_id()
        self.assertTrue(tid.startswith("c"))
        self.assertNotIn(tid, theme.PRESET_THEMES)
