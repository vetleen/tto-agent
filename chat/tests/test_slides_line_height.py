"""Line height for slide text: schema, the shared resolver, and both renderers
(pure — no DB, no LibreOffice)."""

from __future__ import annotations

import io
import re
import zipfile
from io import BytesIO

from django.test import SimpleTestCase
from PIL import Image, ImageChops

from chat.slides import pillow_render, schema
from chat.slides import theme as theme_mod
from chat.slides.pptx_build import build_deck_pptx
from chat.slides.schema import mint_ids

_DPI = 96
_SCALE = _DPI / 72


def _deck(elements, theme=None):
    deck = {"version": 1, "size": {"w": 960, "h": 540}, "slides": [{"id": "s1", "skip_footer": True, "elements": elements}]}
    if theme:
        deck["theme"] = theme
    mint_ids(deck)
    return deck


def _text(paragraphs, cls="body", **extra):
    return {"type": "text", "x": 48, "y": 48, "w": 800, "h": 400, "class": cls,
            "paragraphs": paragraphs, **extra}


def _three_lines(**para):
    return [{"runs": [{"t": "Alpha\nBravo\nCharlie", "size": 20}], **para}]


def _png(deck):
    png, _w, _h = pillow_render.render_slide_png(deck, 0, dpi=_DPI)
    return png


def _ink_box(png):
    """Bounding box of everything that is not the background colour."""
    img = Image.open(BytesIO(png)).convert("RGB")
    bg = Image.new("RGB", img.size, img.getpixel((2, 2)))
    return ImageChops.difference(img, bg).getbbox()


def _slide_xml(deck):
    data, _warns = build_deck_pptx(deck)
    return zipfile.ZipFile(io.BytesIO(data)).read("ppt/slides/slide1.xml").decode()


_ALL_CLASSES_TALL = {"text_styles": {
    cls: {"line_height": 2.5} for cls in ("headline", "subhead", "body", "data", "quote", "caption")
}}


class LineHeightSchemaTests(SimpleTestCase):
    def _issues(self, value):
        return schema.validate_deck(_deck([_text([{"runs": [{"t": "x"}], "line_height": value}])]))

    def test_in_range_values_are_accepted(self):
        for value in (0.5, 1, 1.25, 3.0):
            self.assertEqual(self._issues(value), [], value)

    def test_out_of_range_and_non_numbers_are_rejected(self):
        for value in (0.2, 5, "tight"):
            self.assertTrue(self._issues(value), value)


class LineHeightResolverTests(SimpleTestCase):
    def _theme(self, body_value=None):
        override = {} if body_value is None else {"text_styles": {"body": {"line_height": body_value}}}
        return theme_mod.resolve_theme({"theme": override})

    def test_unset_is_none(self):
        self.assertIsNone(theme_mod.resolve_line_height(self._theme(), "body", {"runs": []}))
        self.assertIsNone(theme_mod.paragraph_line_pitch(self._theme(), "body", {"runs": []}))

    def test_class_value_applies_and_paragraph_beats_it(self):
        theme = self._theme(1.5)
        self.assertEqual(theme_mod.resolve_line_height(theme, "body", {}), 1.5)
        self.assertEqual(theme_mod.resolve_line_height(theme, "body", {"line_height": 1.1}), 1.1)
        # Another class has no value of its own.
        self.assertIsNone(theme_mod.resolve_line_height(theme, "headline", {}))

    def test_bad_class_values_count_as_unset(self):
        # The deck theme dict is not schema-validated.
        for bad in ("1.5", True, 0, 9, None, [1.2]):
            self.assertIsNone(theme_mod.resolve_line_height(self._theme(bad), "body", {}), bad)

    def test_pitch_is_line_height_times_the_largest_run(self):
        theme = self._theme()
        body_size = theme["text_styles"]["body"]["size"]
        para = {"line_height": 1.5, "runs": [{"t": "a"}, {"t": "b", "size": 30}]}
        self.assertEqual(theme_mod.paragraph_line_pitch(theme, "body", para), 45.0)
        # No size override: the class size. No runs at all: the class size too.
        self.assertEqual(
            theme_mod.paragraph_line_pitch(theme, "body", {"line_height": 2, "runs": [{"t": "a"}]}),
            2.0 * body_size)
        self.assertEqual(theme_mod.paragraph_line_pitch(theme, "body", {"line_height": 2}), 2.0 * body_size)


class LineHeightThemeTests(SimpleTestCase):
    """Saved (org/user) themes: optional typography keys, absent when not set."""

    def _validate(self, typography):
        return theme_mod.validate_slide_theme({"label": "T", "typography": typography})

    def test_unset_keys_are_left_out(self):
        clean, err = self._validate({})
        self.assertIsNone(err)
        self.assertFalse([k for k in clean["typography"] if k.endswith("_line_height")])
        self.assertFalse([k for k in theme_mod.slide_theme_defaults()["typography"] if "line_height" in k])
        override = theme_mod.theme_to_deck_override({**clean, "id": "t1"})
        for cls in ("headline", "subhead", "body"):
            self.assertNotIn("line_height", override["text_styles"][cls])

    def test_values_are_kept_and_blank_means_unset(self):
        clean, err = self._validate(
            {"headline_line_height": 1, "subhead_line_height": "  ", "body_line_height": "1.456"})
        self.assertIsNone(err)
        self.assertEqual(clean["typography"]["headline_line_height"], 1.0)
        self.assertEqual(clean["typography"]["body_line_height"], 1.46)
        self.assertNotIn("subhead_line_height", clean["typography"])

    def test_bad_values_are_rejected(self):
        for bad in (0.1, 4, "tall", True, [1.2]):
            clean, err = self._validate({"body_line_height": bad})
            self.assertIsNone(clean, bad)
            self.assertIn("Body line height", err)

    def test_theme_reaches_the_deck_and_round_trips(self):
        clean, _err = self._validate({"headline_line_height": 1.05, "body_line_height": 1.5})
        override = theme_mod.theme_to_deck_override({**clean, "id": "t1"})
        self.assertEqual(override["text_styles"]["headline"]["line_height"], 1.05)
        self.assertEqual(override["text_styles"]["body"]["line_height"], 1.5)
        self.assertNotIn("line_height", override["text_styles"]["subhead"])
        # The renderers' resolver sees it on a deck using the theme...
        theme = theme_mod.resolve_theme({"theme": override})
        self.assertEqual(theme_mod.resolve_line_height(theme, "body", {}), 1.5)
        # ...and expanding the override back into form fields keeps it.
        fields = theme_mod._full_style_from_override(override)
        self.assertEqual(fields["typography"]["body_line_height"], 1.5)
        self.assertNotIn("subhead_line_height", fields["typography"])

    def test_stored_theme_keeps_line_heights_when_read_back(self):
        clean, _err = self._validate({"body_line_height": 1.5})
        upgraded = theme_mod._upgrade_legacy_theme({**clean, "id": "t1"})
        self.assertEqual(upgraded["typography"]["body_line_height"], 1.5)
        self.assertEqual(upgraded["id"], "t1")


class LineHeightPreviewTests(SimpleTestCase):
    def test_pitch_follows_line_height(self):
        tight = _ink_box(_png(_deck([_text(_three_lines(line_height=1.0))])))
        loose = _ink_box(_png(_deck([_text(_three_lines(line_height=2.0))])))
        # Three 20pt lines, baseline 0.75 of the pitch below each line's top:
        # doubling the line height moves the last line 2 pitches + 0.75 of one.
        self.assertAlmostEqual(loose[3] - tight[3], 2.75 * 20 * _SCALE, delta=2)
        # The first line moves by 0.75 of the extra pitch only.
        self.assertAlmostEqual(loose[1] - tight[1], 0.75 * 20 * _SCALE, delta=2)

    def test_default_spacing_is_powerpoint_single(self):
        # No line height: 1.2 × the font size per line, like the download.
        unset = _ink_box(_png(_deck([_text(_three_lines())])))
        one_two = _ink_box(_png(_deck([_text(_three_lines(line_height=1.2))])))
        self.assertAlmostEqual(unset[3] - unset[1], one_two[3] - one_two[1], delta=1)

    def test_class_value_matches_the_same_paragraph_value(self):
        by_class = _png(_deck([_text(_three_lines())], theme={"text_styles": {"body": {"line_height": 2.0}}}))
        by_para = _png(_deck([_text(_three_lines(line_height=2.0))]))
        self.assertEqual(_ink_box(by_class), _ink_box(by_para))
        self.assertNotEqual(_ink_box(by_class), _ink_box(_png(_deck([_text(_three_lines())]))))

    def test_paragraph_beats_class(self):
        both = _png(_deck([_text(_three_lines(line_height=1.0))],
                          theme={"text_styles": {"body": {"line_height": 2.0}}}))
        self.assertEqual(_ink_box(both), _ink_box(_png(_deck([_text(_three_lines(line_height=1.0))]))))

    def test_shape_text_takes_line_height(self):
        def shape(**para):
            return {"type": "shape", "x": 48, "y": 48, "w": 500, "h": 400, "shape": "rect",
                    "fill": "lt1", "text": {"valign": "top", "paragraphs": _three_lines(**para)}}

        tight = _ink_box(_png(_deck([shape(line_height=1.0)])))
        loose = _ink_box(_png(_deck([shape(line_height=2.0)])))
        self.assertGreater(loose[3], tight[3])

    def test_bullet_stays_on_its_first_line(self):
        def top_of_ink(line_height):
            para = {"bullet": True, "line_height": line_height, "runs": [{"t": "Xx", "size": 20}]}
            return _ink_box(_png(_deck([_text([para])])))

        tight, loose = top_of_ink(1.0), top_of_ink(3.0)
        # Glyph and text move together: one ink block, shifted by 0.75 of the
        # extra pitch (2 × 20pt).
        self.assertAlmostEqual(loose[1] - tight[1], 30 * _SCALE, delta=2)
        self.assertAlmostEqual(loose[3] - tight[3], 30 * _SCALE, delta=2)

    def test_table_cells_and_network_labels_ignore_a_class_value(self):
        elements = [
            {"type": "table", "x": 48, "y": 60, "w": 500, "h": 160, "header": True,
             "rows": [[{"t": "A"}, {"t": "B"}], [{"t": "1"}, {"t": "2"}]]},
            {"type": "network", "x": 600, "y": 60, "w": 300, "h": 300,
             "nodes": [{"x": 0, "y": 0, "label": "Hub"}, {"x": 100, "y": 100, "label": "Leaf"}],
             "edges": [{"a": 0, "b": 1}]},
        ]
        self.assertEqual(_png(_deck(elements)), _png(_deck(elements, theme=_ALL_CLASSES_TALL)))


class LineHeightPptxTests(SimpleTestCase):
    def test_exact_spacing_in_points(self):
        body_size = theme_mod.resolve_theme({})["text_styles"]["body"]["size"]
        xml = _slide_xml(_deck([_text([
            {"line_height": 1.5, "runs": [{"t": "plain"}]},
            {"line_height": 1.0, "runs": [{"t": "small"}, {"t": "big", "size": 30}]},
        ])]))
        self.assertEqual(
            re.findall(r'<a:lnSpc><a:spcPts val="(\d+)"/></a:lnSpc>', xml),
            [str(round(1.5 * body_size * 100)), "3000"])

    def test_unset_writes_no_line_spacing(self):
        self.assertNotIn("lnSpc", _slide_xml(_deck([_text(_three_lines())])))

    def test_class_value_applies_to_text_and_shape_text(self):
        theme = {"text_styles": {"body": {"line_height": 2.0}}}
        xml = _slide_xml(_deck([
            _text([{"runs": [{"t": "a", "size": 10}]}]),
            {"type": "shape", "x": 48, "y": 300, "w": 300, "h": 100, "shape": "rect",
             "text": {"class": "body", "paragraphs": [{"runs": [{"t": "b", "size": 12}]}]}},
        ], theme=theme))
        self.assertEqual(re.findall(r'spcPts val="(\d+)"', xml), ["2000", "2400"])

    def test_table_cells_and_network_labels_get_none(self):
        xml = _slide_xml(_deck([
            {"type": "table", "x": 48, "y": 60, "w": 500, "h": 160, "header": True,
             "rows": [[{"t": "A"}, {"t": "B"}], [{"t": "1"}, {"t": "2"}]]},
            {"type": "network", "x": 600, "y": 60, "w": 300, "h": 300,
             "nodes": [{"x": 0, "y": 0, "label": "Hub"}, {"x": 100, "y": 100, "label": "Leaf"}],
             "edges": [{"a": 0, "b": 1}]},
        ], theme=_ALL_CLASSES_TALL))
        self.assertNotIn("lnSpc", xml)

    def test_paragraph_properties_stay_in_schema_order(self):
        xml = _slide_xml(_deck([_text([
            {"bullet": True, "space_after": 8, "line_height": 1.4, "runs": [{"t": "x"}]},
        ])]))
        ppr = re.search(r"<a:pPr[^>]*>(.*?)</a:pPr>", xml, re.S).group(1)
        # CT_TextParagraphProperties: lnSpc, spcBef, spcAft, bu*.
        self.assertLess(ppr.index("a:lnSpc"), ppr.index("a:spcAft"))
        self.assertLess(ppr.index("a:spcAft"), ppr.index("a:buChar"))
