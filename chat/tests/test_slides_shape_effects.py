"""Corner radius and the deck shadow's parameters: schema, the shared resolvers
and both renderers (pure — no DB, no LibreOffice)."""

from __future__ import annotations

import io
import re
import zipfile
from io import BytesIO

from django.test import SimpleTestCase
from PIL import Image

from chat.slides import pillow_render, schema
from chat.slides import theme as theme_mod
from chat.slides.pptx_build import build_deck_pptx
from chat.slides.schema import mint_ids

_DPI = 96
_SCALE = _DPI / 72
_BG = (255, 255, 255)
_FILL = (32, 64, 192)


def _shape(**extra):
    return {"type": "shape", "shape": "rounded_rect", "x": 100, "y": 100, "w": 300, "h": 80,
            "fill": "#2040C0", **extra}


def _deck(elements, effects=None):
    deck = {"version": 1, "size": {"w": 960, "h": 540},
            "slides": [{"id": "s1", "bg": "#FFFFFF", "skip_footer": True, "elements": elements}]}
    if effects is not None:
        deck["theme"] = {"effects": effects}
    mint_ids(deck)
    return deck


def _png(deck):
    return pillow_render.render_slide_png(deck, 0, dpi=_DPI)[0]


def _img(deck):
    return Image.open(BytesIO(_png(deck))).convert("RGB")


def _at(img, x_pt, y_pt):
    return img.getpixel((int(round(x_pt * _SCALE)), int(round(y_pt * _SCALE))))


def _slide_xml(deck):
    data, _warns = build_deck_pptx(deck)
    return zipfile.ZipFile(io.BytesIO(data)).read("ppt/slides/slide1.xml").decode()


def _theme(effects=None):
    return theme_mod.resolve_theme({"theme": {"effects": effects}} if effects is not None else {})


class CornerRadiusResolverTests(SimpleTestCase):
    def test_default_is_the_capped_card_corner(self):
        self.assertAlmostEqual(theme_mod.shape_corner_radius(_theme(), {"w": 300, "h": 80}), 11.2)
        self.assertEqual(theme_mod.shape_corner_radius(_theme(), {"w": 864, "h": 350}), 12.0)

    def test_shape_beats_deck_beats_default(self):
        theme = _theme({"corner_radius": 30})
        self.assertEqual(theme_mod.shape_corner_radius(theme, {"w": 300, "h": 80}), 30.0)
        self.assertEqual(theme_mod.shape_corner_radius(theme, {"w": 300, "h": 80, "radius": 4}), 4.0)
        self.assertEqual(theme_mod.shape_corner_radius(theme, {"w": 300, "h": 80, "radius": 0}), 0.0)

    def test_clamped_to_a_pill(self):
        self.assertEqual(theme_mod.shape_corner_radius(_theme(), {"w": 300, "h": 80, "radius": 999}), 40.0)
        self.assertEqual(theme_mod.shape_corner_radius(_theme({"corner_radius": 999}), {"w": 60, "h": 200}), 30.0)

    def test_bad_deck_values_fall_back_to_the_default(self):
        for bad in ("20", True, -5, None, [20], float("nan")):
            self.assertAlmostEqual(
                theme_mod.shape_corner_radius(_theme({"corner_radius": bad}), {"w": 300, "h": 80}), 11.2,
                msg=repr(bad))

    def test_schema_takes_radius_and_rejects_negatives(self):
        self.assertEqual(schema.validate_deck(_deck([_shape(radius=20)])), [])
        self.assertEqual(schema.validate_deck(_deck([_shape(radius=0)])), [])
        self.assertTrue(schema.validate_deck(_deck([_shape(radius=-1)])))
        self.assertTrue(schema.validate_deck(_deck([_shape(radius="full")])))

    def test_text_rect_pulls_in_with_the_corner(self):
        rect = pillow_render.shape_text_rect
        self.assertEqual(rect("rounded_rect", 10, 20, 100, 50), (10, 20, 100, 50))
        x, y, w, h = rect("rounded_rect", 10, 20, 100, 50, 20)
        inset = 20 * 0.29289
        self.assertAlmostEqual(x, 10 + inset)
        self.assertAlmostEqual(y, 20 + inset)
        self.assertAlmostEqual(w, 100 - 2 * inset)
        self.assertAlmostEqual(h, 50 - 2 * inset)
        # Other shapes ignore it.
        self.assertEqual(rect("rect", 10, 20, 100, 50, 20), (10, 20, 100, 50))


class CornerRadiusPreviewTests(SimpleTestCase):
    # Probe points measured from the shape's top-left corner (pt).
    def _probe(self, deck, dx, dy):
        return _at(_img(deck), 100 + dx, 100 + dy)

    def test_default_square_and_pill_corners(self):
        def close(pixel, rgb):  # edges are anti-aliased; allow a little bleed
            self.assertLess(sum(abs(a - b) for a, b in zip(pixel, rgb)), 30, (pixel, rgb))

        # 5pt in from the corner: inside the default 11.2pt curve, outside a 40pt one.
        close(self._probe(_deck([_shape()]), 5, 5), _FILL)
        close(self._probe(_deck([_shape(radius=999)]), 5, 5), _BG)
        # 2pt in: outside the default curve, inside a square corner.
        close(self._probe(_deck([_shape()]), 2, 2), _BG)
        close(self._probe(_deck([_shape(radius=0)]), 2, 2), _FILL)

    def test_deck_default_matches_the_same_shape_radius(self):
        self.assertEqual(_png(_deck([_shape()], {"corner_radius": 30})), _png(_deck([_shape(radius=30)])))
        # A shape's own radius wins over the deck's.
        self.assertEqual(_png(_deck([_shape(radius=0)], {"corner_radius": 30})), _png(_deck([_shape(radius=0)])))

    def test_other_shapes_ignore_the_deck_radius(self):
        rect = {**_shape(), "shape": "rect"}
        self.assertEqual(_png(_deck([rect], {"corner_radius": 30})), _png(_deck([rect])))

    def test_gradient_and_shadow_follow_the_corner(self):
        grad = _shape(radius=999, gradient={"from": "#000000", "to": "#101010"})
        img = _img(_deck([grad], {"shape_shadow": {"distance": 0, "blur": 0}}))
        self.assertEqual(_at(img, 105, 105), _BG)  # neither the gradient nor its shadow fills the corner

    def test_text_wraps_inside_the_curve(self):
        def text_left(radius):
            el = _shape(w=400, h=300, radius=radius, text={"valign": "top", "paragraphs": [
                {"align": "left", "runs": [{"t": "Hxgh " * 30, "size": 14, "color": "#FFFF00"}]}]})
            img = _img(_deck([el]))
            ys = [x for x in range(img.width) for y in range(0, img.height, 4)
                  if img.getpixel((x, y))[2] < 80 and img.getpixel((x, y))[0] > 200]
            return min(ys)

        # 60pt corner: the text starts 0.29289 × (60 − 12) pt further in than at the default 12pt.
        self.assertAlmostEqual(text_left(60) - text_left(None), 0.29289 * 48 * _SCALE, delta=2)


class CornerRadiusPptxTests(SimpleTestCase):
    def _adj(self, deck):
        return [int(v) for v in re.findall(r'<a:gd name="adj" fmla="val (\d+)"/>', _slide_xml(deck))]

    def test_adjustment_is_radius_over_short_side(self):
        self.assertEqual(self._adj(_deck([_shape()])), [14000])            # default: 11.2 / 80
        self.assertEqual(self._adj(_deck([_shape(radius=20)])), [25000])   # 20 / 80
        self.assertEqual(self._adj(_deck([_shape(radius=0)])), [0])
        self.assertEqual(self._adj(_deck([_shape(radius=999)])), [50000])  # pill

    def test_deck_default_and_shape_override(self):
        deck = _deck([_shape(), _shape(y=300, radius=8)], {"corner_radius": 30})
        self.assertEqual(self._adj(deck), [37500, 10000])


class ShadowSpecTests(SimpleTestCase):
    def test_flat_unless_switched_on(self):
        self.assertIsNone(theme_mod.shape_shadow_spec(_theme()))
        self.assertIsNone(theme_mod.shape_shadow_spec(_theme({"shape_shadow": False})))
        self.assertIsNone(theme_mod.shape_shadow_spec(_theme({"shape_shadow": {}})))

    def test_true_is_the_default_shadow(self):
        self.assertEqual(
            theme_mod.shape_shadow_spec(_theme({"shape_shadow": True})),
            {"blur_pt": 4.0, "dist_pt": 3.0, "angle": 90.0, "alpha": 0.35, "color": "000000"})

    def test_object_overrides_only_what_it_names(self):
        spec = theme_mod.shape_shadow_spec(_theme({"shape_shadow": {"blur": 10, "color": "#f00"}}))
        self.assertEqual(spec, {"blur_pt": 10.0, "dist_pt": 3.0, "angle": 90.0, "alpha": 0.35, "color": "FF0000"})
        spec = theme_mod.shape_shadow_spec(_theme({"shape_shadow": {
            "distance": 8, "angle": -90, "opacity": 0.5, "color": "accent1"}}))
        self.assertEqual((spec["dist_pt"], spec["angle"], spec["alpha"]), (8.0, 270.0, 0.5))
        accent1 = theme_mod.resolve_theme({})["colors"]["accent1"].lstrip("#").upper()
        self.assertEqual(spec["color"], accent1)

    def test_values_are_clamped_and_bad_ones_keep_the_default(self):
        spec = theme_mod.shape_shadow_spec(_theme({"shape_shadow": {
            "blur": 500, "distance": -4, "opacity": 7, "angle": 450}}))
        self.assertEqual((spec["blur_pt"], spec["dist_pt"], spec["alpha"], spec["angle"]), (40.0, 0.0, 1.0, 90.0))
        spec = theme_mod.shape_shadow_spec(_theme({"shape_shadow": {
            "blur": "soft", "distance": True, "opacity": None, "angle": [90], "color": "nope"}}))
        self.assertEqual(spec, theme_mod.SHAPE_SHADOW)


class ShadowRenderTests(SimpleTestCase):
    _RED = {"blur": 2, "distance": 12, "opacity": 1, "color": "#FF0000"}

    def test_preview_offsets_along_the_angle_in_the_shadow_colour(self):
        # Shape spans x 100–400, y 100–180 (pt). 6pt outside each edge, mid-side.
        right, below, left = (406, 140), (250, 186), (94, 140)
        img = _img(_deck([_shape(radius=0)], {"shape_shadow": {**self._RED, "angle": 0}}))
        self.assertEqual(_at(img, *right), (255, 0, 0))
        self.assertEqual(_at(img, *below), _BG)
        img = _img(_deck([_shape(radius=0)], {"shape_shadow": {**self._RED, "angle": 90}}))
        self.assertEqual(_at(img, *below), (255, 0, 0))
        self.assertEqual(_at(img, *right), _BG)
        img = _img(_deck([_shape(radius=0)], {"shape_shadow": {**self._RED, "angle": 180}}))
        self.assertEqual(_at(img, *left), (255, 0, 0))

    def test_preview_true_is_unchanged_by_an_equal_object(self):
        same = {"blur": 4, "distance": 3, "angle": 90, "opacity": 0.35, "color": "#000000"}
        self.assertEqual(_png(_deck([_shape()], {"shape_shadow": True})),
                         _png(_deck([_shape()], {"shape_shadow": same})))

    def test_pptx_writes_the_spec(self):
        xml = _slide_xml(_deck([_shape()], {"shape_shadow": {**self._RED, "angle": 225, "opacity": 0.6}}))
        self.assertIn('<a:outerShdw blurRad="25400" dist="152400" dir="13500000"', xml)
        self.assertIn('<a:srgbClr val="FF0000"><a:alpha val="60000"/></a:srgbClr>', xml)

    def test_pptx_true_keeps_the_default_shadow(self):
        xml = _slide_xml(_deck([_shape()], {"shape_shadow": True}))
        self.assertIn('<a:outerShdw blurRad="50800" dist="38100" dir="5400000"', xml)
        self.assertIn('<a:srgbClr val="000000"><a:alpha val="35000"/></a:srgbClr>', xml)

    def test_pptx_flat_without_the_switch(self):
        self.assertNotIn("outerShdw", _slide_xml(_deck([_shape()])))
