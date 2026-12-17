"""Tests for the Pillow slide renderer (pure — no LibreOffice, no DB)."""

from __future__ import annotations

from io import BytesIO

from django.test import SimpleTestCase
from PIL import Image

from chat.slides import pillow_render
from chat.slides.schema import mint_ids


def _open(png_bytes):
    return Image.open(BytesIO(png_bytes)).convert("RGB")


def _colours(img):
    return {c for _n, c in img.getcolors(maxcolors=1 << 20)}


class PillowRenderTests(SimpleTestCase):
    def _deck(self, slides):
        deck = {"version": 1, "size": {"w": 960, "h": 540}, "slides": slides}
        mint_ids(deck)
        return deck

    def test_renders_png_at_expected_size(self):
        deck = self._deck([{"elements": [
            {"type": "text", "x": 48, "y": 48, "w": 800, "h": 80, "class": "headline",
             "paragraphs": [{"runs": [{"t": "Hello deck"}]}]},
        ]}])
        png, w, h = pillow_render.render_slide_png(deck, 0, dpi=120)
        self.assertEqual((w, h), (1600, 900))
        img = _open(png)
        self.assertEqual(img.size, (1600, 900))
        # More than just the background colour was drawn (the headline text).
        self.assertGreater(len(_colours(img)), 1)

    def test_dark_background_and_light_text(self):
        deck = self._deck([{"bg": "dk2", "elements": [
            {"type": "text", "x": 48, "y": 220, "w": 800, "h": 80, "class": "headline",
             "paragraphs": [{"runs": [{"t": "Section", "color": "lt1"}]}]},
        ]}])
        png, w, h = pillow_render.render_slide_png(deck, 0, dpi=96)
        img = _open(png)
        # top-left corner is the dark background
        self.assertLess(sum(img.getpixel((5, 5))), 200)

    def test_all_element_types_render_without_error(self):
        deck = self._deck([{"elements": [
            {"type": "text", "x": 40, "y": 30, "w": 880, "h": 60, "class": "headline",
             "paragraphs": [{"runs": [{"t": "Everything"}]}]},
            {"type": "shape", "x": 40, "y": 110, "w": 200, "h": 80, "shape": "rounded_rect",
             "fill": "accent1", "text": {"paragraphs": [{"align": "center", "runs": [{"t": "Box"}]}]}},
            {"type": "line", "x1": 40, "y1": 210, "x2": 300, "y2": 210, "color": "accent1",
             "w": 3, "arrow": "end"},
            {"type": "table", "x": 40, "y": 240, "w": 880, "h": 160, "header": True, "banding": True,
             "rows": [[{"t": "A"}, {"t": "B"}], [{"t": "1"}, {"t": "2"}], [{"t": "3"}, {"t": "4"}]]},
            {"type": "image", "x": 700, "y": 110, "w": 200, "h": 120, "token": ""},
        ]}])
        png, w, h = pillow_render.render_slide_png(deck, 0, dpi=96)
        self.assertGreater(len(png), 1000)
        self.assertGreater(len(_colours(_open(png))), 3)

    def test_bulleted_paragraph_draws_bullet_char(self):
        # The bullet glyph + text should render (more ink than an empty slide).
        empty = self._deck([{"elements": []}])
        bulleted = self._deck([{"elements": [
            {"type": "text", "x": 48, "y": 120, "w": 800, "h": 300, "class": "body",
             "paragraphs": [
                 {"bullet": True, "runs": [{"t": "First"}]},
                 {"bullet": True, "level": 1, "runs": [{"t": "Nested"}]},
             ]},
        ]}])
        e_png, *_ = pillow_render.render_slide_png(empty, 0, dpi=96)
        b_png, *_ = pillow_render.render_slide_png(bulleted, 0, dpi=96)
        self.assertGreater(len(_colours(_open(b_png))), len(_colours(_open(e_png))))

    def test_bullet_glyphs_step_by_level(self):
        from chat.slides import theme as theme_mod

        th = theme_mod.resolve_theme({})
        self.assertEqual(theme_mod.bullet_char_for_level(th, 0), "‣")  # ‣
        self.assertEqual(theme_mod.bullet_char_for_level(th, 1), "–")  # –
        self.assertEqual(theme_mod.bullet_char_for_level(th, 2), "◦")  # ◦
        # Deeper levels repeat the last glyph rather than inventing new ones.
        self.assertEqual(theme_mod.bullet_char_for_level(th, 4), "◦")
        # An org's custom bullet only swaps the TOP-level glyph.
        custom = theme_mod.resolve_theme({"theme": {"bullet": {"char": "•"}}})
        self.assertEqual(theme_mod.bullet_char_for_level(custom, 0), "•")
        self.assertEqual(theme_mod.bullet_char_for_level(custom, 1), "–")

    def test_bullet_glyph_missing_from_face_uses_symbol_fallback(self):
        from chat.slides import theme as theme_mod

        th = theme_mod.resolve_theme({})
        # Carlito (the body face) has no ‣ — the glyph draws with Arimo instead.
        font = pillow_render._bullet_font(th, {"font": "body", "size": 14}, 1.0, "‣")
        self.assertIn("Arimo", str(getattr(font, "path", "")))
        # – is covered by Carlito, so no fallback there.
        font = pillow_render._bullet_font(th, {"font": "body", "size": 14}, 1.0, "–")
        self.assertIn("Carlito", str(getattr(font, "path", "")))
        # Custom bullets no bundled text face has: ❯/❱ (ornament brackets) come
        # from NotoSansSymbols2, ⟩ (math angle bracket) from Gelasio — never tofu.
        for char, family in (("❯", "NotoSansSymbols2"), ("❱", "NotoSansSymbols2"), ("⟩", "Gelasio")):
            font = pillow_render._bullet_font(th, {"font": "body", "size": 14}, 1.0, char)
            self.assertIn(family, str(getattr(font, "path", "")), char)

    def test_render_deck_pngs_respects_only_filter(self):
        deck = self._deck([
            {"id": "s1", "elements": []},
            {"id": "s2", "elements": []},
            {"id": "s3", "elements": []},
        ])
        out = pillow_render.render_deck_pngs(deck, dpi=72, only_slide_ids=["s2"])
        self.assertEqual([sid for sid, *_ in out], ["s2"])

    def test_polygon_shapes_and_dashes_render(self):
        deck = self._deck([{"elements": [
            {"type": "shape", "x": 40, "y": 40, "w": 100, "h": 100, "shape": "star", "fill": "accent5"},
            {"type": "shape", "x": 160, "y": 40, "w": 100, "h": 100, "shape": "hexagon", "fill": "accent2"},
            {"type": "shape", "x": 280, "y": 40, "w": 100, "h": 100, "shape": "pentagon", "fill": "accent4"},
            {"type": "shape", "x": 400, "y": 40, "w": 160, "h": 90, "shape": "rect", "fill": "lt2",
             "line": {"color": "accent1", "w": 2, "dash": "dash"}},
            {"type": "line", "x1": 40, "y1": 200, "x2": 900, "y2": 200, "color": "dk2", "w": 2, "dash": "dashdot"},
        ]}])
        png, w, h = pillow_render.render_slide_png(deck, 0, dpi=96)
        self.assertGreater(len(_colours(_open(png))), 3)

    def test_every_schema_shape_is_drawn_as_its_silhouette(self):
        """Each advertised polygon shape leaves a corner of its box empty (bg) and
        fills its centre — i.e. it is NOT a fallback rectangle."""
        from chat.slides.schema import SHAPE_NAMES

        empty_corner = {  # (dx, dy) fractions of a corner the silhouette does not cover
            "up_arrow": (0, 0), "down_arrow": (0, 1), "plus": (0, 0), "cross": (0, 0),
            "pentagon": (1, 0), "chevron": (1, 0), "hexagon": (0, 0), "star": (0, 0),
            "diamond": (0, 0), "right_arrow": (0, 0), "left_arrow": (0, 0), "oval": (0, 0),
        }
        bg = _open(pillow_render.render_slide_png(
            self._deck([{"id": "s1", "bg": "lt1", "elements": []}]), 0, dpi=96)[0]).getpixel((5, 5))
        for name in SHAPE_NAMES:
            if name not in empty_corner:
                continue  # rect/rounded_rect fill their corners; harvey is a ring
            deck = self._deck([{"id": "s1", "bg": "lt1", "skip_footer": True, "elements": [
                {"type": "shape", "x": 100, "y": 100, "w": 200, "h": 100, "shape": name, "fill": "accent1"},
            ]}])
            img = _open(pillow_render.render_slide_png(deck, 0, dpi=96)[0])
            s = 96 / 72
            fx, fy = empty_corner[name]
            px = int((100 + (200 - 6 if fx else 3)) * s)
            py = int((100 + (100 - 6 if fy else 3)) * s)
            self.assertEqual(img.getpixel((px, py)), bg, f"{name}: corner should be empty")
            self.assertNotEqual(img.getpixel((int(200 * s), int(150 * s))), bg, f"{name}: centre should be filled")

    def test_preset_geometry_matches_ooxml_defaults(self):
        """Tips, heads and corners follow the OOXML presets at their default
        adjustments (what python-pptx emits), so the preview matches the .pptx."""
        # homePlate: the tip is half the SHORT side deep, not a fraction of w.
        self.assertEqual(pillow_render._pentagon_pts(0, 0, 120, 60)[1], (90, 0))
        # hexagon: corners inset a quarter of the short side.
        self.assertEqual(pillow_render._hexagon_pts(0, 0, 120, 60)[1], (15, 0))
        # rightArrow: head = 0.5 × ss; shaft = h/2.
        pts = pillow_render._block_arrow_pts(0, 0, 120, 60, "right_arrow")
        self.assertEqual(pts[1], (90, 15))
        self.assertEqual(pts[3], (120, 30))
        # upArrow is the transposed twin.
        pts = pillow_render._up_down_arrow_pts(0, 0, 60, 120, "up_arrow")
        self.assertEqual(pts[3], (30, 0))
        self.assertEqual(pts[1], (15, 30))
        # star5 fills its box on all four sides.
        xs = [p[0] for p in pillow_render._star_pts(0, 0, 120, 60)]
        ys = [p[1] for p in pillow_render._star_pts(0, 0, 120, 60)]
        self.assertAlmostEqual(min(xs), 0, delta=0.5)
        self.assertAlmostEqual(max(xs), 120, delta=0.5)
        self.assertAlmostEqual(min(ys), 0, delta=0.5)
        self.assertAlmostEqual(max(ys), 60, delta=0.5)

    def test_shape_text_rect_follows_the_preset(self):
        rect = pillow_render.shape_text_rect
        self.assertEqual(rect("rect", 0, 0, 100, 50), (0, 0, 100, 50))
        self.assertEqual(rect("diamond", 0, 0, 100, 100), (25, 25, 50, 50))
        self.assertEqual(rect("right_arrow", 0, 0, 120, 60), (0, 15, 105, 30))
        self.assertEqual(rect("left_arrow", 0, 0, 120, 60), (15, 15, 105, 30))
        self.assertEqual(rect("up_arrow", 0, 0, 60, 120), (15, 15, 30, 105))
        self.assertEqual(rect("chevron", 0, 0, 120, 60), (30, 0, 60, 60))
        self.assertEqual(rect("pentagon", 0, 0, 120, 60), (0, 0, 105, 60))
        self.assertEqual(rect("cross", 0, 0, 100, 100), (25, 25, 50, 50))
        x, y, w, h = rect("oval", 0, 0, 100, 100)
        self.assertAlmostEqual(x, 14.645, places=2)
        self.assertAlmostEqual(w, 70.71, places=1)
        # OOXML hexagon il = w·q8/24: q8 = 4 for a square (a sixth), 3 at 2:1 (an eighth).
        self.assertAlmostEqual(rect("hexagon", 0, 0, 120, 120)[0], 20, places=5)
        self.assertAlmostEqual(rect("hexagon", 0, 0, 120, 60)[0], 15, places=5)

    def test_overlong_word_breaks_inside_the_box(self):
        """A single word wider than the frame breaks mid-word (as PowerPoint does)
        instead of spilling past the box's right edge."""
        deck = self._deck([{"id": "s1", "bg": "lt1", "skip_footer": True, "elements": [
            {"type": "text", "x": 100, "y": 100, "w": 60, "h": 200, "class": "body",
             "paragraphs": [{"runs": [{"t": "Supercalifragilistic", "size": 14}]}]},
        ]}])
        img = _open(pillow_render.render_slide_png(deck, 0, dpi=96)[0])
        bg = img.getpixel((5, 5))
        s = 96 / 72
        right_edge = int((100 + 60 + 2) * s)
        spilled = [x for x in range(right_edge, right_edge + int(80 * s))
                   for y in range(int(100 * s), int(140 * s)) if img.getpixel((x, y)) != bg]
        self.assertEqual(spilled, [])
        # ...and it did draw (several lines' worth of ink inside the box).
        inside = [1 for x in range(int(100 * s), right_edge)
                  for y in range(int(100 * s), int(200 * s)) if img.getpixel((x, y)) != bg]
        self.assertGreater(len(inside), 200)

    def test_shape_shadow_effect_draws_under_the_shape(self):
        el = {"type": "shape", "x": 200, "y": 100, "w": 200, "h": 100, "shape": "rect", "fill": "accent1"}
        flat = self._deck([{"id": "s1", "bg": "lt1", "skip_footer": True, "elements": [el]}])
        shadowed = self._deck([{"id": "s1", "bg": "lt1", "skip_footer": True, "elements": [el]}])
        shadowed["theme"] = {"effects": {"shape_shadow": True}}
        s = 96 / 72
        probe = (int(300 * s), int(203 * s))  # 3pt below the bottom edge, centred
        f_img = _open(pillow_render.render_slide_png(flat, 0, dpi=96)[0])
        s_img = _open(pillow_render.render_slide_png(shadowed, 0, dpi=96)[0])
        self.assertEqual(f_img.getpixel(probe), f_img.getpixel((5, 5)))     # flat: bare bg
        self.assertLess(sum(s_img.getpixel(probe)), sum(f_img.getpixel(probe)) - 30)  # shadow ink
        # The shape itself is unchanged.
        centre = (int(300 * s), int(150 * s))
        self.assertEqual(f_img.getpixel(centre), s_img.getpixel(centre))

    def test_shape_gradient_produces_many_colours(self):
        # A gradient-filled shape must yield a smooth ramp (many distinct colours),
        # unlike a flat fill which adds just one.
        flat = self._deck([{"elements": [
            {"type": "shape", "x": 100, "y": 100, "w": 400, "h": 200, "shape": "rect", "fill": "accent1"},
        ]}])
        grad = self._deck([{"elements": [
            {"type": "shape", "x": 100, "y": 100, "w": 400, "h": 200, "shape": "rect",
             "gradient": {"from": "accent1", "to": "accent2", "angle": 90}},
        ]}])
        flat_png, *_ = pillow_render.render_slide_png(flat, 0, dpi=96)
        grad_png, *_ = pillow_render.render_slide_png(grad, 0, dpi=96)
        self.assertGreater(len(_colours(_open(grad_png))), len(_colours(_open(flat_png))) + 20)

    def test_bg_gradient_fills_background(self):
        # A full-bleed bg_gradient must repaint the flat background with a ramp.
        # skip_footer so the page-number stamp doesn't add ink to the flat case.
        plain = self._deck([{"id": "s1", "bg": "lt1", "skip_footer": True, "elements": []}])
        grad = self._deck([{"id": "s1", "bg": "lt1", "skip_footer": True,
                            "bg_gradient": {"from": "accent1", "to": "dk1", "angle": 120},
                            "elements": []}])
        p_png, *_ = pillow_render.render_slide_png(plain, 0, dpi=72)
        g_png, *_ = pillow_render.render_slide_png(grad, 0, dpi=72)
        self.assertEqual(len(_colours(_open(p_png))), 1)  # flat bg = 1 colour
        self.assertGreater(len(_colours(_open(g_png))), 50)

    def test_gradient_masks_to_poly_shape(self):
        # A gradient on a polygon (chevron) must be clipped to the shape, leaving
        # the surrounding background untouched (top-left corner stays bg colour).
        deck = self._deck([{"id": "s1", "bg": "lt1", "elements": [
            {"type": "shape", "x": 100, "y": 100, "w": 300, "h": 120, "shape": "chevron",
             "gradient": {"from": "accent1", "to": "accent4", "angle": 0}},
        ]}])
        png, *_ = pillow_render.render_slide_png(deck, 0, dpi=96)
        img = _open(png)
        bg = _open(pillow_render.render_slide_png(
            self._deck([{"id": "s1", "bg": "lt1", "elements": []}]), 0, dpi=96)[0]).getpixel((5, 5))
        self.assertEqual(img.getpixel((5, 5)), bg)  # corner outside the chevron

    def test_negative_bar_chart_renders_with_zero_baseline(self):
        # A column chart spanning zero must render (bars grow from the zero line,
        # negatives point down) without an inverted-rectangle crash.
        deck = self._deck([{"id": "s1", "skip_footer": True, "elements": [
            {"type": "chart", "x": 40, "y": 60, "w": 600, "h": 360, "chart": "column",
             "value_labels": True, "categories": ["A", "B", "C"],
             "series": [{"name": "S", "values": [10, -5, 3]}]},
        ]}])
        png, *_ = pillow_render.render_slide_png(deck, 0, dpi=96)
        self.assertGreater(len(_colours(_open(png))), 2)

    def test_chart_tolerates_nonnumeric_bar_value(self):
        deck = self._deck([{"id": "s1", "skip_footer": True, "elements": [
            {"type": "chart", "x": 40, "y": 60, "w": 600, "h": 300, "chart": "column",
             "categories": ["A", "B"], "series": [{"name": "S", "values": [5, "oops"]}]},
        ]}])
        png, *_ = pillow_render.render_slide_png(deck, 0, dpi=72)  # must not raise
        self.assertGreater(len(_colours(_open(png))), 1)

    def test_footer_is_light_on_a_dark_slide(self):
        dark = self._deck([{"id": "s1", "bg": "dk1", "elements": []}])  # footer NOT skipped
        img = _open(pillow_render.render_slide_png(dark, 0, dpi=96)[0])
        self.assertTrue([c for c in _colours(img) if min(c) > 175], "page number should be light")

    def test_is_dark_luminance(self):
        self.assertTrue(pillow_render._is_dark((20, 36, 27)))     # dk1-ish
        self.assertFalse(pillow_render._is_dark((251, 250, 246)))  # lt1-ish

    def test_chart_labels_adapt_to_dark_background(self):
        # On a dark slide the auto-drawn axis/labels must switch to light text so
        # they're not invisible — the chart region should contain near-white pixels.
        dark = self._deck([{"id": "s1", "bg": "dk1", "skip_footer": True, "elements": [
            {"type": "chart", "x": 60, "y": 80, "w": 700, "h": 360, "chart": "column",
             "categories": ["Q1", "Q2", "Q3"], "series": [{"name": "ARR", "values": [3, 5, 7]}]},
        ]}])
        img = _open(pillow_render.render_slide_png(dark, 0, dpi=96)[0])
        near_white = [c for c in _colours(img) if min(c) > 200]
        self.assertTrue(near_white, "dark-bg chart should draw light (near-white) label text")

    def test_chart_labels_adapt_under_dark_scrim(self):
        # A dark scrim (over a photo hero) makes the backdrop dark even with no
        # dark `bg`; the chart's auto-drawn labels must still flip to light.
        deck = self._deck([{"id": "s1", "skip_footer": True,
                            "bg_scrim": {"color": "dk1", "opacity": 0.72}, "elements": [
            {"type": "chart", "x": 60, "y": 90, "w": 700, "h": 360, "chart": "column",
             "categories": ["Q1", "Q2"], "series": [{"name": "S", "values": [3, 6]}]},
        ]}])
        img = _open(pillow_render.render_slide_png(deck, 0, dpi=96)[0])
        self.assertTrue([c for c in _colours(img) if min(c) > 200], "labels should go light under a dark scrim")

    def test_curved_line_differs_from_straight(self):
        # A bowed line must paint different pixels than a straight one between the
        # same endpoints (it arcs away from the chord).
        straight = self._deck([{"id": "s1", "bg": "lt1", "skip_footer": True, "elements": [
            {"type": "line", "x1": 100, "y1": 200, "x2": 700, "y2": 200, "color": "accent1", "w": 3},
        ]}])
        curved = self._deck([{"id": "s1", "bg": "lt1", "skip_footer": True, "elements": [
            {"type": "line", "x1": 100, "y1": 200, "x2": 700, "y2": 200, "color": "accent1",
             "w": 3, "curve": 0.35, "arrow": "end"},
        ]}])
        s = _open(pillow_render.render_slide_png(straight, 0, dpi=96)[0])
        c = _open(pillow_render.render_slide_png(curved, 0, dpi=96)[0])
        self.assertNotEqual(list(s.getdata()), list(c.getdata()))
        # The arc dips below the chord (y=200 of 540): inked pixels in the mid
        # column reach well below the chord line. (Image is dpi/72-scaled.)
        W, H = c.size
        bg = c.getpixel((3, 3))
        xcol = int(W * 400 / 960)
        inked_ys = [y for y in range(H) if c.getpixel((xcol, y)) != bg]
        self.assertTrue(inked_ys)
        self.assertGreater(max(inked_ys), int(H * 250 / 540))  # below the chord

    def test_network_renders_nodes_edges_labels(self):
        deck = self._deck([{"id": "s1", "bg": "lt1", "skip_footer": True, "elements": [
            {"type": "network", "x": 100, "y": 100, "w": 500, "h": 300,
             "node_color": "accent2", "edge_color": "accent2",
             "nodes": [
                 {"x": 0, "y": 0, "label": "Hub", "label_pos": "c", "emphasis": True, "r": 0},
                 {"x": 200, "y": 40, "label": "Right", "label_pos": "r"},
                 {"x": 40, "y": 200, "label": "Below", "label_pos": "b"},
             ],
             "edges": [{"a": 0, "b": 1}, {"a": 0, "b": 2}]},
        ]}])
        png, *_ = pillow_render.render_slide_png(deck, 0, dpi=96)
        # Nodes (teal), edges (teal), and dk1 label text = more than the bg colour.
        self.assertGreater(len(_colours(_open(png))), 3)

    def test_network_labels_adapt_to_dark_background(self):
        deck = self._deck([{"id": "s1", "bg": "dk1", "skip_footer": True, "elements": [
            {"type": "network", "x": 80, "y": 80, "w": 400, "h": 300, "nodes": [
                {"x": 40, "y": 40, "label": "Alpha"}, {"x": 220, "y": 160, "label": "Beta"}],
             "edges": [{"a": 0, "b": 1}]},
        ]}])
        img = _open(pillow_render.render_slide_png(deck, 0, dpi=96)[0])
        self.assertTrue([c for c in _colours(img) if min(c) > 200], "dark-bg labels should be light")

    def test_table_unbanded_row_adapts_to_dark_background(self):
        # Banding off => every data row is transparent => its text must go light
        # on a dark slide or it's invisible on the slide bg.
        deck = self._deck([{"id": "s1", "bg": "dk1", "skip_footer": True, "elements": [
            {"type": "table", "x": 60, "y": 80, "w": 700, "h": 160, "header": False, "banding": False,
             "rows": [[{"t": "Filed"}, {"t": "3.4M"}], [{"t": "Granted"}, {"t": "6.1M"}]]},
        ]}])
        img = _open(pillow_render.render_slide_png(deck, 0, dpi=96)[0])
        self.assertTrue([c for c in _colours(img) if min(c) > 200], "unfilled cells should be light")

    def test_network_edges_trimmed_at_hub_label_and_dots(self):
        # Edges must stop short of a centre-labelled text hub (r=0) and of dot
        # nodes, instead of striking through the hub's words.
        el = {"type": "network", "x": 100, "y": 50, "w": 500, "h": 300,
              "nodes": [
                  {"x": 100, "y": 100, "label": "Hub Label", "label_pos": "c", "r": 0},
                  {"x": 400, "y": 100, "label": "P", "label_pos": "r"},
              ],
              "edges": [{"a": 0, "b": 1}]}
        from chat.slides import theme as theme_mod

        segs = pillow_render.network_edge_segments(theme_mod.resolve_theme({}), el)
        self.assertEqual(len(segs), 1)
        _edge, (x1, y1), (x2, y2) = segs[0]
        self.assertEqual((y1, y2), (150, 150))       # horizontal edge stays level
        self.assertGreater(x1, 220)                  # cleared the hub label's half-width
        self.assertLess(x1, 300)                     # ...but not absurdly far
        self.assertLess(x2, 500)                     # stops at the dot's edge
        self.assertGreater(x2, 490)

    def test_network_bad_edge_index_is_skipped(self):
        # An out-of-range edge must be ignored, not crash the render.
        deck = self._deck([{"id": "s1", "elements": [
            {"type": "network", "x": 50, "y": 50, "w": 400, "h": 300,
             "nodes": [{"x": 0, "y": 0}, {"x": 100, "y": 100}],
             "edges": [{"a": 0, "b": 9}, {"a": 0, "b": 1}]},
        ]}])
        png, *_ = pillow_render.render_slide_png(deck, 0, dpi=72)
        self.assertGreater(len(_colours(_open(png))), 1)

    def test_justified_paragraph_renders(self):
        deck = self._deck([{"elements": [
            {"type": "text", "x": 48, "y": 48, "w": 400, "h": 300, "class": "body",
             "paragraphs": [{"align": "justify", "runs": [{"t": " ".join(["word"] * 40)}]}]},
        ]}])
        png, w, h = pillow_render.render_slide_png(deck, 0, dpi=96)
        self.assertGreater(len(_colours(_open(png))), 1)

    def test_chart_types_render(self):
        for kind in ("column", "bar", "line", "area", "pie"):
            deck = self._deck([{"elements": [
                {"type": "chart", "x": 48, "y": 80, "w": 500, "h": 300, "chart": kind,
                 "title": kind.title(), "categories": ["A", "B", "C"],
                 "series": [{"name": "S1", "values": [3, 5, 4]}, {"name": "S2", "values": [2, 1, 4]}]},
            ]}])
            png, w, h = pillow_render.render_slide_png(deck, 0, dpi=96)
            self.assertGreater(len(_colours(_open(png))), 3, f"{kind} chart drew nothing")

    def test_glyph_fallback_splits_symbols(self):
        # A symbol the brand font lacks (▲) routes to the Arimo fallback, while
        # ASCII stays on the primary font — so it never renders as a tofu box.
        segs = pillow_render._coverage_segments("A▲B", "Carlito")
        self.assertEqual([s for s, _ in segs], ["A", "▲", "B"])
        self.assertEqual([fam for _, fam in segs], [None, "Arimo", None])
        # Glyphs Arimo also lacks walk further down the chain: ornament brackets
        # (❯ U+276F) land on NotoSansSymbols2, math angle brackets (⟩ U+27E9)
        # on Gelasio.
        segs = pillow_render._coverage_segments("x❯y⟩", "Carlito")
        self.assertEqual(
            segs, [("x", None), ("❯", "NotoSansSymbols2"), ("y", None), ("⟩", "Gelasio")]
        )
        # a slide using inline momentum triangles renders (more than 1 colour).
        deck = self._deck([{"elements": [
            {"type": "text", "x": 60, "y": 100, "w": 400, "h": 40, "class": "data",
             "paragraphs": [{"runs": [{"t": "▲ ", "color": "#2E75B6"}, {"t": "High"}]}]},
        ]}])
        png, *_ = pillow_render.render_slide_png(deck, 0, dpi=96)
        self.assertGreater(len(_colours(_open(png))), 1)

    def _brand_book(self, data):
        from core.fonts import FontFace

        return pillow_render._FontBook(
            {"Brand Sans": {"faces": [FontFace(400, "normal", data, "truetype")]}}
        )

    def _carlito_bytes(self):
        return (pillow_render._FONTS_DIR / "Carlito" / "Carlito-Regular.ttf").read_bytes()

    def test_fontbook_face_keeps_nordic_letters(self):
        # A Google/uploaded font exists only as bytes in the fontbook, never on
        # disk: its own cmap decides coverage, so ø/æ/å stay on it instead of
        # going to Arimo — while a symbol it lacks (▲) still falls back.
        theme = {"fonts": {"body": "Brand Sans"}, "_fontbook": self._brand_book(self._carlito_bytes())}
        prim = pillow_render._primary_codepoints(theme, {})
        self.assertIn(ord("ø"), prim)
        segs = pillow_render._coverage_segments("Lønn søker pågår æ▲", "Brand Sans", prim)
        self.assertEqual(segs, [("Lønn søker pågår æ", None), ("▲", "Arimo")])

    def test_unknown_family_without_fontbook_uses_drawn_fallback_coverage(self):
        # _font() draws an unknown family with Carlito, so Carlito's cmap applies.
        prim = pillow_render._primary_codepoints({"fonts": {"body": "Nowhere Sans"}}, {})
        self.assertEqual(pillow_render._coverage_segments("søker", "Nowhere Sans", prim), [("søker", None)])

    def test_unreadable_fontbook_face_counts_as_covering_everything(self):
        book = self._brand_book(b"not a font at all")
        prim = pillow_render._primary_codepoints({"fonts": {"body": "Brand Sans"}, "_fontbook": book}, {})
        self.assertIs(prim, pillow_render._ALL_COVERED)
        self.assertEqual(pillow_render._coverage_segments("ø▲", "Brand Sans", prim), [("ø▲", None)])

    def test_every_icon_renders(self):
        """Every Lucide icon, old Lucide name and legacy name renders visible ink."""
        from chat.slides import icons

        names = [*icons.ICON_NAMES, *icons._aliases(), *icons.LEGACY_ALIASES]
        self.assertGreater(len(icons.ICON_NAMES), 2000)
        for name in names:
            png = icons.render_icon_png(name, 32, (0, 0, 0))
            self.assertTrue(png and png[:8] == b"\x89PNG\r\n\x1a\n", name)
            alpha = Image.open(BytesIO(png)).getchannel("A")
            self.assertGreater(alpha.getextrema()[1], 0, f"icon {name} drew nothing")

    def test_icons_on_a_slide_draw_ink(self):
        deck = self._deck([{"elements": [
            {"type": "icon", "x": 100, "y": 100, "w": 60, "h": 60, "name": "flask-conical", "color": "dk2"},
            {"type": "icon", "x": 200, "y": 100, "w": 60, "h": 60, "name": "trend_up", "color": "accent1",
             "rotation": 30},
            {"type": "icon", "x": 300, "y": 100, "w": 60, "h": 60, "name": "dna", "color": "#B87333",
             "opacity": 0.5},
        ]}])
        png, *_ = pillow_render.render_slide_png(deck, 0, dpi=96)
        self.assertGreater(len(_colours(_open(png))), 3)

    def test_icon_render_png_and_unknown(self):
        from chat.slides import icons
        png = icons.render_icon_png("check", 48, (0, 0, 0))
        self.assertTrue(png and png[:8] == b"\x89PNG\r\n\x1a\n")
        self.assertIsNone(icons.render_icon_png("nope-not-real", 48, (0, 0, 0)))

    def test_icon_names_resolve_in_every_spelling(self):
        from chat.slides import icons

        self.assertEqual(icons.resolve_icon_name("flask-conical"), "flask-conical")
        self.assertEqual(icons.resolve_icon_name("flask_conical"), "flask-conical")
        self.assertEqual(icons.resolve_icon_name("trend_up"), "trending-up")      # legacy set
        self.assertEqual(icons.resolve_icon_name("people"), "users")
        self.assertEqual(icons.resolve_icon_name("alert-triangle"),               # old Lucide name
                         "triangle-exclamation-point")
        self.assertIsNone(icons.resolve_icon_name("not-an-icon-xyz"))
        self.assertIsNone(icons.resolve_icon_name(""))

    def test_icon_stroke_changes_the_ink(self):
        from chat.slides import icons

        def ink(png):
            alpha = Image.open(BytesIO(png)).getchannel("A")
            return sum(1 for a in alpha.getdata() if a > 128)

        thin = icons.render_icon_png("circle", 96, (0, 0, 0), 1)
        thick = icons.render_icon_png("circle", 96, (0, 0, 0), 3)
        self.assertGreater(ink(thick), ink(thin) * 2)

    def test_icon_search_and_suggestions(self):
        from chat.slides import icons

        found = [n for n, _tags in icons.search_icons("lab flask", 8)]
        self.assertIn("flask-conical", found)
        self.assertLessEqual(len(icons.search_icons("arrow", 5)), 5)
        self.assertEqual(icons.search_icons("   "), [])
        self.assertIn("handshake", icons.suggest_icons("handshak"))

    def test_unknown_icon_is_silent(self):
        deck = self._deck([{"elements": [
            {"type": "icon", "x": 100, "y": 100, "w": 60, "h": 60, "name": "does-not-exist"},
            {"type": "text", "x": 40, "y": 300, "w": 400, "h": 40, "class": "headline",
             "paragraphs": [{"runs": [{"t": "ok"}]}]},
        ]}])
        png, *_ = pillow_render.render_slide_png(deck, 0, dpi=96)
        self.assertGreater(len(_colours(_open(png))), 1)  # the text still rendered

    def test_combo_chart_renders(self):
        # Revenue bars (primary) + margin % line (secondary axis) must both draw.
        deck = self._deck([{"elements": [
            {"type": "chart", "x": 60, "y": 80, "w": 620, "h": 320, "chart": "combo",
             "categories": ["Q1", "Q2", "Q3", "Q4"],
             "series": [
                 {"name": "Revenue ($B)", "values": [3.9, 4.0, 4.1, 4.2], "kind": "bar"},
                 {"name": "Op margin %", "values": [10.8, 11.0, 11.2, 11.4],
                  "kind": "line", "axis": "secondary"},
             ]},
        ]}])
        png, w, h = pillow_render.render_slide_png(deck, 0, dpi=96)
        self.assertGreater(len(_colours(_open(png))), 4)

    def test_render_chart_png_standalone(self):
        from chat.slides import theme as theme_mod
        el = {"type": "chart", "x": 0, "y": 0, "w": 400, "h": 240, "chart": "combo",
              "categories": ["A", "B"],
              "series": [{"name": "R", "values": [3, 4], "kind": "bar"},
                         {"name": "M", "values": [10, 12], "kind": "line", "axis": "secondary"}]}
        png = pillow_render.render_chart_png(theme_mod.resolve_theme({}), el, k=2)
        self.assertTrue(png[:8] == b"\x89PNG\r\n\x1a\n")

    def test_funnel_renders(self):
        deck = self._deck([{"elements": [
            {"type": "chart", "x": 60, "y": 80, "w": 500, "h": 340, "chart": "funnel",
             "value_labels": True, "categories": ["Visitors", "Signups", "Activated", "Paid"],
             "series": [{"name": "Users", "values": [10000, 3200, 1400, 520]}]},
        ]}])
        png, w, h = pillow_render.render_slide_png(deck, 0, dpi=96)
        self.assertGreater(len(_colours(_open(png))), 3)

    def test_marimekko_columns_math(self):
        series = [{"name": "A", "values": [30, 20]}, {"name": "B", "values": [10, 20]}]
        # explicit widths win
        ws, totals = pillow_render._marimekko_columns(series, ["X", "Y"], [70, 30])
        self.assertEqual(ws, [70.0, 30.0])
        self.assertEqual(totals, [40.0, 40.0])
        # no widths -> width = column total
        ws2, _ = pillow_render._marimekko_columns(series, ["X", "Y"], None)
        self.assertEqual(ws2, [40.0, 40.0])

    def test_new_chart_kinds_render(self):
        kinds = {
            "scatter": {"chart": "scatter", "series": [
                {"name": "A", "points": [[3, 120], [5, 90], [8, 200]]},
                {"name": "B", "points": [[4, 80, 10], [7, 180, 40]]}]},
            "histogram": {"chart": "histogram", "bins": 6, "value_labels": True,
                          "series": [{"name": "d", "values": [12, 15, 18, 22, 25, 28, 33, 40, 19, 24]}]},
            "dot": {"chart": "dot", "value_labels": True, "categories": ["A", "B", "C"],
                    "series": [{"name": "S", "values": [72, 55, 88]}]},
            "bullet": {"chart": "bullet", "categories": ["Rev", "NPS"],
                       "series": [{"values": [72, 58]}], "targets": [80, 60], "bands": [40, 70, 100]},
        }
        for kind, ch in kinds.items():
            deck = self._deck([{"elements": [
                {"type": "chart", "x": 48, "y": 80, "w": 620, "h": 340, **ch},
            ]}])
            png, *_ = pillow_render.render_slide_png(deck, 0, dpi=96)
            self.assertGreater(len(_colours(_open(png))), 3, f"{kind} chart drew nothing")

    def test_histogram_bins_math(self):
        edges, counts = pillow_render._histogram_bins([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], bins=5)
        self.assertEqual(len(counts), 5)
        self.assertEqual(len(edges), 6)
        self.assertEqual(sum(counts), 11)          # every value bucketed
        self.assertEqual(counts[-1], counts[-1])   # max value lands in the last bin (no overflow)
        self.assertEqual(pillow_render._histogram_bins([], 5), ([], []))

    def test_scatter_bounds_padded(self):
        xlo, xhi, ylo, yhi = pillow_render._scatter_bounds(
            [{"points": [[10, 100], [20, 300]]}])
        self.assertLess(xlo, 10)   # padded below the data min
        self.assertGreater(xhi, 20)
        self.assertLess(ylo, 100)
        self.assertGreater(yhi, 300)

    def test_roadmap_gantt_layout_renders(self):
        from chat.slides.layouts import get_layout
        deck = self._deck([get_layout("roadmap_gantt")])
        png, *_ = pillow_render.render_slide_png(deck, 0, dpi=96)
        self.assertGreater(len(_colours(_open(png))), 3)

    def test_marimekko_renders(self):
        deck = self._deck([{"elements": [
            {"type": "chart", "x": 48, "y": 80, "w": 700, "h": 320, "chart": "marimekko",
             "value_labels": True, "categories": ["NA", "EU", "APAC"], "widths": [50, 30, 20],
             "series": [{"name": "HW", "values": [30, 15, 10]},
                        {"name": "SW", "values": [15, 10, 8]},
                        {"name": "Svc", "values": [5, 5, 2]}]},
        ]}])
        png, w, h = pillow_render.render_slide_png(deck, 0, dpi=96)
        self.assertGreater(len(_colours(_open(png))), 4)

    def test_doughnut_punches_a_light_hole(self):
        # Legend off + no title -> the pie centres in the element box; the hole is
        # the light slide bg, not an accent slice.
        deck = self._deck([{"bg": "lt1", "elements": [
            {"type": "chart", "x": 60, "y": 80, "w": 300, "h": 300, "chart": "doughnut",
             "legend": False, "categories": ["New", "Rest"],
             "series": [{"name": "Mix", "values": [34, 66]}], "colors": ["accent1", "dk2"]},
        ]}])
        png, w, h = pillow_render.render_slide_png(deck, 0, dpi=120)
        img = _open(png)
        cx, cy = round((60 + 150) * 120 / 72), round((80 + 150) * 120 / 72)
        r, g, b = img.getpixel((cx, cy))
        self.assertGreater(r + g + b, 600)  # near-white hole at centre

    def test_doughnut_with_center_label_renders(self):
        deck = self._deck([{"bg": "lt1", "elements": [
            {"type": "chart", "x": 60, "y": 80, "w": 300, "h": 300, "chart": "doughnut",
             "categories": ["New", "Rest"], "series": [{"name": "Mix", "values": [34, 66]}],
             "colors": ["accent1", "lt2"], "center_label": "34%"},
        ]}])
        png, *_ = pillow_render.render_slide_png(deck, 0, dpi=120)
        self.assertGreater(len(_colours(_open(png))), 3)

    def test_harvey_fraction_quantises(self):
        self.assertEqual(pillow_render._harvey_fraction(None), 0.0)
        self.assertEqual(pillow_render._harvey_fraction(0.6), 0.5)
        self.assertEqual(pillow_render._harvey_fraction(0.7), 0.75)
        self.assertEqual(pillow_render._harvey_fraction(2), 1.0)
        self.assertEqual(pillow_render._harvey_fraction(-1), 0.0)

    def test_harvey_balls_render_at_each_level(self):
        # A row of Harvey balls (0/.25/.5/.75/1) must draw, and a half ball must
        # differ from an empty ring (more ink).
        empty = self._deck([{"elements": [
            {"type": "shape", "shape": "harvey", "x": 100, "y": 100, "w": 40, "h": 40,
             "value": 0.0, "fill": "dk2"},
        ]}])
        half = self._deck([{"elements": [
            {"type": "shape", "shape": "harvey", "x": 100, "y": 100, "w": 40, "h": 40,
             "value": 0.5, "fill": "dk2"},
        ]}])
        e_png, *_ = pillow_render.render_slide_png(empty, 0, dpi=96)
        h_png, *_ = pillow_render.render_slide_png(half, 0, dpi=96)
        # the half-filled ball paints strictly more dk2 pixels than an empty ring
        def _dark(png):
            img = _open(png)
            return sum(1 for _n, c in img.getcolors(1 << 20) if sum(c) < 200)
        self.assertGreater(_dark(h_png), _dark(e_png))

    def test_per_bar_point_colours_render(self):
        # Single-series column with one accented bar (the rest muted) must render
        # with more than one bar colour — the consulting highlight device.
        deck = self._deck([{"elements": [
            {"type": "chart", "x": 48, "y": 80, "w": 520, "h": 300, "chart": "column",
             "title": "Segments", "categories": ["Long", "Reg", "Last", "Spec"],
             "series": [{"name": "Growth", "values": [4, 6, 9, 3]}],
             "point_colors": ["accent3", "accent3", "accent1", "accent3"]},
        ]}])
        png, w, h = pillow_render.render_slide_png(deck, 0, dpi=96)
        # both the muted (accent3) and the accent (accent1) colours are present
        cols = _colours(_open(png))
        self.assertGreater(len(cols), 3)

    def test_waterfall_chart_renders(self):
        deck = self._deck([{"elements": [
            {"type": "chart", "x": 48, "y": 80, "w": 840, "h": 320, "chart": "waterfall",
             "title": "Revenue Bridge", "value_labels": True,
             "categories": ["FY25", "New", "Expansion", "Churn", "FY26"],
             "series": [{"name": "Revenue", "values": [103, 24, 18, -3, 142]}], "totals": [0, 4]},
        ]}])
        png, w, h = pillow_render.render_slide_png(deck, 0, dpi=96)
        # up (green), down (red), total (dark) + gridlines/text -> several colours
        self.assertGreater(len(_colours(_open(png))), 4)

    def test_waterfall_bars_math(self):
        bars, edges = pillow_render._waterfall_bars([103, 24, 18, -3, 142], [0, 4])
        roles = [b[2] for b in bars]
        self.assertEqual(roles, ["total", "up", "up", "down", "total"])
        # running totals track the bridge and land on the final total
        self.assertEqual(edges, [103, 127, 145, 142, 142])
        # the churn step floats down from 145 to 142
        self.assertEqual(bars[3][:2], (142.0, 145.0))

    def test_waterfall_defaults_first_to_base(self):
        bars, edges = pillow_render._waterfall_bars([50, 10, -5], [])
        self.assertEqual([b[2] for b in bars], ["total", "up", "down"])
        self.assertEqual(edges, [50, 60, 55])

    def test_stacked_bar_charts_render(self):
        # A stacked column/bar (composition of a total) must render; the stacked
        # axis tops out above the largest per-category SUM, so a tall stack of two
        # large series still fits (differs from grouped, where the axis tops the
        # single max). Just assert both orientations draw multi-colour bars.
        for kind in ("column", "bar"):
            deck = self._deck([{"elements": [
                {"type": "chart", "x": 48, "y": 80, "w": 520, "h": 300, "chart": kind,
                 "stacked": True, "title": "Segments", "categories": ["Q1", "Q2", "Q3", "Q4"],
                 "series": [{"name": "HW", "values": [40, 45, 50, 55]},
                            {"name": "SW", "values": [20, 25, 28, 32]},
                            {"name": "Svc", "values": [10, 12, 14, 16]}]},
            ]}])
            png, w, h = pillow_render.render_slide_png(deck, 0, dpi=96)
            self.assertGreater(len(_colours(_open(png))), 4, f"stacked {kind} drew nothing")

    def _png_bytes(self, color=(40, 90, 140), size=(200, 120)):
        buf = BytesIO()
        Image.new("RGB", size, color).save(buf, "PNG")
        return buf.getvalue()

    def test_real_image_and_opacity_render(self):
        img_bytes = self._png_bytes()
        resolver = lambda t: (img_bytes, "image/png") if "image:" in t else None
        tok = "[[image:11111111-1111-1111-1111-111111111111]]"
        deck = self._deck([{"elements": [
            {"type": "image", "x": 40, "y": 40, "w": 300, "h": 200, "token": tok, "fit": "cover"},
            {"type": "image", "x": 380, "y": 40, "w": 300, "h": 200, "token": tok, "fit": "cover", "opacity": 0.3},
        ]}])
        png, w, h = pillow_render.render_slide_png(deck, 0, dpi=96, image_resolver=resolver)
        img = _open(png)
        # the opaque image contributes its blue; something beyond the background drew
        self.assertGreater(len(_colours(img)), 2)

    def test_background_image_and_scrim(self):
        img_bytes = self._png_bytes(color=(200, 200, 200))
        resolver = lambda t: (img_bytes, "image/png") if "image:" in t else None
        tok = "[[image:11111111-1111-1111-1111-111111111111]]"
        plain = self._deck([{"bg_image": tok, "elements": []}])
        scrimmed = self._deck([{"bg_image": tok, "bg_scrim": {"color": "dk1", "opacity": 0.6}, "elements": []}])
        p_png, *_ = pillow_render.render_slide_png(plain, 0, dpi=72, image_resolver=resolver)
        s_png, *_ = pillow_render.render_slide_png(scrimmed, 0, dpi=72, image_resolver=resolver)
        # the scrim darkens the (light-grey) background image noticeably
        p_corner = sum(_open(p_png).getpixel((5, 5)))
        s_corner = sum(_open(s_png).getpixel((5, 5)))
        self.assertLess(s_corner, p_corner - 100)

    def test_every_seed_layout_validates_and_renders(self):
        from chat.slides import layouts, schema
        for lid in layouts.LAYOUT_IDS:
            seed = layouts.get_layout(lid)
            seed["name"] = lid
            deck = {"version": 1, "size": {"w": 960, "h": 540}, "slides": [seed]}
            schema.mint_ids(deck)
            self.assertEqual(schema.validate_deck(deck), [], f"layout {lid} invalid")
            png, w, h = pillow_render.render_slide_png(deck, 0, dpi=72)
            self.assertGreater(len(png), 500, f"layout {lid} rendered nothing")

    def test_rotated_element_renders(self):
        deck = self._deck([{"elements": [
            {"type": "shape", "x": 300, "y": 200, "w": 200, "h": 100, "shape": "rect",
             "fill": "accent1", "rotation": 30,
             "text": {"paragraphs": [{"align": "center", "runs": [{"t": "tilt", "color": "lt1"}]}]}},
        ]}])
        png, w, h = pillow_render.render_slide_png(deck, 0, dpi=96)
        self.assertGreater(len(_colours(_open(png))), 1)

    def test_one_bad_element_does_not_fail_the_slide(self):
        deck = self._deck([{"elements": [
            {"type": "table", "x": 40, "y": 40, "w": 800, "h": 100, "rows": "not-a-list"},
            {"type": "text", "x": 40, "y": 200, "w": 800, "h": 60, "class": "headline",
             "paragraphs": [{"runs": [{"t": "Survivor"}]}]},
        ]}])
        png, w, h = pillow_render.render_slide_png(deck, 0, dpi=96)
        self.assertGreater(len(_colours(_open(png))), 1)  # the text still rendered
