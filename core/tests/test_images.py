"""Tests for core.images.sanitize_raster_image."""

from __future__ import annotations

import io
from unittest.mock import patch

from django.test import TestCase, override_settings
from PIL import Image

from core.images import (
    image_format,
    optimize_for_vision,
    oversized_dimensions,
    oversized_image_label,
    sanitize_raster_image,
    to_vision_format,
)


def _img_bytes(fmt="PNG", size=(4, 4), color=(255, 0, 0), mode="RGB"):
    img = Image.new(mode, size, color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class OversizedDimensionsTests(TestCase):
    """``oversized_dimensions`` tells "too many pixels" from "not an image"."""

    def test_image_within_the_cap_is_none(self):
        self.assertIsNone(oversized_dimensions(_img_bytes("PNG", size=(50, 40))))

    def test_image_over_the_cap_reports_its_size(self):
        with patch("core.images._MAX_IMAGE_PIXELS", 100):
            self.assertEqual(oversized_dimensions(_img_bytes("PNG", size=(50, 40))), (50, 40))
            # Any format Pillow opens counts, not only the ones we can re-encode.
            self.assertEqual(oversized_dimensions(_img_bytes("TIFF", size=(50, 40))), (50, 40))

    def test_garbage_is_none(self):
        with patch("core.images._MAX_IMAGE_PIXELS", 100):
            self.assertIsNone(oversized_dimensions(b"this is not an image"))
            self.assertIsNone(oversized_dimensions(b""))

    def test_pillow_bomb_error_counts_as_oversized_with_unknown_size(self):
        # Pillow refuses to open anything over twice its own limit.
        with patch("PIL.Image.MAX_IMAGE_PIXELS", 100):
            self.assertEqual(oversized_dimensions(_img_bytes("PNG", size=(50, 40))), (0, 0))

    def test_label(self):
        self.assertEqual(oversized_image_label(300, 200), "too large to process (300×200 px)")
        self.assertEqual(oversized_image_label(0, 0), "too large to process")


class SanitizeRasterImageTests(TestCase):
    def test_valid_png_roundtrips(self):
        out = sanitize_raster_image(_img_bytes("PNG"))
        self.assertIsNotNone(out)
        safe_bytes, ctype = out
        self.assertEqual(ctype, "image/png")
        # Re-decodes as a real PNG.
        with Image.open(io.BytesIO(safe_bytes)) as img:
            self.assertEqual(img.format, "PNG")

    def test_valid_jpeg(self):
        out = sanitize_raster_image(_img_bytes("JPEG"))
        self.assertIsNotNone(out)
        self.assertEqual(out[1], "image/jpeg")

    def test_valid_webp(self):
        out = sanitize_raster_image(_img_bytes("WEBP"))
        self.assertIsNotNone(out)
        self.assertEqual(out[1], "image/webp")

    def test_garbage_bytes_rejected(self):
        self.assertIsNone(sanitize_raster_image(b"this is not an image"))

    def test_html_spoofed_as_image_rejected(self):
        # An attacker serving HTML under Content-Type image/png.
        self.assertIsNone(sanitize_raster_image(b"<html><body>hi</body></html>"))

    def test_svg_rejected(self):
        svg = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'
        self.assertIsNone(sanitize_raster_image(svg))

    def test_empty_rejected(self):
        self.assertIsNone(sanitize_raster_image(b""))

    def test_pixel_bomb_rejected(self):
        # A real (small) image, but with the pixel guard lowered so its
        # dimensions exceed the cap — exercises the header-based bomb guard.
        png = _img_bytes("PNG", size=(50, 50))
        with patch("core.images._MAX_IMAGE_PIXELS", 100):  # 50*50 = 2500 > 100
            self.assertIsNone(sanitize_raster_image(png))

    def test_animated_gif_collapses_to_first_frame(self):
        # Two-frame animated GIF; sanitized output is a single-frame image.
        frames = [Image.new("P", (4, 4), 0), Image.new("P", (4, 4), 1)]
        buf = io.BytesIO()
        frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:])
        out = sanitize_raster_image(buf.getvalue())
        self.assertIsNotNone(out)
        safe_bytes, ctype = out
        self.assertEqual(ctype, "image/gif")
        with Image.open(io.BytesIO(safe_bytes)) as img:
            self.assertEqual(getattr(img, "n_frames", 1), 1)


def _noisy(fmt="PNG", size=(200, 120), mode="RGB"):
    """An image with varied pixels so re-encoding actually changes size."""
    import os

    bpp = 4 if mode == "RGBA" else 3
    img = Image.frombytes(mode, size, os.urandom(size[0] * size[1] * bpp))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _mpo(size=(200, 120)):
    """An iPhone-style MPO: a primary JPEG plus a second picture (a gain map)."""
    import os

    primary = Image.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3))
    buf = io.BytesIO()
    primary.save(buf, "MPO", save_all=True, append_images=[Image.new("RGB", (20, 12))])
    return buf.getvalue()


@override_settings(
    VISION_IMAGE_MAX_EDGE=50, VISION_IMAGE_MAX_PIXELS=100_000, VISION_IMAGE_JPEG_QUALITY=82
)
class MpoPhotoTests(TestCase):
    """iPhone photos open as MPO; every image check reads them as JPEG."""

    def test_image_format_reads_mpo_as_jpeg(self):
        with Image.open(io.BytesIO(_mpo())) as img:
            self.assertEqual(img.format, "MPO")
            self.assertEqual(image_format(img), "JPEG")

    def test_optimize_for_vision_accepts_mpo(self):
        out = optimize_for_vision(_mpo())
        self.assertIsNotNone(out)
        data, media = out
        self.assertEqual(media, "image/jpeg")
        with Image.open(io.BytesIO(data)) as img:
            self.assertEqual(img.format, "JPEG")
            self.assertLessEqual(max(img.size), 50)

    def test_optimize_for_vision_keep_format_writes_jpeg(self):
        data, media = optimize_for_vision(_mpo(), allow_transcode=False)
        self.assertEqual(media, "image/jpeg")
        with Image.open(io.BytesIO(data)) as img:
            self.assertEqual(img.format, "JPEG")

    def test_sanitize_keeps_only_the_primary_picture(self):
        data, media = sanitize_raster_image(_mpo())
        self.assertEqual(media, "image/jpeg")
        with Image.open(io.BytesIO(data)) as img:
            self.assertEqual(img.format, "JPEG")
            self.assertEqual(img.size, (200, 120))


@override_settings(
    VISION_IMAGE_MAX_EDGE=50, VISION_IMAGE_MAX_PIXELS=100_000, VISION_IMAGE_JPEG_QUALITY=82
)
class OptimizeForVisionTests(TestCase):
    def _dims(self, data):
        with Image.open(io.BytesIO(data)) as img:
            return img.width, img.height

    def test_downscales_to_edge_cap(self):
        out = optimize_for_vision(_noisy(size=(200, 120)))
        self.assertIsNotNone(out)
        data, _media = out
        w, h = self._dims(data)
        self.assertLessEqual(max(w, h), 50)

    def test_opaque_transcodes_to_jpeg(self):
        out = optimize_for_vision(_noisy("PNG", size=(200, 120)))
        self.assertIsNotNone(out)
        data, media = out
        self.assertEqual(media, "image/jpeg")

    def test_alpha_stays_png(self):
        out = optimize_for_vision(_noisy("PNG", size=(200, 120), mode="RGBA"))
        self.assertIsNotNone(out)
        _data, media = out
        self.assertEqual(media, "image/png")

    def test_keep_format_preserves_png(self):
        out = optimize_for_vision(_noisy("PNG", size=(200, 120)), allow_transcode=False)
        self.assertIsNotNone(out)
        data, media = out
        self.assertEqual(media, "image/png")
        with Image.open(io.BytesIO(data)) as img:
            self.assertEqual(img.format, "PNG")

    def test_never_inflates_tiny_image(self):
        raw = _img_bytes("PNG", size=(4, 4))
        out = optimize_for_vision(raw)
        self.assertIsNotNone(out)
        data, _media = out
        self.assertLessEqual(len(data), len(raw))

    def test_no_upscale(self):
        raw = _noisy("PNG", size=(20, 12))  # well under the 50px cap
        out = optimize_for_vision(raw)
        self.assertIsNotNone(out)
        w, h = self._dims(out[0])
        self.assertEqual((w, h), (20, 12))

    def test_exif_orientation_applied(self):
        img = Image.new("RGB", (40, 20), (10, 20, 30))
        exif = img.getexif()
        exif[274] = 6  # Orientation: rotate 90° → dims swap to (20, 40)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", exif=exif)
        out = optimize_for_vision(buf.getvalue(), allow_transcode=False)
        self.assertIsNotNone(out)
        w, h = self._dims(out[0])
        self.assertEqual((w, h), (20, 40))

    def test_pixel_bomb_rejected(self):
        png = _img_bytes("PNG", size=(50, 50))
        with patch("core.images._MAX_IMAGE_PIXELS", 100):
            self.assertIsNone(optimize_for_vision(png))

    def test_large_jpeg_downscaled_not_rejected(self):
        # A large JPEG over the pixel guard is downscaled-on-decode (draft), not
        # rejected — so huge photos are shrunk instead of bypassing optimization.
        raw = _noisy("JPEG", size=(1000, 1000))  # 1M px
        with patch("core.images._MAX_IMAGE_PIXELS", 20_000):
            out = optimize_for_vision(raw)
        self.assertIsNotNone(out)  # draft got it under the guard
        w, h = self._dims(out[0])
        self.assertLessEqual(max(w, h), 50)

    def test_large_nonjpeg_still_rejected(self):
        # PNG/WEBP/GIF can't downscale on decode → the bomb guard still rejects.
        raw = _noisy("PNG", size=(1000, 1000))
        with patch("core.images._MAX_IMAGE_PIXELS", 20_000):
            self.assertIsNone(optimize_for_vision(raw))

    def test_garbage_rejected(self):
        self.assertIsNone(optimize_for_vision(b"not an image"))


@override_settings(
    VISION_IMAGE_MAX_EDGE=50, VISION_IMAGE_MAX_PIXELS=100_000, VISION_IMAGE_JPEG_QUALITY=82
)
class ToVisionFormatTests(TestCase):
    """JPEG 2000 / TIFF / BMP (common inside scanned PDFs and Office files) are
    accepted by no vision provider — they are converted to PNG/JPEG."""

    def _open(self, data):
        img = Image.open(io.BytesIO(data))
        img.load()
        return img

    def test_jpeg2000_to_jpeg_downscaled(self):
        out = to_vision_format(_noisy("JPEG2000", size=(400, 200)))
        self.assertIsNotNone(out)
        data, media = out
        self.assertEqual(media, "image/jpeg")
        img = self._open(data)
        self.assertEqual(img.format, "JPEG")
        self.assertLessEqual(max(img.size), 50)

    def test_bilevel_tiff_scan_to_png(self):
        buf = io.BytesIO()
        Image.new("1", (120, 80), 1).save(buf, format="TIFF", compression="group4")
        data, media = to_vision_format(buf.getvalue())
        self.assertEqual(media, "image/png")
        self.assertEqual(self._open(data).mode, "L")

    def test_bmp_and_alpha(self):
        self.assertEqual(to_vision_format(_img_bytes("BMP", size=(20, 20)))[1], "image/jpeg")
        rgba = _img_bytes("TIFF", size=(20, 20), color=(1, 2, 3, 100), mode="RGBA")
        self.assertEqual(to_vision_format(rgba)[1], "image/png")

    def test_supported_formats_and_garbage_untouched(self):
        self.assertIsNone(to_vision_format(_img_bytes("PNG")))
        self.assertIsNone(to_vision_format(_img_bytes("JPEG")))
        self.assertIsNone(to_vision_format(b"not an image"))

    def test_pixel_bomb_rejected(self):
        with patch("core.images._MAX_IMAGE_PIXELS", 100):
            self.assertIsNone(to_vision_format(_img_bytes("TIFF", size=(50, 50))))
