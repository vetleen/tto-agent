"""``chat_crop_image``: cut a pixel box out of a thread image into a new asset.

No image model is involved; the tool reads, crops and stores bytes only.
"""

from __future__ import annotations

import io
import json
from types import SimpleNamespace
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.test import TestCase
from PIL import Image, ImageDraw

from chat.assets import image_token, store_thread_image, store_thread_mask
from chat.image_tools import ChatCropImageTool
from chat.models import Asset, ChatThread
from llm.types.context import RunContext

User = get_user_model()

RED, GREEN, BLUE, YELLOW = (220, 20, 20), (20, 200, 20), (20, 20, 220), (230, 230, 20)


def _quadrants_png(size=(400, 200)) -> bytes:
    """Four solid quadrants: red top-left, green top-right, blue bottom-left, yellow bottom-right."""
    w, h = size
    im = Image.new("RGB", size)
    draw = ImageDraw.Draw(im)
    draw.rectangle((0, 0, w // 2 - 1, h // 2 - 1), fill=RED)
    draw.rectangle((w // 2, 0, w - 1, h // 2 - 1), fill=GREEN)
    draw.rectangle((0, h // 2, w // 2 - 1, h - 1), fill=BLUE)
    draw.rectangle((w // 2, h // 2, w - 1, h - 1), fill=YELLOW)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _token_id(token: str) -> str:
    return token.split(":")[1].split("|")[0]


def _open(asset):
    with asset.blob.open("rb") as fh:
        im = Image.open(io.BytesIO(fh.read()))
        im.load()
        return im


def _near(a, b, tol=12):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


class CropToolTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(email="crop@test.com", password="pass")
        self.thread = ChatThread.objects.create(created_by=self.user)
        self.image = store_thread_image(
            self.thread, img_bytes=_quadrants_png(), content_type="image/png",
            description="a slide mockup", created_by=self.user,
        )
        self.ctx = RunContext.create(user_id=self.user.pk, conversation_id=str(self.thread.id))

    def _invoke(self, **args):
        tool = ChatCropImageTool()
        tool.set_context(self.ctx)
        return json.loads(tool.invoke(args))

    def _crop(self, asset=None, **box):
        box = {"x": 200, "y": 100, "width": 200, "height": 100, **box}
        return self._invoke(image=image_token((asset or self.image).id, ""), **box)

    def test_crops_the_asked_area_into_a_new_thread_asset(self):
        result = self._crop()
        self.assertEqual(result["status"], "ok")
        self.assertEqual((result["width"], result["height"]), (200, 100))
        new = Asset.objects.get(id=_token_id(result["token"]))
        self.assertNotEqual(new.id, self.image.id)
        self.assertEqual(new.thread_id, self.thread.id)
        self.assertEqual(new.role, Asset.ROLE_EMBEDDED)
        self.assertEqual(new.content_type, "image/png")
        self.assertIn("a slide mockup", new.description)
        im = _open(new)
        self.assertEqual(im.size, (200, 100))
        # The bottom-right quadrant only.
        self.assertEqual(im.convert("RGB").getpixel((5, 5)), YELLOW)
        self.assertEqual(im.convert("RGB").getpixel((195, 95)), YELLOW)
        self.assertEqual(ChatCropImageTool().end_label_for_result(result), "Cropped image")
        # The crop gets a thumbnail on its timeline row.
        self.assertEqual(ChatCropImageTool().result_image_ids(result), [str(new.id)])

    def test_crop_is_shown_to_the_agent(self):
        result = self._crop()
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(self.ctx.pending_native_assets), 1)
        self.assertEqual(self.ctx.pending_native_assets[0]["asset_id"], result["token"])
        self.assertEqual(self.ctx.pending_native_assets[0]["media_type"], "image/png")

    def test_budget_exhausted_still_ok(self):
        from llm.types.context import native_asset_pool_bytes

        self.ctx._b64_used_by_pathway["dataroom"] = native_asset_pool_bytes()
        result = self._crop()
        self.assertEqual(result["status"], "ok")
        self.assertIn("Inline preview not attached", result["message"])

    def test_bad_boxes_are_refused_with_the_image_size(self):
        before = Asset.objects.filter(thread=self.thread).count()
        cases = [
            {"x": -1},
            {"y": -5},
            {"x": 300},  # 300 + 200 > 400
            {"height": 101},  # 100 + 101 > 200
            {"width": 0},
            {"width": -10},
            {"height": 15},  # under the 16 px minimum
        ]
        for box in cases:
            with self.subTest(**box):
                result = self._crop(**box)
                self.assertEqual(result["status"], "error")
                self.assertIn("400 × 200", result["message"])
        self.assertEqual(Asset.objects.filter(thread=self.thread).count(), before)
        self.assertEqual(
            ChatCropImageTool().end_label_for_result(result), "Image cropping failed"
        )

    def test_whole_image_is_a_valid_box(self):
        result = self._crop(x=0, y=0, width=400, height=200)
        self.assertEqual(result["status"], "ok")

    def test_unreachable_images_are_not_found(self):
        other = User.objects.create_user(email="crop-other@test.com", password="pass")
        theirs = store_thread_image(
            ChatThread.objects.create(created_by=other),
            img_bytes=_quadrants_png(), content_type="image/png",
        )
        base = store_thread_image(
            self.thread, img_bytes=_quadrants_png((600, 600)), content_type="image/png"
        )
        mask = store_thread_mask(self.thread, base, _mask_png())
        render = store_thread_image(
            self.thread, img_bytes=_quadrants_png((300, 300)), content_type="image/png"
        )
        Asset.objects.filter(id=render.id).update(role=Asset.ROLE_PAGE_RENDER)
        cases = {
            "another user's": image_token(theirs.id, ""),
            "a mask": image_token(mask.id, ""),
            "a page render": image_token(render.id, ""),
            "no token": "no token here",
        }
        for label, ref in cases.items():
            with self.subTest(label):
                result = self._invoke(image=ref, x=0, y=0, width=100, height=100)
                self.assertEqual(result["status"], "error")
                self.assertIn("wasn't found", result["message"])

    def test_png_alpha_is_kept(self):
        im = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
        ImageDraw.Draw(im).ellipse((20, 20, 80, 80), fill=(200, 0, 0, 255))
        buf = io.BytesIO()
        im.save(buf, "PNG")
        cutout = store_thread_image(self.thread, img_bytes=buf.getvalue(), content_type="image/png")
        result = self._crop(cutout, x=0, y=0, width=60, height=60)
        self.assertEqual(result["status"], "ok")
        out = _open(Asset.objects.get(id=_token_id(result["token"])))
        self.assertEqual(out.mode, "RGBA")
        self.assertEqual(out.getpixel((0, 0))[3], 0)
        self.assertEqual(out.getpixel((50, 50))[3], 255)

    def test_jpeg_stays_jpeg(self):
        buf = io.BytesIO()
        Image.open(io.BytesIO(_quadrants_png())).save(buf, "JPEG", quality=95)
        jpeg = store_thread_image(self.thread, img_bytes=buf.getvalue(), content_type="image/jpeg")
        result = self._crop(jpeg, x=0, y=0, width=200, height=100)
        self.assertEqual(result["status"], "ok")
        new = Asset.objects.get(id=_token_id(result["token"]))
        self.assertEqual(new.content_type, "image/jpeg")
        out = _open(new)
        self.assertEqual(out.format, "JPEG")
        self.assertTrue(_near(out.getpixel((100, 50)), RED))

    def test_exif_rotation_is_applied_before_cropping(self):
        # Stored 400 x 200 with orientation 6 (rotate 90° clockwise to display),
        # so it displays as 200 x 400 and the stored top-left (red) shows top-right.
        raw = Image.open(io.BytesIO(_quadrants_png())).convert("RGB")
        exif = Image.Exif()
        exif[0x0112] = 6
        buf = io.BytesIO()
        raw.save(buf, "JPEG", quality=95, exif=exif)
        rotated = store_thread_image(self.thread, img_bytes=buf.getvalue(), content_type="image/jpeg")
        result = self._crop(rotated, x=100, y=0, width=100, height=200)
        self.assertEqual(result["status"], "ok")
        out = _open(Asset.objects.get(id=_token_id(result["token"])))
        self.assertEqual(out.size, (100, 200))
        self.assertTrue(_near(out.getpixel((50, 100)), RED))
        # A box that only fits the stored (unrotated) size is refused.
        self.assertEqual(self._crop(rotated, x=0, y=0, width=400, height=200)["status"], "error")

    def test_same_crop_twice_gives_the_same_token(self):
        first = self._crop()
        second = self._crop()
        self.assertEqual(first["token"], second["token"])

    def test_needs_no_image_model(self):
        no_model = SimpleNamespace(image_model="", allowed_image_models=[])
        with patch("core.preferences.get_preferences", return_value=no_model):
            result = self._crop()
        self.assertEqual(result["status"], "ok")

    def test_tool_metadata(self):
        tool = ChatCropImageTool()
        self.assertEqual(tool.name, "chat_crop_image")
        self.assertEqual(tool.audience, "main")
        self.assertEqual(tool.section, "skills")
        self.assertTrue(tool.start_label and tool.end_label)


def _mask_png(size=(600, 600)) -> bytes:
    im = Image.new("L", size, 0)
    ImageDraw.Draw(im).rectangle((100, 100, 300, 300), fill=255)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()
