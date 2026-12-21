"""Marked-area image edits: mask storage + upload, the ``image_edit`` message
payload and its history marker, the tool's ``mask`` argument, and upscaling.

The image service is faked; no Gemini SDK or network is touched.
"""

from __future__ import annotations

import io
import json
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

from channels.db import database_sync_to_async
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, TransactionTestCase, override_settings
from django.urls import reverse
from PIL import Image, ImageDraw

from chat.assets import ImageMaskError, image_token, store_thread_image, store_thread_mask
from chat.consumers import ChatConsumer
from chat.image_tools import ChatGenerateImageTool, ChatUpscaleImageTool
from chat.models import Asset, ChatMessage, ChatThread
from chat.services import image_edit_marker
from llm.service.image_generation_service import ImageCapacityError, ImageGenerationResult
from llm.types.context import RunContext

User = get_user_model()

NB3 = "gemini/gemini-nano-banana-3"
LITE = "gemini/gemini-3.1-flash-lite-image"


def _prefs(model_id=NB3):
    return SimpleNamespace(image_model=model_id, allowed_image_models=[model_id])


def _patch_prefs(model_id=NB3):
    return patch("core.preferences.get_preferences", return_value=_prefs(model_id))


def _png(size=(600, 600), color=(40, 120, 60), mode="RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, "PNG")
    return buf.getvalue()


def _mask_png(size=(600, 600), box=(100, 100, 300, 300), fmt="PNG", fill=255) -> bytes:
    im = Image.new("L", size, 0)
    if box:
        ImageDraw.Draw(im).rectangle(box, fill=fill)
    buf = io.BytesIO()
    im.save(buf, fmt)
    return buf.getvalue()


class _Base(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(email="mask@test.com", password="pass")
        self.thread = ChatThread.objects.create(created_by=self.user)
        self.image = store_thread_image(
            self.thread, img_bytes=_png(), content_type="image/png", created_by=self.user
        )


class StoreThreadMaskTests(_Base):
    def test_stores_binary_mask(self):
        # A soft-edged grey value above the midpoint counts as "edit".
        mask = store_thread_mask(self.thread, self.image, _mask_png(fill=200), created_by=self.user)
        self.assertEqual(mask.role, Asset.ROLE_MASK)
        self.assertEqual(mask.thread_id, self.thread.id)
        self.assertEqual((mask.width, mask.height), (600, 600))
        self.assertEqual(mask.content_type, "image/png")
        with mask.blob.open("rb") as fh, Image.open(fh) as im:
            self.assertEqual(im.format, "PNG")
            self.assertEqual(sorted(set(im.convert("L").tobytes())), [0, 255])

    def test_transparent_pixels_are_kept_area(self):
        # A painter that exports strokes on a transparent canvas: alpha 0 = keep.
        im = Image.new("RGBA", (600, 600), (255, 255, 255, 0))
        ImageDraw.Draw(im).rectangle((10, 10, 50, 50), fill=(255, 255, 255, 255))
        buf = io.BytesIO()
        im.save(buf, "PNG")
        mask = store_thread_mask(self.thread, self.image, buf.getvalue())
        with mask.blob.open("rb") as fh, Image.open(fh) as stored:
            px = stored.convert("L")
            self.assertEqual(px.getpixel((30, 30)), 255)
            self.assertEqual(px.getpixel((300, 300)), 0)

    def test_same_mask_is_reused(self):
        first = store_thread_mask(self.thread, self.image, _mask_png())
        second = store_thread_mask(self.thread, self.image, _mask_png())
        self.assertEqual(first.id, second.id)

    def test_rejections(self):
        cases = {
            "size": _mask_png(size=(300, 300), box=(10, 10, 50, 50)),
            "PNG": _mask_png(fmt="JPEG"),
            "Nothing is marked": _mask_png(box=None),
            "could not be read": b"not an image",
        }
        for expected, data in cases.items():
            with self.subTest(expected=expected):
                with self.assertRaises(ImageMaskError) as cm:
                    store_thread_mask(self.thread, self.image, data)
                self.assertIn(expected, str(cm.exception))
        self.assertFalse(Asset.objects.filter(role=Asset.ROLE_MASK).exists())

    def test_base_size_limits(self):
        small = store_thread_image(
            self.thread, img_bytes=_png(size=(300, 300)), content_type="image/png"
        )
        with self.assertRaises(ImageMaskError) as cm:
            store_thread_mask(self.thread, small, _mask_png(size=(300, 300), box=(1, 1, 9, 9)))
        self.assertIn("too small", str(cm.exception))
        big = store_thread_image(
            self.thread, img_bytes=_png(size=(4096, 4096)), content_type="image/png"
        )
        with self.assertRaises(ImageMaskError) as cm:
            store_thread_mask(self.thread, big, _mask_png(size=(4096, 4096)))
        self.assertIn("2K", str(cm.exception))


class UploadImageMaskViewTests(_Base):
    def setUp(self):
        super().setUp()
        self.client.force_login(self.user)
        self.url = reverse("chat_upload_image_mask", args=[self.thread.id])

    def _post(self, asset_id=None, data=None, url=None):
        payload = {"asset_id": str(asset_id or self.image.id)}
        if data is not None:
            payload["mask"] = SimpleUploadedFile("mask.png", data, content_type="image/png")
        return self.client.post(url or self.url, payload)

    def test_upload_ok(self):
        with _patch_prefs():
            resp = self._post(data=_mask_png())
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["asset_id"], str(self.image.id))
        mask = Asset.objects.get(id=body["mask_id"])
        self.assertEqual(mask.role, Asset.ROLE_MASK)
        self.assertEqual(mask.thread_id, self.thread.id)
        self.assertEqual(mask.created_by_id, self.user.id)

    def test_model_without_mask_support(self):
        with _patch_prefs(LITE):
            resp = self._post(data=_mask_png())
        self.assertEqual(resp.status_code, 400)
        self.assertFalse(Asset.objects.filter(role=Asset.ROLE_MASK).exists())

    def test_bad_mask_returns_its_reason(self):
        with _patch_prefs():
            resp = self._post(data=_mask_png(box=None))
            missing = self._post()
        self.assertEqual(resp.status_code, 400)
        self.assertIn("Nothing is marked", resp.json()["error"])
        self.assertEqual(missing.status_code, 400)

    def test_other_users_image_and_thread(self):
        other = User.objects.create_user(email="mask-other@test.com", password="pass")
        other_thread = ChatThread.objects.create(created_by=other)
        theirs = store_thread_image(other_thread, img_bytes=_png(), content_type="image/png")
        with _patch_prefs():
            image_resp = self._post(asset_id=theirs.id, data=_mask_png())
            thread_resp = self._post(
                data=_mask_png(), url=reverse("chat_upload_image_mask", args=[other_thread.id])
            )
            junk = self.client.post(self.url, {"asset_id": "nope"})
        self.assertEqual(image_resp.status_code, 404)
        self.assertEqual(thread_resp.status_code, 404)
        self.assertEqual(junk.status_code, 404)

    def test_a_mask_is_not_an_editable_image(self):
        mask = store_thread_mask(self.thread, self.image, _mask_png())
        with _patch_prefs():
            resp = self._post(asset_id=mask.id, data=_mask_png())
        self.assertEqual(resp.status_code, 404)

    def test_login_required(self):
        self.client.logout()
        self.assertEqual(self._post(data=_mask_png()).status_code, 302)


class _FakeService:
    def __init__(self):
        self.calls = []
        self.upscales = []

    def generate(self, prompt, model_id, context=None, input_images=None, **kwargs):
        self.calls.append({"prompt": prompt, "input_images": list(input_images or []), **kwargs})
        roles = [i.role for i in input_images or []]
        return ImageGenerationResult(
            img_bytes=_png(color=(1, 2, 3)), media_type="image/png", model=model_id,
            width=600, height=600, cost_usd=Decimal("0.045"),
            is_edit=bool(input_images), masked="mask" in roles,
        )

    def upscale(self, image, model_id, context=None, *, image_size):
        self.upscales.append({"image": image, "image_size": image_size})
        return ImageGenerationResult(
            img_bytes=_png(size=(1200, 1200)), media_type="image/png", model=model_id,
            width=1200, height=1200, cost_usd=Decimal("0.06"), is_edit=False, task="upscale",
        )


def _patch_service(fake):
    return patch(
        "llm.service.image_generation_service.get_image_generation_service", return_value=fake
    )


class _ToolBase(_Base):
    tool_class = ChatGenerateImageTool

    def setUp(self):
        super().setUp()
        self.ctx = RunContext.create(user_id=self.user.pk, conversation_id=str(self.thread.id))
        self.fake = _FakeService()

    def _invoke(self, args, model_id=NB3):
        tool = self.tool_class()
        tool.set_context(self.ctx)
        with _patch_prefs(model_id), _patch_service(self.fake):
            return json.loads(tool.invoke(args))


class MaskedEditToolTests(_ToolBase):
    def setUp(self):
        super().setUp()
        self.mask = store_thread_mask(self.thread, self.image, _mask_png())
        self.args = {
            "prompt": "a ladybug",
            "input_images": [image_token(self.image.id, "")],
            "mask": str(self.mask.id),
        }

    def test_masked_edit_sends_base_and_mask(self):
        result = self._invoke({**self.args, "aspect_ratio": "16:9"})
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["masked"])
        call = self.fake.calls[0]
        self.assertEqual([i.role for i in call["input_images"]], ["base", "mask"])
        self.assertEqual(call["input_images"][1].mime_type, "image/png")
        # The base image decides the shape.
        self.assertIsNone(call["aspect_ratio"])
        self.assertIsNone(call["image_size"])
        self.assertEqual(
            ChatGenerateImageTool().end_label_for_result(result), "Edited image area"
        )

    def test_large_base_keeps_its_resolution(self):
        big = store_thread_image(
            self.thread, img_bytes=_png(size=(2048, 2048)), content_type="image/png"
        )
        mask = store_thread_mask(self.thread, big, _mask_png(size=(2048, 2048)))
        result = self._invoke({
            "prompt": "x", "input_images": [image_token(big.id, "")], "mask": str(mask.id),
        })
        self.assertEqual(result["status"], "ok")
        self.assertEqual(self.fake.calls[0]["image_size"], "2K")

    def test_errors(self):
        other_image = store_thread_image(
            self.thread, img_bytes=_png(size=(800, 600)), content_type="image/png"
        )
        other_user = User.objects.create_user(email="mask-o2@test.com", password="pass")
        other_thread = ChatThread.objects.create(created_by=self.user)
        other_base = store_thread_image(other_thread, img_bytes=_png(), content_type="image/png")
        foreign_mask = store_thread_mask(other_thread, other_base, _mask_png())
        self.assertIsNotNone(other_user)
        cases = [
            ({"input_images": []}, "exactly one image"),
            ({"input_images": self.args["input_images"] * 2}, "exactly one image"),
            ({"mask": "00000000-0000-0000-0000-000000000000"}, "mask id"),
            ({"mask": str(self.image.id)}, "mask id"),  # an image is not a mask
            ({"mask": str(foreign_mask.id)}, "mask id"),  # another thread's mask
            ({"input_images": [image_token(other_image.id, "")]}, "different image"),
            ({"size": "4K"}, "2K"),
        ]
        for extra, expected in cases:
            with self.subTest(**{k: str(v)[:40] for k, v in extra.items()}):
                result = self._invoke({**self.args, **extra})
                self.assertEqual(result["status"], "error")
                self.assertIn(expected, result["message"])
        self.assertEqual(self.fake.calls, [])

    def test_model_without_mask_support(self):
        result = self._invoke(self.args, model_id=LITE)
        self.assertEqual(result["status"], "error")
        self.assertIn("Omit 'mask'", result["message"])
        self.assertEqual(self.fake.calls, [])

    def test_a_mask_is_never_a_plain_input_image(self):
        result = self._invoke({
            "prompt": "x", "input_images": [image_token(self.mask.id, "")],
        })
        self.assertEqual(result["status"], "ok")
        self.assertEqual(self.fake.calls[0]["input_images"], [])


class UpscaleToolTests(_ToolBase):
    tool_class = ChatUpscaleImageTool

    def test_upscale_stores_a_new_image(self):
        result = self._invoke({"image": image_token(self.image.id, ""), "size": "4k"})
        self.assertEqual(result["status"], "ok")
        self.assertEqual(self.fake.upscales[0]["image_size"], "4K")
        self.assertEqual(self.fake.upscales[0]["image"].role, "reference")
        new_id = result["token"].split(":")[1].split("|")[0]
        self.assertNotEqual(new_id, str(self.image.id))
        asset = Asset.objects.get(id=new_id)
        self.assertEqual(asset.thread_id, self.thread.id)
        self.assertEqual(asset.role, Asset.ROLE_EMBEDDED)
        # The upscale gets a thumbnail on its timeline row.
        self.assertEqual(ChatUpscaleImageTool().result_image_ids(result), [str(asset.id)])

    def test_default_size_is_2k(self):
        self._invoke({"image": image_token(self.image.id, "")})
        self.assertEqual(self.fake.upscales[0]["image_size"], "2K")

    def test_errors(self):
        other = User.objects.create_user(email="up-other@test.com", password="pass")
        theirs = store_thread_image(
            ChatThread.objects.create(created_by=other), img_bytes=_png(), content_type="image/png"
        )
        mine = image_token(self.image.id, "")
        cases = [
            ({"image": mine, "size": "1K"}, NB3, "2K, 4K"),
            ({"image": mine, "size": "8K"}, NB3, "2K, 4K"),
            ({"image": image_token(theirs.id, "")}, NB3, "wasn't found"),
            ({"image": "no token here"}, NB3, "wasn't found"),
            ({"image": mine}, LITE, "can't upscale"),
        ]
        for args, model_id, expected in cases:
            with self.subTest(args=str(args)[:60], model=model_id):
                result = self._invoke(args, model_id=model_id)
                self.assertEqual(result["status"], "error")
                self.assertIn(expected, result["message"])
        self.assertEqual(self.fake.upscales, [])

    def test_provider_at_capacity(self):
        before = Asset.objects.filter(thread=self.thread).count()
        with patch.object(
            self.fake, "upscale", side_effect=ImageCapacityError("at capacity (429)")
        ):
            result = self._invoke({"image": image_token(self.image.id, "")})
        self.assertEqual(result["status"], "error")
        self.assertTrue(result["retryable"])
        self.assertIn("Do not call again immediately", result["message"])
        self.assertEqual(Asset.objects.filter(thread=self.thread).count(), before)

    def test_size_cap(self):
        with override_settings(IMAGE_MAX_SIZE="2K"):
            result = self._invoke({"image": image_token(self.image.id, ""), "size": "4K"})
        self.assertEqual(result["status"], "error")
        self.assertEqual(self.fake.upscales, [])

    def test_tool_metadata(self):
        tool = ChatUpscaleImageTool()
        self.assertEqual(tool.audience, "main")
        self.assertEqual(tool.section, "skills")
        self.assertTrue(tool.start_label and tool.end_label)


class ImageEditMessageTests(TransactionTestCase):
    """The ``image_edit`` payload: validated on receipt, shown to the model as a
    marker after the user's text on every turn."""

    def setUp(self):
        self.user = User.objects.create_user(email="edit-msg@test.com", password="pass")
        self.thread = ChatThread.objects.create(created_by=self.user)
        self.image = store_thread_image(self.thread, img_bytes=_png(), content_type="image/png")
        self.mask = store_thread_mask(self.thread, self.image, _mask_png())
        self.consumer = ChatConsumer()
        self.consumer.scope = {"user": self.user}
        self.consumer.user = self.user

    async def test_valid_pair_is_kept(self):
        got = await self.consumer._resolve_image_edit(
            {"image": str(self.image.id), "mask": str(self.mask.id), "extra": "x"}, self.thread
        )
        self.assertEqual(got, {"image": str(self.image.id), "mask": str(self.mask.id)})

    async def test_invalid_pairs_are_dropped(self):
        other = await database_sync_to_async(User.objects.create_user)(
            email="edit-other@test.com", password="pass"
        )
        other_thread = await database_sync_to_async(ChatThread.objects.create)(created_by=other)
        theirs = await database_sync_to_async(store_thread_image)(
            other_thread, img_bytes=_png(), content_type="image/png"
        )
        their_mask = await database_sync_to_async(store_thread_mask)(
            other_thread, theirs, _mask_png()
        )
        image, mask = str(self.image.id), str(self.mask.id)
        cases = [
            None,
            "nope",
            {"image": image},
            {"image": "junk", "mask": mask},
            {"image": image, "mask": image},  # an image is not a mask
            {"image": mask, "mask": mask},  # a mask is not an image
            {"image": image, "mask": str(their_mask.id)},  # another thread's mask
            {"image": str(theirs.id), "mask": mask},  # someone else's image
        ]
        for raw in cases:
            with self.subTest(raw=str(raw)[:60]):
                self.assertIsNone(await self.consumer._resolve_image_edit(raw, self.thread))

    async def test_history_carries_the_marker(self):
        edit = {"image": str(self.image.id), "mask": str(self.mask.id)}
        await database_sync_to_async(ChatMessage.objects.create)(
            thread=self.thread, role="user", content="make this a sun",
            metadata={"image_edit": edit},
        )
        await database_sync_to_async(ChatMessage.objects.create)(
            thread=self.thread, role="assistant", content="Done.",
        )
        await database_sync_to_async(ChatMessage.objects.create)(
            thread=self.thread, role="user", content="thanks",
        )
        messages = (await self.consumer._load_history(self.thread))["messages"]
        users = [m["content"] for m in messages if m["role"] == "user"]
        marker = image_edit_marker(edit["image"], edit["mask"])
        self.assertEqual(users[0], f"make this a sun\n\n{marker}")
        self.assertIn(f"[[image:{self.image.id}|]]", marker)
        self.assertIn(str(self.mask.id), marker)
        self.assertEqual(users[1], "thanks")
        # The stored text stays what the user typed.
        stored = await database_sync_to_async(
            lambda: ChatMessage.objects.filter(thread=self.thread, role="user").first().content
        )()
        self.assertEqual(stored, "make this a sun")



class MaskPainterPageTests(TestCase):
    """The chat page loads the painter and tells it whether the image model
    takes a mask; a message sent with a marked area shows a badge on reload."""

    def setUp(self):
        self.user = User.objects.create_user(email="painter@test.com", password="pass")
        self.client.force_login(self.user)

    @override_settings(IMAGE_ALLOWED_MODELS=[], IMAGE_DEFAULT_MODEL="")
    def test_painter_is_loaded_and_off_without_a_mask_model(self):
        response = self.client.get(reverse("chat_home"))
        self.assertContains(response, "js/image-mask-painter.js")
        self.assertContains(response, "enabled: false,")

    @override_settings(IMAGE_ALLOWED_MODELS=[NB3], IMAGE_DEFAULT_MODEL=NB3)
    def test_painter_is_on_with_a_mask_model(self):
        response = self.client.get(reverse("chat_home"))
        self.assertContains(response, "enabled: true,")

    @override_settings(IMAGE_ALLOWED_MODELS=[LITE], IMAGE_DEFAULT_MODEL=LITE)
    def test_painter_is_off_for_a_model_without_masks(self):
        response = self.client.get(reverse("chat_home"))
        self.assertContains(response, "enabled: false,")

    def test_sent_message_shows_the_marked_area_badge(self):
        thread = ChatThread.objects.create(created_by=self.user)
        ChatMessage.objects.create(thread=thread, role="user", content="plain message")
        url = reverse("chat_home") + f"?thread={thread.id}"
        self.assertNotContains(self.client.get(url), "Marked area of an image</span></div>")
        ChatMessage.objects.create(
            thread=thread, role="user", content="make it a sun",
            metadata={"image_edit": {"image": "a", "mask": "b"}},
        )
        self.assertContains(self.client.get(url), "Marked area of an image</span></div>", count=1)

    def test_painter_script_exports_a_black_and_white_png(self):
        from pathlib import Path

        from django.conf import settings

        script = (Path(settings.BASE_DIR) / "static" / "js" / "image-mask-painter.js").read_text(
            encoding="utf-8"
        )
        self.assertIn('toBlob(resolve, "image/png")', script)
        self.assertIn('ctx.fillStyle = "#000"', script)
        self.assertIn('paint(ctx, "#fff")', script)
        self.assertIn("/image-mask/", script)
        # The mask must match the image's own pixel size, not its on-screen size.
        self.assertIn("ui.canvas.width = img.naturalWidth", script)
