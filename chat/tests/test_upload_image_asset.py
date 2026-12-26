"""An uploaded image gets its own Asset, so it can be edited, edited by marked
area and upscaled like a generated one: the asset at upload / re-attach / branch,
its token in the history marker and the attachment tool's result, and the image
tools and mask endpoint accepting it.

The image service is faked; no Gemini SDK or network is touched.
"""

from __future__ import annotations

import io
import json
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse
from PIL import Image, ImageDraw

from chat.assets import attachment_image_asset_ids, store_attachment_image
from chat.attachment_tools import AttachmentViewTool
from chat.image_tools import ChatGenerateImageTool, ChatUpscaleImageTool
from chat.models import Asset, ChatAttachment, ChatMessage, ChatThread
from chat.services import attachment_marker, list_thread_attachments
from llm.service.image_generation_service import ImageGenerationResult
from llm.types.context import RunContext

User = get_user_model()

NB3 = "gemini/gemini-nano-banana-3"

_IN_MEMORY_STORAGE = override_settings(
    STORAGES={
        "default": {"BACKEND": "django.core.files.storage.InMemoryStorage"},
        "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
    },
)


def _png(size=(600, 600), color=(40, 120, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def _mask_png(size=(600, 600), box=(100, 100, 300, 300)) -> bytes:
    im = Image.new("L", size, 0)
    ImageDraw.Draw(im).rectangle(box, fill=255)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _patch_prefs(model_id=NB3):
    prefs = SimpleNamespace(image_model=model_id, allowed_image_models=[model_id])
    return patch("core.preferences.get_preferences", return_value=prefs)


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


@_IN_MEMORY_STORAGE
class _Base(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(email="upimg@test.com", password="pass")
        self.user.email_verified = True
        self.user.save(update_fields=["email_verified"])
        self.client.force_login(self.user)
        self.thread = ChatThread.objects.create(created_by=self.user)

    def _upload(self, name="photo.png", data=None, content_type="image/png", thread=None):
        url = reverse("chat_upload_attachments", args=[(thread or self.thread).id])
        f = SimpleUploadedFile(name, _png() if data is None else data, content_type=content_type)
        resp = self.client.post(url, {"files": f})
        self.assertEqual(resp.status_code, 200, resp.content)
        return resp.json()["attachments"][0]

    def _asset_of(self, attachment_id):
        return Asset.objects.get(attachment_id=attachment_id, role=Asset.ROLE_EMBEDDED)


class UploadCreatesAssetTests(_Base):
    def test_image_upload_gets_one_asset_with_the_stored_bytes(self):
        entry = self._upload()
        att = ChatAttachment.objects.get(id=entry["id"])
        asset = self._asset_of(att.id)
        self.assertEqual(entry["image_asset_id"], str(asset.id))
        self.assertEqual(asset.kind, Asset.KIND_IMAGE)
        self.assertEqual(asset.content_type, att.content_type)
        self.assertEqual((asset.width, asset.height), (600, 600))
        self.assertEqual(asset.alt_text, att.original_filename)
        self.assertEqual(asset.created_by_id, self.user.id)
        with att.file.open("rb") as a, asset.blob.open("rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_iphone_mpo_photo_is_downscaled_and_gets_an_asset(self):
        """An iPhone HDR photo is an MPO (JPEG + gain map); it was stored raw
        with no asset, so the assistant had no token to edit it with."""
        buf = io.BytesIO()
        Image.new("RGB", (3000, 2000), (90, 60, 30)).save(
            buf, "MPO", save_all=True, append_images=[Image.new("RGB", (750, 500))]
        )
        entry = self._upload("IMG_6512.jpeg", buf.getvalue(), "image/jpeg")
        self.assertTrue(entry["image_asset_id"])
        att = ChatAttachment.objects.get(id=entry["id"])
        self.assertEqual(att.content_type, "image/jpeg")
        self.assertLess(att.size_bytes, len(buf.getvalue()))
        [(n, listed)] = list_thread_attachments(self.thread.id)
        self.assertIn(f"[[image:{entry['image_asset_id']}|]]", attachment_marker(n, listed))

    def test_undecodable_image_gets_no_asset(self):
        entry = self._upload(data=b"not an image at all")
        self.assertIsNone(entry["image_asset_id"])
        self.assertFalse(Asset.objects.filter(attachment_id=entry["id"]).exists())

    def test_other_files_get_no_asset(self):
        with patch("chat.attachment_processing.dispatch_after_commit"):
            entry = self._upload("a.pdf", b"%PDF-1.4 test", "application/pdf")
        self.assertIsNone(entry["image_asset_id"])
        self.assertFalse(Asset.objects.filter(attachment_id=entry["id"]).exists())

    def test_asset_failure_does_not_fail_the_upload(self):
        with patch("chat.assets.store_attachment_image", side_effect=RuntimeError("storage down")):
            entry = self._upload()
        self.assertIsNone(entry["image_asset_id"])
        self.assertTrue(ChatAttachment.objects.filter(id=entry["id"]).exists())

    def test_reattach_gives_the_copy_its_own_asset(self):
        entry = self._upload()
        url = reverse("chat_reattach_attachment", args=[self.thread.id, entry["id"]])
        resp = self.client.post(url)
        self.assertEqual(resp.status_code, 200, resp.content)
        body = resp.json()
        self.assertNotEqual(body["id"], entry["id"])
        self.assertTrue(body["image_asset_id"])
        self.assertNotEqual(body["image_asset_id"], entry["image_asset_id"])
        self.assertEqual(str(self._asset_of(body["id"]).id), body["image_asset_id"])

    def test_reattach_gives_an_old_upload_an_asset(self):
        # An image uploaded before assets existed: the fresh copy gets one.
        old = ChatAttachment.objects.create(
            thread=self.thread, uploaded_by=self.user,
            file=SimpleUploadedFile("old.png", _png()), original_filename="old.png",
            content_type="image/png", size_bytes=10,
        )
        url = reverse("chat_reattach_attachment", args=[self.thread.id, old.id])
        body = self.client.post(url).json()
        self.assertTrue(body["image_asset_id"])
        self.assertFalse(Asset.objects.filter(attachment=old).exists())

    def test_branch_gives_the_copy_its_own_asset(self):
        entry = self._upload()
        msg = ChatMessage.objects.create(
            thread=self.thread, role="user", content="look",
            metadata={"attachment_ids": [entry["id"]]},
        )
        ChatAttachment.objects.filter(id=entry["id"]).update(message=msg)
        reply = ChatMessage.objects.create(thread=self.thread, role="assistant", content="ok")
        resp = self.client.post(
            reverse("thread_branch", args=[self.thread.id]),
            data=json.dumps({"message_id": str(reply.id)}), content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200, resp.content)
        copy = ChatAttachment.objects.get(thread_id=resp.json()["thread_id"])
        asset = self._asset_of(copy.id)
        self.assertNotEqual(str(asset.id), entry["image_asset_id"])
        # The branch's marker names the branch's own asset.
        [(n, listed)] = list_thread_attachments(copy.thread_id)
        self.assertIn(str(asset.id), attachment_marker(n, listed))


class MarkerTests(_Base):
    def test_marker_carries_the_image_token(self):
        entry = self._upload()
        [(n, att)] = list_thread_attachments(self.thread.id)
        self.assertEqual(
            attachment_marker(n, att),
            f"[Attached: #1 photo.png (image, [[image:{entry['image_asset_id']}|]])]",
        )
        self.assertEqual(
            attachment_marker(n, att, still_processing=True),
            f"[Attached: #1 photo.png (image, [[image:{entry['image_asset_id']}|]]; still processing)]",
        )

    def test_upload_without_an_asset_keeps_the_old_marker(self):
        # Older uploads (no asset) must keep their exact marker: an earlier
        # message in the history never changes.
        ChatAttachment.objects.create(
            thread=self.thread, uploaded_by=self.user,
            file=SimpleUploadedFile("old.png", _png()), original_filename="old.png",
            content_type="image/png", size_bytes=10,
        )
        [(n, att)] = list_thread_attachments(self.thread.id)
        self.assertIsNone(att.image_asset_id)
        self.assertEqual(attachment_marker(n, att), "[Attached: #1 old.png (image)]")

    def test_pictures_inside_a_document_are_not_the_uploads_asset(self):
        pdf = ChatAttachment.objects.create(
            thread=self.thread, uploaded_by=self.user,
            file=SimpleUploadedFile("a.pdf", b"%PDF"), original_filename="a.pdf",
            content_type="application/pdf", size_bytes=4,
        )
        store_attachment_image(pdf, img_bytes=_png(), content_type="image/png")
        self.assertEqual(attachment_image_asset_ids([pdf.id]), {})
        [(n, att)] = list_thread_attachments(self.thread.id)
        self.assertEqual(attachment_marker(n, att), "[Attached: #1 a.pdf (PDF)]")

    def test_attachment_view_returns_the_token(self):
        entry = self._upload()
        msg = ChatMessage.objects.create(thread=self.thread, role="user", content="see")
        ChatAttachment.objects.filter(id=entry["id"]).update(message=msg)
        ctx = RunContext.create(user_id=self.user.pk, conversation_id=str(self.thread.id))
        ctx.model_id = "anthropic/claude-haiku-5-5"
        tool = AttachmentViewTool()
        tool.set_context(ctx)
        result = json.loads(tool.invoke({"attachment_number": 1}))
        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(result["image"], f"[[image:{entry['image_asset_id']}|]]")


class ImageToolsTakeUploadsTests(_Base):
    def setUp(self):
        super().setUp()
        self.entry = self._upload()
        self.token = f"[[image:{self.entry['image_asset_id']}|]]"
        self.ctx = RunContext.create(user_id=self.user.pk, conversation_id=str(self.thread.id))
        self.fake = _FakeService()

    def _invoke(self, tool_class, args):
        tool = tool_class()
        tool.set_context(self.ctx)
        with _patch_prefs(), patch(
            "llm.service.image_generation_service.get_image_generation_service",
            return_value=self.fake,
        ):
            return json.loads(tool.invoke(args))

    def _mask(self, asset_id=None):
        url = reverse("chat_upload_image_mask", args=[self.thread.id])
        with _patch_prefs():
            return self.client.post(url, {
                "asset_id": asset_id or self.entry["image_asset_id"],
                "mask": SimpleUploadedFile("mask.png", _mask_png(), content_type="image/png"),
            })

    def test_whole_image_edit(self):
        result = self._invoke(
            ChatGenerateImageTool, {"prompt": "make it night", "input_images": [self.token]}
        )
        self.assertEqual(result["status"], "ok", result)
        [image] = self.fake.calls[0]["input_images"]
        with ChatAttachment.objects.get(id=self.entry["id"]).file.open("rb") as fh:
            self.assertEqual(image.data, fh.read())

    def test_marked_area_edit(self):
        resp = self._mask()
        self.assertEqual(resp.status_code, 200, resp.content)
        result = self._invoke(ChatGenerateImageTool, {
            "prompt": "a ladybug", "input_images": [self.token], "mask": resp.json()["mask_id"],
        })
        self.assertEqual(result["status"], "ok", result)
        self.assertTrue(result["masked"])
        self.assertEqual([i.role for i in self.fake.calls[0]["input_images"]], ["base", "mask"])

    def test_upscale(self):
        result = self._invoke(ChatUpscaleImageTool, {"image": self.token})
        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(len(self.fake.upscales), 1)

    def test_another_users_upload_is_rejected(self):
        other = User.objects.create_user(email="other-upimg@test.com", password="pass")
        other_thread = ChatThread.objects.create(created_by=other)
        theirs = ChatAttachment.objects.create(
            thread=other_thread, uploaded_by=other,
            file=SimpleUploadedFile("t.png", _png()), original_filename="t.png",
            content_type="image/png", size_bytes=10,
        )
        asset = store_attachment_image(theirs, img_bytes=_png(), content_type="image/png")
        self.assertEqual(self._mask(asset_id=str(asset.id)).status_code, 404)
        # The image tool skips a reference the user can't access: their bytes
        # never reach the model.
        self._invoke(
            ChatGenerateImageTool,
            {"prompt": "x", "input_images": [f"[[image:{asset.id}|]]"]},
        )
        self.assertEqual(self.fake.calls[0]["input_images"], [])
        result = self._invoke(ChatUpscaleImageTool, {"image": f"[[image:{asset.id}|]]"})
        self.assertEqual(result["status"], "error")
        self.assertEqual(self.fake.upscales, [])


# A thumbnail rendered by the server (the page script builds the same markup by
# concatenation, so this literal only matches real thumbnails).
_RENDERED_THUMB = '<img src="/chat/asset/'


class UploadThumbnailPageTests(_Base):
    """A sent message shows its uploaded images as thumbnails that open the
    lightbox; the composer gets the asset id back for an unsent upload."""

    def _send(self, entry, content="look"):
        msg = ChatMessage.objects.create(
            thread=self.thread, role="user", content=content,
            metadata={"attachment_ids": [entry["id"]]},
        )
        ChatAttachment.objects.filter(id=entry["id"]).update(message=msg)
        return msg

    def _page(self):
        return self.client.get(reverse("chat_home") + f"?thread={self.thread.id}")

    def test_sent_upload_shows_a_lightbox_thumbnail(self):
        entry = self._upload()
        self._send(entry)
        response = self._page()
        src = reverse("chat_image_asset", args=[entry["image_asset_id"]])
        self.assertContains(response, f'<img src="{src}"', count=1)
        self.assertContains(response, _RENDERED_THUMB, count=1)

    def test_pictures_inside_an_uploaded_document_are_not_shown(self):
        pdf = ChatAttachment.objects.create(
            thread=self.thread, uploaded_by=self.user,
            file=SimpleUploadedFile("a.pdf", b"%PDF"), original_filename="a.pdf",
            content_type="application/pdf", size_bytes=4,
        )
        store_attachment_image(pdf, img_bytes=_png(), content_type="image/png")
        self._send({"id": str(pdf.id)})
        self.assertNotContains(self._page(), _RENDERED_THUMB)

    def test_old_upload_without_an_asset_shows_only_its_pill(self):
        old = ChatAttachment.objects.create(
            thread=self.thread, uploaded_by=self.user,
            file=SimpleUploadedFile("old.png", _png()), original_filename="old.png",
            content_type="image/png", size_bytes=10,
        )
        self._send({"id": str(old.id)})
        response = self._page()
        self.assertContains(response, "old.png")
        self.assertNotContains(response, _RENDERED_THUMB)

    def test_unsent_upload_comes_back_with_its_asset_id(self):
        entry = self._upload()
        response = self._page()
        [pending] = response.context["pending_attachments"]
        self.assertEqual(pending["image_asset_id"], entry["image_asset_id"])

    def test_page_opens_thumbnails_in_the_lightbox(self):
        response = self.client.get(reverse("chat_home"))
        self.assertContains(response, "a.upload-thumb")
        self.assertContains(response, "function uploadThumbHtml")
