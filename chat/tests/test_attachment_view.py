"""chat_attachment_view: resolve a chat attachment by number and show it to the
model natively (images/PDFs) or as extracted text, stating which form it got."""

from __future__ import annotations

import io
import json
from unittest.mock import patch

from channels.db import database_sync_to_async
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, TransactionTestCase, override_settings

from django.core.files.base import ContentFile

from chat.attachment_tools import ATTACHMENT_VIEW_TEXT_CAP, AttachmentViewTool, _slides_text
from chat.consumers import ChatConsumer
from chat.models import Asset, ChatAttachment, ChatMessage, ChatThread
from chat.tests.test_image_view import _slide_jpeg
from chat.tools import AttachmentOpenToCanvasTool
from llm.types.context import RunContext

User = get_user_model()

_DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_PPTX_MIME = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
_DECK_TEXT = "## Slide 1\n\nIntro\n\n## Slide 2\n\nMarket\n\n## Slide 3\n\nTeam"

_IN_MEMORY_STORAGE = override_settings(
    STORAGES={
        "default": {"BACKEND": "django.core.files.storage.InMemoryStorage"},
        "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
    },
)


def _pdf_bytes(pages: int = 2) -> bytes:
    """A real (image-only) multi-page PDF generated with Pillow."""
    from PIL import Image

    imgs = [Image.new("RGB", (200, 260), (255, 255, 255)) for _ in range(pages)]
    buf = io.BytesIO()
    imgs[0].save(buf, format="PDF", save_all=True, append_images=imgs[1:])
    return buf.getvalue()


def _png_bytes() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


@_IN_MEMORY_STORAGE
class AttachmentViewToolTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(email="view@test.com", password="pass")
        self.thread = ChatThread.objects.create(created_by=self.user)
        self.msg = ChatMessage.objects.create(thread=self.thread, role="user", content="here")

    def _ctx(self, model_id=None):
        ctx = RunContext.create(user_id=self.user.pk, conversation_id=str(self.thread.id))
        ctx.model_id = model_id
        return ctx

    def _make(self, name, content_type, body=b"x", *, sent=True, extracted=""):
        return ChatAttachment.objects.create(
            thread=self.thread, uploaded_by=self.user,
            message=self.msg if sent else None,
            file=SimpleUploadedFile(name, body), original_filename=name,
            content_type=content_type, size_bytes=len(body),
            extracted_content=extracted,
        )

    def _view(self, args, ctx=None):
        ctx = ctx or self._ctx()
        tool = AttachmentViewTool()
        tool.set_context(ctx)
        return json.loads(tool.invoke(args)), ctx

    def _deck(self, n_renders, *, total=None, state=None, processing=None, body=b"PK deck",
              extracted=_DECK_TEXT, error=""):
        Render = ChatAttachment.PageRenderState
        att = ChatAttachment.objects.create(
            thread=self.thread, uploaded_by=self.user, message=self.msg,
            file=SimpleUploadedFile("deck.pptx", body), original_filename="deck.pptx",
            content_type=_PPTX_MIME, size_bytes=len(body),
            page_count=total if total is not None else n_renders,
            page_render_state=state or Render.READY,
            processing_state=processing or ChatAttachment.ProcessingState.READY,
            extracted_content=extracted, processing_error=error,
        )
        for n in range(1, n_renders + 1):
            asset = Asset(
                attachment=att, kind=Asset.KIND_IMAGE, role=Asset.ROLE_PAGE_RENDER,
                page_number=n, content_type="image/jpeg", description=f"Slide {n}",
            )
            asset.blob.save(f"{asset.id}.jpg", ContentFile(_slide_jpeg(n)), save=True)
        return att

    # --- metadata ---------------------------------------------------------

    def test_is_always_on_main_only(self):
        tool = AttachmentViewTool()
        self.assertEqual(tool.section, "chat")
        self.assertEqual(tool.audience, "main")
        self.assertIn("only visible to you during the reply", tool.description)

    # --- resolution / refusals ---------------------------------------------

    def test_missing_number_lists_available(self):
        self._make("notes.txt", "text/plain")
        result, _ = self._view({"attachment_number": 9})
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["available_attachments"], [{"number": 1, "filename": "notes.txt"}])

    def test_draft_attachment_refused(self):
        self._make("draft.txt", "text/plain", sent=False)
        result, _ = self._view({"attachment_number": 1})
        self.assertEqual(result["status"], "error")
        self.assertIn("draft", result["message"])

    def test_redacted_attachment_refused(self):
        self.msg.is_redacted = True
        self.msg.save(update_fields=["is_redacted"])
        self._make("x.txt", "text/plain")
        result, _ = self._view({"attachment_number": 1})
        self.assertEqual(result["status"], "error")
        self.assertIn("removed", result["message"])

    def test_numbering_matches_open_to_canvas(self):
        self._make("a.txt", "text/plain", b"AAA")
        self._make("b.txt", "text/plain", b"BBB")
        result, _ = self._view({"attachment_number": 2})
        self.assertEqual(result["filename"], "b.txt")
        tool = AttachmentOpenToCanvasTool()
        tool.set_context(self._ctx())
        canvas_result = json.loads(tool.invoke({"attachment_number": 2}))
        self.assertEqual(canvas_result["filename"], "b.txt")

    # --- images -------------------------------------------------------------

    def test_image_is_native(self):
        self._make("pic.png", "image/png", _png_bytes())
        result, ctx = self._view({"attachment_number": 1, "mode": "extracted"})
        self.assertEqual(result["representation"], "native")
        self.assertIn("always shown natively", result["note"])
        self.assertEqual(len(ctx.pending_native_assets), 1)
        self.assertEqual(ctx.pending_native_assets[0]["_pathway"], "attachment")

    def test_image_on_non_vision_model_is_error(self):
        self._make("pic.png", "image/png", _png_bytes())
        with patch("llm.display.supports_modality", return_value=False):
            result, ctx = self._view({"attachment_number": 1}, self._ctx(model_id="text-only"))
        self.assertEqual(result["status"], "error")
        self.assertIn("cannot view images", result["message"])
        self.assertEqual(ctx.pending_native_assets, [])

    @override_settings(NATIVE_ASSET_BUDGET_B64_BYTES=10)
    def test_image_over_budget_is_error(self):
        self._make("pic.png", "image/png", _png_bytes())
        result, _ = self._view({"attachment_number": 1})
        self.assertEqual(result["status"], "error")
        self.assertIn("budget", result["message"])

    # --- PDFs ---------------------------------------------------------------

    def test_pdf_native_with_page_count(self):
        att = self._make("deck.pdf", "application/pdf", _pdf_bytes(2), extracted="BODY")
        result, ctx = self._view({"attachment_number": 1})
        self.assertEqual(result["representation"], "native")
        self.assertEqual(result["total_pages"], 2)
        item = ctx.pending_native_assets[0]
        self.assertEqual(item["kind"], "pdf")
        self.assertEqual(item["pages"], 2)
        self.assertEqual(item["_pathway"], "attachment")
        att.refresh_from_db()
        self.assertEqual(att.page_count, 2)

    def test_pdf_page_selection_native(self):
        self._make("deck.pdf", "application/pdf", _pdf_bytes(3), extracted="BODY")
        result, ctx = self._view({"attachment_number": 1, "pages": "2-3"})
        self.assertEqual(result["representation"], "native")
        self.assertEqual(result["pages"], "2-3")
        self.assertEqual(ctx.pending_native_assets[0]["pages"], 2)

    @override_settings(NATIVE_REQUEST_MAX_PDF_PAGES=1)
    def test_pdf_over_page_cap_attaches_page_images(self):
        self._make("deck.pdf", "application/pdf", _pdf_bytes(2), extracted="BODY TEXT")
        result, ctx = self._view({"attachment_number": 1})
        self.assertEqual(result["representation"], "native_pages_as_images")
        self.assertEqual(result["pages_attached"], 2)
        self.assertIn("too many pages", result["reason"])
        self.assertIn("BODY TEXT", result["content"])
        self.assertTrue(all(i["kind"] == "image" for i in ctx.pending_native_assets))

    @override_settings(NATIVE_ASSET_BUDGET_B64_BYTES=10)
    def test_pdf_budget_floor_is_extracted_with_reason(self):
        self._make("deck.pdf", "application/pdf", _pdf_bytes(2), extracted="BODY TEXT")
        result, ctx = self._view({"attachment_number": 1})
        self.assertEqual(result["representation"], "extracted")
        self.assertIn("budget", result["reason"])
        self.assertEqual(result["content"], "BODY TEXT")
        self.assertEqual(ctx.pending_native_assets, [])

    def test_pdf_non_pdf_model_is_extracted_with_reason(self):
        self._make("deck.pdf", "application/pdf", _pdf_bytes(1), extracted="BODY")
        with patch("llm.display.supports_modality", return_value=False):
            result, ctx = self._view({"attachment_number": 1}, self._ctx(model_id="text-only"))
        self.assertEqual(result["representation"], "extracted")
        self.assertIn("cannot view PDFs", result["reason"])
        self.assertEqual(ctx.pending_native_assets, [])

    def test_pdf_extracted_mode_pages_are_page_scoped(self):
        self._make("deck.pdf", "application/pdf", _pdf_bytes(3), extracted="FULL")
        result, ctx = self._view({"attachment_number": 1, "mode": "extracted", "pages": "2"})
        self.assertEqual(result["representation"], "extracted")
        self.assertEqual(result["pages"], "2")
        self.assertIn("--- page 2 ---", result["content"])
        self.assertNotIn("--- page 1 ---", result["content"])
        self.assertEqual(ctx.pending_native_assets, [])

    # --- presentations ---------------------------------------------------------

    def test_pptx_default_attaches_the_first_slides(self):
        self._deck(10)
        result, ctx = self._view({"attachment_number": 1})
        self.assertEqual(result["representation"], "slides")
        self.assertEqual(result["slides"], [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(result["total_slides"], 10)
        self.assertNotIn("pages", result)
        self.assertIn("Slides 1–8 of 10 are attached below as images", result["note"])
        self.assertIn("Pass pages='9-10' to view more", result["note"])
        pending = ctx.pending_native_assets
        self.assertEqual(len(pending), 8)
        self.assertEqual(pending[0]["description"], "'deck.pptx' slide 1 of 10")
        self.assertTrue(all(p["asset_id"] == "" and p["_pathway"] == "attachment" for p in pending))
        self.assertEqual(
            AttachmentViewTool().end_label_for_result(result), "Viewed deck.pptx (slides 1–8 of 10)",
        )

    def test_pptx_pages_selects_slides(self):
        self._deck(10)
        result, ctx = self._view({"attachment_number": 1, "pages": "3-5"})
        self.assertEqual(result["representation"], "slides")
        self.assertEqual(result["slides"], [3, 4, 5])
        self.assertEqual(result["pages"], "3-5")
        self.assertEqual([p["description"] for p in ctx.pending_native_assets],
                         [f"'deck.pptx' slide {n} of 10" for n in (3, 4, 5)])
        self.assertEqual(
            AttachmentViewTool().end_label_for_result(result), "Viewed deck.pptx (slides 3–5 of 10)",
        )

    def test_pptx_single_slide_label(self):
        self._deck(4)
        result, _ = self._view({"attachment_number": 1, "pages": "4"})
        self.assertEqual(result["slides"], [4])
        self.assertIn("Slide 4 of 4 is attached", result["note"])
        self.assertEqual(AttachmentViewTool().end_label_for_result(result), "Viewed deck.pptx (slide 4 of 4)")

    @override_settings(DOCUMENT_RENDER_VIEW_MAX_SLIDES=3)
    def test_pptx_per_call_cap(self):
        self._deck(10)
        result, ctx = self._view({"attachment_number": 1, "pages": "1-10"})
        self.assertEqual(result["slides"], [1, 2, 3])
        self.assertEqual(len(ctx.pending_native_assets), 3)
        self.assertIn("At most 3 slides are shown per call", result["note"])
        self.assertIn("Pass pages='4-10'", result["note"])

    def test_pptx_missing_render_is_reported(self):
        att = self._deck(5, state=ChatAttachment.PageRenderState.PARTIAL)
        Asset.objects.filter(attachment=att, page_number=2).delete()
        result, ctx = self._view({"attachment_number": 1, "pages": "1-3"})
        self.assertEqual(result["slides"], [1, 3])
        self.assertIn("Slide 2 has no preview", result["note"])

    def test_pptx_pending_is_extracted_with_reason(self):
        self._deck(0, total=6, state=ChatAttachment.PageRenderState.PENDING,
                   processing=ChatAttachment.ProcessingState.PENDING)
        result, ctx = self._view({"attachment_number": 1})
        self.assertEqual(result["representation"], "extracted")
        self.assertIn("still being prepared", result["reason"])
        self.assertEqual(result["content"], _DECK_TEXT)
        self.assertEqual(ctx.pending_native_assets, [])

    def test_pptx_skipped_reason_comes_from_the_render_step(self):
        self._deck(0, total=80, state=ChatAttachment.PageRenderState.SKIPPED,
                   error="The deck has 80 slides; slide previews are only rendered for decks up to 50.")
        result, ctx = self._view({"attachment_number": 1})
        self.assertEqual(result["representation"], "extracted")
        self.assertIn("80 slides", result["reason"])
        self.assertIn("extracted text returned", result["reason"])
        self.assertEqual(ctx.pending_native_assets, [])

    def test_pptx_failed_and_unrendered_states_explain_themselves(self):
        self._deck(0, total=3, state=ChatAttachment.PageRenderState.FAILED)
        result, _ = self._view({"attachment_number": 1})
        self.assertIn("could not be rendered", result["reason"])
        self.msg2 = ChatMessage.objects.create(thread=self.thread, role="user", content="again")
        self._deck(0, total=3, state=ChatAttachment.PageRenderState.NONE)
        result, _ = self._view({"attachment_number": 2})
        self.assertIn("no slide previews exist", result["reason"])

    def test_pptx_non_vision_model_is_extracted_with_reason(self):
        self._deck(3)
        with patch("llm.display.supports_modality", return_value=False):
            result, ctx = self._view({"attachment_number": 1}, self._ctx(model_id="text-only"))
        self.assertEqual(result["representation"], "extracted")
        self.assertIn("cannot view images", result["reason"])
        self.assertEqual(ctx.pending_native_assets, [])

    @override_settings(NATIVE_ASSET_BUDGET_B64_BYTES=10)
    def test_pptx_budget_floor_is_extracted_with_reason(self):
        self._deck(3)
        result, ctx = self._view({"attachment_number": 1})
        self.assertEqual(result["representation"], "extracted")
        self.assertIn("budget", result["reason"])
        self.assertEqual(ctx.pending_native_assets, [])

    def test_pptx_extracted_mode_never_queues_and_scopes_by_slide(self):
        self._deck(3)
        result, ctx = self._view({"attachment_number": 1, "mode": "extracted", "pages": "2"})
        self.assertEqual(result["representation"], "extracted")
        self.assertEqual(result["pages"], "2")
        self.assertEqual(result["content"], "## Slide 2\n\nMarket")
        self.assertNotIn("reason", result)
        self.assertEqual(ctx.pending_native_assets, [])
        self.assertEqual(AttachmentViewTool().end_label_for_result(result), "Read deck.pptx (extracted text, p. 2)")

    def test_pptx_slide_count_is_learned_from_the_file_when_unknown(self):
        from documents.tests.test_page_render import _deck as _deck_bytes

        att = self._deck(0, total=0, state=ChatAttachment.PageRenderState.NONE, body=_deck_bytes(2, notes=False))
        result, _ = self._view({"attachment_number": 1})
        self.assertEqual(result["representation"], "extracted")
        att.refresh_from_db()
        self.assertEqual(att.page_count, 2)

    def test_slides_text_helper(self):
        self.assertEqual(_slides_text(_DECK_TEXT, "1,3", 3), "## Slide 1\n\nIntro\n\n## Slide 3\n\nTeam")
        self.assertEqual(_slides_text(_DECK_TEXT, "9", 3), "")
        self.assertEqual(_slides_text("no headings", "1", 3), "")
        self.assertEqual(_slides_text(_DECK_TEXT, None, 3), "")

    # --- extracted text / paging ------------------------------------------

    def test_extracted_text_pages_with_char_offset(self):
        body = ("a" * ATTACHMENT_VIEW_TEXT_CAP + "TAIL").encode()
        self._make("long.txt", "text/plain", body)
        first, _ = self._view({"attachment_number": 1})
        self.assertEqual(first["representation"], "extracted")
        self.assertTrue(first["truncated"])
        self.assertEqual(first["next_char_offset"], ATTACHMENT_VIEW_TEXT_CAP)
        second, _ = self._view({"attachment_number": 1, "char_offset": first["next_char_offset"]})
        self.assertEqual(second["content"], "TAIL")
        self.assertFalse(second["truncated"])

    def test_char_offset_past_end_is_error(self):
        self._make("s.txt", "text/plain", b"short")
        result, _ = self._view({"attachment_number": 1, "char_offset": 999})
        self.assertEqual(result["status"], "error")

    def test_docx_native_mode_explains_fallback(self):
        self._make("d.docx", _DOCX_MIME, b"PK", extracted="# Cached body")
        result, _ = self._view({"attachment_number": 1, "mode": "native"})
        self.assertEqual(result["representation"], "extracted")
        self.assertEqual(result["content"], "# Cached body")
        self.assertIn("can't be shown natively", result["reason"])

    # --- labels ---------------------------------------------------------------

    def test_end_labels(self):
        tool = AttachmentViewTool()
        self.assertEqual(
            tool.end_label_for_result({"status": "ok", "filename": "t.pdf", "representation": "native", "pages": "1-5"}),
            "Viewed t.pdf (native, p. 1–5)",
        )
        self.assertEqual(
            tool.end_label_for_result({"status": "ok", "filename": "t.pdf", "representation": "native"}),
            "Viewed t.pdf (native)",
        )
        self.assertEqual(
            tool.end_label_for_result({
                "status": "ok", "filename": "t.pdf", "representation": "native_pages_as_images",
                "pages_attached": 20, "total_pages": 140,
            }),
            "Viewed t.pdf (first 20 of 140 pages as images)",
        )
        self.assertEqual(
            tool.end_label_for_result({"status": "ok", "filename": "d.docx", "representation": "extracted"}),
            "Read d.docx (extracted text)",
        )
        self.assertEqual(
            tool.end_label_for_result({
                "status": "ok", "filename": "deck.pptx", "representation": "slides",
                "slides": [3, 4, 5], "total_slides": 17,
            }),
            "Viewed deck.pptx (slides 3–5 of 17)",
        )
        self.assertEqual(
            tool.end_label_for_result({"status": "error", "message": "x"}),
            "Couldn't view attachment",
        )


class AttachmentViewGatingTests(TransactionTestCase):
    """The tool is offered only when the thread has a sent attachment."""

    def setUp(self):
        self.user = User.objects.create_user(email="gate@test.com", password="pass")
        self.thread = ChatThread.objects.create(created_by=self.user)

    def _consumer(self):
        c = ChatConsumer()
        c.scope = {"user": self.user}
        c.user = self.user
        c.resolved_prefs = None
        c.data_room_ids = []
        c.active_skill_ids = []
        return c

    async def test_hidden_without_sent_attachment(self):
        await database_sync_to_async(ChatAttachment.objects.create)(
            thread=self.thread, uploaded_by=self.user,
            file=SimpleUploadedFile("d.txt", b"x"), original_filename="d.txt",
            content_type="text/plain", size_bytes=1,
        )  # draft only
        tools, _ = await self._consumer()._resolve_selected_tools(
            is_loop_turn=False, thread_id=str(self.thread.id)
        )
        self.assertNotIn("chat_attachment_view", tools)

    async def test_offered_with_sent_attachment(self):
        msg = await database_sync_to_async(ChatMessage.objects.create)(
            thread=self.thread, role="user", content="hi",
        )
        await database_sync_to_async(ChatAttachment.objects.create)(
            thread=self.thread, uploaded_by=self.user, message=msg,
            file=SimpleUploadedFile("d.txt", b"x"), original_filename="d.txt",
            content_type="text/plain", size_bytes=1,
        )
        tools, _ = await self._consumer()._resolve_selected_tools(
            is_loop_turn=False, thread_id=str(self.thread.id)
        )
        self.assertIn("chat_attachment_view", tools)

    async def test_offered_with_a_generated_image_and_no_attachments(self):
        from chat.assets import store_thread_image

        with _IN_MEMORY_STORAGE:
            await database_sync_to_async(store_thread_image)(
                self.thread, img_bytes=_png_bytes(), content_type="image/png",
                description="comp", created_by=self.user,
            )
            tools, _ = await self._consumer()._resolve_selected_tools(
                is_loop_turn=False, thread_id=str(self.thread.id)
            )
        self.assertIn("chat_attachment_view", tools)

    async def test_hidden_with_neither_attachments_nor_images(self):
        tools, _ = await self._consumer()._resolve_selected_tools(
            is_loop_turn=False, thread_id=str(self.thread.id)
        )
        self.assertNotIn("chat_attachment_view", tools)


def _big_png(w: int = 3000, h: int = 1700) -> bytes:
    """A noisy PNG larger than the vision cap, so optimize_for_vision shrinks it."""
    import os

    from PIL import Image

    img = Image.frombytes("RGB", (w, h), os.urandom(w * h * 3))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@_IN_MEMORY_STORAGE
class ThreadImageViewTests(TestCase):
    """chat_attachment_view(images=[tokens]): this conversation's own images, again."""

    def setUp(self):
        self.user = User.objects.create_user(email="imgview@test.com", password="pass")
        self.thread = ChatThread.objects.create(created_by=self.user)

    def _store(self, thread=None, body=None, **kw):
        from chat.assets import image_token, store_thread_image

        asset = store_thread_image(
            thread or self.thread, img_bytes=body or _png_bytes(), content_type="image/png",
            description="A comp of the problem slide", created_by=self.user, **kw,
        )
        return asset, image_token(asset.id, "")

    def _view(self, args, model_id=None, budget=None):
        ctx = RunContext.create(user_id=self.user.pk, conversation_id=str(self.thread.id))
        ctx.model_id = model_id
        tool = AttachmentViewTool()
        tool.set_context(ctx)
        if budget is not None:
            with override_settings(NATIVE_ASSET_BUDGET_B64_BYTES=budget):
                return json.loads(tool.invoke(args)), ctx
        return json.loads(tool.invoke(args)), ctx

    def test_generated_image_is_shown_natively(self):
        _, token = self._store()
        result, ctx = self._view({"images": [token]})
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["representation"], "images")
        self.assertEqual(result["images"], [{"image": token, "shown": True}])
        self.assertEqual(len(ctx.pending_native_assets), 1)
        item = ctx.pending_native_assets[0]
        self.assertEqual(item["_pathway"], "attachment")
        self.assertEqual(item["asset_id"], token)
        self.assertIn("A comp of the problem slide", item["description"])

    def test_large_image_is_downscaled(self):
        import base64

        from PIL import Image

        _, token = self._store(body=_big_png())
        result, ctx = self._view({"images": [token]})
        self.assertEqual(result["status"], "ok")
        data = base64.b64decode(ctx.pending_native_assets[0]["b64"])
        with Image.open(io.BytesIO(data)) as img:
            self.assertLessEqual(max(img.size), 1568)

    def test_several_tokens_and_duplicates(self):
        _, t1 = self._store()
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (8, 8), (200, 0, 0)).save(buf, format="PNG")
        _, t3 = self._store(body=buf.getvalue())
        result, ctx = self._view({"images": [t1, t1, t3]})
        self.assertEqual([e["image"] for e in result["images"]], [t1, t3])
        self.assertEqual(len(ctx.pending_native_assets), 2)

    def test_more_than_four_is_refused(self):
        _, token = self._store()
        tokens = [token] + [f"[[image:00000000-0000-0000-0000-00000000000{i}|]]" for i in range(4)]
        result, ctx = self._view({"images": tokens})
        self.assertEqual(result["status"], "error")
        self.assertIn("at most 4", result["message"])
        self.assertEqual(ctx.pending_native_assets, [])

    def test_other_threads_and_users_images_are_refused(self):
        other_thread = ChatThread.objects.create(created_by=self.user)
        _, mine_elsewhere = self._store(thread=other_thread)
        stranger = User.objects.create_user(email="stranger@test.com", password="pass")
        theirs = ChatThread.objects.create(created_by=stranger)
        _, their_token = self._store(thread=theirs)
        result, ctx = self._view({"images": [mine_elsewhere, their_token]})
        self.assertEqual(result["status"], "error")
        self.assertTrue(all(not e["shown"] for e in result["images"]))
        self.assertIn("not an image from this conversation", result["images"][0]["reason"])
        self.assertEqual(ctx.pending_native_assets, [])

    def test_masks_and_page_renders_are_refused(self):
        mask, _ = self._store()
        mask.role = Asset.ROLE_MASK
        mask.save(update_fields=["role"])
        result, _ = self._view({"images": [str(mask.id)]})
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["images"][0]["reason"], "no image with this token")

    def test_data_room_image_is_refused_with_a_hint(self):
        from documents.models import DataRoom, DataRoomDocument, DataRoomDocumentVersion

        room = DataRoom.objects.create(name="R", slug="r-tiv", created_by=self.user)
        doc = DataRoomDocument.objects.create(
            data_room=room, uploaded_by=self.user, original_filename="c.png",
            mime_type="image/png", doc_index=1, status=DataRoomDocument.Status.READY,
        )
        version = DataRoomDocumentVersion.objects.create(
            document=doc, parser_type="image", mime_type="image/png",
            native_blob=ContentFile(_png_bytes(), name="c.png"),
        )
        asset = Asset.objects.create(version=version, kind=Asset.KIND_IMAGE, content_type="image/png")
        result, _ = self._view({"images": [str(asset.id)]})
        self.assertEqual(result["status"], "error")
        self.assertIn("document_view_native", result["images"][0]["reason"])

    def test_redacted_message_image_is_refused(self):
        msg = ChatMessage.objects.create(thread=self.thread, role="assistant", content="x", is_redacted=True)
        asset = Asset(message=msg, kind=Asset.KIND_IMAGE, content_type="image/png")
        asset.blob.save(f"{asset.id}.png", ContentFile(_png_bytes()), save=True)
        result, _ = self._view({"images": [str(asset.id)]})
        self.assertEqual(result["status"], "error")
        self.assertIn("content safety", result["images"][0]["reason"])

    def test_mixed_good_and_bad_tokens(self):
        _, token = self._store()
        result, ctx = self._view({"images": [token, "not-a-token"]})
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["images"][0], {"image": token, "shown": True})
        self.assertFalse(result["images"][1]["shown"])
        self.assertEqual(len(ctx.pending_native_assets), 1)

    def test_both_or_neither_argument_is_an_error(self):
        _, token = self._store()
        result, _ = self._view({"images": [token], "attachment_number": 1})
        self.assertEqual(result["status"], "error")
        self.assertIn("not both", result["message"])
        result, _ = self._view({})
        self.assertEqual(result["status"], "error")
        self.assertIn("attachment_number", result["message"])

    def test_non_vision_model_is_an_error(self):
        _, token = self._store()
        with patch("llm.display.supports_modality", return_value=False):
            result, ctx = self._view({"images": [token]}, model_id="text-only")
        self.assertEqual(result["status"], "error")
        self.assertIn("cannot view images", result["message"])
        self.assertEqual(ctx.pending_native_assets, [])

    def test_exhausted_budget_is_reported_per_image(self):
        _, token = self._store()
        result, ctx = self._view({"images": [token]}, budget=10)
        self.assertEqual(result["status"], "error")
        self.assertIn("budget", result["images"][0]["reason"])
        self.assertEqual(ctx.pending_native_assets, [])

    def test_end_label(self):
        tool = AttachmentViewTool()
        self.assertEqual(
            tool.end_label_for_result({"representation": "images", "images": [{"shown": True}, {"shown": True}]}),
            "Viewed 2 images",
        )
        self.assertEqual(
            tool.end_label_for_result({"representation": "images", "images": [{"shown": False}]}),
            "Couldn't view image",
        )

    def test_subagent_tool_has_no_images_argument(self):
        from chat.attachment_tools import SubagentAttachmentViewTool

        fields = SubagentAttachmentViewTool().args_schema.model_fields
        self.assertNotIn("images", fields)
        self.assertTrue(fields["attachment_number"].is_required())
