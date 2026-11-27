"""``chat.assets.AttachmentImageDescriber`` — the chat/meeting-attachment arm of
the shared two-phase describer: concurrent vision calls, in-document dedupe,
the org cache shared with data rooms, the unique-picture cap, and the progress
hook ``extract_attachment_text`` exposes to the worker task.

Locmem cache (the real backend is fail-open Redis) and in-memory file storage,
as in ``documents/tests/test_progress.py`` / ``test_attachment_processing.py``.
"""
from __future__ import annotations

import hashlib
import threading
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.test import TestCase, override_settings

from chat.assets import AttachmentImageDescriber, store_attachment_image
from chat.models import Asset, ChatThread
from chat.tests.test_attachment_processing import _DOCX_MIME, _PDF_MIME, _make_attachment
from chat.tests.test_attachments import _docx_with_image
from documents.models import DataRoom, DataRoomDocument, DataRoomDocumentVersion
from documents.services.image_assets import EmbeddedImageDescriber
from documents.tests.test_progress import LOCMEM, _FakeImg, _png

User = get_user_model()
_MODEL = "anthropic/claude-opus-4-8"
_STORAGE = override_settings(
    STORAGES={
        "default": {"BACKEND": "django.core.files.storage.InMemoryStorage"},
        "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
    },
)


@_STORAGE
@override_settings(CACHES=LOCMEM, DOCUMENT_IMAGE_DESCRIBE_CONCURRENCY=4)
class AttachmentImageDescriberTests(TestCase):
    def setUp(self):
        cache.clear()
        self.user = User.objects.create_user(email="desc@example.com", password="pw")
        self.thread = ChatThread.objects.create(created_by=self.user)
        self.att = _make_attachment(self.thread, self.user, "d.pdf", _PDF_MIME, b"%PDF")

    def _describer(self, **kw):
        kw.setdefault("model", _MODEL)
        org_id = kw.pop("org_id", None)
        d = AttachmentImageDescriber(self.att, self.user, **kw)
        d.org_id = org_id  # stable org id without a Membership fixture
        return d

    def _embedded(self):
        return Asset.objects.filter(attachment=self.att, role=Asset.ROLE_EMBEDDED)

    def test_runs_concurrently_and_reports_progress(self):
        n = 4
        barrier = threading.Barrier(n, timeout=8)  # deadlocks if calls run serially
        threads_seen = set()

        def fake_describe(image_bytes, content_type, user, alt_text=None, model=None, conversation_id=None,
                          thinking_level=None):
            threads_seen.add(threading.get_ident())
            barrier.wait()
            return f"desc {len(image_bytes)}"

        d = self._describer()
        tokens = [d.sink(_FakeImg(_png(i)), i + 1) for i in range(n)]
        self.assertEqual(d.total, n)
        progress_calls = []
        with patch("chat.services.describe_image", side_effect=fake_describe):
            described = d.run_descriptions(progress_cb=lambda c, t: progress_calls.append((c, t)))

        self.assertEqual(len(described), n)
        self.assertEqual(len(threads_seen), n)
        self.assertEqual(progress_calls[-1], (n, n))
        self.assertEqual(self._embedded().count(), n)
        self.assertTrue(all(a.description.startswith("desc ") for a in self._embedded()))
        text = d.substitute("\n".join(tokens), described)
        self.assertNotIn("PNG image", text)

    @override_settings(DOCUMENT_IMAGE_DESCRIBE_CONCURRENCY=2)
    def test_workers_keep_their_db_connection_for_the_run(self):
        """A vision call logs an LLMCallLog row on its worker thread. Closing
        that connection after every picture reconnected once per image
        (WILFRED-9N: a 24-picture deck = 24 ``connect`` spans); a worker keeps
        it for its next picture and the pool releases the workers' connections
        once they have exited."""
        from django.db import connections

        seen = {}  # worker thread ident -> its DatabaseWrapper

        def fake_describe(image_bytes, content_type, user, alt_text=None, model=None, conversation_id=None,
                          thinking_level=None):
            seen[threading.get_ident()] = connections["default"]
            return "desc"

        d = self._describer()
        for i in range(8):
            d.sink(_FakeImg(_png(20 + i)), i + 1)
        with patch("chat.services.describe_image", side_effect=fake_describe), \
             patch("django.db.close_old_connections") as per_call_close, \
             patch("documents.services.image_assets._close_worker_connections") as release:
            self.assertEqual(len(d.run_descriptions()), 8)
        per_call_close.assert_not_called()
        release.assert_called_once()
        self.assertEqual(release.call_args.args[0], set(seen.values()))
        self.assertTrue(seen)

    def test_release_may_close_a_connection_another_thread_opened(self):
        """Django refuses to close a connection from a thread other than its
        owner; the owner (a pool worker) has exited by the time the describer
        releases it, so the release claims thread sharing around the close."""
        from django.db import connections

        from documents.services.image_assets import _close_worker_connections

        opened = {}

        def open_connection():
            connections["default"].ensure_connection()
            opened["conn"] = connections["default"]

        t = threading.Thread(target=open_connection)
        t.start()
        t.join()
        _close_worker_connections([opened["conn"]])  # DatabaseError without thread sharing
        self.assertFalse(opened["conn"].allow_thread_sharing)  # claim released again

    def test_release_is_best_effort_and_keeps_the_claim_scoped(self):
        from unittest.mock import MagicMock, call

        from documents.services.image_assets import _close_worker_connections

        bad, ok = MagicMock(), MagicMock()
        bad.close.side_effect = RuntimeError("socket gone")
        _close_worker_connections([bad, ok])
        for conn in (bad, ok):
            self.assertEqual(
                conn.mock_calls, [call.inc_thread_sharing(), call.close(), call.dec_thread_sharing()],
            )

    def test_vision_calls_are_billed_to_the_attachment_thread(self):
        """Picture descriptions carry the thread id so /cost counts them."""
        d = self._describer()
        self.assertEqual(d.conversation_id, str(self.thread.id))
        with patch("chat.services.describe_image", return_value="A chart") as describe:
            d.sink(_FakeImg(_png(1)), 1)
            d.run_descriptions()
        self.assertEqual(describe.call_args.kwargs["conversation_id"], str(self.thread.id))

    def test_jpeg2000_and_tiff_are_converted_then_described(self):
        """Scanned PDFs embed JPEG 2000 / TIFF, which no vision provider accepts:
        the describer must store and describe a PNG/JPEG conversion instead of
        silently keeping a format-only "JP2 image" label."""
        import io

        from PIL import Image

        def encode(fmt, mode):
            buf = io.BytesIO()
            Image.new(mode, (120, 80), 200 if mode == "L" else (200, 30, 30)).save(buf, format=fmt)
            return buf.getvalue()

        d = self._describer()
        with patch("chat.services.describe_image", return_value="A scanned page") as describe:
            t1 = d.sink(_FakeImg(encode("JPEG2000", "RGB"), content_type="image/jp2"), 1)
            t2 = d.sink(_FakeImg(encode("TIFF", "L"), content_type="image/tiff"), 2)
            described = d.run_descriptions()
        self.assertEqual(describe.call_count, 2)
        sent_types = sorted(c.args[1] for c in describe.call_args_list)
        self.assertEqual(sent_types, ["image/jpeg", "image/png"])
        self.assertEqual(
            sorted(self._embedded().values_list("content_type", flat=True)), ["image/jpeg", "image/png"],
        )
        text = d.substitute(t1 + t2, described)
        self.assertNotIn("JP2 image", text)
        self.assertEqual(text.count("A scanned page"), 2)

    def test_converted_pictures_are_not_optimized_twice(self):
        """to_vision_format already caps and re-encodes: its output is stored as
        is, while a provider-accepted format still goes through
        optimize_for_vision once."""
        import io

        from PIL import Image

        from core.images import optimize_for_vision, to_vision_format

        big = (2400, 1600)  # above the vision cap, so the conversion downscales
        buf = io.BytesIO()
        Image.new("L", big, 200).save(buf, format="TIFF")
        tiff = buf.getvalue()

        d = self._describer()
        with patch("chat.services.describe_image", return_value="d"), \
             patch("core.images.optimize_for_vision", wraps=optimize_for_vision) as optimize:
            d.sink(_FakeImg(tiff, content_type="image/tiff"), 1)
            optimize.assert_not_called()
            d.sink(_FakeImg(_png(7)), 2)
            optimize.assert_called_once()

        converted, _media_type = to_vision_format(tiff)
        stored = self._embedded().get(sha256=hashlib.sha256(converted).hexdigest())
        self.assertEqual(stored.content_type, "image/png")
        with stored.blob.open("rb") as f, Image.open(f) as img:
            self.assertLessEqual(img.width * img.height, 1_150_000)
            self.assertLessEqual(max(img.size), 1568)

    def test_dedupes_identical_pictures_and_numbers_unique_ones(self):
        d = self._describer()
        with patch("chat.services.describe_image", return_value="A logo") as describe:
            t1 = d.sink(_FakeImg(_png(1)), 1)
            t2 = d.sink(_FakeImg(_png(1)), 2)  # same bytes again (docx/pptx repeat)
            t3 = d.sink(_FakeImg(_png(2)), 3)
            self.assertEqual(d.total, 2)
            d.run_descriptions()
        self.assertEqual(t1, t2)
        self.assertIn("Image 1:", t1)
        self.assertIn("Image 2:", t3)
        self.assertEqual(self._embedded().count(), 2)
        self.assertEqual(describe.call_count, 2)

    @override_settings(CHAT_ATTACHMENT_MAX_DESCRIBED_IMAGES=2)
    def test_cap_comes_from_the_setting_and_counts_unique_pictures(self):
        d = self._describer()
        self.assertEqual(d.max_described, 2)
        tokens = [d.sink(_FakeImg(_png(i)), i + 1) for i in (1, 1, 2, 3)]
        self.assertEqual(d.total, 2)  # the repeat is not a new picture
        self.assertIn("PNG image", tokens[3])  # third unique picture: fallback label

    def test_org_cache_is_shared_with_data_rooms(self):
        room = DataRoom.objects.create(name="R", slug="r-desc", created_by=self.user)
        doc = DataRoomDocument.objects.create(
            data_room=room, uploaded_by=self.user, original_filename="d.pdf",
            status=DataRoomDocument.Status.UPLOADED,
        )
        version = DataRoomDocumentVersion.objects.create(document=doc, version_index=0)
        png = _png(9)
        with patch("chat.services.describe_image", return_value="A shared chart") as describe:
            data_room = EmbeddedImageDescriber(version, doc)
            data_room.org_id = 7
            data_room.model = _MODEL
            data_room.sink(_FakeImg(png), 1)
            data_room.run_descriptions()

            chat = self._describer(org_id=7)
            token = chat.sink(_FakeImg(png), 1)
            self.assertEqual(chat.total, 0)  # cache hit → no call
            self.assertIn("A shared chart", token)
            self.assertEqual(chat.run_descriptions(), {})
        self.assertEqual(describe.call_count, 1)
        self.assertEqual(self._embedded().get().description, "A shared chart")

    def test_reprocessing_reuses_rows_and_keeps_real_descriptions(self):
        png = _png(5)
        existing = store_attachment_image(
            self.att, img_bytes=png, content_type="image/png", description="Old description",
            created_by=self.user,
        )
        d = self._describer()
        with patch("chat.services.describe_image", return_value="new") as describe:
            token = d.sink(_FakeImg(png), 1)
            d.run_descriptions()
        self.assertIn(str(existing.id), token)
        self.assertIn("Old description", token)
        self.assertEqual(d.total, 0)
        describe.assert_not_called()
        self.assertEqual(self._embedded().count(), 1)

    def test_reprocessing_redescribes_a_fallback_labelled_row(self):
        png = _png(6)
        existing = store_attachment_image(
            self.att, img_bytes=png, content_type="image/png", description="PNG image",
            created_by=self.user,
        )
        d = self._describer()
        with patch("chat.services.describe_image", return_value="Finally described"):
            d.sink(_FakeImg(png), 1)
            self.assertEqual(d.total, 1)
            d.run_descriptions()
        existing.refresh_from_db()
        self.assertEqual(existing.description, "Finally described")
        self.assertEqual(self._embedded().count(), 1)

    def test_no_vision_model_stores_pictures_with_fallback_labels(self):
        with patch("chat.services.resolve_vision_model", return_value=None) as resolver, \
             patch("chat.services.describe_image") as describe:
            d = AttachmentImageDescriber(self.att, self.user)
            token = d.sink(_FakeImg(_png(3)), 1)
            self.assertEqual(d.run_descriptions(), {})
        resolver.assert_called_once_with(self.user)
        describe.assert_not_called()
        self.assertIn("PNG image", token)
        self.assertEqual(self._embedded().count(), 1)

    def test_picture_over_the_pixel_cap_is_not_stored_or_described(self):
        """Both optimizers refuse an over-cap picture; its raw bytes must not
        be stored or sent to the vision model at full size."""
        d = self._describer()
        with patch("chat.services.describe_image", return_value="d") as describe:
            with patch("core.images._MAX_IMAGE_PIXELS", 10), \
                 self.assertLogs("documents.services.image_assets", level="WARNING"):
                token = d.sink(_FakeImg(_png(1)), 1)  # 8x8 = 64 px
            self.assertEqual(token, "[Image 1: too large to process (8×8 px)]")
            self.assertEqual(d.total, 0)
            self.assertEqual(self._embedded().count(), 0)
            # The next picture is unaffected and takes the first number.
            ok = d.sink(_FakeImg(_png(2)), 2)
            d.run_descriptions()
        self.assertIn("Image 1:", ok)
        self.assertEqual(describe.call_count, 1)
        self.assertEqual(self._embedded().count(), 1)

    def test_undecodable_picture_keeps_its_fallback_label(self):
        """Only an over-cap picture is left out: an unsupported format is
        still stored with its format label, as before."""
        d = self._describer()
        with patch("chat.services.describe_image", return_value=""):
            token = d.sink(_FakeImg(b"not an image at all", content_type="image/x-emf"), 1)
        self.assertIn("[[image:", token)
        self.assertEqual(self._embedded().count(), 1)

    def test_model_is_resolved_once_per_attachment(self):
        with patch("chat.services.resolve_vision_model", return_value=_MODEL) as resolver, \
             patch("chat.services.describe_image", return_value="d") as describe:
            d = AttachmentImageDescriber(self.att, self.user)
            for i in range(3):
                d.sink(_FakeImg(_png(10 + i)), i + 1)
            d.run_descriptions()
        self.assertEqual(resolver.call_count, 1)
        self.assertEqual(describe.call_count, 3)
        self.assertTrue(all(c.kwargs["model"] == _MODEL for c in describe.call_args_list))


@_STORAGE
@override_settings(CACHES=LOCMEM)
class ExtractAttachmentTextProgressTests(TestCase):
    def setUp(self):
        cache.clear()
        self.user = User.objects.create_user(email="stages@example.com", password="pw")
        self.thread = ChatThread.objects.create(created_by=self.user)

    def test_stages_are_reported_and_final_labels_are_cached(self):
        from chat.services import get_or_extract_attachment_text

        att = _make_attachment(self.thread, self.user, "n.docx", _DOCX_MIME, _docx_with_image())
        seen: list = []
        with patch("chat.services.resolve_vision_model", return_value=_MODEL), \
             patch("chat.services.describe_image", return_value="A red rectangle"):
            text = get_or_extract_attachment_text(
                att, _docx_with_image(), user=self.user, progress=lambda s, c, t: seen.append((s, c, t)),
            )
        self.assertEqual(seen, [
            ("extracting", 0, 0),
            ("extracting", 1, 0),  # one tick per stored picture
            ("describing_images", 0, 1),
            ("describing_images", 1, 1),
        ])
        att.refresh_from_db()
        self.assertIn("Image 1: A red rectangle", text)
        self.assertEqual(att.extracted_content, text)  # cached with the final label

    def test_progress_hook_errors_never_fail_extraction(self):
        from chat.services import get_or_extract_attachment_text

        att = _make_attachment(self.thread, self.user, "n.docx", _DOCX_MIME, _docx_with_image())

        def boom(*_a):
            raise RuntimeError("redis down")

        with patch("chat.services.resolve_vision_model", return_value=_MODEL), \
             patch("chat.services.describe_image", return_value="ok"):
            text = get_or_extract_attachment_text(att, _docx_with_image(), user=self.user, progress=boom)
        self.assertIn("Image 1: ok", text)
