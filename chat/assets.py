"""Persist chat-embedded images as Assets (canvas docx import, and
docx/pdf/pptx chat and meeting attachments).

Attachments use ``AttachmentImageDescriber``, the chat arm of the shared
two-phase describer in ``documents.services.image_assets`` (concurrent vision
calls, in-document dedupe, org-wide description cache), owning the pictures on
the ``ChatAttachment``. The canvas import keeps a simple inline sink scoped to
the ``ChatCanvas`` (interactive, one document at a time).
"""

from __future__ import annotations

import hashlib
import logging
import re

from documents.services.image_assets import EmbeddedImageDescriberBase

logger = logging.getLogger(__name__)

# Collapses runs of whitespace (incl. newlines) in a token label.
_TOKEN_WS_RE = re.compile(r"\s+")


def _ext_for(content_type: str) -> str:
    return (content_type.split("/")[-1] if content_type else "bin").lower().lstrip("x-") or "bin"


def _sanitize_for_token(text: str) -> str:
    """Strip token-breaking chars and collapse whitespace — the [[image:uuid|desc]]
    token is single-line; an embedded newline (multi-paragraph description) breaks
    the Markdown renderer that turns it into an <img>."""
    text = text.replace("[", "(").replace("]", ")").replace("|", "/")
    return _TOKEN_WS_RE.sub(" ", text).strip()


def image_token(asset_id, label: str) -> str:
    """Build a canvas image reference token ``[[image:<uuid>|<label>]]``."""
    return f"[[image:{asset_id}|{_sanitize_for_token(label)}]]"


# Shown (in preview, chat, and .docx export) when a token can't be resolved —
# the source was deleted or the viewer lost access. Threads/canvases are
# fleeting, so a neutral note is friendlier than a broken-image icon.
IMAGE_UNAVAILABLE_TEXT = "[An image was here, but it can no longer be accessed]"


def get_or_create_version_image_token(*, version_id, mime="", description="") -> str:
    """Return a stable ``[[image:uuid|]]`` token for a data-room image.

    Lazily creates a single *reference* Asset (no blob) scoped to the
    version — the bytes stay on the document's native file; the asset is just the
    addressable token target. Idempotent: the same version always yields the same
    asset (and token), so the model can reuse the token across the thread, and
    existing images work with no backfill.

    The caption is left **empty**: it's not a stored alt-text. The model may add
    its own caption between the ``|`` and ``]]`` when it embeds the token.
    """
    from chat.models import Asset

    asset = Asset.objects.filter(
        version_id=version_id, blob="", kind=Asset.KIND_IMAGE
    ).first()
    if asset is None:
        asset = Asset.objects.create(
            version_id=version_id, kind=Asset.KIND_IMAGE,
            content_type=mime or "", description=description or "",
        )
    return image_token(asset.id, "")


def image_asset_source(asset):
    """Resolve where an Asset's bytes live → ``(filefield_or_None, content_type)``.

    A normal asset owns its ``blob``. A *reference* asset (empty blob,
    version-owned) falls back to the data-room version's native image
    (``native_blob`` else the document's ``original_file``).
    """
    if asset.blob:
        return asset.blob, (asset.content_type or "application/octet-stream")
    if asset.version_id:
        version = asset.version
        document = version.document
        source = version.native_blob if version.native_blob else document.original_file
        ct = asset.content_type or document.mime_type or "image/png"
        if source:
            return source, ct
    return None, (asset.content_type or "application/octet-stream")


# Shown (in chat and .docx export) when a file token can't be resolved — the
# source was deleted or the viewer lost access. Mirrors IMAGE_UNAVAILABLE_TEXT.
FILE_UNAVAILABLE_TEXT = "[A file was here, but it can no longer be accessed]"


def file_token(asset_id, label: str) -> str:
    """Build a data-room file-download reference token ``[[file:<uuid>|<label>]]``."""
    return f"[[file:{asset_id}|{_sanitize_for_token(label)}]]"


def get_or_create_version_file_token(*, version_id, mime="", filename="") -> str:
    """Return a stable ``[[file:uuid|]]`` token for downloading a data-room document.

    Mirrors get_or_create_version_image_token but mints a *file* reference asset
    (``kind=file``), kept distinct from any image reference for the same version so
    the two never share a uuid. The download resolves the document's LATEST native
    file at serve time (see latest_native_file), so an old token tracks the newest
    upload — like a symlink, not a snapshot.

    The label is left **empty**; the model may add its own between ``|`` and ``]]``.
    """
    from chat.models import Asset

    asset = Asset.objects.filter(
        version_id=version_id, blob="", kind=Asset.KIND_FILE
    ).first()
    if asset is None:
        asset = Asset.objects.create(
            version_id=version_id, kind=Asset.KIND_FILE,
            content_type=mime or "", description=(filename or "")[:1024],
        )
    return file_token(asset.id, "")


def latest_native_file(document):
    """``(filefield_or_None, filename, content_type)`` for *document*'s newest
    downloadable native file.

    Walks versions newest-first for one carrying native bytes, else falls back to
    the document's ``original_file``. Markdown/canvas-only edit versions (empty
    ``native_blob``) are skipped — they have no downloadable original form — so the
    result is the latest *uploaded* file, which is what a ``[[file:]]`` link offers.
    """
    version = (
        document.versions.exclude(native_blob="")
        .order_by("-version_index")
        .first()
    )
    if version and version.native_blob:
        return (
            version.native_blob,
            version.native_filename or document.original_filename or "",
            version.mime_type or document.mime_type or "application/octet-stream",
        )
    if document.original_file:
        return (
            document.original_file,
            document.original_filename or "",
            document.mime_type or "application/octet-stream",
        )
    return None, "", "application/octet-stream"


def file_asset_source(asset):
    """Resolve a file reference asset to its document's latest native file →
    ``(filefield_or_None, filename, content_type)``. Anchored on a version for the
    one-owner constraint + ACL walk, but the *version is ignored* for resolution so
    a stale token always serves the newest upload."""
    if asset.version_id:
        return latest_native_file(asset.version.document)
    return None, "", "application/octet-stream"


def file_token_for_document(document) -> str | None:
    """Return a ``[[file:uuid|]]`` download handle for *document*, or ``None`` if it
    has no downloadable native file (e.g. a from-scratch canvas doc).

    Surfaced by the document tools so the model can offer a download. Anchors the
    reference on the document's current version (any version works — serving always
    resolves the document's latest native file)."""
    source, filename, ct = latest_native_file(document)
    if source is None:
        return None
    version_id = document.current_version_id or document.active_searchable_version_id
    if not version_id:
        return None
    return get_or_create_version_file_token(version_id=version_id, mime=ct, filename=filename)


def user_can_access_asset(user, asset) -> bool:
    """Re-derive access from the asset's owner (version / canvas / message /
    thread / slide set / attachment).

    Returns False for orphans. This is the single gate on serving or reusing an
    asset's bytes (images and file downloads alike) — never a presigned S3 URL.
    Version-scoped assets defer to the data-room ACL; the rest are owned via the
    thread's creator. Kept here (beside the byte resolvers) so any caller that
    resolves an asset to bytes can authorize it without importing the views.
    """
    if asset.canvas_id:
        return asset.canvas.thread.created_by_id == user.id
    if asset.message_id:
        return asset.message.thread.created_by_id == user.id
    if asset.thread_id:
        return asset.thread.created_by_id == user.id
    if asset.slide_set_id:
        return asset.slide_set.thread.created_by_id == user.id
    if asset.attachment_id:
        return asset.attachment.thread.created_by_id == user.id
    if asset.version_id:
        from documents.views import _user_can_access_data_room

        return _user_can_access_data_room(user, asset.version.document.data_room)
    return False


def thread_image_asset(ref: str, user, thread_id) -> tuple[object | None, str]:
    """Resolve an ``[[image:uuid|…]]`` token (or bare uuid) to one of *this
    conversation's own* images → ``(asset, "")`` or ``(None, reason)``.

    Used by ``chat_attachment_view(images=…)`` to show an image again in a later
    reply. Only ordinary pictures (``role=embedded``; never a mask or a page
    render) owned by the thread itself or by one of its messages, canvases, decks
    or attachments. Data-room images are refused (the document tools view those,
    with their quarantine checks), and so is anything on a redacted message.
    """
    from chat.image_tools import _UUID_RE
    from chat.models import Asset

    m = _UUID_RE.search(ref or "")
    if not m:
        return None, "not an image token"
    asset = (
        Asset.objects.select_related(
            "message", "canvas", "slide_set", "attachment", "attachment__message",
        )
        .filter(id=m.group(0), kind=Asset.KIND_IMAGE, role=Asset.ROLE_EMBEDDED)
        .first()
    )
    if asset is None:
        return None, "no image with this token"
    if asset.version_id:
        return None, (
            "a data-room image — view it with the document tools "
            "(document_view_native) instead"
        )
    owner_thread = (
        asset.thread_id
        or (asset.message.thread_id if asset.message_id else None)
        or (asset.canvas.thread_id if asset.canvas_id else None)
        or (asset.slide_set.thread_id if asset.slide_set_id else None)
        or (asset.attachment.thread_id if asset.attachment_id else None)
    )
    if owner_thread is None or str(owner_thread) != str(thread_id):
        return None, "not an image from this conversation"
    if user is None or not user_can_access_asset(user, asset):
        return None, "not an image from this conversation"
    if (asset.message_id and asset.message.is_redacted) or (
        asset.attachment_id
        and asset.attachment.message_id
        and asset.attachment.message.is_redacted
    ):
        return None, "removed by the content safety system"
    return asset, ""


def store_canvas_image(
    canvas, *, img_bytes, content_type, description="", alt_text="", created_by=None, dedupe=True
):
    """Persist *img_bytes* as an Asset scoped to *canvas*; return the asset.

    When *dedupe* is set, an existing canvas asset with the same bytes (sha256)
    is reused rather than storing a second copy — so re-inserting the same image
    doesn't bloat storage.
    """
    from django.core.files.base import ContentFile

    from chat.models import Asset

    ct = content_type or "application/octet-stream"
    sha = hashlib.sha256(img_bytes).hexdigest()
    if dedupe:
        existing = Asset.objects.filter(canvas=canvas, sha256=sha).first()
        if existing is not None:
            return existing

    asset = Asset(
        canvas=canvas,
        content_type=ct,
        size_bytes=len(img_bytes),
        sha256=sha,
        description=description or "",
        alt_text=(alt_text or "")[:1024],
        created_by=created_by,
    )
    asset.blob.save(f"{asset.id}.{_ext_for(ct)}", ContentFile(img_bytes), save=True)
    return asset


def store_thread_image(
    thread, *, img_bytes, content_type, description="", alt_text="",
    source_url="", source_page_url="", created_by=None, dedupe=True
):
    """Persist *img_bytes* as an Asset scoped to *thread*; return the asset.

    Used for tool-generated images (e.g. ``chat_generate_image``): the assistant
    message doesn't exist yet when the tool runs, but the thread does, so it owns
    the asset. The returned asset's id is the stable token target the model
    embeds in its reply.

    ``source_url`` / ``source_page_url`` carry web provenance for images copied
    from the open web (``web_image_view``); left blank for generated images.

    When *dedupe* is set, an existing thread asset with the same bytes (sha256)
    is reused rather than storing a second copy (its provenance — set on first
    store — is kept).
    """
    from django.core.files.base import ContentFile

    from chat.models import Asset

    ct = content_type or "application/octet-stream"
    sha = hashlib.sha256(img_bytes).hexdigest()
    if dedupe:
        existing = Asset.objects.filter(thread=thread, sha256=sha).first()
        if existing is not None:
            return existing

    asset = Asset(
        thread=thread,
        content_type=ct,
        size_bytes=len(img_bytes),
        sha256=sha,
        description=description or "",
        alt_text=(alt_text or "")[:1024],
        source_url=(source_url or "")[:2048],
        source_page_url=(source_page_url or "")[:2048],
        created_by=created_by,
    )
    asset.blob.save(f"{asset.id}.{_ext_for(ct)}", ContentFile(img_bytes), save=True)
    return asset


def clone_asset_to_thread(asset, thread, *, created_by=None):
    """A thread-owned copy of an image asset with its own blob, or ``None``
    when the bytes can't be read.

    For a branched chat: its canvases and decks keep their pictures when the
    source thread is deleted, and a deck only resolves images of its own
    thread. Two rows never share a blob (deleting a row deletes its file).
    """
    from django.core.files.base import ContentFile

    from chat.models import Asset

    source, ct = image_asset_source(asset)
    if source is None:
        return None
    try:
        with source.open("rb") as fh:
            data = fh.read()
    except Exception:
        return None
    clone = Asset(
        thread=thread,
        content_type=ct,
        size_bytes=len(data),
        width=asset.width,
        height=asset.height,
        sha256=asset.sha256 or hashlib.sha256(data).hexdigest(),
        description=asset.description,
        alt_text=asset.alt_text,
        source_url=asset.source_url,
        source_page_url=asset.source_page_url,
        created_by=created_by,
    )
    clone.blob.save(f"{clone.id}.{_ext_for(ct)}", ContentFile(data), save=True)
    return clone


# A masked edit is capped at the provider's 2K tier (2048 x 2048 worth of
# pixels at any aspect ratio, with a little slack for rounding), and needs a
# base of at least 512 px a side.
MASK_BASE_MAX_PIXELS = 2048 * 2048 * 11 // 10
MASK_BASE_MIN_SIDE = 512
MASK_MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class ImageMaskError(ValueError):
    """The mask or its base image can't be used; ``str()`` is user-facing."""


def image_asset_size(asset):
    """``(width, height)`` of an image asset as displayed (EXIF orientation
    applied), or ``None`` when its bytes can't be read as an image."""
    from PIL import Image, ImageOps

    source, _ct = image_asset_source(asset)
    if source is None:
        return None
    try:
        with source.open("rb") as fh, Image.open(fh) as im:
            return ImageOps.exif_transpose(im).size
    except Exception:
        return None


def store_thread_mask(thread, base_asset, mask_bytes, *, created_by=None):
    """Validate a painted edit mask for *base_asset* and store it as a
    thread-owned ``role=mask`` Asset; return the asset.

    The upload is a PNG the size of the base image; anything lighter than
    mid-grey counts as "edit here". It is stored as a strict black/white PNG
    (what the image model expects). Raises ``ImageMaskError`` with a message
    for the user.
    """
    import io

    from django.core.files.base import ContentFile
    from PIL import Image

    from chat.models import Asset

    if len(mask_bytes) > MASK_MAX_UPLOAD_BYTES:
        raise ImageMaskError("The marked area could not be saved (the mask is too large).")
    base_size = image_asset_size(base_asset)
    if base_size is None:
        raise ImageMaskError("That image can no longer be opened.")
    width, height = base_size
    if min(width, height) < MASK_BASE_MIN_SIDE:
        raise ImageMaskError(
            f"The image is too small to edit by area (it needs at least {MASK_BASE_MIN_SIDE} px a side)."
        )
    if width * height > MASK_BASE_MAX_PIXELS:
        raise ImageMaskError("Editing by area works on images up to 2K. This one is larger.")

    try:
        with Image.open(io.BytesIO(mask_bytes)) as im:
            if im.format != "PNG":
                raise ImageMaskError("The marked area must be a PNG.")
            if im.size != (width, height):
                raise ImageMaskError("The marked area does not match the image's size.")
            # Flatten any alpha onto black first: a transparent pixel is "keep".
            rgba = im.convert("RGBA")
            flat = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            flat.alpha_composite(rgba)
            binary = flat.convert("L").point(lambda v: 255 if v > 127 else 0)
    except ImageMaskError:
        raise
    except Exception as exc:
        raise ImageMaskError("The marked area could not be read.") from exc
    if binary.getextrema()[1] == 0:
        raise ImageMaskError("Nothing is marked. Paint over the part to change first.")

    out = io.BytesIO()
    binary.save(out, "PNG", optimize=True)
    data = out.getvalue()
    sha = hashlib.sha256(data).hexdigest()
    existing = Asset.objects.filter(thread=thread, sha256=sha, role=Asset.ROLE_MASK).first()
    if existing is not None:
        return existing
    asset = Asset(
        thread=thread,
        role=Asset.ROLE_MASK,
        content_type="image/png",
        size_bytes=len(data),
        width=width,
        height=height,
        sha256=sha,
        description=f"Edit mask for image {base_asset.id}",
        created_by=created_by,
    )
    asset.blob.save(f"{asset.id}.png", ContentFile(data), save=True)
    return asset


def store_slide_set_image(slide_set, *, img_bytes, content_type="image/png", dedupe=True):
    """Persist a rendered slide PNG as an Asset scoped to a deck (SlideSet).

    Deduped by sha256 so an unchanged slide re-uses its previous render asset.
    """
    from django.core.files.base import ContentFile

    from chat.models import Asset

    ct = content_type or "image/png"
    sha = hashlib.sha256(img_bytes).hexdigest()
    if dedupe:
        existing = Asset.objects.filter(
            slide_set=slide_set, sha256=sha, kind=Asset.KIND_IMAGE
        ).first()
        if existing is not None:
            return existing
    asset = Asset(
        slide_set=slide_set,
        content_type=ct,
        size_bytes=len(img_bytes),
        sha256=sha,
        kind=Asset.KIND_IMAGE,
    )
    asset.blob.save(f"{asset.id}.{_ext_for(ct)}", ContentFile(img_bytes), save=True)
    return asset


def store_slide_set_file(slide_set, *, file_bytes, content_type="application/pdf"):
    """Persist an exported deck file (e.g. the rendered PDF) as a deck-owned Asset."""
    from django.core.files.base import ContentFile

    from chat.models import Asset

    ct = content_type or "application/pdf"
    sha = hashlib.sha256(file_bytes).hexdigest()
    asset = Asset(
        slide_set=slide_set,
        content_type=ct,
        size_bytes=len(file_bytes),
        sha256=sha,
        kind=Asset.KIND_FILE,
    )
    asset.blob.save(f"{asset.id}.{_ext_for(ct)}", ContentFile(file_bytes), save=True)
    return asset


def store_message_image(
    message, *, img_bytes, content_type, description="", alt_text="", created_by=None, dedupe=True
):
    """Persist *img_bytes* as an Asset scoped to *message*; return the asset.

    Used for images extracted from a user's docx/pdf attachment: the user
    message exists by the time extraction runs, so it owns the asset and the
    token renders inline in the conversation (see serve_image_asset / the
    frontend token pipeline).

    When *dedupe* is set, an existing message asset with the same bytes (sha256)
    is reused rather than storing a second copy.
    """
    from django.core.files.base import ContentFile

    from chat.models import Asset

    ct = content_type or "application/octet-stream"
    sha = hashlib.sha256(img_bytes).hexdigest()
    if dedupe:
        existing = Asset.objects.filter(message=message, sha256=sha).first()
        if existing is not None:
            return existing

    asset = Asset(
        message=message,
        content_type=ct,
        size_bytes=len(img_bytes),
        sha256=sha,
        description=description or "",
        alt_text=(alt_text or "")[:1024],
        created_by=created_by,
    )
    asset.blob.save(f"{asset.id}.{_ext_for(ct)}", ContentFile(img_bytes), save=True)
    return asset


def store_attachment_image(
    attachment, *, img_bytes, content_type, description="", alt_text="", created_by=None, dedupe=True
):
    """Persist *img_bytes* as an ``role=embedded`` Asset owned by a chat
    attachment; return the asset.

    Used for pictures extracted from an uploaded docx/pdf/pptx by the worker-side
    processing task, which runs before the attachment is linked to any message —
    so the attachment (not a message) owns them, alongside its slide renders.
    Access follows the thread's creator (see user_can_access_asset). With
    *dedupe*, an existing asset with the same bytes on this attachment is reused.
    """
    from django.core.files.base import ContentFile

    from chat.models import Asset

    ct = content_type or "application/octet-stream"
    sha = hashlib.sha256(img_bytes).hexdigest()
    if dedupe:
        existing = Asset.objects.filter(
            attachment=attachment, role=Asset.ROLE_EMBEDDED, sha256=sha,
        ).first()
        if existing is not None:
            return existing

    asset = Asset(
        attachment=attachment,
        role=Asset.ROLE_EMBEDDED,
        content_type=ct,
        size_bytes=len(img_bytes),
        sha256=sha,
        description=description or "",
        alt_text=(alt_text or "")[:1024],
        created_by=created_by,
    )
    asset.blob.save(f"{asset.id}.{_ext_for(ct)}", ContentFile(img_bytes), save=True)
    return asset


def store_attachment_upload_image(attachment, data, *, created_by=None):
    """Give an uploaded image its own Asset, so it can be used like any other
    picture (input to ``chat_generate_image`` / ``chat_upscale_image``, the
    lightbox and its "Edit area"). Returns the asset, or ``None`` when the
    attachment is not an image Pillow can open.

    Call it only where the attachment row is created (upload, re-attach, branch):
    the history marker names this asset (``chat.services.attachment_marker``), so
    creating it later for an old upload would rewrite an earlier message.
    """
    import io

    from PIL import Image, ImageOps

    from chat.services import SUPPORTED_IMAGE_TYPES

    if attachment.content_type not in SUPPORTED_IMAGE_TYPES or not data:
        return None
    try:
        with Image.open(io.BytesIO(data)) as im:
            width, height = ImageOps.exif_transpose(im).size
    except Exception:
        return None
    asset = store_attachment_image(
        attachment,
        img_bytes=data,
        content_type=attachment.content_type,
        alt_text=attachment.original_filename or "",
        created_by=created_by,
    )
    if asset.width != width or asset.height != height:
        asset.width, asset.height = width, height
        asset.save(update_fields=["width", "height"])
    return asset


def attachment_image_asset_ids(attachment_ids) -> dict:
    """``{attachment id: asset id}`` for the uploaded images among
    *attachment_ids* (see ``store_attachment_upload_image``). Pictures extracted
    from a pdf/docx/pptx upload are not included: only an image attachment's own
    asset."""
    from chat.models import Asset

    ids = [i for i in attachment_ids if i]
    if not ids:
        return {}
    rows = (
        Asset.objects.filter(
            attachment_id__in=ids,
            attachment__content_type__startswith="image/",
            role=Asset.ROLE_EMBEDDED,
            kind=Asset.KIND_IMAGE,
        )
        .order_by("created_at")
        .values_list("attachment_id", "id")
    )
    out: dict = {}
    for att_id, asset_id in rows:
        out.setdefault(att_id, asset_id)
    return out


class AttachmentImageDescriber(EmbeddedImageDescriberBase):
    """Chat/meeting-attachment arm of the shared two-phase image describer
    (``documents.services.image_assets``): pictures extracted from an uploaded
    docx/pdf/pptx become ``role=embedded`` Assets owned by the attachment and are
    described concurrently after the extraction walk.

    Model: the user's preference cascade (``chat.services.resolve_vision_model``)
    resolved once per attachment, ``""`` when the user has no vision model
    (pictures are still stored, with format-only labels). Org cache: keyed by
    the uploader's org, shared with data rooms, so a picture already described
    anywhere in the org costs no call. Cap: ``CHAT_ATTACHMENT_MAX_DESCRIBED_IMAGES``
    unique pictures (data rooms: ``DOCUMENT_MAX_DESCRIBED_IMAGES``). A re-processed
    attachment reuses its existing rows (``store_attachment_image(dedupe=True)``)
    and never re-describes one that already has a real description.
    """

    def __init__(self, attachment, user, *, model=None, max_described=None):
        from django.conf import settings

        from accounts.models import get_user_org
        from chat.services import image_description_level, resolve_vision_model  # call-time: tests patch it

        org = get_user_org(user) if user is not None else None
        if model is None:
            model = (resolve_vision_model(user) if user is not None else None) or ""
        if max_described is None:
            max_described = getattr(settings, "CHAT_ATTACHMENT_MAX_DESCRIBED_IMAGES", 50)
        super().__init__(
            user=user,
            org_id=org.id if org is not None else None,
            model=model,
            max_described=max_described,
            label=f"attachment_id={attachment.id}",
            conversation_id=str(attachment.thread_id),
            thinking_level=image_description_level(user, model),
        )
        self.attachment = attachment

    def _store_asset(self, *, img_bytes, content_type, sha, description, alt_text):
        return store_attachment_image(
            self.attachment,
            img_bytes=img_bytes,
            content_type=content_type,
            description=description,
            alt_text=alt_text,
            created_by=self.uploaded_by,
            # A re-processed attachment reuses its rows instead of double-storing.
            dedupe=True,
        )


def _describe_and_store_sink(store, user, *, max_described, model=None, conversation_id=None, progress=None):
    """Body of the canvas import sink (``canvas_asset_sink``): describe each
    picture inline (capped, one blocking vision call per occurrence) then persist
    via *store*, a ``(img_bytes, content_type, description, alt_text)`` -> asset
    callable. Emits a ``[[image:uuid|Image N: desc]]`` token. Attachments use
    the concurrent ``AttachmentImageDescriber`` instead."""
    from chat.services import describe_image

    def sink(image, idx: int) -> str:
        ct = image.content_type or "application/octet-stream"
        with image.open() as f:
            img_bytes = f.read()
        if progress is not None:
            try:
                progress("describing_images", idx, 0)
            except Exception:
                logger.debug("canvas import progress callback failed", exc_info=True)

        description = ""
        if idx <= max_described:
            try:
                description = describe_image(
                    img_bytes, ct, user, alt_text=image.alt_text, model=model,
                    conversation_id=conversation_id,
                ) or ""
            except Exception:
                logger.exception("Failed to describe embedded image")
        if not description:
            fmt = ct.split("/")[-1].upper().lstrip("X-")
            description = f"{fmt} image" if fmt else "image"

        asset = store(img_bytes, ct, description, image.alt_text or "")
        return image_token(asset.id, f"Image {idx}: {description}")

    return sink


def canvas_asset_sink(canvas, user, *, max_described: int = 25, progress=None):
    """Return a docx/pdf image_sink that stores each embedded image as an
    Asset scoped to *canvas* and emits a ``[[image:uuid|Image N: desc]]``
    token.

    Descriptions (capped at *max_described*) use the user's vision describer;
    beyond that, images are still stored with a format-only label.
    """

    def store(img_bytes, ct, description, alt_text):
        return store_canvas_image(
            canvas,
            img_bytes=img_bytes,
            content_type=ct,
            description=description,
            alt_text=alt_text,
            created_by=user,
            # docx import emits each embedded image once; no cross-image dedupe.
            dedupe=False,
        )

    return _describe_and_store_sink(
        store, user, max_described=max_described, conversation_id=str(canvas.thread_id),
        progress=progress,
    )
