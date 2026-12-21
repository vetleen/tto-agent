"""Image generation tool: let the assistant create/edit images via an image model.

``chat_generate_image`` is a chat-domain tool (it doesn't touch data rooms). It
calls the image-generation service, persists the result as a thread-owned
Asset, and returns a ``[[image:uuid|]]`` token the model embeds in its reply
to show the user. The same tool edits/restyles existing images when given
``input_images`` (image tokens it already knows about).
"""

from __future__ import annotations

import base64
import json
import logging
import re
import uuid as _uuid

from pydantic import BaseModel, Field

from llm.tools import ContextAwareTool, ReasonBaseModel, get_tool_registry

logger = logging.getLogger(__name__)

_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


def _result_token_ids(result: dict) -> list[str]:
    """The asset id in a successful image-tool result's ``token`` — the picture
    the call produced, shown as a thumbnail on the call's timeline row whether
    or not the model embeds it in its reply."""
    if result.get("status") != "ok":
        return []
    m = _UUID_RE.search(str(result.get("token") or ""))
    return [m.group(0).lower()] if m else []


class ChatGenerateImageInput(ReasonBaseModel):
    prompt: str = Field(
        description="A vivid, detailed description of the image to generate. "
        "When editing, describe the change you want applied to the input image(s)."
    )
    input_images: list[str] = Field(
        default_factory=list,
        description="Optional image tokens to edit or use as references — paste the "
        "[[image:<uuid>|...]] token(s) of image(s) already in this conversation "
        "(ones you generated, or data-room images you viewed). Leave empty to "
        "generate from scratch.",
    )
    aspect_ratio: str | None = Field(
        default=None,
        description="Optional aspect ratio. One of: '1:1', '2:3', '3:2', '3:4', '4:3', "
        "'4:5', '5:4', '9:16', '16:9', '21:9', '1:4', '4:1', '1:8', '8:1'.",
    )
    size: str | None = Field(
        default=None,
        description="Optional output size: '1K' (default, ~1024 px), '2K' or '4K'. Larger "
        "sizes cost more and take longer — use them only when the user asks for high "
        "resolution or print quality, or the image carries dense small text. Not every "
        "image model offers sizes; the tool says so if not.",
    )
    background: str | None = Field(
        default=None,
        description="Set to 'transparent' for a transparent background (a PNG with alpha) "
        "— logos, icons, cut-outs, art placed on slides. Omit for a normal image. Not "
        "every image model supports it.",
    )
    effort: str | None = Field(
        default=None,
        description="Optional: how hard the image model thinks before drawing — 'minimal' "
        "(fast; simple edits and drafts), 'medium' (default) or 'high' (dense text, "
        "precise multi-object layouts). Omit unless one of those cases applies.",
    )
    mask: str | None = Field(
        default=None,
        description="Only when the user's message carries an '[Edit marked area of "
        "[[image:<uuid>|]] using mask <mask-id>]' marker: pass that <mask-id> here and "
        "that one image token in input_images. Only the area the user marked is changed; "
        "the rest of the image is kept. Describe what should appear in the marked area. "
        "Never invent a mask id.",
    )


class ChatGenerateImageTool(ContextAwareTool):
    """Generate (or edit) an image from a text prompt using the configured image model."""

    name: str = "chat_generate_image"
    section: str = "skills"
    audience: str = "main"
    start_label: str = "Generating image..."
    end_label: str = "Generated image"

    def result_image_ids(self, result: dict) -> list[str]:
        return _result_token_ids(result)

    def end_label_for_result(self, result: dict) -> str | None:
        status = result.get("status")
        if not status:
            return None
        if status == "ok":
            if result.get("masked"):
                return "Edited image area"
            return "Edited image" if result.get("is_edit") else "Generated image"
        return "Image generation failed"

    description: str = (
        "Generate an image from a text prompt. Can also EDIT or restyle an existing "
        "image: pass its [[image:<uuid>|...]] token in input_images along with a prompt "
        "describing the change (you can pass several as references). The generated image "
        "is saved and you get back a token — embed that token in your reply to show it to "
        "the user. Generate ONCE, present the result, and wait for the user's feedback; do "
        "not regenerate or iterate on your own unless the user asks."
    )
    args_schema: type[BaseModel] = ChatGenerateImageInput

    def _run(
        self,
        prompt: str,
        input_images: list[str] | None = None,
        aspect_ratio: str | None = None,
        size: str | None = None,
        background: str | None = None,
        effort: str | None = None,
        mask: str | None = None,
        **kwargs,
    ) -> str:
        from chat.assets import image_token, store_thread_image
        from llm.service.image_generation_service import (
            ImageCapacityError,
            ImageGenerationError,
            get_image_generation_service,
        )

        if not prompt or not prompt.strip():
            raise ValueError("chat_generate_image requires a non-empty 'prompt'")

        context = self.context
        user, model_id, info, thread, setup_error = _tool_setup(context)
        if setup_error:
            return json.dumps({"status": "error", "message": setup_error})

        # Validate against the configured model's capabilities up front so the
        # agent gets an actionable error (and can retry) instead of a provider 400.
        if info is not None:
            aspect_ratio = (aspect_ratio or "").strip() or None
            if aspect_ratio and aspect_ratio not in info.supported_aspect_ratios:
                return json.dumps({
                    "status": "error",
                    "message": (
                        f"Aspect ratio '{aspect_ratio}' isn't supported by the image model. "
                        f"Supported: {', '.join(info.supported_aspect_ratios)}."
                    ),
                })
            if len(input_images or []) > info.max_input_images:
                return json.dumps({
                    "status": "error",
                    "message": (
                        f"Too many input images ({len(input_images)}); the image model "
                        f"accepts at most {info.max_input_images}."
                    ),
                })
            size, background, effort, option_error = _resolve_options(
                info, size, background, effort
            )
            if option_error:
                return json.dumps({"status": "error", "message": option_error})
        else:
            size = background = effort = None

        # Resolve any input images (edit / reference). Skip refs the user can't
        # access or that don't resolve, rather than failing the whole call.
        input_assets = [
            asset
            for asset in (_resolve_asset(ref, user) for ref in input_images or [])
            if asset is not None
        ]
        mask = (mask or "").strip() or None
        if mask:
            # A masked edit: the base image decides the shape, the mask the area.
            mask_input, size, mask_error = _resolve_mask(
                mask, input_assets, info, thread, user, size
            )
            if mask_error:
                return json.dumps({"status": "error", "message": mask_error})
            aspect_ratio = None
            resolved_inputs = [_asset_input(input_assets[0], role="base"), mask_input]
            if resolved_inputs[0] is None:
                return json.dumps(
                    {"status": "error", "message": "The image to edit can no longer be opened."}
                )
        else:
            resolved_inputs = [
                img for img in (_asset_input(asset) for asset in input_assets) if img is not None
            ]

        service = get_image_generation_service()
        try:
            result = service.generate(
                prompt,
                model_id,
                context=context,
                input_images=resolved_inputs or None,
                aspect_ratio=aspect_ratio,
                image_size=size,
                background=background,
                thinking_level=effort,
            )
        except ImageGenerationError as exc:
            return json.dumps({"status": "error", "message": str(exc)})
        except ImageCapacityError:
            logger.warning("chat_generate_image: provider at capacity after retries")
            return _provider_busy_result()
        except Exception as exc:  # transport / API failure
            logger.exception("chat_generate_image failed")
            return json.dumps(
                {"status": "error", "message": f"Image generation failed: {exc}"}
            )

        asset = store_thread_image(
            thread,
            img_bytes=result.img_bytes,
            content_type=result.media_type,
            description=prompt[:500],
            created_by=user,
        )
        token = image_token(asset.id, "")

        # Surface the image to the model too, so it can describe/caption it.
        # Budget-gated: on rejection the image is still stored and embeddable
        # via its token — the model just doesn't get an inline preview.
        preview_attached = True
        if context is not None:
            preview_attached = context.try_add_native_asset(
                {
                    "asset_id": token,
                    "b64": base64.b64encode(result.img_bytes).decode("ascii"),
                    "media_type": result.media_type,
                    "description": prompt[:500],
                }
            )

        message = (
            "Image ready. Embed this token in your reply to show it to the user, "
            "then briefly present it and ask if they'd like any changes — do not "
            f"regenerate unless asked: {token}"
        )
        if not preview_attached:
            message += (
                " (Inline preview not attached — the attachment budget for this "
                "run is exhausted.)"
            )
        return json.dumps(
            {
                "status": "ok",
                "is_edit": result.is_edit,
                "masked": result.masked,
                "token": token,
                "width": result.width,
                "height": result.height,
                "message": message,
            }
        )


# The service has already backed off and retried by the time this is returned,
# so the message steers the agent away from an immediate repeat call.
_PROVIDER_BUSY_MESSAGE = (
    "The image provider is at capacity right now. This call was already retried "
    "for about 30 seconds. Do not call again immediately: finish the other work in "
    "this turn first, then try this image once more, and if it still fails tell "
    "the user it can be retried in a few minutes."
)


def _provider_busy_result() -> str:
    return json.dumps(
        {"status": "error", "message": _PROVIDER_BUSY_MESSAGE, "retryable": True}
    )


def _resolve_options(info, size, background, effort):
    """Normalize and check the optional size / background / effort arguments
    against the configured image model.

    Returns ``(size, background, effort, error)``; a value is ``None`` when the
    model's default applies. ``error`` is an actionable message for the agent
    (drop the argument, or pick a listed value) instead of a provider 400.
    """
    from django.conf import settings

    from llm.image_generation_registry import image_size_allowed

    size = (size or "").strip().upper() or None
    background = (background or "").strip().lower() or None
    effort = (effort or "").strip().lower() or None

    if background in ("opaque", "auto", "none"):
        background = None
    if background and background != "transparent":
        return None, None, None, (
            f"Unknown background '{background}'. Use 'transparent' or omit the argument."
        )
    if background and not info.supports_transparency:
        return None, None, None, (
            "The image model can't produce a transparent background. Omit 'background'."
        )

    if size:
        sizes = info.supported_image_sizes
        if not sizes:
            if size != "1K":
                return None, None, None, (
                    "The image model has one output size (about 1024 px). Omit 'size'."
                )
            size = None
        else:
            max_size = getattr(settings, "IMAGE_MAX_SIZE", "4K")
            allowed = [s for s in sizes if image_size_allowed(s, max_size)]
            if size not in allowed:
                return None, None, None, (
                    f"Size '{size}' isn't available. Supported: {', '.join(allowed)}."
                )

    if effort:
        levels = info.thinking_levels
        if not levels:
            # A hint, not a requirement: a model without levels just draws.
            effort = None
        elif effort not in levels:
            return None, None, None, (
                f"Unknown effort '{effort}'. Supported: {', '.join(levels)}."
            )

    return size, background, effort, None


def _resolve_user(context):
    if context is None:
        return None
    cached = getattr(context, "_cached_user", None)
    if cached is not None:
        return cached
    if not getattr(context, "user_id", None):
        return None
    from django.contrib.auth import get_user_model

    User = get_user_model()
    try:
        return User.objects.get(pk=context.user_id)
    except (User.DoesNotExist, ValueError, TypeError):
        return None


def _resolve_thread(context):
    cid = getattr(context, "conversation_id", None) if context else None
    if not cid:
        return None
    from chat.models import ChatThread

    try:
        return ChatThread.objects.get(pk=_uuid.UUID(str(cid)))
    except (ChatThread.DoesNotExist, ValueError, TypeError):
        return None


def _resolve_asset(ref: str, user, *, role: str | None = None):
    """Resolve an [[image:uuid|...]] token (or bare uuid) to an Asset the user
    may access, or None. ``role`` defaults to an ordinary picture: an edit mask
    or a page render is never a valid image reference."""
    m = _UUID_RE.search(ref or "")
    if not m:
        return None
    from chat.assets import user_can_access_asset
    from chat.models import Asset

    try:
        asset = Asset.objects.get(id=m.group(0))
    except (Asset.DoesNotExist, ValueError):
        return None
    if asset.role != (role or Asset.ROLE_EMBEDDED):
        return None
    if not user_can_access_asset(user, asset):
        return None
    return asset


def _asset_input(asset, *, role: str = "reference"):
    """The asset's bytes as an InputImage, or None when they can't be read."""
    from chat.assets import image_asset_source
    from llm.service.image_generation_service import InputImage

    source, ct = image_asset_source(asset)
    if source is None:
        return None
    try:
        with source.open("rb") as f:
            return InputImage(data=f.read(), mime_type=ct or "image/png", role=role)
    except Exception:
        return None


def _resolve_input_image(ref: str, user):
    """Resolve an [[image:uuid|...]] token (or bare uuid) to an InputImage the
    user may access, or None."""
    asset = _resolve_asset(ref, user)
    return _asset_input(asset) if asset is not None else None


def _resolve_mask(mask_ref, input_assets, info, thread, user, size):
    """Check a masked edit and load its mask.

    Returns ``(mask_input, size, error)``. The mask must be one the user painted
    in this conversation, for an image of the same dimensions as the single
    input image. Without an explicit ``size`` the output follows the base (2K
    for a base larger than 1K), so an edit doesn't shrink the picture.
    """
    from chat.assets import image_asset_size
    from chat.models import Asset

    if info is None or not info.supports_mask:
        return None, size, (
            "The image model can't edit a marked area. Omit 'mask' and describe the "
            "change in the prompt instead."
        )
    if len(input_assets) != 1:
        return None, size, (
            "A marked-area edit takes exactly one image in input_images: the one "
            "named in the user's '[Edit marked area ...]' marker."
        )
    mask_asset = _resolve_asset(mask_ref, user, role=Asset.ROLE_MASK)
    if mask_asset is None or mask_asset.thread_id != thread.id:
        return None, size, (
            "That mask id isn't one from this conversation. Use the id from the "
            "user's '[Edit marked area ...]' marker, or omit 'mask'."
        )
    base_size = image_asset_size(input_assets[0])
    if base_size is None or base_size != (mask_asset.width, mask_asset.height):
        return None, size, (
            "That mask was painted on a different image. Pass the image named in "
            "the same '[Edit marked area ...]' marker."
        )
    if size == "4K":
        return None, size, "A marked-area edit is limited to 2K. Omit 'size'."
    if size is None and base_size[0] * base_size[1] > 1024 * 1024 * 13 // 10:
        size = "2K" if "2K" in info.supported_image_sizes else None
    mask_input = _asset_input(mask_asset, role="mask")
    if mask_input is None:
        return None, size, "The marked area can no longer be opened. Ask the user to mark it again."
    return mask_input, size, None


def _tool_setup(context):
    """Shared start of the image tools: ``(user, model_id, info, thread, error)``."""
    from core.preferences import get_preferences
    from llm.image_generation_registry import get_image_generation_model_info

    user = _resolve_user(context)
    if user is None:
        return None, None, None, None, "No user in context."
    model_id = get_preferences(user).image_model
    if not model_id:
        return user, None, None, None, "Image generation is not enabled for this account."
    thread = _resolve_thread(context)
    if thread is None:
        return user, model_id, None, None, "Could not resolve the conversation."
    return user, model_id, get_image_generation_model_info(model_id), thread, None


class ChatUpscaleImageInput(ReasonBaseModel):
    image: str = Field(
        description="The [[image:<uuid>|...]] token of the image to enlarge (one you "
        "generated, or a data-room image you viewed).",
    )
    size: str = Field(
        default="2K",
        description="Target size: '2K' (default) or '4K'.",
    )


class ChatUpscaleImageTool(ContextAwareTool):
    """Enlarge an existing image to a higher resolution without changing it."""

    name: str = "chat_upscale_image"
    section: str = "skills"
    audience: str = "main"
    start_label: str = "Upscaling image..."
    end_label: str = "Upscaled image"

    def result_image_ids(self, result: dict) -> list[str]:
        return _result_token_ids(result)

    def end_label_for_result(self, result: dict) -> str | None:
        status = result.get("status")
        if not status:
            return None
        return "Upscaled image" if status == "ok" else "Image upscaling failed"

    description: str = (
        "Enlarge an existing image to a higher resolution (2K or 4K) without changing "
        "what it shows — for print, large slides, or when the user asks for a sharper or "
        "bigger version. Pass the image's [[image:<uuid>|...]] token. You get back a new "
        "token; embed it in your reply. To change the picture itself, use "
        "chat_generate_image instead."
    )
    args_schema: type[BaseModel] = ChatUpscaleImageInput

    def _run(self, image: str, size: str = "2K", **kwargs) -> str:
        from django.conf import settings

        from chat.assets import image_token, store_thread_image
        from llm.image_generation_registry import image_size_allowed
        from llm.service.image_generation_service import (
            ImageCapacityError,
            ImageGenerationError,
            get_image_generation_service,
        )

        context = self.context
        user, model_id, info, thread, setup_error = _tool_setup(context)
        if setup_error:
            return json.dumps({"status": "error", "message": setup_error})
        if info is None or not info.supports_upscale:
            return json.dumps(
                {"status": "error", "message": "The image model in use can't upscale images."}
            )

        size = (size or "2K").strip().upper()
        max_size = getattr(settings, "IMAGE_MAX_SIZE", "4K")
        allowed = [
            s for s in info.supported_image_sizes if s != "1K" and image_size_allowed(s, max_size)
        ]
        if size not in allowed:
            return json.dumps({
                "status": "error",
                "message": f"Size '{size}' isn't available. Supported: {', '.join(allowed) or 'none'}.",
            })

        asset = _resolve_asset(image, user)
        source = _asset_input(asset) if asset is not None else None
        if source is None:
            return json.dumps({
                "status": "error",
                "message": "That image wasn't found. Pass an [[image:<uuid>|]] token from this conversation.",
            })

        try:
            result = get_image_generation_service().upscale(
                source, model_id, context=context, image_size=size
            )
        except ImageGenerationError as exc:
            return json.dumps({"status": "error", "message": str(exc)})
        except ImageCapacityError:
            logger.warning("chat_upscale_image: provider at capacity after retries")
            return _provider_busy_result()
        except Exception as exc:  # transport / API failure
            logger.exception("chat_upscale_image failed")
            return json.dumps({"status": "error", "message": f"Image upscaling failed: {exc}"})

        upscaled = store_thread_image(
            thread,
            img_bytes=result.img_bytes,
            content_type=result.media_type,
            description=(asset.description or "")[:500],
            alt_text=asset.alt_text or "",
            created_by=user,
        )
        token = image_token(upscaled.id, "")
        # No inline preview: the picture is the one the model already saw, and a
        # 4K image would spend the turn's attachment budget for nothing.
        return json.dumps({
            "status": "ok",
            "token": token,
            "width": result.width,
            "height": result.height,
            "message": (
                "Upscaled image ready (same picture, higher resolution). Embed this "
                f"token in your reply to show it to the user: {token}"
            ),
        })


# A crop smaller than this is too little for the image model to redraw from.
CROP_MIN_SIDE = 16


class ChatCropImageInput(ReasonBaseModel):
    image: str = Field(
        description="The [[image:<uuid>|...]] token of the image to crop.",
    )
    x: int = Field(description="Left edge of the area, in pixels from the image's left edge.")
    y: int = Field(description="Top edge of the area, in pixels from the image's top edge.")
    width: int = Field(description="Width of the area in pixels.")
    height: int = Field(description="Height of the area in pixels.")


class ChatCropImageTool(ContextAwareTool):
    """Cut a rectangle out of an existing image into a new image (no model call)."""

    name: str = "chat_crop_image"
    section: str = "skills"
    audience: str = "main"
    start_label: str = "Cropping image..."
    end_label: str = "Cropped image"

    def result_image_ids(self, result: dict) -> list[str]:
        return _result_token_ids(result)

    def end_label_for_result(self, result: dict) -> str | None:
        status = result.get("status")
        if not status:
            return None
        return "Cropped image" if status == "ok" else "Image cropping failed"

    description: str = (
        "Cut a rectangle out of an existing image and save it as a new image, unchanged. "
        "Use it to hand the image model just one part of a picture (e.g. one illustration "
        "in a slide mockup, to redraw cleanly with chat_generate_image), or to reuse part "
        "of an image. Coordinates are pixels of that image, origin at the top left; the "
        "tool result that made the image gives its width and height. You get back a new "
        "token and see the crop, so check it caught the right area."
    )
    args_schema: type[BaseModel] = ChatCropImageInput

    def _run(self, image: str, x: int, y: int, width: int, height: int, **kwargs) -> str:
        import io

        from PIL import Image, ImageOps

        from chat.assets import image_asset_source, image_token, store_thread_image
        from core.images import oversized_dimensions

        context = self.context
        user = _resolve_user(context)
        if user is None:
            return json.dumps({"status": "error", "message": "No user in context."})
        thread = _resolve_thread(context)
        if thread is None:
            return json.dumps({"status": "error", "message": "Could not resolve the conversation."})

        not_found = json.dumps({
            "status": "error",
            "message": "That image wasn't found. Pass an [[image:<uuid>|]] token from this conversation.",
        })
        asset = _resolve_asset(image, user)
        if asset is None:
            return not_found
        source, _ct = image_asset_source(asset)
        if source is None:
            return not_found
        try:
            with source.open("rb") as fh:
                raw = fh.read()
        except Exception:
            return not_found
        if oversized_dimensions(raw) is not None:
            return json.dumps({"status": "error", "message": "That image is too large to crop."})

        try:
            with Image.open(io.BytesIO(raw)) as opened:
                fmt = opened.format
                im = ImageOps.exif_transpose(opened)
                im.load()
        except Exception:
            return json.dumps({"status": "error", "message": "That image can't be opened."})

        img_w, img_h = im.size
        if (
            width < CROP_MIN_SIDE or height < CROP_MIN_SIDE
            or x < 0 or y < 0 or x + width > img_w or y + height > img_h
        ):
            return json.dumps({
                "status": "error",
                "message": (
                    f"The area must lie inside the image, which is {img_w} × {img_h} px, and "
                    f"be at least {CROP_MIN_SIDE} px a side. You asked for x={x}, y={y}, "
                    f"width={width}, height={height}."
                ),
            })

        cropped = im.crop((x, y, x + width, y + height))
        buf = io.BytesIO()
        if fmt == "JPEG":
            if cropped.mode not in ("RGB", "L"):
                cropped = cropped.convert("RGB")
            cropped.save(buf, "JPEG", quality=95)
            media_type = "image/jpeg"
        else:
            # PNG keeps an alpha channel, so a transparent cut-out stays transparent.
            cropped.save(buf, "PNG")
            media_type = "image/png"
        img_bytes = buf.getvalue()

        description = f"Crop of: {asset.description}" if asset.description else "Cropped image"
        crop_asset = store_thread_image(
            thread,
            img_bytes=img_bytes,
            content_type=media_type,
            description=description[:500],
            created_by=user,
        )
        token = image_token(crop_asset.id, "")

        preview_attached = True
        if context is not None:
            preview_attached = context.try_add_native_asset(
                {
                    "asset_id": token,
                    "b64": base64.b64encode(img_bytes).decode("ascii"),
                    "media_type": media_type,
                    "description": description[:500],
                }
            )
        message = (
            "Cropped image ready. Pass this token to chat_generate_image in input_images "
            "to redraw or reuse this part; only show it to the user if it helps: "
            f"{token}"
        )
        if not preview_attached:
            message += (
                " (Inline preview not attached — the attachment budget for this "
                "run is exhausted.)"
            )
        return json.dumps({
            "status": "ok",
            "token": token,
            "width": width,
            "height": height,
            "message": message,
        })


_registry = get_tool_registry()
_registry.register_tool(ChatGenerateImageTool())
_registry.register_tool(ChatUpscaleImageTool())
_registry.register_tool(ChatCropImageTool())
