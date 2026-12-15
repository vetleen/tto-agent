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


class ChatGenerateImageTool(ContextAwareTool):
    """Generate (or edit) an image from a text prompt using the configured image model."""

    name: str = "chat_generate_image"
    section: str = "skills"
    audience: str = "main"
    start_label: str = "Generating image..."
    end_label: str = "Generated image"

    def end_label_for_result(self, result: dict) -> str | None:
        status = result.get("status")
        if not status:
            return None
        if status == "ok":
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
        **kwargs,
    ) -> str:
        from chat.assets import image_token, store_thread_image
        from chat.models import ChatThread
        from core.preferences import get_preferences
        from llm.image_generation_registry import get_image_generation_model_info
        from llm.service.image_generation_service import (
            ImageGenerationError,
            get_image_generation_service,
        )

        if not prompt or not prompt.strip():
            raise ValueError("chat_generate_image requires a non-empty 'prompt'")

        context = self.context
        user = _resolve_user(context)
        if user is None:
            return json.dumps({"status": "error", "message": "No user in context."})

        prefs = get_preferences(user)
        model_id = prefs.image_model
        if not model_id:
            return json.dumps(
                {"status": "error", "message": "Image generation is not enabled for this account."}
            )

        thread = _resolve_thread(context)
        if thread is None:
            return json.dumps({"status": "error", "message": "Could not resolve the conversation."})

        # Validate against the configured model's capabilities up front so the
        # agent gets an actionable error (and can retry) instead of a provider 400.
        info = get_image_generation_model_info(model_id)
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
        resolved_inputs = []
        for ref in input_images or []:
            img = _resolve_input_image(ref, user)
            if img is not None:
                resolved_inputs.append(img)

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
                "token": token,
                "width": result.width,
                "height": result.height,
                "message": message,
            }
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


def _resolve_input_image(ref: str, user):
    """Resolve an [[image:uuid|...]] token (or bare uuid) to an InputImage the
    user may access, or None."""
    m = _UUID_RE.search(ref or "")
    if not m:
        return None
    from chat.assets import image_asset_source
    from chat.models import Asset
    from chat.views import _user_can_access_asset
    from llm.service.image_generation_service import InputImage

    try:
        asset = Asset.objects.get(id=m.group(0))
    except (Asset.DoesNotExist, ValueError):
        return None
    if not _user_can_access_asset(user, asset):
        return None
    source, ct = image_asset_source(asset)
    if source is None:
        return None
    try:
        with source.open("rb") as f:
            return InputImage(data=f.read(), mime_type=ct or "image/png")
    except Exception:
        return None


_registry = get_tool_registry()
_registry.register_tool(ChatGenerateImageTool())
