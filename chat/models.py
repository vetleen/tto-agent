from __future__ import annotations

import uuid

from django.conf import settings
from django.db import models
from django.utils import timezone

from chat.loop_defaults import DEFAULT_LOOP_MAX_RUNS
from core.retention import RETENTION_PERIODS


class ChatThread(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    data_rooms = models.ManyToManyField(
        "documents.DataRoom",
        through="ChatThreadDataRoom",
        related_name="chat_threads",
        blank=True,
    )
    skills = models.ManyToManyField(
        "agent_skills.AgentSkill",
        through="ChatThreadSkill",
        related_name="chat_threads",
        blank=True,
    )
    active_canvas = models.ForeignKey(
        "ChatCanvas",
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="+",
    )
    title = models.CharField(max_length=255, blank=True)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="chat_threads",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    is_archived = models.BooleanField(default=False)
    emoji = models.CharField(max_length=8, blank=True, default="")

    # Per-thread LLM model choice. Empty → the user's preferred chat model.
    # A stored model that's no longer allowed falls back by tier; see
    # core.preferences.resolve_thread_model.
    model = models.CharField(max_length=128, blank=True, default="")

    # Automatic model choice state (chat/auto_model.py), its own column so it
    # never races writes to ``metadata``. Keys: enabled (thread is on
    # Automatic), category, model + thinking_level (the last turn's),
    # last_turn_at (ISO) and summary_up_to (the summary cutoff at that turn's
    # end) — the last two decide whether the provider cache is still warm.
    auto_route = models.JSONField(null=True, blank=True)

    # Generic per-thread context bag for features like edit-in-chat.
    # Known keys:
    #   - source_skill_id (str UUID): the skill being edited (or its fork)
    #   - pending_initial_turn (bool): trigger an assistant turn on next load
    metadata = models.JSONField(default=dict, blank=True)

    # Rolling summary of older messages
    summary = models.TextField(blank=True, default="")
    summary_token_count = models.PositiveIntegerField(default=0)
    summary_up_to_message_id = models.UUIDField(null=True, blank=True)
    summary_message_count = models.PositiveIntegerField(default=0)

    # Agent-only append-only scratchpad: the assistant's private working notes,
    # injected into every turn and immune to history windowing/summarization so
    # findings survive aggressive tool-result pruning. Never shown to the user.
    scratchpad = models.TextField(blank=True, default="")

    retain_until = models.DateTimeField(null=True, blank=True, db_index=True)

    def save(self, *args, **kwargs):
        self.retain_until = timezone.now() + RETENTION_PERIODS["chat.ChatThread"]
        update_fields = kwargs.get("update_fields")
        if update_fields is not None:
            if "retain_until" not in update_fields:
                kwargs["update_fields"] = list(update_fields) + ["retain_until"]
        super().save(*args, **kwargs)

    class Meta:
        ordering = ["-updated_at"]
        indexes = [
            models.Index(fields=["created_by", "-updated_at"]),
        ]

    def __str__(self) -> str:
        return self.title or f"Thread {self.id}"


class ChatThreadDataRoom(models.Model):
    thread = models.ForeignKey(
        ChatThread,
        on_delete=models.CASCADE,
        related_name="thread_data_rooms",
    )
    data_room = models.ForeignKey(
        "documents.DataRoom",
        on_delete=models.CASCADE,
        related_name="thread_links",
    )
    attached_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = [("thread", "data_room")]
        ordering = ["attached_at"]

    def __str__(self) -> str:
        return f"{self.thread_id} ↔ {self.data_room_id}"


class ChatThreadSkill(models.Model):
    class AttachedBy(models.TextChoices):
        # UI pill/modal, loop setup, seed threads, branch copies — anything the
        # user did or that was done on the user's behalf.
        USER = "user", "User"
        # chat_skill_attach — the only origin chat_skill_detach may remove.
        AGENT = "agent", "Agent"

    thread = models.ForeignKey(
        ChatThread,
        on_delete=models.CASCADE,
        related_name="thread_skills",
    )
    skill = models.ForeignKey(
        "agent_skills.AgentSkill",
        on_delete=models.CASCADE,
        related_name="thread_skill_links",
    )
    attached_at = models.DateTimeField(auto_now_add=True)
    # Who attached it. Skills the user attached are protected from the agent's
    # detach tool ("clearly the user meant for that skill to be used"); the
    # origin survives UI round-trips (see chat.thread_skills.replace_thread_skills).
    attached_by = models.CharField(
        max_length=8, choices=AttachedBy.choices, default=AttachedBy.USER,
    )

    class Meta:
        unique_together = [("thread", "skill")]
        # Composite ordering: attach order, with id as a deterministic
        # tie-break when several rows are bulk-created in the same request
        # (so prompt order, tool-union, and template collision resolution
        # are stable).
        ordering = ["attached_at", "id"]

    def __str__(self) -> str:
        return f"{self.thread_id} ↔ {self.skill_id}"


class Loop(models.Model):
    """A recurring, scheduled chat turn bound 1:1 to a ChatThread.

    The same ``prompt`` fires on a cadence; each fire runs a full agent turn
    headlessly (see ``chat/loop_service.py``) and persists to the thread, so the
    loop is also a normal, browsable chat. The loop is "stupid": it stores only
    ``next_run`` (when to fire next), recomputed from the fire time after each
    run, never when it last ran.
    """

    class Status(models.TextChoices):
        ACTIVE = "active", "Active"
        PAUSED = "paused", "Paused"

    class HistoryMode(models.TextChoices):
        FRESH = "fresh", "Fresh each run"
        CONVERSATIONAL = "conversational", "Conversational"

    class Cadence(models.TextChoices):
        INTERVAL = "interval", "Interval"
        CLOCK = "clock", "Clock"

    class ClockFrequency(models.TextChoices):
        DAILY = "daily", "Daily"
        WEEKDAYS = "weekdays", "Weekdays"
        WEEKLY = "weekly", "Weekly"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    thread = models.OneToOneField(
        ChatThread, on_delete=models.CASCADE, related_name="loop",
    )
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="loops",
    )

    prompt = models.TextField()
    history_mode = models.CharField(
        max_length=16, choices=HistoryMode.choices, default=HistoryMode.FRESH,
    )

    # --- Schedule: the cadence kind drives next_run; the loop stores only when
    # it should next fire. ---
    cadence_kind = models.CharField(
        max_length=16, choices=Cadence.choices, default=Cadence.INTERVAL,
    )
    interval_seconds = models.PositiveIntegerField(null=True, blank=True)
    clock_time = models.TimeField(null=True, blank=True)
    clock_frequency = models.CharField(
        max_length=16, choices=ClockFrequency.choices, blank=True, default="",
    )
    clock_weekday = models.PositiveSmallIntegerField(
        null=True, blank=True,
    )  # 0=Mon … 6=Sun, used when clock_frequency=weekly
    tz = models.CharField(max_length=64, default="UTC")  # resolves clock times

    next_run = models.DateTimeField(db_index=True)

    # --- Run limits / state ---
    # Optional run cap. New loops default to a finite safety cap; NULL remains
    # an explicit "unlimited" opt-out. A positive integer makes the loop
    # auto-pause once ``runs_completed`` reaches it.
    max_runs = models.PositiveIntegerField(
        null=True, blank=True, default=DEFAULT_LOOP_MAX_RUNS,
    )
    runs_completed = models.PositiveIntegerField(default=0)
    status = models.CharField(
        max_length=8, choices=Status.choices, default=Status.ACTIVE, db_index=True,
    )

    # Reentrancy lock — the tick-and-scan task claims a loop via an atomic CAS
    # on (running=False → True) so a still-running turn is never double-fired.
    running = models.BooleanField(default=False)
    locked_at = models.DateTimeField(null=True, blank=True)

    # Output / unread tracking
    last_result_at = models.DateTimeField(null=True, blank=True)
    last_seen_at = models.DateTimeField(null=True, blank=True)

    consecutive_errors = models.PositiveIntegerField(default=0)

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["status", "next_run"]),
            models.Index(fields=["created_by", "-last_result_at"]),
        ]

    def __str__(self) -> str:
        return f"Loop {self.id} ({self.status})"

    @property
    def is_unread(self) -> bool:
        """A loop is unread when it produced a result the owner hasn't opened."""
        if not self.last_result_at:
            return False
        return self.last_seen_at is None or self.last_result_at > self.last_seen_at

    @property
    def schedule_label(self) -> str:
        """Human-readable cadence, e.g. 'Every 6 hours' or 'Weekdays at 09:00'."""
        if self.cadence_kind == self.Cadence.INTERVAL and self.interval_seconds:
            secs = self.interval_seconds
            if secs % 86400 == 0:
                n = secs // 86400
                unit = "day" if n == 1 else "days"
            elif secs % 3600 == 0:
                n = secs // 3600
                unit = "hour" if n == 1 else "hours"
            else:
                n = max(1, secs // 60)
                unit = "minute" if n == 1 else "minutes"
            return f"Every {n} {unit}"
        if self.cadence_kind == self.Cadence.CLOCK and self.clock_time:
            t = self.clock_time.strftime("%H:%M")
            if self.clock_frequency == self.ClockFrequency.WEEKLY:
                days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
                day = days[self.clock_weekday] if self.clock_weekday is not None else "weekly"
                return f"{day}s at {t}"
            if self.clock_frequency == self.ClockFrequency.WEEKDAYS:
                return f"Weekdays at {t}"
            return f"Daily at {t}"
        return "—"


class ChatMessage(models.Model):
    class Role(models.TextChoices):
        SYSTEM = "system", "System"
        USER = "user", "User"
        ASSISTANT = "assistant", "Assistant"
        TOOL = "tool", "Tool"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    thread = models.ForeignKey(
        ChatThread,
        on_delete=models.CASCADE,
        related_name="messages",
    )
    role = models.CharField(max_length=10, choices=Role.choices)
    content = models.TextField()
    tool_call_id = models.CharField(max_length=255, null=True, blank=True)
    metadata = models.JSONField(default=dict, blank=True)
    token_count = models.PositiveIntegerField(default=0)
    is_redacted = models.BooleanField(default=False)
    # Server-injected messages that should be sent to the LLM but not rendered
    # in the chat UI (e.g. seed messages from "edit skill in chat").
    is_hidden_from_user = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at"]
        indexes = [
            models.Index(fields=["thread", "created_at"]),
        ]

    def save(self, *args, **kwargs):
        if not self.token_count and self.content and not self.is_redacted:
            from core.tokens import count_tokens

            self.token_count = count_tokens(self.content)
        super().save(*args, **kwargs)

    def __str__(self) -> str:
        return f"{self.role}: {self.content[:50]}"


class ChatAttachment(models.Model):
    class ProcessingState(models.TextChoices):
        """Worker-side processing (text extraction, page count, slide renders).

        A turn is held until every attachment on its message leaves PENDING
        (chat/consumers.py ``_wait_for_attachments``). READY is the model default
        so legacy rows and ORM-created rows never hold a turn; only the upload
        view and the meetings copy set PENDING and dispatch the task.
        """

        PENDING = "pending", "Processing"
        READY = "ready", "Ready"
        FAILED = "failed", "Failed"

    class PageRenderState(models.TextChoices):
        """Per-slide image renders for pptx attachments (mirrors
        documents.DataRoomDocumentVersion.PageRenderState)."""

        NONE = "none", "Not rendered"
        PENDING = "pending", "Rendering"
        PARTIAL = "partial", "Partially rendered"
        READY = "ready", "Rendered"
        SKIPPED = "skipped", "Skipped"
        FAILED = "failed", "Failed"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    message = models.ForeignKey(
        ChatMessage,
        on_delete=models.CASCADE,
        related_name="attachments",
        null=True,
        blank=True,
    )
    thread = models.ForeignKey(
        ChatThread,
        on_delete=models.CASCADE,
        related_name="attachments",
    )
    uploaded_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
    )
    file = models.FileField(upload_to="chat_attachments/%Y/%m/", max_length=500)
    original_filename = models.CharField(max_length=255)
    content_type = models.CharField(max_length=100)
    size_bytes = models.PositiveIntegerField()
    # Cached text extracted from a docx/pdf/pptx attachment (with inline
    # [[image:uuid|...]] tokens for any embedded images persisted as
    # attachment-owned Assets). Populated by the processing task
    # (chat/attachment_processing.py) right after upload; the turn-time path
    # extracts lazily only as a fallback. Empty for images/text.
    extracted_content = models.TextField(blank=True, default="")
    # PDF page count / pptx slide count. Null = unknown / not applicable.
    page_count = models.PositiveIntegerField(null=True, blank=True)
    processing_state = models.CharField(
        max_length=10,
        choices=ProcessingState.choices,
        default=ProcessingState.READY,
        db_index=True,
    )
    processing_error = models.TextField(blank=True, default="")
    # Slide renders (pptx only): Asset rows with role=page_render owned by this
    # attachment. ``ready`` is only set by the task after the render finishes,
    # is skipped (over CHAT_ATTACHMENT_RENDER_MAX_SLIDES) or fails.
    page_render_state = models.CharField(
        max_length=10,
        choices=PageRenderState.choices,
        default=PageRenderState.NONE,
    )
    # A file split out of an uploaded .eml/.msg (chat/email_attachments.py): the
    # email row it came from, and its 1-based position among that email's
    # attachments (documents.services.email_split.EmailPart.ordinal). Children are
    # ordinary attachments; the link only groups the composer pill, follows the
    # email on reattach/branch, and lets the email's text name them.
    parent = models.ForeignKey(
        "self",
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="children",
    )
    email_ordinal = models.PositiveSmallIntegerField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at"]
        indexes = [
            models.Index(fields=["thread", "created_at"]),
            models.Index(fields=["message"]),
        ]

    def __str__(self) -> str:
        return f"Attachment {self.original_filename} ({self.id})"


class ChatCanvas(models.Model):
    thread = models.ForeignKey(
        ChatThread, on_delete=models.CASCADE, related_name="canvases"
    )
    title = models.CharField(max_length=255, blank=True, default="Untitled document")
    content = models.TextField(blank=True, default="")
    accepted_checkpoint = models.ForeignKey(
        "CanvasCheckpoint",
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="+",
    )
    # DEPRECATED (2026-10-15): no longer read or written. Canvas text is never
    # injected into the prompt any more — the model reads canvases on demand with
    # canvas_read — so "active" has no meaning for the model. The columns and
    # their index stay until a later migration drops them.
    is_active = models.BooleanField(default=False)
    last_activated_at = models.DateTimeField(null=True, blank=True)
    # sha256 of the content the agent last SAW: set by canvas_read (any range) and
    # by the agent's own canvas_write / canvas_edit. "" = never read by the agent.
    # Compared with the current content's sha when the per-turn canvas list is
    # built ("changed since you last read it"). NOT set by document/attachment/
    # template opens, canvas_paste_user_text, imports or user saves — the agent
    # has not seen that text. See chat.services.record_agent_canvas_view.
    # db_default too (for both sha columns): during a release, migration 0053 runs
    # while old dynos still serve, and their INSERTs omit these columns.
    agent_seen_sha = models.CharField(max_length=64, blank=True, default="", db_default="")
    # Token count of ``content`` as of ``content_sha``: a sha-keyed cache, so a
    # mismatch at prompt-build time triggers a recount and no write path has to
    # remember to invalidate it (chat.services.canvas_prompt_entry).
    content_sha = models.CharField(max_length=64, blank=True, default="", db_default="")
    token_count = models.PositiveIntegerField(null=True, blank=True)
    # Consecutive blocked (GDPR Art 9/10) sync saves of this canvas to a data room.
    # Reset on a successful save and after the agent's retry budget is exhausted (then
    # the doc is deferred to a quarantined draft and the user is warned). See
    # CanvasSaveToDocumentTool / documents.services.sync_scan.
    dr_save_attempts = models.PositiveSmallIntegerField(default=0)
    # Original length when the content was cut to CANVAS_MAX_CHARS on the way in
    # (document/attachment open, import, oversized write); None = complete. A full
    # rewrite that fits clears it. canvas_save_to_document requires the agent to
    # acknowledge it before overwriting a document. See chat.services.clip_to_canvas.
    truncated_from_chars = models.PositiveIntegerField(null=True, blank=True)
    # The data-room document this canvas was opened from (document_open_to_canvas).
    source_document = models.ForeignKey(
        "documents.DataRoomDocument",
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="+",
    )
    # Soft delete: a non-null timestamp hides the canvas from the agent (prompt +
    # tool lookups) and the UI tabs, as if deleted, while preserving content and
    # version history for an Undo/restore. Enumeration/lookup sites filter on
    # deleted_at__isnull=True; see chat.services.soft_delete_canvas / restore_canvas.
    deleted_at = models.DateTimeField(null=True, blank=True, db_index=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["created_at"]
        constraints = [
            # Titles are unique only among *live* canvases, so a soft-deleted
            # canvas keeps its title without blocking a new one that reuses it.
            models.UniqueConstraint(
                fields=["thread", "title"],
                condition=models.Q(deleted_at__isnull=True),
                name="unique_canvas_title_per_thread",
            ),
        ]
        indexes = [
            models.Index(fields=["thread", "created_at"]),
            models.Index(fields=["thread", "is_active", "-last_activated_at"]),
        ]

    def __str__(self):
        return f"Canvas for thread {self.thread_id}: {self.title}"


class CanvasCheckpoint(models.Model):
    class Source(models.TextChoices):
        ORIGINAL = "original", "Original"
        AI_EDIT = "ai_edit", "AI Edit"
        USER_SAVE = "user_save", "User Save"
        IMPORT = "import", "Import"
        RESTORE = "restore", "Restore"
        REDACTED = "redacted", "Redacted"

    canvas = models.ForeignKey(
        ChatCanvas, on_delete=models.CASCADE, related_name="checkpoints"
    )
    title = models.CharField(max_length=255, blank=True, default="")
    content = models.TextField(blank=True, default="")
    source = models.CharField(max_length=20, choices=Source.choices)
    description = models.CharField(max_length=255, blank=True, default="")
    order = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["order"]
        indexes = [models.Index(fields=["canvas", "order"])]

    def __str__(self):
        return f"Checkpoint #{self.order} ({self.source}) for canvas {self.canvas_id}"


class SlideSet(models.Model):
    """An AI-authored slide deck owned by a chat thread — the canvas's sibling.

    ``content`` holds the WHOLE deck as JSON (see chat.slides.schema): slides
    live as a JSON array inside it, NOT as rows, so the assistant edits one
    canonical text document (chat.slides.schema.canonical_deck_text) exactly as
    it edits a canvas, and stable per-slide ids live inside the JSON. Soft
    delete + the partial-unique title mirror ChatCanvas.
    """

    thread = models.ForeignKey(
        ChatThread, on_delete=models.CASCADE, related_name="slide_sets"
    )
    title = models.CharField(max_length=255, blank=True, default="Untitled deck")
    content = models.JSONField(default=dict, blank=True)
    # Which registered base template .pptx the builder opens (theme scheme +
    # font slots). See chat.slides.pptx_build / template_gen.
    base_template = models.CharField(max_length=100, blank=True, default="wilfred_default")
    is_active = models.BooleanField(default=False)
    last_activated_at = models.DateTimeField(null=True, blank=True)
    # What the agent last saw of each slide: {slide_id: {"h": slide_seen_hash,
    # "w": iso time of the agent's last write to it}}. Stamped only by the deck
    # tools that return or write slide JSON (chat.slides.service.
    # record_agent_slide_view); drives the outline's "changed since you read it"
    # and unaddressed-comment flags. The deck sibling of ChatCanvas.agent_seen_sha.
    agent_seen = models.JSONField(default=dict, blank=True)
    # Number of slides in ``content``, kept by save() so the per-turn deck list
    # never loads the decks' JSON to count them. None = written before the column
    # (or by an old dyno during a release): active_deck_for_prompt heals it.
    slide_count = models.PositiveSmallIntegerField(null=True, blank=True)
    # Token count of the canonical deck JSON as of ``content_sha`` — the sha-keyed
    # cache ChatCanvas has, so no write path has to invalidate it
    # (chat.slides.service.deck_token_count).
    content_sha = models.CharField(max_length=64, blank=True, default="", db_default="")
    token_count = models.PositiveIntegerField(null=True, blank=True)
    deleted_at = models.DateTimeField(null=True, blank=True, db_index=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["created_at"]
        constraints = [
            models.UniqueConstraint(
                fields=["thread", "title"],
                condition=models.Q(deleted_at__isnull=True),
                name="unique_slideset_title_per_thread",
            ),
        ]
        indexes = [
            models.Index(fields=["thread", "created_at"]),
            models.Index(fields=["thread", "is_active", "-last_activated_at"]),
        ]

    def __str__(self):
        return f"SlideSet for thread {self.thread_id}: {self.title}"

    @staticmethod
    def count_slides(content) -> int:
        slides = content.get("slides") if isinstance(content, dict) else None
        return len(slides) if isinstance(slides, list) else 0

    def save(self, *args, **kwargs):
        # Every content write goes through save()/create(); keep slide_count with it.
        update_fields = kwargs.get("update_fields")
        if update_fields is None or "content" in update_fields:
            self.slide_count = self.count_slides(self.content)
            if update_fields is not None:
                kwargs["update_fields"] = [*update_fields, "slide_count"]
        super().save(*args, **kwargs)


class SlideSetCheckpoint(models.Model):
    """Deck version history — mirrors CanvasCheckpoint (guardrail rollback + Undo)."""

    class Source(models.TextChoices):
        ORIGINAL = "original", "Original"
        AI_EDIT = "ai_edit", "AI Edit"
        USER_SAVE = "user_save", "User Save"
        RESTORE = "restore", "Restore"
        REDACTED = "redacted", "Redacted"

    slide_set = models.ForeignKey(
        SlideSet, on_delete=models.CASCADE, related_name="checkpoints"
    )
    title = models.CharField(max_length=255, blank=True, default="")
    content = models.JSONField(default=dict, blank=True)
    source = models.CharField(max_length=20, choices=Source.choices)
    description = models.CharField(max_length=255, blank=True, default="")
    order = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["order"]
        indexes = [models.Index(fields=["slide_set", "order"])]

    def __str__(self):
        return f"SlideSetCheckpoint #{self.order} ({self.source}) for deck {self.slide_set_id}"


class SlideComment(models.Model):
    """A user comment anchored to a slide by its embedded JSON id (not an FK).

    ``status`` = open (unsent), sent (delivered to the assistant as a composed
    user message), or orphaned (the referenced slide id vanished from the deck).
    """

    class Status(models.TextChoices):
        OPEN = "open", "Open"
        SENT = "sent", "Sent"
        ORPHANED = "orphaned", "Orphaned"

    slide_set = models.ForeignKey(
        SlideSet, on_delete=models.CASCADE, related_name="comments"
    )
    slide_id = models.CharField(max_length=32)
    author = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True
    )
    text = models.TextField()
    status = models.CharField(
        max_length=10, choices=Status.choices, default=Status.OPEN, db_index=True
    )
    created_at = models.DateTimeField(auto_now_add=True)
    # When the comment was sent to the assistant. A sent comment counts as
    # unaddressed in the agent's deck outline until the agent writes its slide.
    sent_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["created_at"]
        indexes = [models.Index(fields=["slide_set", "slide_id"])]

    def __str__(self):
        return f"SlideComment on {self.slide_id} ({self.status})"


class SlideRenderRun(models.Model):
    """Dispatch+poll status row for a worker render — mirrors SubAgentRun-lite.

    The main-agent ``slides_preview_slide`` tool creates one, dispatches
    ``render_deck_task``, and polls ``status`` (exactly like a synchronous
    sub-agent). ``result`` carries the finished payload the poller/consumer reads.
    """

    class Purpose(models.TextChoices):
        AGENT_PREVIEW = "agent_preview", "Agent preview"
        USER_PREVIEW = "user_preview", "User preview"
        PDF_EXPORT = "pdf_export", "PDF export"

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        RUNNING = "running", "Running"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    slide_set = models.ForeignKey(
        SlideSet, on_delete=models.CASCADE, related_name="render_runs"
    )
    purpose = models.CharField(max_length=16, choices=Purpose.choices)
    # Requested slide ids; empty list = the whole deck.
    slide_ids = models.JSONField(default=list, blank=True)
    status = models.CharField(
        max_length=10, choices=Status.choices, default=Status.PENDING, db_index=True
    )
    error = models.TextField(blank=True, default="")
    # Completed payload: {"slides": [{"slide_id","asset_id","width","height","page"}],
    # "pdf_asset_id": <uuid|null>, "warnings": [...]}.
    result = models.JSONField(default=dict, blank=True)
    celery_task_id = models.CharField(max_length=255, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        indexes = [
            models.Index(fields=["slide_set", "created_at"]),
            models.Index(fields=["status", "created_at"]),
        ]

    def __str__(self):
        return f"SlideRenderRun {self.id} ({self.purpose}/{self.status})"


class SlideRender(models.Model):
    """Per-slide render cache: one live PNG Asset per slide, keyed by content hash.

    When a slide's ``content_hash`` (chat.slides.schema.slide_content_hash) is
    unchanged and its asset is alive, the worker skips re-rendering it — which is
    why an agent-previewed deck costs ~nothing at the turn-end user render.
    """

    slide_set = models.ForeignKey(
        SlideSet, on_delete=models.CASCADE, related_name="renders"
    )
    slide_id = models.CharField(max_length=32)
    content_hash = models.CharField(max_length=64)
    asset = models.ForeignKey(
        "Asset", on_delete=models.SET_NULL, null=True, blank=True, related_name="+"
    )
    width = models.PositiveIntegerField(default=0)
    height = models.PositiveIntegerField(default=0)
    rendered_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["slide_set", "slide_id"], name="unique_slide_render_per_slide"
            ),
        ]
        indexes = [models.Index(fields=["slide_set", "slide_id"])]

    def __str__(self):
        return f"SlideRender {self.slide_set_id}/{self.slide_id}"


class SubAgentRun(models.Model):
    class Status(models.TextChoices):
        PENDING = "pending"
        RUNNING = "running"
        COMPLETED = "completed"
        FAILED = "failed"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    thread = models.ForeignKey(ChatThread, on_delete=models.CASCADE, related_name="subagent_runs")
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="subagent_runs")
    status = models.CharField(max_length=10, choices=Status.choices, default=Status.PENDING)

    # Task spec
    prompt = models.TextField()
    # The orchestrator's one-line ``reason`` for the spawn — shown to the user in
    # the sub-agent panel (never sent to the sub-agent itself).
    reason = models.CharField(max_length=500, blank=True, default="")
    skill_slug = models.CharField(max_length=64, blank=True)
    # Model quality: "low" / "medium" / "high" (core.preferences.SUBAGENT_TIERS).
    model_tier = models.CharField(max_length=10, default="medium")
    model_used = models.CharField(max_length=128, blank=True)
    # Round budget the orchestrator picked ("quick" / "standard" / "deep",
    # chat.subagent_service.ROUND_BUDGETS) and how it went: model calls made
    # (the forced final call included), whether the budget ran out, which
    # forces a tool-less final reply and the result header says so, and why the
    # tool loop stopped (``answered`` / ``budget`` / ``truncation`` /
    # ``cancelled``, the pipeline's ``loop_stop``) — a truncation stop also
    # forces the final reply and the header says so.
    # NOT NULL columns added after 2026-10-20 carry a db_default so the old
    # code still serving during a rolling deploy can insert rows.
    round_budget = models.CharField(max_length=10, default="standard", db_default="standard")
    rounds_used = models.PositiveIntegerField(null=True, blank=True)
    budget_exhausted = models.BooleanField(default=False, db_default=False)
    stop_reason = models.CharField(max_length=16, blank=True, default="", db_default="")
    # Continuation (chat_subagent_continue): a new run that picks up a finished
    # run's task with its canvas, scratchpad and final reply. chain_depth counts
    # the continuations before this run (0 = the original); the orchestrator's
    # extra direction for this continuation, if any, is in
    # continuation_instructions.
    continued_from = models.ForeignKey(
        "self", null=True, blank=True, on_delete=models.SET_NULL, related_name="continuations",
    )
    chain_depth = models.PositiveSmallIntegerField(default=0, db_default=0)
    continuation_instructions = models.TextField(blank=True, default="", db_default="")
    # Heartbeat: bumped (throttled) while the run makes progress — a round
    # starts, a tool call finishes, a chunk is streamed, a provider retry wait
    # ticks. The stale-run sweeper fails a RUNNING run only after it has been
    # silent longer than one model request or tool call could legitimately
    # take (chat.subagent_limits.running_silence_limit).
    last_activity_at = models.DateTimeField(null=True, blank=True)
    # Deprecated, unused since 2026-10-20 (the blocking-wait ``timeout`` argument
    # of chat_subagent_create was removed). Kept so a rolling deploy's old dynos
    # can still insert rows; drop in a later release.
    timeout = models.PositiveIntegerField(default=0)

    # Context (copied at creation time)
    data_room_ids = models.JSONField(default=list)
    tool_names = models.JSONField(default=list)

    # Result
    result = models.TextField(blank=True)
    error = models.TextField(blank=True)
    celery_task_id = models.CharField(max_length=255, blank=True)

    # Working canvas: a single durable scratch document the sub-agent builds via
    # the subagent_canvas_* tools. Written through on every tool call (so it
    # survives a crash) and returned to the orchestrator alongside ``result``.
    canvas = models.TextField(blank=True)
    canvas_title = models.CharField(max_length=255, blank=True)

    # Private scratchpad: the sub-agent's own append-only working notes
    # (subagent_scratchpad_append). Re-injected into the system prompt every
    # tool-loop iteration so it survives mid-run tool-result pruning. Unlike the
    # canvas it is NOT returned to the orchestrator and is never shown to the
    # user — it is discarded once the run ends (kept here only for durability
    # during the run / a retry).
    scratchpad = models.TextField(blank=True, default="")
    # The sub-agent's own task plan (subagent_task_update):
    # ``[{"id", "title", "status", "order"}, ...]``. Run-scoped, never the
    # thread's ThreadTask rows (those are the orchestrator's); carried over to a
    # continuation like the scratchpad and never shown to the user.
    task_plan = models.JSONField(default=list, blank=True, db_default=[])

    # Read-only copies of the orchestrator's canvases it chose to share
    # (chat_subagent_create ``canvases``): ``[{"title", "content"}, ...]``.
    # Snapshot taken at spawn — a queued or retried run sees the same text —
    # and never refreshed.
    shared_canvases = models.JSONField(default=list, blank=True)
    # Chat attachments the orchestrator shared (chat_subagent_create
    # ``attachments``): ``[{"id": "<attachment pk>", "number": N}, ...]``, N being
    # the thread-wide attachment number. Ids, not a snapshot — files don't change;
    # subagent_attachment_view re-reads the row (and re-checks redaction) per view.
    shared_attachments = models.JSONField(default=list, blank=True)

    # Metrics
    tokens_used = models.PositiveIntegerField(default=0)
    cost_usd = models.FloatField(default=0.0)

    created_at = models.DateTimeField(auto_now_add=True)
    # PENDING runs wait in arrival order for a free system-wide execution slot
    # (SUBAGENT_WORKER_SLOTS). NULL while the run waits in line — it is not in
    # Celery and holds no slot; set when the dispatcher hands it to Celery, from
    # which point it holds a slot until it finishes. See
    # chat.subagent_limits.dispatch_pending_subagents.
    dispatched_at = models.DateTimeField(null=True, blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    # When the orchestrator claimed this run's result for reporting (see
    # ChatConsumer._claim_unreported_subagents). Acts as a lease: a claim
    # older than the lease window whose run is still undelivered is
    # re-claimable.
    reported_at = models.DateTimeField(null=True, blank=True)
    # When the outcome actually reached the orchestrator model: its hidden
    # outcome message was replayed into a turn that persisted a final assistant
    # message (ChatConsumer._mark_subagents_delivered) (or, before 2026-10-20,
    # the blocking chat_subagent_create wait returned it inline). NULL until then — and
    # forever for user-cancelled runs, which never get an outcome message and
    # are never claimable. The per-run marker (not "some later assistant reply")
    # is what keeps an outcome that lands mid-turn from being skipped.
    delivered_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["user", "status"]),
            models.Index(fields=["thread", "-created_at"]),
            # Dispatcher: "oldest waiting run" and the slot counts filter on
            # status over a table that keeps every historical run.
            models.Index(fields=["status", "created_at"]),
        ]

    def __str__(self) -> str:
        return f"SubAgentRun {self.id} ({self.status})"


class ThreadTask(models.Model):
    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        IN_PROGRESS = "in_progress", "In Progress"
        COMPLETED = "completed", "Completed"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    thread = models.ForeignKey(ChatThread, on_delete=models.CASCADE, related_name="tasks")
    title = models.CharField(max_length=512)
    status = models.CharField(max_length=12, choices=Status.choices, default=Status.PENDING)
    order = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["order", "created_at"]

    def __str__(self):
        return f"[{self.status}] {self.title[:60]}"


class ThreadChunkUsage(models.Model):
    """Records that a chat thread consumed a specific document chunk during RAG retrieval."""

    thread = models.ForeignKey(
        ChatThread,
        on_delete=models.CASCADE,
        related_name="chunk_usages",
    )
    chunk = models.ForeignKey(
        "documents.DataRoomDocumentChunk",
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="thread_usages",
    )
    document = models.ForeignKey(
        "documents.DataRoomDocument",
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="thread_usages",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["thread", "chunk"],
                name="unique_thread_chunk_usage",
                condition=models.Q(chunk__isnull=False),
            ),
        ]
        indexes = [
            models.Index(fields=["document"], name="threadchunkusage_doc_idx"),
        ]

    def __str__(self) -> str:
        return f"Thread {self.thread_id} used chunk {self.chunk_id}"


class Asset(models.Model):
    """A persisted asset: either binary bytes (an image) or a blob-less reference
    to a data-room document version. Backs both inline-image tokens
    (``[[image:uuid]]``) and file-download tokens (``[[file:uuid]]``); ``kind``
    distinguishes the two reference flavours so they never share a row.

    Scoped to exactly one owner — a data-room document version, a canvas, a
    chat message, a chat thread, a slide set, or a chat attachment — via the
    nullable FKs below (enforced by a CheckConstraint). Thread ownership exists
    for tool-generated images: the assistant message isn't persisted until after
    the turn streams, but a tool must mint a stable asset id mid-run (so the
    model can embed its token), and the thread always exists at that point.
    Attachment ownership covers pictures extracted from an uploaded file and
    its rendered slides; both are deleted with the attachment.
    Lives in the chat app (not documents) so every FK points chat -> documents
    or within chat, avoiding a migration cycle (documents must not depend on chat).
    """

    KIND_IMAGE = "image"
    KIND_FILE = "file"

    # What a version-owned image *is*: a picture embedded in the document (the
    # default — tokenized as ``[[image:uuid]]`` in chunk text, shown to users)
    # or a rendered page/slide of the document (``page_render``: agent-only,
    # never tokenized, served to the model by document_view_native).
    ROLE_EMBEDDED = "embedded"
    ROLE_PAGE_RENDER = "page_render"
    # A thread-owned edit mask the user painted over an image (binary PNG the
    # size of that image: white = change, black = keep). Input to
    # chat_generate_image only: never tokenized, never shown to users.
    ROLE_MASK = "mask"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)

    # Exactly one owner is set (see Meta.constraints).
    version = models.ForeignKey(
        "documents.DataRoomDocumentVersion",
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="assets",
    )
    canvas = models.ForeignKey(
        "ChatCanvas",
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="assets",
    )
    message = models.ForeignKey(
        "ChatMessage",
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="assets",
    )
    thread = models.ForeignKey(
        "ChatThread",
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="assets",
    )
    slide_set = models.ForeignKey(
        "SlideSet",
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="assets",
    )
    attachment = models.ForeignKey(
        "ChatAttachment",
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name="assets",
    )

    # Empty for a *reference* asset (version-owned, ``role=embedded`` with no
    # bytes of its own): the bytes live on the data-room version's native file
    # (native_blob / the document's original_file) and are resolved on serve —
    # see image_asset_source / file_asset_source. Version-owned assets that DO
    # carry a blob are extracted embedded pictures and rendered pages
    # (``role=page_render``).
    blob = models.FileField(upload_to="image_assets/%Y/%m/", max_length=500, blank=True)
    content_type = models.CharField(max_length=100)
    # Render/serve mode, only meaningful for reference assets: an inline image
    # (``[[image:]]``) vs a file download (``[[file:]]``). Blob-owning assets are
    # always images. Keeps an image-ref and a file-ref for the SAME version as
    # distinct rows (their dedup queries filter on this).
    kind = models.CharField(
        max_length=8,
        choices=[(KIND_IMAGE, KIND_IMAGE), (KIND_FILE, KIND_FILE)],
        default=KIND_IMAGE,
        db_index=True,
    )
    role = models.CharField(
        max_length=16,
        choices=[
            (ROLE_EMBEDDED, ROLE_EMBEDDED),
            (ROLE_PAGE_RENDER, ROLE_PAGE_RENDER),
            (ROLE_MASK, ROLE_MASK),
        ],
        default=ROLE_EMBEDDED,
        db_index=True,
    )
    # 1-based page/slide number; set only for ``role=page_render`` (unique per
    # version and per attachment, see Meta.constraints — the render task relies
    # on that for idempotent resumes).
    page_number = models.PositiveIntegerField(null=True, blank=True)
    size_bytes = models.PositiveIntegerField(default=0)
    width = models.PositiveIntegerField(null=True, blank=True)
    height = models.PositiveIntegerField(null=True, blank=True)
    # Hex SHA-256 of the bytes — lets the same image dedupe across owners later.
    sha256 = models.CharField(max_length=64, blank=True, default="", db_index=True)
    description = models.TextField(blank=True, default="")
    alt_text = models.CharField(max_length=1024, blank=True, default="")
    # Provenance for assets whose bytes were copied from the web (e.g. an image
    # the assistant viewed via web_image_view and then embedded). Blank for
    # generated or document-extracted assets. Structured fields (rather than
    # relying on the model to write attribution) so the source survives into any
    # canvas/DOCX/PDF the image lands in. Not a URLField: these are external,
    # already-validated URLs and we never want save() to reject a stored asset.
    source_url = models.CharField(max_length=2048, blank=True, default="")
    source_page_url = models.CharField(max_length=2048, blank=True, default="")
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [
            models.Index(fields=["version"]),
            models.Index(fields=["canvas"]),
            models.Index(fields=["thread"]),
            models.Index(fields=["slide_set"]),
            models.Index(fields=["attachment"]),
        ]
        constraints = [
            models.CheckConstraint(
                name="imageasset_exactly_one_owner",
                condition=(
                    models.Q(version__isnull=False, canvas__isnull=True, message__isnull=True, thread__isnull=True, slide_set__isnull=True, attachment__isnull=True)
                    | models.Q(version__isnull=True, canvas__isnull=False, message__isnull=True, thread__isnull=True, slide_set__isnull=True, attachment__isnull=True)
                    | models.Q(version__isnull=True, canvas__isnull=True, message__isnull=False, thread__isnull=True, slide_set__isnull=True, attachment__isnull=True)
                    | models.Q(version__isnull=True, canvas__isnull=True, message__isnull=True, thread__isnull=False, slide_set__isnull=True, attachment__isnull=True)
                    | models.Q(version__isnull=True, canvas__isnull=True, message__isnull=True, thread__isnull=True, slide_set__isnull=False, attachment__isnull=True)
                    | models.Q(version__isnull=True, canvas__isnull=True, message__isnull=True, thread__isnull=True, slide_set__isnull=True, attachment__isnull=False)
                ),
            ),
            models.UniqueConstraint(
                fields=["version", "page_number"],
                condition=models.Q(role="page_render"),
                name="asset_unique_page_render_per_version",
            ),
            models.UniqueConstraint(
                fields=["attachment", "page_number"],
                condition=models.Q(role="page_render"),
                name="asset_unique_page_render_per_attachment",
            ),
        ]

    def __str__(self) -> str:
        return f"Asset {self.id} ({self.content_type})"


class CanvasImportJob(models.Model):
    """One file import into a canvas, run on the worker (chat/canvas_import.py).

    The import view validates the upload, picks/creates the target canvas,
    stores the file here and queues ``process_canvas_import``; the browser polls
    ``canvas_import_status`` (and also gets a best-effort ``canvas.updated``
    push). Deliberately not a ``ChatAttachment``: an import is not something the
    agent should see in the attachment list, and it must not count toward the
    thread's attachment byte budget. The stored file is deleted once the job
    reaches a terminal state.
    """

    class State(models.TextChoices):
        PENDING = "pending", "Pending"
        RUNNING = "running", "Running"
        READY = "ready", "Ready"
        FAILED = "failed", "Failed"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    thread = models.ForeignKey(ChatThread, on_delete=models.CASCADE, related_name="canvas_imports")
    canvas = models.ForeignKey(
        ChatCanvas, on_delete=models.SET_NULL, null=True, blank=True, related_name="+",
    )
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="canvas_imports",
    )
    file = models.FileField(upload_to="canvas_imports/%Y/%m/", max_length=500, blank=True)
    original_filename = models.CharField(max_length=255)
    content_type = models.CharField(max_length=255, blank=True, default="")
    size_bytes = models.PositiveIntegerField(default=0)
    # The view created the target canvas for this import (delete it on failure).
    created_canvas = models.BooleanField(default=False)
    state = models.CharField(max_length=10, choices=State.choices, default=State.PENDING, db_index=True)
    error = models.TextField(blank=True, default="")
    original_chars = models.PositiveIntegerField(null=True, blank=True)
    thread_title = models.CharField(max_length=255, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        indexes = [models.Index(fields=["canvas", "state"])]

    def __str__(self) -> str:
        return f"CanvasImportJob {self.id} ({self.state})"
