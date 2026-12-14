# Runbook

Operational reference for Wilfred (tto-agent). For dev setup see README.md, for coding conventions see CLAUDE.md.

## Infrastructure

| Component | Role | Config |
|-----------|------|--------|
| **Daphne** | ASGI server (HTTP + WebSocket) | `config/asgi.py` |
| **Postgres** | Primary database + pgvector embeddings | `DATABASE_URL` |
| **Redis** | Celery broker (db 0), Channels/WebSocket (db 0) | `REDIS_URL` |
| **Cache Redis** | Django cache (separate add-on, `allkeys-lru`; falls back to db 1 of `REDIS_URL` when unset) | `CACHE_REDIS_URL` |
| **Celery** | Async task processing (document pipeline, sub-agents, guardrails) | `config/celery.py` |
| **Sentry** | Error tracking + performance monitoring | `SENTRY_DSN` |

## Deployment (Heroku)

**Buildpacks:** apt (first, installs ffmpeg) → Node.js (builds Tailwind CSS) → Python → pgbouncer (`heroku/heroku-buildpack-pgbouncer`, in-dyno connection pooler).

**Procfile:**
```
web:     bin/start-pgbouncer daphne -b 0.0.0.0 -p $PORT --websocket-max-message-size 8388608 --websocket-max-frame-size 8388608 config.asgi:application
worker:  bin/start-pgbouncer celery -A config worker -l info --pool=threads --concurrency=${CELERY_WORKER_CONCURRENCY:-8} -B
release: python manage.py migrate --noinput && python manage.py collectstatic --noinput
```

**WebSocket size limits.** daphne ≥ 4.2.2 drops any incoming WebSocket message or frame
over 1 MiB by default (before that it had no limit — PYSEC-2026-213). Live meeting audio
goes up as 30 s WebM/MP4 chunks (~0.5 MB at browser-default bitrates, server cap
`MEETING_CHUNK_MAX_BYTES` 20 MB), so a high-bitrate browser could cross 1 MiB and get stuck
re-sending the same chunk after every reconnect. The Procfile raises both limits to 8 MiB:
still bounded, with room for audio. Chat messages (75k chars) and canvas saves stay far
below it. The flags need daphne ≥ 4.2.2.

**`bin/start-pgbouncer`** (from the pgbouncer buildpack) wraps the `web` and `worker`
processes so their DB connections go through an in-dyno PgBouncer; `release` stays direct
so migrations don't run through a transaction pooler. See the Database section.

**Worker pool & concurrency.** The worker runs the **threads** pool
(`--pool=threads`), Celery's `ThreadPoolExecutor` backend. It needs no monkeypatching
and no extra dependencies, and — unlike the gevent/eventlet pools — it supports embedded
beat (`-B`, below). Note the Celery 5 invocation order: `-A config` is a **global**
option *before* the `worker` subcommand (`celery -A config worker …`), not after it
(Celery 5 removed `-A` as a worker-subcommand option). Wilfred's tasks are largely
I/O-bound (they wait on LLM / transcription / embedding APIs), so threads overlap many
of them in one process at ~constant RAM while still preempting the partly CPU-bound work
(PDF parsing, rerank, tokenization). That shifts the binding constraint to **database
connections, not RAM**: Django holds one connection per thread, so `--concurrency=N` ≈
up to N connections — but the worker runs behind an in-dyno PgBouncer (see Database), so
those multiplex onto `PGBOUNCER_DEFAULT_POOL_SIZE` real connections rather than counting
1:1 against the cap. Concurrency is driven by the `CELERY_WORKER_CONCURRENCY` config var
(default **8**); with PgBouncer fronting Postgres it can be raised for throughput without
increasing real DB connections — no code change, just `heroku config:set`. Local Windows dev is unaffected: it uses the solo
pool (`config/celery.py:win32` override).

**Sub-agent execution queue.** Sub-agents are the worker's main RSS spike, so how many run
at once is capped separately from thread concurrency by `SUBAGENT_WORKER_SLOTS` (production:
8). Admitted runs (`SUBAGENT_MAX_PER_USER` per user, `SUBAGENT_MAX_SYSTEM` waiting + running
system-wide — the queue depth) wait in arrival order as `SubAgentRun` rows with
`dispatched_at = NULL` and are handed to Celery by `chat.subagent_limits.dispatch_pending_subagents`
whenever a slot frees (on every run's completion, on user cancel, and from the 120 s
`expire_stale_subagent_runs` sweeper as a backstop). The tool tells the orchestrator
"queued (position N)" from the real line. **On a worker R14 day, lowering
`SUBAGENT_WORKER_SLOTS` is the first lever** — it takes effect on the next dispatch, no restart.
Caveat: a worker restart mid-load leaves RUNNING ghosts that hold their slots until the sweeper
expires them. A run is stale once its heartbeat (`SubAgentRun.last_activity_at`, bumped on every
streamed chunk, provider retry wait, round start and tool-call end) has been silent longer than one
step could take: the longer of the model's request timeout and the slowest sub-agent tool timeout,
+ 2 min (~6.5 min on OpenAI/Anthropic and Gemini Flash, 12 min on Gemini 4 Neon/3.1 Pro, whose 600 s
timeout is the whole-generation deadline — per model, `ModelInfo.request_timeout_seconds`;
`chat.subagent_limits.running_silence_limit`). There is no wall-clock
limit: a run is bounded by its round budget (quick 10 / standard 20 / deep 40 rounds), and each
sub-agent tool call by its `timeout_seconds` (a timed-out call is abandoned and logged at WARNING;
its thread's retry and rate-window waits stop at that deadline, and a result that still arrives
later is discarded — timeouts per turn, with when the call eventually returned, are on
`LLMCallLog.tool_timeouts` for recalibrating the timeouts).

**Chat-turn queue (web).** The web dyno has its own, unrelated queue for interactive chat
turns: `chat/turn_gate.py`. At most `CHAT_TURN_MAX_PER_USER` (2) of one user's turns and
`CHAT_TURN_MAX_CONCURRENT` (8) turns overall may stream at once in the Daphne process; a turn
over either cap **queues and starts by itself** when a slot frees, and is never refused. It
gives up after `CHAT_TURN_QUEUE_TIMEOUT_SECONDS` (300) with the ordinary error event asking the
user to send again — keep that at or under 300 s so a timed-out sub-agent continuation is still
re-claimed by the report lease. The user sees the existing spinner relabelled via a `turn.queued`
event, and Stop works throughout.

Unlike the sub-agent and document queues this one is **in-memory and per process**: a slot is
held only for as long as its streaming task is alive and is released in that task's `finally`,
so a stop, a disconnect, an exception or a dyno restart cannot strand one. There is nothing to
sweep and nothing that survives a restart. A slot covers history assembly, streaming and
guardrail finalization; title generation and summarization deliberately run after it is
released. Loop turns run on the worker and are not gated. Because the caps are per process,
scaling web past one dyno multiplies the effective system cap by the dyno count.
`LLM_MAX_CONCURRENT_STREAMS` (20, `llm/service/llm_service.py`) sits one level below as a
backstop and is non-binding while `CHAT_TURN_MAX_CONCURRENT` is lower.

**`-B` embeds Celery beat in the worker.** Beat is the scheduler for periodic tasks
(`CELERY_BEAT_SCHEDULE` in `config/settings.py`, e.g. `expire_stale_subagent_runs`
every 120s) and **must run on exactly one process.** The threads pool supports embedding
it (the gevent/eventlet pools reject `-B`), and it is fine while there is a single worker
dyno. Before scaling the worker to 2+ dynos of the same type — or adding a second worker
process type — move beat to its own process (`beat: celery -A config beat -l info`) and
drop `-B` from the workers, or keep `-B` on exactly one process type that never scales
past one dyno. Otherwise every scheduled task fires once per worker dyno.

**Worker memory (R14) & the levers.** The threads pool is a single long-lived process
whose RSS **plateaus and never reclaims** (no `max-tasks-per-child` — that's prefork-only).
On the 512 MB Basic dyno the worker boots at **~250 MB** idle. Once a *real* workload runs —
a document upload (extract → chunk → embed → guardrails LLM scan over every chunk) and/or a
chat/subagent query — the lazily-imported LLM/ML stack (three provider SDKs, tiktoken,
embeddings, the guardrails classifier, pypdf, and FlashRank/onnxruntime *if* reranking) fully
materializes and the plateau climbs to **~500–510 MB**, tipping just over the cap → sustained
but **benign R14 (Memory quota exceeded)** (the process swaps a few MB; ~100% of quota, far
from the R15 / 300% OOM-kill — tasks complete normally). Measured on production 2026-06-02
with a 116-chunk doc + a multi-turn query: doc-processing + guardrails alone reached **~494 MB
*before* the query**, which then added only ~12 MB → ~506 RSS / ~516 total, sustained R14.
Per-component (measured, prod one-off dyno): the plateau is **runtime materialization, not
code imports** (library imports add only ~24 MB beyond Django boot). The big runtime slice is
**tiktoken's BPE encoding (~80 MB**, loaded on any LLM call that counts tokens), followed by
LLM client pools / embeddings / the guardrails classifier over chunks; **FlashRank is only
~45 MB** (the TinyBERT model + onnxruntime session — *not* the ~100–150 MB earlier estimates
assumed).

- **`MALLOC_ARENA_MAX=2`** (config var on staging + production) caps glibc malloc arenas to
  fight threads-pool fragmentation; it dropped the plateau from ~535–550 to ~500 MB. It is
  read once at process start, so a **worker restart** is required to pick it up.
- **`RERANK_ON_WORKER=false`** (the default) stops FlashRank reranking from running *on the
  worker* (verified: the worker process boots with `RERANK_ENABLED=False`), so the
  ~45 MB FlashRank/onnxruntime chunk (a ~3 MB TinyBERT-L-2 model + onnxruntime session) never
  loads there. **This does not, on its own, get
  a real doc+query workload under 512 MB** — production testing showed the plateau stays
  ~505 MB with rerank off, because the rest of the LLM/ML stack already sums to ~250 MB on top
  of the 250 MB idle. (The earlier "drops to ~360–400" estimate was an artifact of a trivial
  1-chunk test doc that under-loaded those other components.) Its real value is keeping
  FlashRank from stacking *another* ~45 MB on top, which under concurrency would push
  toward the R15 kill — so **keep it off** on the Basic worker. Reranking stays **on for
  main-thread chat**, which runs inline on the web dyno (not memory-constrained). Wired in the
  Procfile, which shadows the worker process's `RERANK_ENABLED` from this var
  (`RERANK_ENABLED=${RERANK_ON_WORKER:-false}`), leaving the app-wide `RERANK_ENABLED` (web)
  untouched. Enable `RERANK_ON_WORKER=true` only after a Standard-2X / 1 GB bump gives
  headroom; toggling requires a worker restart. Trade-off when off: subagent retrieval returns
  hybrid-search (RRF) order without the FlashRank re-ranking pass — slightly less precise
  top-k, but functionally complete; main-chat retrieval is unchanged.

**For durable headroom under real production load the lever is Standard-2X (1 GB), not the
free knobs above** — import-footprint trimming won't move the floor much because the worker is
already ~250 MB idle and the full stack loads on any heavy task. Consistent with the standing
decision: accept benign R14 on staging / low load, revisit Standard-2X before heavy production
load. **Exception — live testing on staging:** bump staging to production size first
(`heroku ps:type web=standard-2x worker=standard-2x -a wilfred-staging`) and downgrade
afterwards (`heroku ps:type web=basic worker=basic -a wilfred-staging`); on Basic the dynos
swap under a realistic walkthrough and uploads hit H12, so the test measures the infrastructure
rather than the feature.

**Deploy flow:** push to `main` on GitHub → `wilfred-staging` auto-builds (release phase runs migrations + collectstatic, then web/worker dynos restart) → verify on staging → `heroku pipelines:promote -a wilfred-staging` ships the same slug to `wilfred-production`. Never `git push heroku main` directly to production — it bypasses staging. See CLAUDE.md > Heroku & Environments for the full pipeline.

**Required config vars:** `DJANGO_SECRET_KEY`, `DJANGO_CSRF_TRUSTED_ORIGINS`, `DJANGO_ALLOWED_HOSTS`, at least one LLM API key (`OPENAI_API_KEY`), `LLM_DEFAULT_MODEL`, `LLM_ALLOWED_MODELS`.

**Auto-provisioned by Heroku add-ons:** `DATABASE_URL` (Heroku Postgres), `REDIS_URL` (Heroku Redis), `CACHE_REDIS_URL` (the second Heroku Redis, attached `--as CACHE_REDIS`).

**Provisioning a fresh app:** `app.json` declares the stack, buildpacks, add-ons, formation, and config-var names, so a new app can be created from the manifest (Heroku "Deploy" button or `heroku` setup) instead of re-running the steps by hand. Buildpacks and config vars are **per-app** — `pipelines:promote` copies only the slug, not these — so each app (staging, production) needs them set once. The pgbouncer buildpack is what provides `bin/start-pgbouncer`; without it the wrapped Procfile lines fail.

**Inbound IP allowlist:** `DJANGO_ALLOWED_IP_RANGES` accepts comma-separated
individual addresses or CIDRs and gates both HTTP and WebSocket access. Empty or
unset disables the gate. Production is restricted to NTNU's verified public range:

```bash
heroku config:set DJANGO_ALLOWED_IP_RANGES=129.241.0.0/16 -a wilfred-production
```

Test a changed range on staging from both an allowed network and an outside
network before setting it on production. Invalid values fail application startup.
For emergency recovery, disable the gate (the config change restarts the web dyno):

```bash
heroku config:unset DJANGO_ALLOWED_IP_RANGES -a wilfred-production
```

### Slide decks (AI-authored PowerPoint) — deploy & rollout

Two halves, both LibreOffice-free and Heroku-ready:

- **Authoring + `.pptx` export** — pure `python-pptx` on the **web** dyno. Users author a deck
  with the assistant and download a real, correct `.pptx`.
- **Slide-preview rendering + PDF export** — on the **worker**, our JSON deck is drawn straight
  to PNGs by **Pillow** (`chat/slides/pillow_render.py`), and the PDF export is those PNGs
  combined with Pillow. **No LibreOffice, no browser, no native render engine** — so it runs
  anywhere (this replaced the LibreOffice pipeline, which never bootstrapped under Heroku's apt
  buildpack). `SLIDE_RENDER_BACKEND` defaults to `pillow`; `libreoffice`/`powerpoint` remain
  opt-in for anyone who wants to render the actual `.pptx` (the `powerpoint` COM backend is the
  local-dev fidelity ground truth used to tune the Pillow output).

Rollout steps:
1. **Global kill-switch.** `SLIDES_ENABLED=true` (default); `false` disables the feature.
2. **Per-org enablement.** The `slide_deck_tools` seed skill is **off by default per
   org**. Enable for a pilot via `org.preferences["skills"]["slide_deck_tools"]["enabled"] = True`.
3. **Verify on staging:** author a deck → the filmstrip fills with rendered previews, the
   `.pptx` and PDF download and open correctly, per-slide comments round-trip, and the agent's
   `slides_preview_slide` returns images it reacts to. Watch worker `sample#memory_rss` on a
   ~30-slide render (Pillow is far lighter than LibreOffice, but confirm headroom).

If a render ever fails, the panel degrades gracefully — a "Slide previews are unavailable"
banner with a prominent **Download .pptx** button, labelled slide placeholders, no stuck
spinners, PDF button hidden — and recovers automatically when rendering works again.

Fidelity note: the preview is Pillow rendering our JSON with the metric-compatible fonts
(Carlito≈Calibri, Caladea≈Cambria), tuned to match PowerPoint's layout. Ground truth for the
downloaded file is still PowerPoint opening the `.pptx`; the fonts keep them close.

### Document render service (Gotenberg)

Uploaded data-room `.pptx` files get one JPEG per slide so the assistant can *see* decks
(`document_view_native` with `pages=`). The rendering (LibreOffice) runs in a separate, stateless
Heroku container app — **`wilfred-render`**, EU, Basic dyno, shared by staging and production —
built from `deploy/gotenberg/` (Dockerfile + heroku.yml; full create/deploy/config/rotate guide in
`deploy/gotenberg/README.md`). The worker (`documents/services/page_render.py`,
task `render_document_pages`) optimizes the deck once, splits it into batches of
`DOCUMENT_RENDER_BATCH_SIZE` slides with python-pptx, POSTs each batch, rasterizes the returned
PDF, and stores `chat.Asset` rows (`role=page_render`). Rendering starts when a version reaches
READY and never blocks searchability; state lives in `DataRoomDocumentVersion.page_render_state`.

- **Deploy the render app:** `git subtree push --prefix deploy/gotenberg heroku-render main`
  (Heroku builds the image; no local Docker). First time: `heroku apps:create wilfred-render
  --region eu --stack container`, set `GOTENBERG_API_BASIC_AUTH_USERNAME/PASSWORD`, `heroku ps:scale
  web=1:basic`. Health: `curl https://<host>/health`.
- **Enable on a main app:** set `DOCUMENT_RENDER_SERVICE_URL`, `DOCUMENT_RENDER_SERVICE_USER`,
  `DOCUMENT_RENDER_SERVICE_PASSWORD` via `heroku api PATCH` (config:set is broken on the dev
  machine) and restart the worker. Empty URL = feature off (tool falls back to extracted text).
  Production config changes are **user-gated** (see CLAUDE.md).
- **Zero retention / security:** nothing persisted on the render app, no addons, no log drains,
  opaque upload names, basic auth over TLS with a long secret (no IP allowlisting exists on the
  common runtime). Rotate by PATCHing the render app, then the consumers, then restarting workers.
- **Limits:** Heroku's router cuts requests at 30 s (H12 → 503) and Gotenberg answers 503 when its
  queue is full; the worker retries with backoff and falls back to single-slide batches. Decks over
  `DOCUMENT_RENDER_MAX_SLIDES` are marked `skipped`. Stuck `pending` renders are re-dispatched by
  `requeue_stale_documents` after 30 min (max 3 attempts → `failed`). Watch
  `heroku logs -a wilfred-render` for `R14` before considering a bigger dyno.
- **Chat / meeting attachments** use the same service through `process_chat_attachment`
  (`chat/attachment_render.py`): uploads are named `a-<attachment uuid>-<batch>.pptx`, decks over
  `CHAT_ATTACHMENT_RENDER_MAX_SLIDES` (50) get text only, and there is no stale sweeper — Celery's
  3 retries bound the attempts, after which the row is `page_render_state=failed` (text still
  works). The chat turn waits for the row (`CHAT_ATTACHMENT_READY_TIMEOUT_SECONDS`, 180 s, extended
  60 s at a time while progress keeps moving, up to `CHAT_ATTACHMENT_READY_MAX_SECONDS`, 300 s) and
  then proceeds with text; a busy render service therefore shows up as "still processing" markers
  on the upload turn, with the slides viewable via `chat_attachment_view` on the next one.
  Embedded pictures are described by the same concurrent describer as data rooms
  (`DOCUMENT_IMAGE_DESCRIBE_CONCURRENCY` calls in flight, org-wide cache `imgdesc:v2:*`, cap
  `CHAT_ATTACHMENT_MAX_DESCRIBED_IMAGES`), and the task publishes its stage to Redis
  (`attprogress:v1:<attachment>`: `extracting` → `describing_images i/N` → `rendering i/N`) for the
  composer pill and the held turn's bubble ("Viewing images 6 of 30…"); a missing key just means
  "Preparing…", it is never an error.

### Rollback

```bash
heroku releases                          # list releases
heroku rollback v42                      # roll back to specific release
heroku run python manage.py showmigrations  # check if migration rollback needed
```

If the release included a migration, rolling back the code without reversing the migration is usually safe (Django migrations are additive — nullable columns, new tables). Only reverse a migration if it removed columns or tables that the rolled-back code needs.

## Dependencies

`requirements.in` lists what we depend on directly (loose or exact, with comments).
`requirements.txt` is **generated**: every package, transitive ones included, pinned with
hashes, so a build installs exactly the reviewed versions and pip refuses any file whose hash
differs (a re-uploaded or poisoned release). The Heroku Python buildpack installs it with plain
`pip install -r requirements.txt`; hashes switch pip into `--require-hashes` mode automatically.
The lock is universal (platform markers), so the same file installs on Heroku Linux and on
Windows/macOS dev machines. Never edit `requirements.txt` by hand.

Recompile after editing `requirements.in` (keeps every existing pin, only resolves what changed):

```bash
uv pip compile requirements.in --universal --python-version 3.13 --generate-hashes --no-header -o requirements.txt
```

Upgrading: name the package, and give it a cooldown so a release from the last 7 days is never
picked (malicious releases such as litellm 1.107.0, 2026-10-21, are usually pulled within hours):

```bash
uv pip compile requirements.in --universal --python-version 3.13 --generate-hashes --no-header -o requirements.txt --upgrade-package <name> --exclude-newer-package "<name>=$(date -u -d '7 days ago' +%Y-%m-%dT%H:%M:%SZ)"
```

Use the per-package `--exclude-newer-package`, not the global `--exclude-newer`: the global one
also applies to every existing pin and silently **downgrades** anything published inside the
window (tried 2026-10-22: 22 pins moved back, Pillow 13 → 12.3). Review the `requirements.txt`
diff (an upgrade can pull new transitive versions, which get no cooldown) before committing, then let staging build and verify it before promoting. `config/tests/test_requirements_lock.py`
fails when the lock is missing hashes or a package from `requirements.in`.

The resolver also produces three PyPy-only lines (`brotlicffi`, `cbor2==5.9.0`,
`u-msgpack-python`); CPython never installs them.

## Celery Tasks

| Task | App | Retries | Time Limit | Purpose |
|------|-----|---------|------------|---------|
| `process_document_task` | documents | 5 | 600s hard / 540s soft | Extract → chunk → embed uploaded documents |
| `run_subagent_task` | chat | 2 | none (bounded by its round budget) | Execute sub-agent runs (slot-gated — see *Sub-agent execution queue*) |
| `scan_document_chunks` | guardrails | 3 | 600s hard / 570s soft | Adversarial content scanning (heuristic + LLM) |
| `transcribe_meeting_chunk_task` | meetings | default | 600s hard / 540s soft | Transcribe a live-meeting audio chunk |
| `transcribe_uploaded_audio_task` | meetings | default | 1800s hard / 1740s soft | Transcribe an uploaded audio file (may be long) |
| `render_document_pages` | documents | 3 | 1800s hard / 1740s soft | Render a READY data-room pptx version's slides to JPEGs via the Gotenberg render service (batches of 8, one conversion in flight per worker; retries busy/unavailable with 30 s → 600 s backoff) |
| `process_chat_attachment` | chat | 3 | 900s hard / 840s soft | Process a pdf/docx/pptx chat or meeting attachment right after upload: text extraction (embedded pictures → attachment-owned Assets), page/slide count, and for decks the slide renders via the render service. The chat turn waits on `ChatAttachment.processing_state` (≤ `CHAT_ATTACHMENT_READY_TIMEOUT_SECONDS`); retries busy/unavailable with 30 s → 300 s backoff |
| `shadow_chunk_scan_nightly` | guardrails | 0 | none (bounded by `GUARDRAIL_SHADOW_MAX_CHUNKS`/`_REVIEWS`) | Beat 02:37 Europe/Oslo (beat crontabs follow Django's `TIME_ZONE`): fills in the pending `ChunkScanShadowResult` rows the chunk scan recorded (production = Decisions) by running the legacy batch classifier on the stored chunk text, and blind-reviews chunks only the legacy classifier flagged (`guardrails/shadow.py`). Resumable: capped rows stay pending. Side-effect free: writes only `ChunkScanShadowRun`/`ChunkScanShadowResult` + its own `LLMCallLog` rows. `GUARDRAIL_SHADOW_ENABLED=false` turns it (and the pending-row writes) off |
| `shadow_classifier_task` | guardrails | 0 | none (one legacy classifier call + at most one reviewer call) | Off-dyno half of the text-classifier shadow (`guardrails/shadow_classifier.py`): the chat-message and identity-field call sites enqueue it from the web dyno with the text and the production (Decisions) outcome; it runs the legacy classifier and records both verdicts in `ClassifierShadowResult` (ids and a hash, never text). The web-content and skill scans shadow inline on the worker instead. Bounded by `CLASSIFIER_SHADOW_MAX_PER_DAY`/`_MAX_REVIEWS_PER_DAY`; `CLASSIFIER_SHADOW_ENABLED=false` turns every inline shadow off |
| `shadow_pii_scan_nightly` | documents | 0 | none (bounded by `PII_SHADOW_MAX_WINDOWS`/`_REVIEWS`) | Beat 02:52 Europe/Oslo: fills in the pending `PIIScanShadowResult` rows the PII scan recorded (production = Decisions): rebuilds each window (skipped when its chunk range drifted), runs the legacy structured classifier, records the version's PII tags and the window's Art. 9/10 review event, and blind-reviews legacy-only gated positives with the PII reviewer (`documents/services/pii_shadow.py`). Side-effect free: writes only `PIIScanShadowRun`/`PIIScanShadowResult` + its own `LLMCallLog` rows. `PII_SHADOW_ENABLED=false` turns it off |

Tasks use exponential backoff on retry, except `run_subagent_task`, which retries after a fixed 30 s: a retrying run keeps holding its sub-agent execution slot, so it must not sit idle for long.

### Stuck/failed tasks

```bash
# Check active/reserved tasks
heroku run celery -A config inspect active
heroku run celery -A config inspect reserved

# Purge all pending tasks (destructive — use only if queue is jammed)
heroku run celery -A config purge
```

A document stuck in PROCESSING usually means the Celery task failed after all retries. Check Sentry for the error, fix the cause, then re-trigger:

```python
# Django shell
from documents.tasks import process_document_task
process_document_task.delay(document_id)
```

## Management Commands

```bash
# Backfill full-text search vectors for existing document chunks
python manage.py backfill_search_vectors
python manage.py backfill_search_vectors --batch-size 200

# Generate LLM descriptions for documents missing them
python manage.py backfill_descriptions
python manage.py backfill_descriptions --doc-ids 30 33

# Enforce data-retention policies. Deletes expired records and redacts old
# LLM logs. Idempotent — safe to run repeatedly. Scheduled daily via Heroku Scheduler.
python manage.py enforce_retention
python manage.py enforce_retention --dry-run
python manage.py enforce_retention --target LLMCallLog   # single target (content redaction)
python manage.py enforce_retention --target LLMCallLogIdentity   # user/reference anonymization

# Chunk-scan shadow comparison (production = Decisions, shadow = the legacy classifier
# since 2026-11; --direction decisions_shadow shows the earlier comparison; see
# shadow_chunk_scan_nightly). Agreement, probability deciles, false-positive rates
# (blind reviewer "allow" share per system), skipped counters and cost.
python manage.py shadow_chunk_scan_report                       # last 7 days up to yesterday
python manage.py shadow_chunk_scan_report --date 2026-10-23 --days 1
python manage.py shadow_chunk_scan_report --days 14 --disagreements   # + live text previews
python manage.py shadow_chunk_scan_report --run 2026-10-23      # run the shadow for that day first (a write: one-off dyno on prod is user-gated)

# Text-classifier shadow (chat message, web content, skill content, identity fields;
# see guardrails/shadow_classifier.py; --direction as above). Same numbers per family, plus the production
# verdict distribution and the shadow's own cost per family.
python manage.py classifier_shadow_report                        # last 7 days up to yesterday, all families
python manage.py classifier_shadow_report --date 2026-10-25 --days 1
python manage.py classifier_shadow_report --family web_content --family chat_message
python manage.py classifier_shadow_report --days 14 --disagreements   # chat rows get a live preview; others ids + hash

# Nightly PII shadow (documents/services/pii_shadow.py; see shadow_pii_scan_nightly;
# --direction as above, plus a window-level comparison in the legacy_shadow direction).
# Version-level agreement per GDPR category (quick max probability vs. the version's
# tags), the Art. 9/10 section (production reviewer on classifier candidates vs. the
# same reviewer on quick-only candidates), skipped counters and cost.
python manage.py pii_shadow_report                              # last 7 days up to yesterday
python manage.py pii_shadow_report --date 2026-10-25 --days 1
python manage.py pii_shadow_report --days 14 --disagreements    # + live previews of the strongest window
python manage.py pii_shadow_report --run 2026-10-25             # run the shadow for that day first (a write: one-off dyno on prod is user-gated)
```

### Data-retention scheduling

`enforce_retention` must run at least daily in staging and production. It handles:

| Target | Retention | Action |
|--------|-----------|--------|
| ChatThread | 365 days after last activity | Delete (cascades messages, attachments, canvases) |
| DataRoom | 365 days after last activity | Delete (cascades documents, chunks) |
| Meeting | 90 days after last activity | Delete (cascades segments, attachments) |
| GuardrailEvent | 180 days | Delete |
| Feedback | 90 days | Delete (removes screenshot from storage) |
| EmailVerificationToken | 1 day | Delete |
| LLMCallLog | 30 days (`LLM_LOG_CONTENT_RETENTION_DAYS`) | Redact content: `prompt`, `raw_output`, `tools` (preserves cost/usage analytics) |
| LLMCallLogIdentity | 365 days (`LLM_LOG_IDENTITY_RETENTION_DAYS`) | Anonymize: `user` → NULL, `run_id`/`trace_id`/`conversation_id`/`document_id`/`data_room_id` cleared; the user's organization is stamped on `org_id` first, so cost still aggregates per organization and model |

LLMCallLog content is also redacted at once when the user, the chat thread, the data-room
document or the data room it belongs to is deleted (`pre_delete` signals in `accounts`, `chat`,
`documents`; the retention deletes above fire them too). Document rows are linked through
`LLMCallLog.document_id`/`data_room_id`, written since 2026-11; older document rows and the
nightly shadow rows (which span documents) are covered by the 30-day redaction only. Meeting
transcription rows hold no transcript text. `error_message` and `response_metadata` are not redacted.

Provisioned via the Heroku Scheduler add-on (one-off setup):

```bash
heroku addons:create scheduler:standard -a wilfred-staging
heroku addons:create scheduler:standard -a wilfred-production
heroku addons:open scheduler -a wilfred-staging     # then add the job in the UI
heroku addons:open scheduler -a wilfred-production  # then add the job in the UI
```

Job definition (same on both apps):

- Command: `python manage.py enforce_retention`
- Frequency: every day at 03:00 UTC
- Dyno size: Standard-1X

Verify after provisioning:

```bash
heroku run python manage.py enforce_retention --dry-run -a wilfred-staging
heroku logs --tail -a wilfred-staging
```

## Database

**Production:** Postgres via `DATABASE_URL` (Heroku add-on). `conn_max_age=0` (close each connection at the end of its request/task) and `disable_server_side_cursors=True` (required by PgBouncer transaction mode).

**Connection pooling (PgBouncer).** The `essential-0` plan caps the database at **20
connections**, shared across every web and worker dyno. To decouple app concurrency from
that cap, the `web` and `worker` processes run behind an **in-dyno PgBouncer**
(`heroku/heroku-buildpack-pgbouncer`, `transaction` pool mode) via the
`bin/start-pgbouncer` wrapper in the Procfile; the `release` dyno stays direct. Real
Postgres connections per dyno are capped by `PGBOUNCER_DEFAULT_POOL_SIZE`, so total real
connections ≈ `2 × pool_size`:

| DB plan | Conn limit | `PGBOUNCER_DEFAULT_POOL_SIZE` |
|---------|-----------|-------------------------------|
| essential-0 | 20 | 5 |
| essential-2 | 40 | 10 |
| standard-0 | 120 | 25 |

Config vars (set **per app** — staging and production separately; `pipelines:promote`
does not copy them): `PGBOUNCER_POOL_MODE=transaction`, `PGBOUNCER_DEFAULT_POOL_SIZE`
(per table), `PGBOUNCER_MAX_CLIENT_CONN=100`, and for log volume
`PGBOUNCER_LOG_CONNECTIONS=0`, `PGBOUNCER_LOG_DISCONNECTIONS=0`, `PGBOUNCER_STATS_PERIOD=600`
(per-connection lines were ~20% of the 10 MB/day Papertrail quota). With PgBouncer in front,
`CELERY_WORKER_CONCURRENCY` can be raised for throughput without increasing real DB
connections (the pool size is the real ceiling). Check live usage with `heroku pg:info`.

**Local dev:** SQLite when `DATABASE_URL` is unset.

**pgvector:** Used for embedding storage and semantic search. Requires Postgres with the pgvector extension. Configured via `PGVECTOR_CONNECTION` (falls back to `DATABASE_URL`).

### Migrations

```bash
heroku run python manage.py showmigrations  # check status
heroku run python manage.py migrate          # apply (also runs automatically on deploy via release phase)
```

### Backups

```bash
heroku pg:backups:capture                   # manual backup
heroku pg:backups:schedules                 # view schedule
heroku pg:backups:restore b001              # restore specific backup
```

## Monitoring

### Sentry

Enabled when `SENTRY_DSN` is set. Graceful no-op otherwise.

- Auto-instruments: Django views, DB queries, template rendering, Celery tasks, Redis ops.
- `RequestIDMiddleware` (`core/middleware.py`) tags Sentry events with Heroku's `X-Request-ID` for log-to-error correlation.
- Celery tasks tagged with `celery_task_id` and `celery_task_name` via `task_prerun` signal.
- Sample rates (`SENTRY_TRACES_SAMPLE_RATE`, `SENTRY_PROFILES_SAMPLE_RATE`) default to 1.0 (100%) for alpha. Lower when traffic grows.
- Custom error pages: `templates/errors/` (404, 403, 500) with bare fallback at `templates/500.html`.

### Logs

```bash
heroku logs --tail                          # all logs
heroku logs --tail --dyno=worker            # celery worker only
heroku logs --tail --source=app             # app logs only (no router/heroku)
```

Log format: `timestamp level logger [request_id] message`. Control verbosity with `LOG_LEVEL` env var (default: `INFO`). Django framework logs stay at `WARNING`.

Per-app loggers: `accounts`, `chat`, `documents`, `llm`, `core`, `guardrails`, `celery`.

## Redis

```bash
heroku redis:info                           # connection count, memory
heroku redis:cli                            # interactive shell
```

There are two Redis instances per app (staging and production):

| Instance | Attachment | Used by | Eviction policy |
|----------|------------|---------|-----------------|
| Main (`premium-0` on production, `mini` on staging) | `REDIS_URL` | Celery broker (db 0), Channels pub/sub | `volatile-lru` |
| Cache (`mini`) | `CACHE_REDIS_URL` | Django cache (`CACHES`) | `allkeys-lru` |

**Why two.** On 2026-10-08 the cache still shared the main instance (db 1). Parallel
sub-agent web research cached tens of MB of page text, Redis hit its 50 MB cap under
`noeviction`, and refused 613 writes: 65 Celery enqueues were lost and the broker's
startup `sadd`s failed, crashing the worker (`Unrecoverable error: OutOfMemoryError`).
With the cache on its own LRU instance, cached data can never starve the broker.
Without `CACHE_REDIS_URL` (local dev, tests, review apps without the add-on) the cache
falls back to db 1 of `REDIS_URL` (`_cache_location` in `config/settings.py`).

**Eviction policies.** Set with `heroku redis:maxmemory <ATTACHMENT> --policy <policy> -a <app>`;
applies immediately, no restart. `volatile-lru` on the main instance only ever evicts keys
that have a TTL — Celery's queues have none, so the broker is never evicted; it only matters
as a backstop if something with a TTL lands there. `allkeys-lru` on the cache instance
evicts anything; every cache user already treats a miss as "recompute" (`ResilientRedisCache`
also degrades errors to misses). The meetings presence lock re-takes itself on the next
heartbeat if evicted (`_refresh_presence_lock`).

**Memory headroom.** `premium-0` reports 50 MB, but ~15 MB of that is fixed overhead
(a 10 MB HA replication backlog plus bookkeeping), so ~34 MB is usable for data.

```bash
# Set up the cache instance on a new app (staging first; production is user-gated)
heroku addons:create heroku-redis:mini --as CACHE_REDIS -a <app>   # sets CACHE_REDIS_URL, restarts dynos
heroku redis:wait CACHE_REDIS -a <app>
heroku redis:maxmemory CACHE_REDIS --policy allkeys-lru -a <app>
```

**Connection limits.** The `mini` plan caps Redis at **20 connections** (`premium-0`: 40).
The broker and Channels share the main instance; the cache pool now lives on the cache
instance, so its 6/process count against that instance's own cap. Django's cache handler
is thread-local, so the stock `RedisCache` gave every *thread* its own pool;
`ResilientRedisCache` shares one blocking pool per process, which is what makes "6" a
per-process number (before that fix one staging research run had 85 connections
rejected by the cache Mini). Every pool is explicitly bounded,
because redis-py defaults `max_connections` to 2**31 — effectively unlimited — and an
unbounded pool will grow straight past the cap, at which point Heroku drops the
over-limit TLS handshakes for *every* consumer on the instance:

| Consumer | Bound | Setting |
|----------|-------|---------|
| Celery broker | 4 | `CELERY_BROKER_POOL_LIMIT` |
| Channels layer | 6 | `CHANNELS_REDIS_MAX_CONNECTIONS` (env, default 6) |
| Django cache | 6 | `CACHE_REDIS_MAX_CONNECTIONS` (env, default 6) |

Open WebSockets no longer drive the connection count. The channel layer is
`RedisPubSubChannelLayer`, which holds one publisher + one subscriber per process and
multiplexes every channel and group over them, so its footprint is flat regardless of
how many sockets are live or how many worker threads call `group_send`. The previous
`RedisChannelLayer` took a pool connection per concurrent operation, which is what let
a 16-thread worker fan-out exhaust the cap on its own (WILFRED-6P).

**Diagnosing saturation.** `connected_clients` in `heroku redis:info` is an instantaneous
sample and will look healthy between bursts. The cumulative counter is the reliable
signal:

```bash
heroku redis:cli -a wilfred-production --confirm wilfred-production <<< 'info stats'
# rejected_connections > 0 means the cap has been hit since the instance last restarted
heroku redis:cli -a wilfred-production --confirm wilfred-production <<< 'client list'
# per-connection `cmd=` shows which consumer owns what (brpop/psubscribe = Celery,
# publish/subscribe = channels, get/set = cache)
```

Moving off `mini` (premium-0: 40 connections + HA, $15/mo) remains the capacity fix if
these bounds ever stop fitting.

**What surfaces in Sentry.** Best-effort channel-layer broadcasts swallow their failures
so a dead group can't break a turn, which for a long time also hid genuine Redis trouble —
they logged at DEBUG, and prod `LOG_LEVEL` is INFO, so nothing was emitted at all. They now
route through `core/redis_errors.log_broadcast_failure`, which logs a *Redis* failure at
WARNING (an event, per the LoggingIntegration's `event_level`) and everything else at DEBUG:

| Path | Reporting |
|------|-----------|
| `chat/sinks.py` `BroadcastSink` | Runs per streamed token — reports the **first** blip per sink, then stays quiet until a send succeeds |
| `chat/tasks.py` `_notify_consumer` | Unthrottled (once per sub-agent completion) |
| `chat/slides/render_service.py` `notify_render_event` | Unthrottled (a few per render run) |
| `meetings/tasks.py` `_push_to_ws` | Unthrottled, already `logger.exception` |
| `core/cache.py` `ResilientRedisCache` | **INFO by design** — breadcrumb only, so a degraded cache does not re-flood the issue stream |

Note there is still no *metric* alert on Redis capacity — the alert rules are issue-based,
so `rejected_connections` is only visible when someone runs the command above.

**TLS cert verification (`rediss://`).** Heroku Data for Redis serves a self-signed cert chain that fails default verification, so all three Redis consumers — Celery broker, Channels layer, and Django cache — set `ssl_cert_reqs=CERT_NONE` (`config/settings.py`, gated on `_redis_is_tls`). This disables certificate *verification* only; the connection is still TLS-encrypted and stays within Heroku's private network. Accepted risk, consistent with Heroku's documented guidance for redis-py / Celery / channels_redis. Revisit (move to `CERT_REQUIRED` with a CA bundle) only if we migrate off Heroku Redis or a verifiable CA becomes available.

## Environment Variables

See `.env.example` for the full list with comments. Key production variables:

| Variable | Required | Purpose |
|----------|----------|---------|
| `DJANGO_SECRET_KEY` | Yes | Cryptographic signing (sessions, CSRF) |
| `DJANGO_CSRF_TRUSTED_ORIGINS` | Yes | Comma-separated origins for CSRF (e.g., `https://app.herokuapp.com`) |
| `DJANGO_ALLOWED_IP_RANGES` | No | Comma-separated inbound IP/CIDR allowlist for HTTP and WebSockets; empty disables it. Production: `129.241.0.0/16`. |
| `DATABASE_URL` | Auto | Postgres connection (set by Heroku add-on) |
| `REDIS_URL` | Auto | Redis connection for the Celery broker and Channels (set by Heroku add-on) |
| `CACHE_REDIS_URL` | Auto | Dedicated cache Redis (add-on attached `--as CACHE_REDIS`, `allkeys-lru`). Unset → cache uses db 1 of `REDIS_URL` |
| `WEB_FETCH_MAX_INFLIGHT` | No | Dyno-wide cap on uncached web fetches in flight (download/Jina + extract + scan; default: 8). Bounds worker RSS during parallel sub-agent research |
| `WEB_FETCH_INFLIGHT_WAIT_SECONDS` | No | How long a fetch waits for an in-flight slot before returning a "try again shortly" error (default: 60) |
| `WEB_FETCH_MAX_CONTENT_CHARS` | No | Extracted text kept per page; longer pages are cut and the result says so (default: 300000) |
| `WEB_FETCH_JINA_MAX_RESPONSE_BYTES` | No | Byte cap on a Jina Reader response (default: 4000000). Direct downloads use `WEB_FETCH_MAX_RESPONSE_BYTES` |
| `WEB_FETCH_CACHE_TTL` | No | Seconds a fetched page stays cached for paginated re-reads (default: 300) |
| `WEB_FETCH_MAX_PARSE_BYTES` | No | HTML characters handed to the parser; the rest is truncated before parsing (default: 3000000) |
| `WEB_FETCH_LARGE_PAGE_CHARS` | No | HTML this large or larger parses one page at a time per dyno (default: 500000) |
| `CACHE_REDIS_POOL_TIMEOUT` | No | Seconds a cache call waits for a free connection in the process-wide pool before degrading to a miss (default: 2) |
| `CELERY_WORKER_CONCURRENCY` | No | threads-pool worker thread count (default 8; ≈ max worker DB connections). Raise to ~16–20 on a 40-connection Postgres plan. |
| `SUBAGENT_WORKER_SLOTS` | No | Max sub-agents executing at once, system-wide (default 4; production 8). The sub-agent memory lever — applies on the next dispatch, no restart. See *Sub-agent execution queue*. |
| `SUBAGENT_MAX_SYSTEM` | No | Max sub-agents waiting + running system-wide, i.e. the queue depth (default 8; production 24). Above it a spawn is refused with "system busy". |
| `SUBAGENT_MAX_PER_USER` | No | Max sub-agents waiting + running per user (default 4). Hard deny; the orchestrator prompt states this number. |
| `CHAT_TURN_MAX_PER_USER` | No | Max chat turns streaming at once for one user in the web process (default 2). Because a new message on a socket cancels that socket's turn, this is effectively how many of one person's tabs may stream together. Over the cap a turn queues and starts by itself — never refused. 0 disables. See *Chat-turn queue (web)*. |
| `CHAT_TURN_MAX_CONCURRENT` | No | Max chat turns streaming at once in the web process across all users (default 8). The web dyno's streaming-memory and API-burst lever. 0 disables. |
| `CHAT_TURN_QUEUE_TIMEOUT_SECONDS` | No | How long a queued chat turn waits before giving up with "please send again" (default 300). Keep at or under 300 so a timed-out sub-agent continuation is still re-claimed by the 5-minute report lease. 0 waits forever. |
| `RERANK_ON_WORKER` | No | Enable FlashRank rerank on the Celery worker (default `false`). The model + session is ~45 MB, but until 2026-09-08 the onnxruntime *memory arena* grew with every concurrent rerank and never shrank (+240 MB RSS after four concurrent 20-passage batches, 1 GB reserved after eight) — the worker's post-burst memory ratchet. `documents/services/retrieval.py` now builds the session with the arena off, 2 intra-op threads and no spinning, and caps concurrent reranks at `RERANK_MAX_CONCURRENT` (default 2). Main-chat rerank (web) is controlled separately by `RERANK_ENABLED` and gets the same session. Worker restart required to take effect. |
| `DOCUMENT_EXTRACT_CONCURRENCY` | No | Dyno-wide cap on concurrent document extract+chunk stages (default 2). A figure-heavy PDF is 100–200 MB of transient RSS even after the pypdf cache fix; four concurrent ingests R15-killed the 1 GB staging worker on 2026-09-08. Queued versions heartbeat `updated_at` so the stale sweeper leaves them alone. Embedding and scanning run outside the cap. |
| `RERANK_MAX_CONCURRENT` / `RERANK_INTRA_OP_THREADS` | No | Process-wide cap on concurrent FlashRank reranks (default 2; each 20×512-token batch is ~60 MB of transient activations) and onnxruntime intra-op threads per rerank (default 2). |
| `MALLOC_ARENA_MAX` | No | Caps glibc malloc arenas to reduce threads-pool memory fragmentation. Set to `2` on staging + production. Worker restart required to take effect. |
| `MEM_DEBUG_WORKER` | No | Worker memory attribution (`core.memreport`): logs a `MEMREPORT` line set before/after every non-trivial task (RSS delta, glibc `mallinfo2`, pymalloc arenas, gc type movers, busy-thread stacks, tracemalloc growth when `MEM_DEBUG_TRACEMALLOC=1`) plus a periodic sample every `MEM_DEBUG_INTERVAL` s. Diagnostics only — leave unset in production. Independently of it, `manage.py memreport` enqueues a one-off report from the live worker. Read with `heroku logs --dyno worker \| grep MEMREPORT`. |
| `OPENAI_API_KEY` | Yes | Embeddings + OpenAI LLM provider + the quick decisions pathway (Decisions endpoint) |
| `LLM_DEFAULT_MODEL` | Yes | Primary model (e.g., `openai/gpt-5.2`) |
| `LLM_DEFAULT_MEDIUM_MODEL` | Yes | Medium-tier model (also medium-quality sub-agents). The old name `LLM_DEFAULT_MID_MODEL` is still read as a fallback |
| `LLM_DEFAULT_CHEAP_MODEL` | Yes | Fast model for descriptions, classification (also low-quality sub-agents and the structured decisions pathway) |
| `LLM_ALLOWED_MODELS` | Yes | Comma-separated `provider/model` allowlist |
| `DECISIONS_QUICK_TIMEOUT_SECONDS` | No | Decisions (`llm/service/decisions_service.py`): read timeout per attempt at OpenAI's Decisions endpoint (default 15; measured calls take 1–3.5 s at any input size). On failure the request falls back to the structured pathway. Keep it well above normal latency — a timeout also opens the skip window. |
| `DECISIONS_QUICK_MAX_RETRIES` | No | SDK retries per Decisions endpoint call — 408/409/429/5xx/connection errors with exponential backoff (default 1; worst case before the fallback ≈ (retries + 1) × timeout). |
| `DECISIONS_QUICK_SKIP_SECONDS` | No | After a failed Decisions endpoint call, every process (web + worker, via the cache) uses the structured pathway for this long (default 60; `0` = retry the endpoint on every request). One WARNING per skip episode. |
| `DECISIONS_STRUCTURED_BATCH_SIZE` | No | Questions per structured-output call on the structured decisions pathway (default 25). |
| `DECISIONS_MAX_INPUT_TOKENS` | No | Cap on a decision call's shared input, cl100k estimate (default 100000); over it the call raises `LLMRequestTooLargeError` without trying either pathway. `0` = no cap. |
| `DECISIONS_PRIMARY_ENABLED` | No | The classification jobs (chunk scan, chat/web/skill/identity classifiers, PII scan) take their verdict from the Decisions service, with the legacy classifier as fallback (default `true`; forced off under `manage.py test`). `false` = every job uses its legacy classifier directly: the kill switch to undo the 2026-11 migration without a deploy. Fallbacks are countable: `LLMCallLog.response_metadata.kind = "decisions_fallback"`. |
| `GUARDRAIL_SHADOW_ENABLED` | No | Legacy-classifier shadow of the chunk scan (`shadow_chunk_scan_nightly` and the chunk scan's pending-row writes, default `true`). `false` turns both off. |
| `GUARDRAIL_SHADOW_MAX_CHUNKS` | No | Chunks the shadow compares per night (default 3000; the rest stay pending). |
| `GUARDRAIL_SHADOW_MAX_REVIEWS` | No | Blind Layer-2 reviewer calls the shadow makes per night, over legacy-only positives (default 60). |
| `CLASSIFIER_SHADOW_ENABLED` | No | Legacy-classifier shadow of the text classifiers (chat message, web content, skill content, identity fields; `guardrails/shadow_classifier.py`; default `true`, forced off under `manage.py test`). `false` turns every text shadow off. |
| `CLASSIFIER_SHADOW_FAMILIES` | No | Comma list of the families to shadow (default all four: `chat_message,web_content,skill_content,identity_field`). |
| `CLASSIFIER_SHADOW_MAX_PER_DAY` | No | Comparisons per family per day (default 2000; ~550 web scans/day at today's volume). |
| `CLASSIFIER_SHADOW_MAX_REVIEWS_PER_DAY` | No | Blind Layer-2 reviewer calls per day over all families' positives (default 30). |
| `PII_SHADOW_ENABLED` | No | Legacy-classifier shadow of the PII scan (`shadow_pii_scan_nightly` and the PII scan's pending-row writes, default `true`). `false` turns both off. |
| `PII_SHADOW_MAX_WINDOWS` | No | PII windows the shadow compares per night, one legacy call each (default 500; the rest stay pending). |
| `PII_SHADOW_MAX_REVIEWS` | No | Blind PII reviewer calls per night over legacy-only Art. 9/10 positives (default 20). |
| `LLM_LOG_CONTENT_RETENTION_DAYS` | No | Days before `enforce_retention` redacts `LLMCallLog` content: `prompt`, `raw_output`, `tools` (default 30). |
| `LLM_LOG_IDENTITY_RETENTION_DAYS` | No | Days before `enforce_retention` anonymizes `LLMCallLog` rows: user and run/trace/conversation/document references removed, organization kept on `org_id` (default 365). |
| `ANTHROPIC_API_KEY` | No | Anthropic LLM provider |
| `GEMINI_API_KEY` | No | Google Gemini LLM provider |
| `MOONSHOT_API_KEY` | No | Moonshot/Kimi LLM provider |
| `BRAVE_SEARCH_API_KEY` | No | Web search tool in chat |
| `WEB_SEARCH_READ_BACKEND` | No | `web_search_read` backend: `llm_context` (default — Brave LLM Context, query-relevant extracts in one call, sized by the tool's `depth`) or `fetch` (rollback — Brave web search + fetch each result page) |
| `SENTRY_DSN` | No | Error tracking (disabled if unset) |
| `SENTRY_ENVIRONMENT` | No | Sentry environment tag (default: `production`) |
| `EMAIL_SENDING_ENABLED` | No | Enable email delivery (default: `false`) |
| `MAILGUN_API_KEY` | No | Mailgun email provider |
| `LOG_LEVEL` | No | App log verbosity (default: `INFO`) |
| `PGVECTOR_CONNECTION` | No | pgvector DB connection (falls back to `DATABASE_URL`) |
| `PGBOUNCER_POOL_MODE` | Heroku | In-dyno PgBouncer mode; keep `transaction` (see Database) |
| `PGBOUNCER_DEFAULT_POOL_SIZE` | Heroku | Real PG conns per dyno (5 = essential-0, 10 = essential-2) |
| `PGBOUNCER_MAX_CLIENT_CONN` | Heroku | Max app→local-pgbouncer conns (default 100) |
| `PGBOUNCER_LOG_CONNECTIONS` / `_LOG_DISCONNECTIONS` | Heroku | `0`: no per-connection log lines (log volume; see Database) |
| `PGBOUNCER_STATS_PERIOD` | Heroku | Seconds between PgBouncer stats lines; `600` |
| `DOCUMENT_UPLOAD_MAX_SIZE_BYTES` | No | Max data-room upload size (default: 50 MB) |
| `SKILL_RESOURCE_IMAGE_MAX_SIZE_BYTES` | No | Max skill-resource image upload (default: 25 MB; downscaled at ingest) |
| `SKILL_RESOURCE_PDF_MAX_SIZE_BYTES` | No | Max skill-resource PDF upload (default: 15 MB) |
| `CHAT_ATTACHMENT_IMAGE_MAX_SIZE_BYTES` | No | Max chat-attachment image upload (default: 25 MB; downscaled at ingest) |
| `CHAT_ATTACHMENT_PDF_MAX_SIZE_BYTES` | No | Max chat-attachment PDF upload (default: 30 MB) |
| `CHAT_ATTACHMENT_PPTX_MAX_SIZE_BYTES` | No | Max chat/meeting-attachment `.pptx` upload (default: 30 MB; rendered slide-by-slide on the worker, never sent as-is) |
| `CHAT_ATTACHMENT_READY_TIMEOUT_SECONDS` | No | Max time a chat turn is held for its attachments' worker-side processing (default: 180; `0` = no hold → turn runs with in-turn extraction / text only) |
| `CHAT_ATTACHMENT_READY_EXTEND_SECONDS` | No | At the hold deadline, extend by this much if the attachments showed progress within the last this-much (default: 60; `0` = never extend) |
| `CHAT_ATTACHMENT_READY_MAX_SECONDS` | No | Absolute cap on the hold including extensions (default: 300) |
| `CHAT_ATTACHMENT_RENDER_MAX_SLIDES` | No | Attached decks above this many slides get text only, no slide renders (default: 50) |
| `CHAT_ATTACHMENT_INITIAL_SLIDES` | No | Slides of attached decks shown natively on the upload turn, per message (default: 20); the rest via `chat_attachment_view(pages=…)` |
| `CHAT_ATTACHMENT_MAX_DESCRIBED_IMAGES` | No | Unique embedded pictures vision-described per pdf/docx/pptx chat or meeting attachment (default: 50). The rest are stored with a format-only label; ~0.6 s and ~$0.0001 per picture on Luna |
| `DOCUMENT_MAX_DESCRIBED_IMAGES` | No | Same cap per data-room document / email attachment tree (default: 50) |
| `DOCUMENT_IMAGE_DESCRIBE_CONCURRENCY` | No | Concurrent vision calls while describing a document's or attachment's pictures (default: 5). Each briefly holds a DB connection: peak ≈ this × concurrently processing documents/attachments |
| `IMGDESC_CACHE_TTL` | No | Seconds an org-wide picture description stays cached in Redis (`imgdesc:v2:<org>:<sha>`, default: 7 days); shared by data rooms and chat attachments |
| `DOCPROGRESS_CACHE_TTL` | No | Seconds a processing-progress dict lives in Redis (`docprogress:v1:<version>`, `attprogress:v1:<attachment>`, default: 600); every write refreshes it |
| `VISION_IMAGE_MAX_EDGE` | No | Ingest image downscale: max long edge in px (default: 1568) |
| `VISION_IMAGE_MAX_PIXELS` | No | Ingest image downscale: max pixel area (default: 1_150_000) |
| `VISION_IMAGE_JPEG_QUALITY` | No | Ingest image re-encode JPEG quality (default: 82) |
| `NATIVE_ASSET_BUDGET_B64_BYTES` | No | Native-asset (PDF/image) budget per request, base64 bytes across all pathways (default: 50 MB) |
| `NATIVE_ASSET_SKILL_FRACTION` | No | Fraction of that budget a skill asset may occupy (default: `0.5`) |
| `NATIVE_REQUEST_MAX_B64_BYTES_ANTHROPIC` | No | Per-request native ceiling for Anthropic, base64 bytes (default: 32 MB) |
| `NATIVE_REQUEST_MAX_PDF_PAGES` | No | Per-PDF page cap for native attach (default: 100; Anthropic allows 600 @1M ctx) |
| `DOCUMENT_RENDER_SERVICE_URL` | No | Base URL of the Gotenberg render app (`https://<wilfred-render host>`). Empty = slide rendering off (default). See *Document render service*. |
| `DOCUMENT_RENDER_SERVICE_USER` | No | Basic-auth username for the render app (matches its `GOTENBERG_API_BASIC_AUTH_USERNAME`) |
| `DOCUMENT_RENDER_SERVICE_PASSWORD` | No | Basic-auth secret for the render app (matches its `GOTENBERG_API_BASIC_AUTH_PASSWORD`) |
| `DOCUMENT_RENDER_BATCH_SIZE` | No | Slides per conversion request (default: 8; ~350 MB peak on the render dyno, well under the 30 s router cut) |
| `DOCUMENT_RENDER_MAX_SLIDES` | No | Decks with more slides are marked `skipped` and never rendered (default: 200) |
| `DOCUMENT_RENDER_HTTP_TIMEOUT` | No | Read timeout in seconds for one conversion request (default: 60; the router answers at 30 s regardless) |
| `DOCUMENT_RENDER_VIEW_DEFAULT_SLIDES` | No | Slides `document_view_native` attaches when the model passes no `pages` (default: 8) |
| `DOCUMENT_RENDER_VIEW_MAX_SLIDES` | No | Cap on slides attached per `document_view_native` call (default: 12) |

### Production security (automatic when `DEBUG=False`)

- `SESSION_COOKIE_SECURE=True` — HTTPS-only session cookies
- `CSRF_COOKIE_SECURE=True` — HTTPS-only CSRF tokens
- `SECURE_HSTS_SECONDS=31536000` — enforce HTTPS in browsers for one year
- `SECURE_HSTS_INCLUDE_SUBDOMAINS=True` — apply HSTS to every subdomain
- `SECURE_HSTS_PRELOAD=False` — deliberately not requesting browser preload-list inclusion
- `SECURE_SSL_REDIRECT=True` — HTTP → HTTPS redirect

## First Deploy Gotchas

**CSRF_TRUSTED_ORIGINS:** Set `DJANGO_CSRF_TRUSTED_ORIGINS` to your app URL (e.g., `https://myapp.herokuapp.com`) before the first deploy. Without it every form submission will 403.

**Secret key rotation:** The dev `SECRET_KEY` in `.env` must not be reused in production. Generate a fresh `DJANGO_SECRET_KEY` for Heroku config vars. Rotate any API keys that have appeared in the repo history.

**HSTS policy:** Production uses a one-year HSTS policy with `includeSubDomains` after HTTPS was verified on `wilfred.work` and `www.wilfred.work`. Provision valid HTTPS before creating any additional subdomain, including internal subdomains, because browsers that have visited the apex domain will require HTTPS for them. Keep `SECURE_HSTS_PRELOAD=False` unless the entire domain namespace has been inventoried, HTTPS has remained stable long-term, and the operational consequences described at [hstspreload.org](https://hstspreload.org/) are accepted. Enabling the directive alone does not add the domain to browser preload lists; submission is a separate, difficult-to-reverse step.

## Common Issues

**WebSocket connections dropping:** Usually Redis. Check `heroku redis:info` for memory/connection limits. Heroku Redis hobby tier has a 20-connection limit.

**Document processing not starting:** Celery worker not running. Check `heroku ps` for worker dyno. Check `heroku logs --tail --dyno=worker` for errors.

**R14 (Memory quota exceeded) on the worker:** Expected and benign on the 512 MB Basic worker dyno under load — the threads pool plateaus and doesn't reclaim, so it swaps (far from the R15 / 300% kill). A real doc+query workload plateaus at ~505 MB RSS / ~516 total and fires **sustained** R14 even with `MALLOC_ARENA_MAX=2` and `RERANK_ON_WORKER=false` set — those lower the ceiling but don't clear it under real load (the shared LLM/ML import stack dominates; see *Worker pool & concurrency*). Tasks still complete normally. Only escalate to Standard-2X / 1 GB if it climbs toward R15 or causes dyno restarts.

**"DB locked" in tests:** Expected — tests use SQLite. Not a real issue.

**Rate limiting (429):** Login and signup views are rate-limited via `django_ratelimit`. Uses `X-Forwarded-For` on Heroku (not `REMOTE_ADDR`). See `accounts/views/auth.py`.

**Migrations fail on test DB:** Unset `DATABASE_URL` and `PGVECTOR_CONNECTION` when running tests (see CLAUDE.md).
