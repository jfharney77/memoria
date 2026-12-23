# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository layout

The app lives in `memoria/` (all paths below are relative to it) and stays nested because the repo root also carries the design handoff, which is a reference for the app rather than part of it.

## What this is

Memoria: a locally-hosted "living photo album" — upload photos, generate ~5 s AI video continuations (like Apple Live Photos), tuned to run on an 8 GB GPU.

The app's UI is **Reverie** — a "shoebox from the attic" redesign implemented from the read-only handoff in `design_handoff_reverie/` at the repo root (README.md there holds the screens and copy; `Reverie Prototype.dc.html` is the canonical reference — recreate its choices, don't improvise). Design tokens (colour, type scale, spacing, radii, shadows, motion) live only in `frontend/tokens.css`, served at `/tokens.css`. `index.html` must use `var(--…)` and never raw values, and `tests/test_tokens.py` checks this against the prototype. `python scripts/visual_compare.py` screenshots eight screens (album, direct, developing, drawer, chosen take, album after keeping, tapped face, Restore + another era) next to the prototype (rendered through `scripts/visual/dc_shim.js`, since the handoff lacks the design runtime) into `design_checks/<date>/`. The latest dated folder is the last visual comparison, and its `results.md` holds the review notes. The Direct-this-Memory flow adds eras (ffmpeg chains in `backend/generation/style.py`, CSS previews in the frontend), occasion packs and the prompt compiler (`backend/generation/prompts.py`), multi-take batches with keep semantics, a tender flag, and face boxes (`/api/photos/{id}/faces`, empty unless `insightface` + `opencv-python` are installed). Features the handoff marks "not yet designed" (people naming/consent, reels, timeline, queue panel) must not be improvised.


Phase 1 (video) is built. Scene ambience (Phase 3, `backend/generation/audio.py`) and spoken lines (Phase 2, `voice.py`) are built behind pluggable backends that default to off: `AMBIENCE_BACKEND=none|stable-audio|mmaudio|fal` and `VOICE_BACKEND=none|f5|command`; each module's docstring says what its backends need. `generation/sound.py` lays both under a finished take (new job state `adding_sound`) and never fails a take over sound: the outcome is stored as `settings["sound"]` and shown in the recipe. A Sketch take is never sent to cloud sound. Voices live in the `voices` table and `data/voices/` (not served over HTTP), and `POST /api/voices` refuses a sample without a consent statement. There is no page for adding voices or naming people yet: the handoff has no design for it, so it is API-only. No audio model is installed in this venv; Chatterbox (the spec's original pick) was retired upstream in August 2026 and its pins conflict with this environment, so it can only be used through the `command` backend from its own virtualenv. `memoria/SPEC.md` is the authoritative spec: model choices, VRAM constraints, and the phase roadmap.

## Commands

```bash
cd memoria
python -m venv .venv && source .venv/bin/activate
# Install PyTorch with CUDA for your system first (pytorch.org), then:
pip install -r backend/requirements.txt
uvicorn backend.app:app --reload --port 8000   # serves API + UI at http://localhost:8000
```

Tests: `pip install -r requirements-dev.txt && python -m pytest` (from `memoria/`; no GPU, no network — generation is faked). `tests/test_browser.py` drives the real page in Chrome against `tests/browser_server.py` and skips itself when Chrome or Playwright is missing; `-m 'not browser'` leaves it out for a fast run. No linter is configured. First local generation downloads LTX-Video (~10 GB).

Cloud backend: `export FAL_KEY=...` (optionally `FAL_MODEL`, default `fal-ai/wan/v2.2-a14b/image-to-video`). Tuning env vars: `VIDEO_BACKEND=local|fal`, `LTX_MODEL`, `NUM_FRAMES` (default 121 ≈ 5 s @ 24 fps), `NUM_STEPS` (default 30; use ~8 with a distilled checkpoint).

## Architecture

Single-process FastAPI app (`backend/app.py`) with everything in one file: SQLite schema (`photos`, `clips` tables), REST API, and an in-process job queue. GPU work is serialized by design — a single daemon thread drains a `queue.Queue` of clip IDs, one job at a time; the frontend polls `GET /api/batches/{id}` (or `/api/jobs/{id}`). No Redis/Celery; don't add them.

Each take is a job with explicit states: `queued → loading_model → generating → encoding → adding_sound → done | failed | cancelled`. The worker claims a queued row in one UPDATE, writes to `<id>.part.mp4` and renames to `<id>.mp4` only on success, and removes partial files on failure. `POST /api/clips/{id}/cancel` and `POST /api/batches/{id}/cancel` stop queued takes at once and takes in progress at their next progress report (`video.Cancelled`). A take that reports nothing for longer than `STALL_SECONDS` is flagged `stalled` in the API; a hung local generation can't be killed in-process, so the UI tells the user to stop it or restart. `run_job()` records `progress`, `started_at`/`finished_at` (per-stage durations go in `clips.timings`; ETAs are the median of recent finished takes with the same settings, else scaled from the nearest settings, else a guess, and the API says which in `eta_basis`; model-load time is estimated separately and only added for the take that pays it) and `peak_vram_gb`. Every failure is stored twice: `error` is a plain sentence with a remedy from `backend/generation/errors.py` (shown in the UI), `error_detail` is the raw exception. CUDA OOM frees memory and raises `video.OutOfVRAM`; `run_job` then retries at lighter settings from `video.step_down()` (3 seconds, then small size), storing the settings actually used plus `stepped_down_from` (`OOM_STEP_DOWN=0` turns this off). `POST /api/preflight` (`backend/generation/preflight.py`) estimates VRAM per take before a batch; takes run one at a time, so more takes cost time, not memory. `MEMORIA_DATA` overrides the data dir and `MEMORIA_NO_WORKER=1` skips the worker thread (both used by tests).

The app has no login, so it only answers to its own address: `TrustedHostMiddleware` allows `localhost` and `127.0.0.1` (add LAN hostnames with `MEMORIA_ALLOWED_HOSTS`), state-changing requests with a foreign `Origin` get 403, and uploads are checked with Pillow (real JPEG/PNG/WebP, `MEMORIA_MAX_UPLOAD_MB` default 50). Keep these when adding routes. The backend for a batch is resolved once when it is queued and stored on the clip; Restore sends fal.ai a re-encoded copy without EXIF (`video.cloud_copy`), never the original file.

Every take stores its recipe: `clips.prompt` (compiled), `final_prompt` (exactly what the model got, motion suffix included), `negative_prompt`, `seed` (chosen when the job is queued), and `settings` (JSON: model, size, frames, steps, fps). `run_job` passes these with `exact=True`. The UI shows the recipe for any take (DETAILS in the takes drawer, HOW THIS WAS MADE for a kept clip) and offers `POST /api/clips/{id}/regenerate` with the exact recipe or a tweaked prompt. `prompts.recipe()` is the single place prompt text is assembled: capitalised direction sentences, then `video.STAY_PUT`, then the era's look, then `video.CLOSING`. That order and wording, and `DEFAULT_NEGATIVE_PROMPT`, were chosen from real takes on 2026-12-04 (the comments in `video.py` hold the numbers); don't reword them without running real takes again. Text embeddings are cached between takes (`video._prompt_embeds`), because the T5 encoder alone is bigger than an 8 GB card. `tests/snapshots/prompts.json` pins every era × occasion pack; after an intentional wording change, run `UPDATE_SNAPSHOTS=1 python -m pytest tests/test_prompts.py` and review the diff.

Generation backends are pluggable behind one function: `backend/generation/video.py` exposes `generate(image_path, prompt, out_path, backend)` and dispatches to local (LTX-Video via diffusers) or fal.ai cloud. New backends follow the same pattern: one private function per backend, selected by the `backend` string / `VIDEO_BACKEND` env var. Heavy pipelines load lazily via `@lru_cache` so the first job pays the model-load cost.

The frontend is a single dependency-free page, `frontend/index.html` (plus `frontend/tokens.css` and the self-hosted fonts in `frontend/fonts/` with `frontend/fonts.css`), served by FastAPI at `/`. The page makes no request to any other host, and the browser tests fail on one. Every response carries a Content-Security-Policy whose `script-src` is the hash of the page's one inline script (recomputed when the file changes), so don't add inline event handlers or a second script. Every control is a real button or has a role, a name and a stable `data-k` key that `keepFocus()` uses to restore focus across re-renders; `tests/test_browser_a11y.py` drives the flow by keyboard and audits names. Media files live on disk under `memoria/data/` (created at runtime) and are served via `StaticFiles` mounts:
- `data/originals/` → `/media/originals`: uploads, **immutable**. Stored content-addressed (`<sha[:2]>/<sha256><ext>`, see `backend/originals.py`), written once and chmod'ed read-only. Never open them for writing. `photos.sha256` and `photos.original` point at them.
- `data/clips/` → `/media/clips`: the outputs tree for every derivative (takes, era re-encodes). `originals.guard_derivative()` refuses write targets inside the originals store, and `style.apply_era` refuses read-only inputs.
- `data/thumbs/` → `/media/thumbs`: 640 px JPEG thumbnails named from the original's sha256, made at upload and lazily (at most `THUMB_BUDGET_SECONDS` per album listing) for older photos. `GET /api/photos` returns `thumb`, which equals `url` when there is none; never generate from a thumbnail. A purge removes a thumbnail only when no other photo shares it.
- `data/photos/` → `/media/photos`: legacy uploads from before content addressing. On startup `adopt_legacy_photos()` copies them into the store and leaves the old files in place.

`POST /api/photos` does not store the same photo twice: bytes already in the album (by sha256, among photos not set aside) come back as the existing photo with `duplicate: true`, and `again=1` keeps a second print on purpose. `POST /api/photos/bulk` takes up to 200 files with the same checks as the single upload and reports `added`, `skipped` (with a plain reason each) and `duplicates` instead of failing the request. `photos.taken_at` comes from EXIF and drives the tape-label date; album order is newest-added first unless the user presses SORT BY DATE TAKEN (`GET /api/photos?order=taken`: oldest taken first, undated photos last; the choice is kept in `localStorage`). The handoff has no design for that toggle; it reuses the tab style. HEIC is accepted only when `pillow_heif` is installed.

`GET /api/clips/{id}/export?format=mp4|gif&mark=1|0` (`backend/generation/export.py`) hands out a copy of a finished take labelled as AI-generated in its metadata and, unless `mark=0`, with a visible line in the corner; copies live in `data/clips/exports/` for a day. `scripts/album_check.py check` verifies the album read-only (hashes, orphans, database) and `backup <dir>` makes a verified incremental copy; `GET /api/health/album` returns the same report.

Removing a photo takes two steps. `DELETE /api/photos/{id}` removes the derivatives and sets the photo aside (`removed_at`), but its original stays. `POST /api/originals/purge` deletes originals only when `confirm_count` equals the number of photos that will be lost. It deletes the rows first and the files after the commit, and for a photo adopted from `data/photos/` it removes that legacy copy too, so nothing purged is still served. `POST /api/photos/{id}/restore` brings a set-aside photo back. Don't add any other path that deletes originals.

Design constraints to preserve (from SPEC.md):
- 8 GB VRAM is the binding constraint for local generation: bfloat16 + `enable_model_cpu_offload()` + VAE tiling, 704×480 (or 480×704 portrait), keep total pixels modest.
- A photo without a clip is just a photo — the album must degrade gracefully.
- Metadata in SQLite, files on disk; backup = copy the `data/` folder.

## Ethics note (from SPEC.md)

Voice cloning and animating real people is for the user's own memories with consent of those involved; don't build features that clone voices of non-consenting people, and AI-enhanced media should be labeled when shared.
