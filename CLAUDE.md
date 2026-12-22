# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository layout

The app lives in `memoria/` (all paths below are relative to it) and stays nested because the repo root also carries the design handoff, which is a reference for the app rather than part of it.

## What this is

Memoria: a locally-hosted "living photo album" — upload photos, generate ~5 s AI video continuations (like Apple Live Photos), tuned to run on an 8 GB GPU.

The app's UI is **Reverie** — a "shoebox from the attic" redesign implemented from the read-only handoff in `design_handoff_reverie/` at the repo root (README.md there holds the screens and copy; `Reverie Prototype.dc.html` is the canonical reference — recreate its choices, don't improvise). Design tokens (colour, type scale, spacing, radii, shadows, motion) live only in `frontend/tokens.css`, served at `/tokens.css`. `index.html` must use `var(--…)` and never raw values, and `tests/test_tokens.py` checks this against the prototype. `python scripts/visual_compare.py` screenshots album, direct, developing, and drawer next to the prototype (rendered through `scripts/visual/dc_shim.js`, since the handoff lacks the design runtime) into `design_checks/<date>/`. The latest dated folder is the last visual comparison, and its `results.md` holds the review notes. The Direct-this-Memory flow adds eras (ffmpeg chains in `backend/generation/style.py`, CSS previews in the frontend), occasion packs and the prompt compiler (`backend/generation/prompts.py`), multi-take batches with keep semantics, a tender flag, and face boxes (`/api/photos/{id}/faces`, empty unless `insightface` + `opencv-python` are installed). Features the handoff marks "not yet designed" (people naming/consent, reels, timeline, queue panel) must not be improvised.


Phase 1 (video) is built; voice cloning (Phase 2) and scene ambience (Phase 3) exist as stubs in `backend/generation/voice.py` and `audio.py`. `memoria/SPEC.md` is the authoritative spec: model choices, VRAM constraints, and the phase roadmap.

## Commands

```bash
cd memoria
python -m venv .venv && source .venv/bin/activate
# Install PyTorch with CUDA for your system first (pytorch.org), then:
pip install -r backend/requirements.txt
uvicorn backend.app:app --reload --port 8000   # serves API + UI at http://localhost:8000
```

Tests: `pip install -r requirements-dev.txt && python -m pytest` (from `memoria/`; no GPU, no network — generation is faked). No linter is configured. First local generation downloads LTX-Video (~10 GB).

Cloud backend: `export FAL_KEY=...` (optionally `FAL_MODEL`, default `fal-ai/wan-i2v`). Tuning env vars: `VIDEO_BACKEND=local|fal`, `LTX_MODEL`, `NUM_FRAMES` (default 121 ≈ 5 s @ 24 fps), `NUM_STEPS` (default 30; use ~8 with a distilled checkpoint).

## Architecture

Single-process FastAPI app (`backend/app.py`) with everything in one file: SQLite schema (`photos`, `clips` tables), REST API, and an in-process job queue. GPU work is serialized by design — a single daemon thread drains a `queue.Queue` of clip IDs, one job at a time; the frontend polls `GET /api/batches/{id}` (or `/api/jobs/{id}`). No Redis/Celery; don't add them.

Each take is a job with explicit states: `queued → loading_model → generating → encoding → done | failed | cancelled`. Stopping a take (`POST /api/clips/{id}/cancel`, `POST /api/batches/{id}/cancel`, rules in `backend/cancelling.py`) cancels a queued take at once; a take being made gets `clips.cancel_requested_at` and stops at its next progress report, because `set_stage` raises `cancelling.Cancelled` from inside the backend's own callback. Every worker write (claim, progress, done) is a conditional UPDATE on that column, so a stop is never lost and a stopped take never ends as done; keep new worker writes going through `cancelling`. A cancelled take has no `error` and no file. `run_job()` records `progress`, `started_at`/`finished_at` (ETAs come from the observed mean per-take time) and `peak_vram_gb`. Every failure is stored twice: `error` is a plain sentence with a remedy from `backend/generation/errors.py` (shown in the UI), `error_detail` is the raw exception. CUDA OOM frees memory and raises `video.OutOfVRAM`. `POST /api/preflight` (`backend/generation/preflight.py`) estimates VRAM per take before a batch; takes run one at a time, so more takes cost time, not memory. `MEMORIA_DATA` overrides the data dir and `MEMORIA_NO_WORKER=1` skips the worker thread (both used by tests).

Every take stores its recipe: `clips.prompt` (compiled), `final_prompt` (exactly what the model got, motion suffix included), `negative_prompt`, `seed` (chosen when the job is queued), and `settings` (JSON: model, size, frames, steps, fps). `run_job` passes these with `exact=True`. The UI shows the recipe for any take (DETAILS in the takes drawer, HOW THIS WAS MADE for a kept clip) and offers `POST /api/clips/{id}/regenerate` with the exact recipe or a tweaked prompt. `prompts.recipe()` is the single place prompt text is assembled. `tests/snapshots/prompts.json` pins every era × occasion pack; after an intentional wording change, run `UPDATE_SNAPSHOTS=1 python -m pytest tests/test_prompts.py` and review the diff.

Generation backends are pluggable behind one function: `backend/generation/video.py` exposes `generate(image_path, prompt, out_path, backend)` and dispatches to local (LTX-Video via diffusers) or fal.ai cloud. New backends follow the same pattern: one private function per backend, selected by the `backend` string / `VIDEO_BACKEND` env var. Heavy pipelines load lazily via `@lru_cache` so the first job pays the model-load cost.

The frontend is a single dependency-free page, `frontend/index.html` (plus `frontend/tokens.css`), served by FastAPI at `/`. Media files live on disk under `memoria/data/` (created at runtime) and are served via `StaticFiles` mounts:
- `data/originals/` → `/media/originals`: uploads, **immutable**. Stored content-addressed (`<sha[:2]>/<sha256><ext>`, see `backend/originals.py`), written once and chmod'ed read-only. Never open them for writing. `photos.sha256` and `photos.original` point at them.
- `data/clips/` → `/media/clips`: the outputs tree for every derivative (takes, era re-encodes). `originals.guard_derivative()` refuses write targets inside the originals store, and `style.apply_era` refuses read-only inputs.
- `data/photos/` → `/media/photos`: legacy uploads from before content addressing. On startup `adopt_legacy_photos()` copies them into the store and leaves the old files in place.

Albums (SPEC.md §4): `albums(id, name, created_at)` and `photos.album_id`, one album per photo, none meaning loose in the shoebox. The rules live in `backend/albums.py` (names trimmed, ≤60 characters, unique regardless of case). Deleting an album only loosens its photos; never make it delete photos, clips or originals. Album tabs sit in the tab row between EVERYTHING and the occasion tabs, with ids `album:<id>` / `occ:<NAME>`.

Removing a photo takes two steps. `DELETE /api/photos/{id}` removes the derivatives and sets the photo aside (`removed_at`), but its original stays. `POST /api/originals/purge` deletes originals only when `confirm_count` equals the number of photos that will be lost. `POST /api/photos/{id}/restore` brings a set-aside photo back. Don't add any other path that deletes originals.

Design constraints to preserve (from SPEC.md):
- 8 GB VRAM is the binding constraint for local generation: bfloat16 + `enable_model_cpu_offload()` + VAE tiling, 704×480 (or 480×704 portrait), keep total pixels modest.
- A photo without a clip is just a photo — the album must degrade gracefully.
- Metadata in SQLite, files on disk. Backup is `GET /api/backup` (the album's BACK UP THE SHOEBOX tab) or `scripts/backup.py --out DIR`, both through `backend/backup.py`: a SQLite backup-API snapshot of the database (never a raw copy of the live file) plus `originals/`, `clips/` and `photos/`, stored uncompressed, CRC-checked before it is handed out, unzipping into a working `MEMORIA_DATA`. Takes still being made are left out. `data/backups/` is scratch space and is never itself backed up.

## Ethics note (from SPEC.md)

Voice cloning and animating real people is for the user's own memories with consent of those involved; don't build features that clone voices of non-consenting people, and AI-enhanced media should be labeled when shared. The way a clip leaves the app is `GET /api/clips/{id}/download` (`backend/labeling.py`): the AI label is always written into the file's metadata, and by default an AI-IMAGINED mark is burned into the frame too, since sharing sites strip metadata. Don't add a download path that hands out an unlabeled clip.

A directed line (`directions[].line`) is shown as a subtitle. `backend/subtitles.py` turns it into cues timed as fractions of the clip; the clip JSON carries them as `subtitles`, the page draws them over the video, and `labeling.py` draws them into the downloaded copy. The stored clip never contains text, because the album crops it.
