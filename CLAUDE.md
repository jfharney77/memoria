# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository layout

The actual project lives in the `memoria/` subdirectory — all paths below are relative to it. The repo root also holds `memoria.zip` and `SPEC (1).md`, which are stale copies (the spec is identical to `memoria/SPEC.md`); ignore them.

## What this is

Memoria: a locally-hosted "living photo album" — upload photos, generate ~5 s AI video continuations (like Apple Live Photos), tuned to run on an 8 GB GPU.

The app's UI is **Reverie** — a "shoebox from the attic" redesign implemented from the handoff in `design_handoff_reverie/design_handoff_reverie/` (README.md there holds the design tokens, screens, and copy; `Reverie Prototype.dc.html` is the canonical reference — recreate its choices, don't improvise). The Direct-this-Memory flow adds eras (ffmpeg chains in `backend/generation/style.py`, CSS previews in the frontend), occasion packs and the prompt compiler (`backend/generation/prompts.py`), multi-take batches with keep semantics, a tender flag, and face boxes (`/api/photos/{id}/faces`, empty unless `insightface` + `opencv-python` are installed). Features the handoff marks "not yet designed" (people naming/consent, reels, timeline, queue panel) must not be improvised.


Phase 1 (video) is built; voice cloning (Phase 2) and scene ambience (Phase 3) exist as stubs in `backend/generation/voice.py` and `audio.py`. `memoria/SPEC.md` is the authoritative spec: model choices, VRAM constraints, and the phase roadmap.

## Commands

```bash
cd memoria
python -m venv .venv && source .venv/bin/activate
# Install PyTorch with CUDA for your system first (pytorch.org), then:
pip install -r backend/requirements.txt
uvicorn backend.app:app --reload --port 8000   # serves API + UI at http://localhost:8000
```

There are no tests and no linter configured. First local generation downloads LTX-Video (~10 GB).

Cloud backend: `export FAL_KEY=...` (optionally `FAL_MODEL`, default `fal-ai/wan-i2v`). Tuning env vars: `VIDEO_BACKEND=local|fal`, `LTX_MODEL`, `NUM_FRAMES` (default 121 ≈ 5 s @ 24 fps), `NUM_STEPS` (default 30; use ~8 with a distilled checkpoint).

## Architecture

Single-process FastAPI app (`backend/app.py`) with everything in one file: SQLite schema (`photos`, `clips` tables), REST API, and an in-process job queue. GPU work is serialized by design — a single daemon thread drains a `queue.Queue` of clip IDs, one job at a time; the frontend polls `GET /api/jobs/{id}`. No Redis/Celery; don't add them.

Generation backends are pluggable behind one function: `backend/generation/video.py` exposes `generate(image_path, prompt, out_path, backend)` and dispatches to local (LTX-Video via diffusers) or fal.ai cloud. New backends follow the same pattern: one private function per backend, selected by the `backend` string / `VIDEO_BACKEND` env var. Heavy pipelines load lazily via `@lru_cache` so the first job pays the model-load cost.

The frontend is a single dependency-free file, `frontend/index.html`, served by FastAPI at `/`. Media files live on disk under `memoria/data/` (created at runtime; photos, clips, SQLite db) and are served via `StaticFiles` mounts at `/media/photos` and `/media/clips`.

Design constraints to preserve (from SPEC.md):
- 8 GB VRAM is the binding constraint for local generation: bfloat16 + `enable_model_cpu_offload()` + VAE tiling, 704×480 (or 480×704 portrait), keep total pixels modest.
- A photo without a clip is just a photo — the album must degrade gracefully.
- Metadata in SQLite, files on disk; backup = copy the `data/` folder.

## Ethics note (from SPEC.md)

Voice cloning and animating real people is for the user's own memories with consent of those involved; don't build features that clone voices of non-consenting people, and AI-enhanced media should be labeled when shared.
