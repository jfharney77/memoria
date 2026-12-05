# Memoria — living photo album

Turn still photos into 5-second living memories, locally on an 8 GB GPU (or via a frontier cloud model). See `SPEC.md` for the full spec, model rationale, and Phase 2/3 roadmap (voices + ambience).

## Quick start

```bash
cd memoria
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
# 1. Install PyTorch with CUDA for your system (pick command at pytorch.org), then:
pip install -r backend/requirements.txt
# 2. Run the server
uvicorn backend.app:app --port 8000
# 3. Open http://localhost:8000
```

Add a photo, open it, say what happens in the scene, and press **Imagine it — Sketch**. First run downloads LTX-Video (~10 GB to disk); a 5 s clip at 704×480 takes a few minutes on an 8 GB card. While takes are being made you can close the overlay (they keep developing) or press **STOP MAKING THIS**.

Reverie has no login, so it only answers on `localhost` / `127.0.0.1`. To reach it from another device on purpose, start uvicorn with `--host` and list that hostname in `MEMORIA_ALLOWED_HOSTS` (comma-separated); anyone who can reach it can see and remove the photos.

## Cloud backend (better quality)

```bash
export FAL_KEY=your_key            # fal.ai
export FAL_MODEL=fal-ai/wan-i2v    # or a Kling/Veo image-to-video endpoint
```
Then choose **Restore** on the Direct screen. Restore sends fal.ai a re-encoded copy of the photo with its metadata (location, device) removed, never the original file.

## Sound (optional, off by default)

- **Ambience**: `AMBIENCE_BACKEND=stable-audio` (Stable Audio Open on this computer: `pip install torchsde`, accept the model's licence on Hugging Face and log in once), `mmaudio` (MMAudio from its own checkout: set `MMAUDIO_DIR` and `MMAUDIO_PYTHON`), or `fal` (MMAudio in the cloud, Restore takes only). The occasion pack decides what the day sounded like.
- **Spoken lines**: `VOICE_BACKEND=f5` (`pip install f5-tts`) or `VOICE_BACKEND=command` with `VOICE_COMMAND` for an engine in its own virtualenv. A voice is added with `POST /api/voices` (a 5–60 s recording, the person's name, and a note of who agreed), listed with `GET /api/voices`, and withdrawn with `DELETE /api/voices/{id}`. There is no page for this yet.
- Sound never fails a take: if it can't be added the take stays silent, and DETAILS says so. Files with sound are tagged as AI-generated in their metadata. Tap a take to hear it.

## Tuning for 8 GB

- Env vars: `NUM_FRAMES` (default 121 ≈ 5 s), `NUM_STEPS` (default 30 — drop to 8 if you switch `LTX_MODEL` to a distilled checkpoint).
- If the card runs out of memory, Reverie retries the take by itself at lighter settings (3 seconds, then the small size) and DETAILS shows what was used; `OOM_STEP_DOWN=0` turns that off. Closing anything else that uses the GPU helps most.

## Layout

```
backend/app.py               FastAPI server + job queue + SQLite
backend/generation/video.py  LTX-Video local + fal.ai cloud backends
backend/generation/voice.py  spoken lines in a consented voice (pluggable, off by default)
backend/generation/audio.py  scene ambience backends + ffmpeg muxing (off by default)
backend/generation/sound.py  lays ambience and lines under a finished take
backend/generation/prompts.py  prompt compiler (snapshot-tested in tests/test_prompts.py)
backend/originals.py         immutable, content-addressed store for uploaded photos
frontend/index.html          the album UI
frontend/tokens.css          design tokens from the Reverie handoff (the only source)
tests/                       pytest suite: pip install -r requirements-dev.txt && python -m pytest
                             (-m "not browser" skips the Chrome end-to-end tests)
scripts/visual_compare.py    screenshots vs the Reverie prototype -> design_checks/<date>/
data/                        originals, clips, database (created at runtime)
```
