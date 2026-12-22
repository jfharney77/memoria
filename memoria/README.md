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

Upload a photo, click it, add an optional "what happens next" prompt, and press **Develop into video**. First run downloads LTX-Video (~10 GB to disk); a 5 s clip at 704×480 takes a few minutes on an 8 GB card.

## Cloud backend (better quality)

```bash
export FAL_KEY=your_key            # fal.ai
export FAL_MODEL=fal-ai/wan-i2v    # or a Kling/Veo image-to-video endpoint
```
Then pick "Cloud (fal.ai)" in the animate dialog.

## Backing up

Click **BACK UP THE SHOEBOX** in the album's tab row. The browser saves one zip holding a
snapshot of the database and every original photo and clip; the archive is checked before it
is sent. For a scheduled backup, run `python scripts/backup.py --out /path/to/backups`.

To restore, stop the server, unzip the archive into an empty folder, and start the server
with `MEMORIA_DATA` pointing at it (`RESTORE.txt` in the archive says the same).

## Sharing a clip

Open a live print and choose **DOWNLOAD, LABELED AS AI-MADE**. The copy says it was
imagined by AI in its metadata and, unless you choose "label in the file only", in a small
AI-IMAGINED mark in the corner. The kept clip in the album is not changed.

## Subtitles

Tap a face and fill in "What do they say?", and that line is shown over the clip while it
plays, in the takes drawer and on the print. Two people's lines take turns. A downloaded
copy has the line drawn in. If you tweak a take's prompt and change the line there, it is
no longer shown.

## Stopping a take

While the takes develop, choose **STOP DEVELOPING** (on the developing screen, or on the
print's page after closing it). Takes still waiting are dropped at once; the one being made
stops within a step or two and leaves nothing behind. Takes already made stay in the drawer.
A Restore take that has already gone to the cloud finishes there, and its result is thrown
away.

## Tuning for 8 GB

- Env vars: `NUM_FRAMES` (default 121 ≈ 5 s), `NUM_STEPS` (default 30 — drop to 8 if you switch `LTX_MODEL` to a distilled checkpoint).
- If you OOM: close anything else using the GPU, lower resolution in `backend/generation/video.py`, or add `pipe.enable_attention_slicing()`.

## Layout

```
backend/app.py               FastAPI server + job queue + SQLite
backend/generation/video.py  LTX-Video local + fal.ai cloud backends
backend/generation/voice.py  Phase 2: Chatterbox voice cloning (stub)
backend/generation/audio.py  Phase 3: ambience + ffmpeg muxing
backend/generation/prompts.py  prompt compiler (snapshot-tested in tests/test_prompts.py)
backend/backup.py            one-click backup archive (database snapshot + media)
backend/labeling.py          labels a downloaded clip as AI-made
backend/subtitles.py         the line a person says: when it shows, and drawing it into a download
backend/albums.py            albums: one per photo; removing one never removes a photo
backend/cancelling.py        stopping a queued or running take
backend/originals.py         immutable, content-addressed store for uploaded photos
frontend/index.html          the album UI
frontend/tokens.css          design tokens from the Reverie handoff (the only source)
tests/                       pytest suite: pip install -r requirements-dev.txt && python -m pytest
scripts/backup.py            the same backup from the command line
scripts/visual_compare.py    screenshots vs the Reverie prototype -> design_checks/<date>/
data/                        originals, clips, database (created at runtime)
```
