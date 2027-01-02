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
export FAL_MODEL=fal-ai/wan/v2.2-a14b/image-to-video    # or a Kling/Veo image-to-video endpoint
```
Then choose **Restore** on the Direct screen. Restore sends fal.ai a re-encoded copy of the photo with its metadata (location, device) removed, never the original file. The Direct screen says so beside the button, and counts the Restore takes sent this month (takes, not money: fal.ai's bill has the amount). A take that gets no answer within `FAL_TIMEOUT_SECONDS` (default 900) is given up on, and the next one is made.

## Sound (optional, off by default)

- **Ambience**: `AMBIENCE_BACKEND=stable-audio` (Stable Audio Open on this computer: `pip install torchsde`, accept the model's licence on Hugging Face and log in once), `mmaudio` (MMAudio from its own checkout: set `MMAUDIO_DIR` and `MMAUDIO_PYTHON`), or `fal` (MMAudio in the cloud, Restore takes only). The occasion pack decides what the day sounded like.
- **Spoken lines**: `VOICE_BACKEND=f5` (`pip install f5-tts`) or `VOICE_BACKEND=command` with `VOICE_COMMAND` for an engine in its own virtualenv. A voice is added with `POST /api/voices` (a 5–60 s recording, the person's name, and a note of who agreed), listed with `GET /api/voices`, and withdrawn with `DELETE /api/voices/{id}`. There is no page for this yet.
- Sound never fails a take: if it can't be added the take stays silent, and DETAILS says so. Files with sound are tagged as AI-generated in their metadata. Tap a take to hear it.

## Changing a clip's era

**CHANGE THE LOOK** on a kept print lays another era over the same imagining, or takes the look off, in a few seconds. Each take with a look keeps its plain picture for this, which about doubles the space it uses. Clips made before this was added can't be changed.

## Albums

**CHOOSE SEVERAL** marks prints with a tap and puts them in an album together. With an album open, **MAKE A FILM** joins its kept clips into one MP4, oldest photo first, each part marked "imagined from a photograph". Prints marked tender are left out unless you ask for them. Above 12 photos a search box finds prints by caption.

## Removing photos

**REMOVE FROM THE SHOEBOX** sets a photo aside: its original and the imagining you kept stay on this computer, and other takes are discarded. The line under the album, "1 photo set aside", opens the Set aside screen, where **Bring back** returns the print as it was and **DELETE FOR GOOD…** removes the original and its imagining permanently.

## Subtitles

Tap a face and fill in "What do they say?", and the line shows over the clip while it plays, on the print and in the takes drawer. Two people's lines take turns, in step with their voices when they are spoken. A saved copy (MP4 or GIF) has the line drawn in. If you tweak a take's prompt and change the line there, it is no longer shown.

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
backend/generation/subtitles.py  the line a person says: when it shows, and drawing it into a copy
backend/generation/prompts.py  prompt compiler (snapshot-tested in tests/test_prompts.py)
backend/generation/film.py   one labelled film of an album's kept clips
backend/albums.py            albums: one per photo; removing one never removes a photo
backend/originals.py         immutable, content-addressed store for uploaded photos
frontend/index.html          the album UI
frontend/tokens.css          design tokens from the Reverie handoff (the only source)
tests/                       pytest suite: pip install -r requirements-dev.txt && python -m pytest
                             (-m "not browser" skips the Chrome end-to-end tests)
scripts/visual_compare.py    screenshots vs the Reverie prototype -> design_checks/<date>/
backend/backup_download.py   the page's one-click backup: album_check's copy, streamed as a zip
scripts/album_check.py       read-only album check and verified backup (see below)
data/                        originals, clips, database (created at runtime)
```

## Backup and checking

```bash
python scripts/album_check.py check                  # is anything missing, damaged or stray?
python scripts/album_check.py backup /mnt/usb/album  # make or update a verified copy
python scripts/album_check.py restore /mnt/usb/album # put one back (a folder, or the page's zip)
```

All three take the data dir from `--data`, else `MEMORIA_DATA`, else `data/`.

`check` only reads: it opens the database read-only and never writes, creates or chmods anything in the data dir. It hashes every original against its name (`--quick` skips that), looks for photos without their file, finished takes without a playable video, files nothing accounts for, voices without their recording, and runs SQLite's own integrity checks. Exit code 0 is clean, 1 means something needs attention, 2 means the data dir can't be read. `--json` prints the same report for scripts, and `GET /api/health/album` returns it from the running app (quick by default, `?full=1` to hash).

`backup <destination>` snapshots the database through SQLite's backup API, so the app can stay running (pick a moment when no take is being made, or files may arrive after their rows were copied), then copies each file to a temp name, verifies it and renames it. Run it again to the same folder and it copies only what changed. It finishes by running `check` on the copy.

- It refuses to run when originals are missing or damaged, so a bad album can't quietly replace a good backup. `--force` backs up the rest; even then a good original in the backup is never overwritten by a damaged one.
- Files that have left the album (discarded takes, purged photos) stay in the backup until you pass `--prune`. The summary says how many.
- Voice recordings are included. `--no-voices` leaves out the recordings and their rows in the copied database.
- The destination must be an empty folder or an earlier backup (it holds a `BACKUP.json`), and can't be inside the data dir.
- It looks first whether the disk has room for what is still to be copied, and says how much is missing instead of stopping halfway.

`restore <backup>` takes a backup folder or the zip the page saves. Stop the app first. It checks the backup (every original hashed), copies it into a new folder beside the data dir, checks that too, and only then puts it in place, with originals read-only again. If there is already an album it refuses, unless you pass `--replace`: then the old one is renamed to `data.before-restore-<date>` and kept. It never deletes one. `--force` restores a damaged or unfinished backup as far as it goes.

From the page, **BACK UP THE SHOEBOX** in the album's tab row saves the same verified copy as one zip (`GET /api/backup`), without voice recordings, which never leave the app over the web. The page says so first when there isn't room to pack it. To restore it, stop the app and run `restore` on the zip (`RESTORE.txt` in it says the same).
