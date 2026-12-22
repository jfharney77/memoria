"""Memoria — living photo album server.

Run:  uvicorn backend.app:app --reload --port 8000
Then open http://localhost:8000
"""
import os
import sqlite3
import threading
import queue
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("MEMORIA_DATA") or ROOT / "data")
PHOTOS_DIR = DATA / "photos"        # legacy uploads (pre content-addressing); read only
ORIGINALS_DIR = DATA / "originals"  # immutable, content-addressed uploads
CLIPS_DIR = DATA / "clips"          # the outputs tree: every take and era re-encode
BACKUPS_DIR = DATA / "backups"      # where a backup archive is built before it's sent; never backed up
EXPORTS_DIR = DATA / "exports"      # labeled copies on their way to a download; deleted once sent
DB_PATH = DATA / "memoria.db"
for d in (PHOTOS_DIR, ORIGINALS_DIR, CLIPS_DIR):
    d.mkdir(parents=True, exist_ok=True)

from backend import cancelling  # noqa: E402
from backend.originals import OriginalsStore  # noqa: E402

originals = OriginalsStore(ORIGINALS_DIR)

app = FastAPI(title="Memoria")

# ---------------------------------------------------------------- database


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS photos (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                caption TEXT DEFAULT '',
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS clips (
                id TEXT PRIMARY KEY,
                photo_id TEXT NOT NULL REFERENCES photos(id),
                filename TEXT,
                prompt TEXT,
                backend TEXT,
                status TEXT NOT NULL DEFAULT 'queued',
                error TEXT,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS faces (
                photo_id TEXT NOT NULL REFERENCES photos(id),
                idx INTEGER NOT NULL,
                name TEXT,
                l REAL, t REAL, w REAL, h REAL,
                PRIMARY KEY (photo_id, idx)
            );
            """
        )
        # migrations for the Reverie design (eras, occasions, directions, takes)
        cols = lambda t: {r[1] for r in conn.execute(f"PRAGMA table_info({t})")}
        photo_cols = cols("photos")
        if "tender" not in photo_cols:
            conn.execute("ALTER TABLE photos ADD COLUMN tender INTEGER DEFAULT 0")
        # protected originals: content address + two-step removal
        for col, ddl in [("sha256", "TEXT"), ("original", "TEXT"), ("removed_at", "REAL")]:
            if col not in photo_cols:
                conn.execute(f"ALTER TABLE photos ADD COLUMN {col} {ddl}")
        clip_cols = cols("clips")
        for col, ddl in [("era", "TEXT"), ("occasion", "TEXT"), ("scene", "TEXT"),
                         ("directions", "TEXT"), ("batch_id", "TEXT"),
                         ("kept", "INTEGER DEFAULT 0"),
                         # job tracking: explicit states, progress, timing, VRAM
                         ("progress", "REAL"), ("started_at", "REAL"), ("finished_at", "REAL"),
                         ("error_detail", "TEXT"), ("peak_vram_gb", "REAL"),
                         ("settings", "TEXT"),
                         # the take's recipe: exactly what the model received
                         ("final_prompt", "TEXT"), ("negative_prompt", "TEXT"),
                         ("seed", "INTEGER"), ("source_clip_id", "TEXT")]:
            if col not in clip_cols:
                conn.execute(f"ALTER TABLE clips ADD COLUMN {col} {ddl}")
        # albums (SPEC.md §4): one album per photo, none means loose in the shoebox
        from backend import albums as _albums
        _albums.migrate(conn)
        # stopping a take (cancelling.py): the API asks, the worker stops at its next report
        cancelling.migrate(conn)
        # older rows stored the raw exception as the error; keep it as detail, show a sentence
        from backend.generation import errors
        for r in conn.execute("SELECT id, error, backend FROM clips WHERE status='error'").fetchall():
            raw = r["error"] or ""
            msg = (errors.INTERRUPTED if raw.startswith("interrupted")
                   else errors.friendly(RuntimeError(raw), {"backend": r["backend"] or "local"}))
            conn.execute("UPDATE clips SET status='failed', error=?, error_detail=? WHERE id=?",
                         (msg, raw, r["id"]))


init_db()


def adopt_legacy_photos():
    """Copy pre-existing uploads from data/photos into the originals store.
    Copy only: the legacy file is left where it was (see DEFERRED_ACTIONS.md)."""
    with db() as conn:
        rows = conn.execute("SELECT id, filename FROM photos WHERE original IS NULL").fetchall()
        for r in rows:
            legacy = PHOTOS_DIR / r["filename"]
            if not legacy.is_file():
                continue
            sha, rel = originals.put(legacy.read_bytes(), legacy.suffix.lower())
            conn.execute("UPDATE photos SET sha256=?, original=? WHERE id=?", (sha, rel, r["id"]))


adopt_legacy_photos()

# Job states, in order. A take is one job. It ends done, failed or cancelled (stopped
# by the person; see cancelling.py).
ACTIVE = cancelling.ACTIVE
PENDING = ("queued",) + ACTIVE
# Seconds per take before any take has finished on this machine (the UI's honest ETAs).
DEFAULT_TAKE_SECONDS = {"local": 240.0, "fal": 60.0}

# Jobs left queued or in progress by a previous process died with it — requeue the
# queued ones after the worker starts; mark the interrupted ones as failed, except those
# already being stopped, which end as cancelled (they were going to stop anyway).
with db() as _conn:
    from backend.generation.errors import INTERRUPTED as _INTERRUPTED
    cancelling.settle_after_restart(_conn)
    _conn.execute(
        f"UPDATE clips SET status='failed', error=?, error_detail='server stopped mid-job'"
        f" WHERE status IN ('running',{','.join('?' * len(ACTIVE))})",
        (_INTERRUPTED, *ACTIVE),
    )
    _orphaned = [r["id"] for r in _conn.execute(
        "SELECT id FROM clips WHERE status='queued' ORDER BY created_at")]

# ------------------------------------------------------------- job queue
# One GPU, one job at a time. A daemon thread drains the queue.

job_queue: "queue.Queue[str]" = queue.Queue()


def run_job(clip_id: str):
    """Make one take. Every failure ends as status='failed' with a plain-language error;
    a take that was stopped ends as status='cancelled' with no error and no file."""
    import json
    from backend.generation import errors
    from backend.generation import video as video_gen

    with db() as conn:
        row = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
        # one conditional UPDATE: a take stopped while it waited is never started
        if not row or not cancelling.claim(conn, clip_id):
            return
    backend = row["backend"] or os.getenv("VIDEO_BACKEND", "local")
    settings = json.loads(row["settings"]) if row["settings"] else None

    def set_stage(stage, progress=None):
        # raises cancelling.Cancelled once a stop is requested, which unwinds the backend
        # from inside its own progress callback (local: within one denoising step)
        with db() as conn:
            cancelling.report(conn, clip_id, stage, progress)

    report = {}
    out_path = None
    stopped = False
    try:
        photo_path = _photo_path(row["photo_id"])
        if not photo_path.exists():
            raise FileNotFoundError(f"photo file missing: {photo_path.name}")
        out_path = originals.guard_derivative(CLIPS_DIR / f"{clip_id}.mp4")
        exact = row["final_prompt"] is not None  # rows from before recipes were stored aren't
        video_gen.generate(
            image_path=str(photo_path),
            prompt=row["final_prompt"] if exact else (row["prompt"] or ""),
            out_path=str(out_path),
            backend=backend,
            negative_prompt=row["negative_prompt"],
            seed=row["seed"],
            exact=exact,
            settings=settings,
            on_stage=set_stage,
            report=report,
        )
        if row["era"]:
            from backend.generation import style
            set_stage("encoding")
            style.apply_era(str(out_path), row["era"])
        with db() as conn:
            cancelling.finish(
                conn, clip_id,
                "status='done', filename=?, error=NULL, error_detail=NULL,"
                " progress=1, finished_at=?, peak_vram_gb=?, seed=COALESCE(seed, ?)",
                (out_path.name, time.time(), report.get("peak_vram_gb"), report.get("seed")),
            )
    except cancelling.Cancelled:
        stopped = True
    except Exception as exc:  # every failure becomes a sentence the UI can show
        with db() as conn:
            if cancelling.requested(conn, clip_id):
                # a backend that wrapped our Cancelled, or failed while being stopped:
                # the person asked for it to stop, so it stopped
                stopped = True
            else:
                conn.execute(
                    "UPDATE clips SET status='failed', error=?, error_detail=?, finished_at=?,"
                    " peak_vram_gb=? WHERE id=?",
                    (errors.friendly(exc, settings or {"backend": backend}),
                     f"{type(exc).__name__}: {exc}"[:2000], time.time(),
                     report.get("peak_vram_gb"), clip_id),
                )
    if stopped:
        # outside the except block, so the traceback no longer pins the backend's tensors
        if out_path is not None:
            out_path.unlink(missing_ok=True)
        if backend == "local":
            video_gen._free_vram()
        with db() as conn:
            cancelling.mark_cancelled(conn, clip_id)


def worker_loop():
    while True:
        clip_id = job_queue.get()
        try:
            run_job(clip_id)
        except Exception:  # never let one bad job kill the only worker
            pass


def _photo_path(photo_id: str) -> Path:
    """Where a photo's original lives. Callers only ever read it."""
    with db() as conn:
        row = conn.execute("SELECT filename, original FROM photos WHERE id=?", (photo_id,)).fetchone()
    if not row:
        raise RuntimeError(f"photo {photo_id} not found")
    return originals.path(row["original"]) if row["original"] else PHOTOS_DIR / row["filename"]


def _photo_url(p) -> str:
    return f"/media/originals/{p['original']}" if p["original"] else f"/media/photos/{p['filename']}"


if not os.getenv("MEMORIA_NO_WORKER"):  # tests drive run_job() directly
    threading.Thread(target=worker_loop, daemon=True).start()
    for _cid in _orphaned:
        job_queue.put(_cid)


def _take_seconds(conn, backend: str) -> float:
    """Observed seconds per take on this machine (mean of the last 10), else a default."""
    rows = conn.execute(
        "SELECT finished_at - started_at AS secs FROM clips WHERE status='done'"
        " AND COALESCE(backend, ?)=? AND started_at IS NOT NULL AND finished_at IS NOT NULL"
        " ORDER BY finished_at DESC LIMIT 10",
        (os.getenv("VIDEO_BACKEND", "local"), backend),
    ).fetchall()
    secs = [r["secs"] for r in rows if r["secs"] and r["secs"] > 0]
    return sum(secs) / len(secs) if secs else DEFAULT_TAKE_SECONDS.get(backend, 240.0)


def _eta_seconds(conn, c) -> float | None:
    """Seconds until this take is done: what's left of the take in progress ahead of it,
    plus a full observed take for each queued one ahead, plus itself."""
    if c["status"] not in PENDING:
        return None
    default_backend = os.getenv("VIDEO_BACKEND", "local")
    now = time.time()
    ahead = conn.execute(
        f"SELECT * FROM clips WHERE status IN ({','.join('?' * len(PENDING))})"
        " AND (created_at < ? OR (created_at = ? AND id < ?)) ORDER BY created_at",
        (*PENDING, c["created_at"], c["created_at"], c["id"]),
    ).fetchall()
    total = 0.0
    for r in list(ahead) + [c]:
        per = _take_seconds(conn, r["backend"] or default_backend)
        if r["status"] in ACTIVE and r["started_at"]:
            left = per - (now - r["started_at"])
            if r["status"] == "generating" and r["progress"]:
                # extrapolate from this take's own pace once it's moving
                left = (now - r["started_at"]) * (1 - r["progress"]) / r["progress"]
            total += max(left, 5.0)
        else:
            total += per
    return round(total)

# ------------------------------------------------------------------ API


class Direction(BaseModel):
    name: str = ""
    action: str = ""
    line: str = ""


class AnimateRequest(BaseModel):
    prompt: str = ""  # legacy free-form prompt; used when no directions/scene given
    backend: str | None = None
    # Direct-this-Memory fields
    scene: str = ""
    directions: list[Direction] = []
    occasion: str | None = None
    era: str | None = None
    engine: str | None = None  # sketch -> local, restore -> fal
    takes: int = 1
    size: str = "standard"  # standard | small  (local only)
    seconds: int = 5        # 5 | 3            (local only)


def _image_size(photo_id: str) -> tuple[int, int] | None:
    from PIL import Image
    try:
        with Image.open(_photo_path(photo_id)) as im:
            return im.size
    except Exception:
        return None


def _batch_settings(photo_id: str | None, backend: str | None, size: str, seconds: int) -> dict:
    from backend.generation import video
    backend = backend or os.getenv("VIDEO_BACKEND", "local")
    return video.resolve_settings(_image_size(photo_id) if photo_id else None, backend,
                                  size=size if size in video.SIZES else "standard",
                                  seconds=seconds if seconds in video.FRAMES_FOR_SECONDS else 5)


def _recipe(c) -> dict:
    """Everything needed to reproduce a take, as shown next to it in the UI."""
    import json
    from backend.generation import style
    from backend.generation.video import DEFAULT_NEGATIVE_PROMPT, build_prompt

    return {
        "compiled_prompt": c["prompt"] or "",
        "prompt": c["final_prompt"] if c["final_prompt"] is not None else build_prompt(c["prompt"] or ""),
        "negative_prompt": c["negative_prompt"] if c["negative_prompt"] is not None else DEFAULT_NEGATIVE_PROMPT,
        "seed": c["seed"],
        "settings": json.loads(c["settings"]) if c["settings"] else None,
        "era": c["era"],
        "era_filter": style.ERA_FILTERS.get(c["era"]) if c["era"] else None,
        "occasion": c["occasion"],
        "scene": c["scene"],
        "directions": json.loads(c["directions"]) if c["directions"] else [],
        "source_clip_id": c["source_clip_id"],
        "reproducible": c["final_prompt"] is not None and c["seed"] is not None,
    }


def _subtitles(recipe: dict) -> list[dict]:
    """The lines this take was directed to say, timed as fractions of the clip."""
    from backend import subtitles
    return subtitles.cues(recipe["directions"], recipe["prompt"])


def _stopping(c) -> bool:
    """A take being made whose stop was requested; it ends as cancelled shortly."""
    return c["status"] in ACTIVE and c["cancel_requested_at"] is not None


def _clip_json(c, conn=None) -> dict:
    import json
    recipe = _recipe(c)
    return {
        "id": c["id"],
        "status": c["status"],
        "stopping": _stopping(c),
        "progress": c["progress"],
        "eta_seconds": _eta_seconds(conn, c) if conn is not None else None,
        "error": c["error"],
        "settings": json.loads(c["settings"]) if c["settings"] else None,
        "url": f"/media/clips/{c['filename']}" if c["filename"] else None,
        "prompt": c["prompt"],
        "era": c["era"],
        "occasion": c["occasion"],
        "batch_id": c["batch_id"],
        "kept": bool(c["kept"]),
        "subtitles": _subtitles(recipe),
        "recipe": recipe,
    }


@app.get("/api/photos")
def list_photos(album: str | None = None):
    """Every print, or one album's (album=<id>), or those in no album (album=loose)."""
    where, args = "removed_at IS NULL", ()
    if album == "loose":
        where += " AND album_id IS NULL"
    elif album:
        where, args = where + " AND album_id=?", (album,)
    with db() as conn:
        photos = conn.execute(
            f"SELECT * FROM photos WHERE {where} ORDER BY created_at DESC", args
        ).fetchall()
        out = []
        for p in photos:
            clips = conn.execute(
                "SELECT * FROM clips WHERE photo_id=? ORDER BY created_at DESC",
                (p["id"],),
            ).fetchall()
            kept = next((c for c in clips if c["kept"] and c["status"] == "done"), None)
            developing = any(c["status"] in PENDING for c in clips)
            latest = clips[0] if clips else None
            date_label = time.strftime("%b '%y", time.localtime(p["created_at"])).upper()
            out.append(
                {
                    "id": p["id"],
                    "url": _photo_url(p),
                    "caption": p["caption"],
                    "tender": bool(p["tender"]),
                    "album_id": p["album_id"],
                    "date": date_label,
                    "kept_clip": _clip_json(kept) if kept else None,
                    "developing": developing,
                    "occasion": (kept or latest)["occasion"] if (kept or latest) else None,
                    # legacy shape, still used by tooling
                    "clip": _clip_json(latest) if latest else None,
                }
            )
    return out


@app.post("/api/photos")
async def upload_photo(file: UploadFile = File(...), caption: str = "", album_id: str | None = None):
    from backend import albums

    ext = Path(file.filename or "photo.jpg").suffix.lower() or ".jpg"
    if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise HTTPException(400, "That file isn't a photo Reverie can use. Choose a JPG, PNG or WebP.")
    if album_id:
        with db() as conn:
            try:
                albums.get(conn, album_id)
            except albums.AlbumError as e:
                raise HTTPException(e.status, e.message) from e
    photo_id = uuid.uuid4().hex[:12]
    sha, rel = originals.put(await file.read(), ext)  # immutable from here on
    with db() as conn:
        conn.execute(
            "INSERT INTO photos (id, filename, caption, created_at, sha256, original, album_id)"
            " VALUES (?,?,?,?,?,?,?)",
            (photo_id, Path(rel).name, caption, time.time(), sha, rel, album_id or None),
        )
    return {"id": photo_id, "url": f"/media/originals/{rel}", "sha256": sha,
            "album_id": album_id or None}


@app.post("/api/photos/{photo_id}/animate")
def animate(photo_id: str, req: AnimateRequest):
    from backend.generation import prompts

    with db() as conn:
        if not conn.execute("SELECT 1 FROM photos WHERE id=? AND removed_at IS NULL",
                            (photo_id,)).fetchone():
            raise HTTPException(404, "photo not found")

    backend = req.backend or {"sketch": "local", "restore": "fal"}.get(req.engine or "", None)
    directions = [d.model_dump() for d in req.directions]
    r = prompts.recipe(req.scene, directions, req.occasion, req.era, fallback=req.prompt)
    takes = max(1, min(3, req.takes))
    settings = _batch_settings(photo_id, backend, req.size, req.seconds)
    return _queue_batch(photo_id, backend, takes, settings, r["compiled_prompt"], r["prompt"],
                        r["negative_prompt"], seeds=[None] * takes, era=req.era,
                        occasion=req.occasion, scene=req.scene, directions=directions)


def _queue_batch(photo_id, backend, takes, settings, compiled, final_prompt, negative_prompt,
                 seeds, era, occasion, scene, directions, source_clip_id=None) -> dict:
    """Insert one clip row per take with its full recipe, then queue them."""
    import json
    from backend.generation.video import new_seed

    batch_id = uuid.uuid4().hex[:12]
    clip_ids = []
    with db() as conn:
        for i in range(takes):
            clip_id = uuid.uuid4().hex[:12]
            conn.execute(
                "INSERT INTO clips (id, photo_id, prompt, backend, status, created_at,"
                " era, occasion, scene, directions, batch_id, settings,"
                " final_prompt, negative_prompt, seed, source_clip_id)"
                " VALUES (?,?,?,?, 'queued', ?,?,?,?,?,?,?,?,?,?,?)",
                (clip_id, photo_id, compiled, backend, time.time(),
                 era, occasion, scene, json.dumps(directions), batch_id,
                 json.dumps(settings), final_prompt, negative_prompt,
                 seeds[i] if seeds[i] is not None else new_seed(), source_clip_id),
            )
            clip_ids.append(clip_id)
    for cid in clip_ids:
        job_queue.put(cid)
    return {"batch_id": batch_id, "clip_ids": clip_ids, "clip_id": clip_ids[0], "status": "queued"}


class RegenerateRequest(BaseModel):
    prompt: str | None = None           # None = the take's exact prompt; text = tweaked
    negative_prompt: str | None = None  # None = the take's exact negative prompt
    same_seed: bool = True              # False = same recipe, new seed
    takes: int = 1


@app.get("/api/clips/{clip_id}")
def clip_detail(clip_id: str):
    with db() as conn:
        row = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
        if not row:
            raise HTTPException(404, "clip not found")
        return _clip_json(row, conn)


@app.post("/api/clips/{clip_id}/regenerate")
def regenerate_clip(clip_id: str, req: RegenerateRequest):
    """Make the take again from its stored recipe: same prompt, negative prompt, seed,
    settings and era, unless the request tweaks the prompt or asks for a new seed."""
    import json

    with db() as conn:
        c = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
        if not c:
            raise HTTPException(404, "clip not found")
        if not conn.execute("SELECT 1 FROM photos WHERE id=? AND removed_at IS NULL",
                            (c["photo_id"],)).fetchone():
            raise HTTPException(404, "The photo for this take has been removed from the shoebox.")
    recipe = _recipe(c)
    tweaked = req.prompt is not None and req.prompt.strip() != recipe["prompt"]
    final_prompt = req.prompt.strip() if tweaked else recipe["prompt"]
    if not final_prompt:
        raise HTTPException(400, "The prompt is empty. Write what should happen, then try again.")
    negative = recipe["negative_prompt"] if req.negative_prompt is None else req.negative_prompt.strip()
    takes = max(1, min(3, req.takes))
    same_seed = req.same_seed and recipe["seed"] is not None
    seeds = [recipe["seed"] if same_seed and i == 0 else None for i in range(takes)]
    settings = recipe["settings"] or _batch_settings(c["photo_id"], c["backend"], "standard", 5)
    return _queue_batch(
        c["photo_id"], c["backend"], takes, settings,
        compiled=final_prompt if tweaked else recipe["compiled_prompt"],
        final_prompt=final_prompt, negative_prompt=negative, seeds=seeds,
        era=c["era"], occasion=c["occasion"], scene=c["scene"],
        directions=json.loads(c["directions"]) if c["directions"] else [],
        source_clip_id=clip_id,
    )


@app.get("/api/batches/{batch_id}")
def batch_status(batch_id: str):
    with db() as conn:
        rows = conn.execute(
            "SELECT * FROM clips WHERE batch_id=? ORDER BY created_at", (batch_id,)
        ).fetchall()
        if not rows:
            raise HTTPException(404, "batch not found")
        takes = [_clip_json(r, conn) for r in rows]
    etas = [t["eta_seconds"] for t in takes if t["eta_seconds"] is not None]
    return {"batch_id": batch_id, "takes": takes, "eta_seconds": max(etas) if etas else None}


def _cancel_call(fn, *args):
    with db() as conn:
        try:
            return fn(conn, *args)
        except cancelling.CancelError as e:
            raise HTTPException(e.status, e.message) from e


@app.post("/api/clips/{clip_id}/cancel")
def cancel_clip(clip_id: str):
    """Stop one take: a queued one at once, one being made at its next progress report."""
    _cancel_call(cancelling.stop, clip_id)
    with db() as conn:
        row = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
        return _clip_json(row, conn)


@app.post("/api/batches/{batch_id}/cancel")
def cancel_batch(batch_id: str):
    """Stop every take in a batch that hasn't finished. Takes already made are kept."""
    return _cancel_call(cancelling.stop_batch, batch_id)


class PreflightRequest(BaseModel):
    engine: str | None = None
    backend: str | None = None
    takes: int = 1
    size: str = "standard"
    seconds: int = 5
    photo_id: str | None = None


@app.post("/api/preflight")
def preflight_check(req: PreflightRequest):
    """Before a batch: will it fit on this GPU, and how long will it take?"""
    from backend.generation import preflight

    backend = (req.backend or {"sketch": "local", "restore": "fal"}.get(req.engine or "")
               or os.getenv("VIDEO_BACKEND", "local"))
    settings = _batch_settings(req.photo_id, backend, req.size, req.seconds)
    takes = max(1, min(3, req.takes))
    with db() as conn:
        per_take = _take_seconds(conn, backend)
        observed = None
        if backend == "local":
            r = conn.execute(
                "SELECT MAX(peak_vram_gb) AS peak FROM clips WHERE peak_vram_gb IS NOT NULL"
                " AND json_extract(settings,'$.width')*json_extract(settings,'$.height')=?"
                " AND json_extract(settings,'$.num_frames')=?",
                (settings["width"] * settings["height"], settings["num_frames"]),
            ).fetchone()
            observed = r["peak"] if r else None
    result = preflight.check(settings, takes, per_take, observed_peak_gb=observed)
    return {**result, "takes": takes, "settings": settings,
            "eta_seconds": round(per_take * takes)}


@app.get("/api/clips/{clip_id}/download")
def download_labeled(clip_id: str, mark: str = "visible"):
    """A copy of a finished take, labeled as AI-made (SPEC.md ethics note). The label is
    always in the file's metadata; mark=visible (the default) also burns it into the frame,
    because sharing sites often strip metadata. A directed line is drawn in as a subtitle
    either way, since a downloaded file has no page to show it. Never falls back to the unlabeled file."""
    import json
    import shutil
    import tempfile
    from backend import labeling, subtitles

    if mark not in ("visible", "file"):
        raise HTTPException(400, "mark must be 'visible' or 'file'.")
    with db() as conn:
        c = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
        if not c:
            raise HTTPException(404, "clip not found")
        if c["status"] != "done" or not c["filename"]:
            raise HTTPException(400, "This take isn't finished yet, so it can't be downloaded.")
        p = conn.execute("SELECT caption FROM photos WHERE id=?", (c["photo_id"],)).fetchone()
    settings = json.loads(c["settings"]) if c["settings"] else {}
    caption = p["caption"] if p else ""
    info = {"caption": caption, "model": settings.get("model"),
            "made_at": c["finished_at"] or c["created_at"]}
    EXPORTS_DIR.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="label-", dir=EXPORTS_DIR))
    dest = originals.guard_derivative(tmp / "labeled.mp4")
    try:
        labeling.label_clip(CLIPS_DIR / c["filename"], dest, info, visible=(mark == "visible"),
                            cues=_subtitles(_recipe(c)))
    except subtitles.SubtitleError as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(500, str(exc)) from exc
    except Exception as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        raise HTTPException(500, "The labeled copy couldn't be made, so nothing was downloaded. "
                                 "Check that ffmpeg is installed, then try again.") from exc
    return FileResponse(dest, media_type="video/mp4", filename=labeling.download_name(caption),
                        background=BackgroundTask(shutil.rmtree, tmp, ignore_errors=True))


@app.post("/api/clips/{clip_id}/keep")
def keep_clip(clip_id: str):
    with db() as conn:
        row = conn.execute("SELECT photo_id, status FROM clips WHERE id=?", (clip_id,)).fetchone()
        if not row:
            raise HTTPException(404, "clip not found")
        if row["status"] != "done":
            raise HTTPException(400, "This take isn't finished yet, so it can't be kept.")
        conn.execute("UPDATE clips SET kept=0 WHERE photo_id=?", (row["photo_id"],))
        conn.execute("UPDATE clips SET kept=1 WHERE id=?", (clip_id,))
    return {"ok": True}


class SuggestRequest(BaseModel):
    occasion: str | None = None
    era: str | None = None


@app.post("/api/photos/{photo_id}/suggest")
def suggest_direction(photo_id: str, req: SuggestRequest):
    """Ask the local vision model (Ollama) to propose the scene direction."""
    from backend.generation import describe

    with db() as conn:
        p = conn.execute("SELECT filename FROM photos WHERE id=?", (photo_id,)).fetchone()
    if not p:
        raise HTTPException(404, "photo not found")
    try:
        scene = describe.suggest_scene(str(_photo_path(photo_id)), req.occasion, req.era)
    except Exception as exc:
        raise HTTPException(503, "Couldn't reach the photo-reading helper (Ollama). "
                                 "Check that Ollama is running, then try again.") from exc
    if not scene:
        raise HTTPException(503, "The photo-reading helper had no suggestion this time. "
                                 "Try again, or write the scene yourself.")
    return {"scene": scene}


@app.delete("/api/clips/{clip_id}")
def delete_clip(clip_id: str):
    with db() as conn:
        row = conn.execute("SELECT filename, status FROM clips WHERE id=?", (clip_id,)).fetchone()
        if not row:
            raise HTTPException(404, "clip not found")
        if row["status"] in ACTIVE:
            raise HTTPException(400, "This take is still being made. Stop it first, or wait for it to finish, then discard it.")
        conn.execute("DELETE FROM clips WHERE id=?", (clip_id,))
    if row["filename"]:
        originals.guard_derivative(CLIPS_DIR / row["filename"]).unlink(missing_ok=True)
    return {"ok": True}


@app.get("/api/photos/{photo_id}/faces")
def photo_faces(photo_id: str):
    """Detected faces as % boxes. Cached in the faces table. Empty list when
    InsightFace isn't installed — the Direct screen degrades to scene-only."""
    with db() as conn:
        p = conn.execute("SELECT filename FROM photos WHERE id=?", (photo_id,)).fetchone()
        if not p:
            raise HTTPException(404, "photo not found")
        cached = conn.execute(
            "SELECT * FROM faces WHERE photo_id=? ORDER BY idx", (photo_id,)
        ).fetchall()
    if cached:
        return [{"name": f["name"], "l": f["l"], "t": f["t"], "w": f["w"], "h": f["h"]} for f in cached]
    try:
        from insightface.app import FaceAnalysis
        import cv2
    except ImportError:
        return []
    img = cv2.imread(str(_photo_path(photo_id)))
    if img is None:
        return []
    fa = _face_analyzer()
    ih, iw = img.shape[:2]
    faces = []
    for i, f in enumerate(fa.get(img)):
        x1, y1, x2, y2 = f.bbox
        faces.append({"name": f"Person {i + 1}",
                      "l": 100 * x1 / iw, "t": 100 * y1 / ih,
                      "w": 100 * (x2 - x1) / iw, "h": 100 * (y2 - y1) / ih})
    with db() as conn:
        for i, f in enumerate(faces):
            conn.execute(
                "INSERT OR REPLACE INTO faces (photo_id, idx, name, l, t, w, h) VALUES (?,?,?,?,?,?,?)",
                (photo_id, i, f["name"], f["l"], f["t"], f["w"], f["h"]),
            )
    return faces


_fa_cache = {}


def _face_analyzer():
    if "fa" not in _fa_cache:
        from insightface.app import FaceAnalysis
        fa = FaceAnalysis(name="buffalo_l")
        fa.prepare(ctx_id=0, det_size=(640, 640))
        _fa_cache["fa"] = fa
    return _fa_cache["fa"]


@app.get("/api/jobs/{clip_id}")
def job_status(clip_id: str):
    with db() as conn:
        row = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
        if not row:
            raise HTTPException(404, "job not found")
        eta = _eta_seconds(conn, row)
    return {
        "id": row["id"],
        "status": row["status"],
        "stopping": _stopping(row),
        "progress": row["progress"],
        "eta_seconds": eta,
        "error": row["error"],
        "url": f"/media/clips/{row['filename']}" if row["filename"] else None,
    }


# Removing a memory is two steps. Step one (DELETE) removes every derivative and
# sets the photo aside; its original stays on disk. Step two (purge) deletes
# originals, and only when the caller confirms the exact number of photos lost.


def _set_aside(conn) -> list:
    return conn.execute(
        "SELECT id, caption, original FROM photos WHERE removed_at IS NOT NULL ORDER BY removed_at"
    ).fetchall()


@app.delete("/api/photos/{photo_id}")
def delete_photo(photo_id: str):
    with db() as conn:
        row = conn.execute("SELECT * FROM photos WHERE id=?", (photo_id,)).fetchone()
        if not row:
            raise HTTPException(404, "photo not found")
        busy = conn.execute(
            f"SELECT 1 FROM clips WHERE photo_id=? AND status IN ({','.join('?' * len(ACTIVE))})",
            (photo_id, *ACTIVE),
        ).fetchone()
        if busy:
            raise HTTPException(400, "A take of this photo is still being made. "
                                     "Stop it, or wait for it to finish, then remove the photo.")
        clips = conn.execute("SELECT filename FROM clips WHERE photo_id=?", (photo_id,)).fetchall()
        for c in clips:
            if c["filename"]:
                originals.guard_derivative(CLIPS_DIR / c["filename"]).unlink(missing_ok=True)
        conn.execute("DELETE FROM clips WHERE photo_id=?", (photo_id,))
        conn.execute("DELETE FROM faces WHERE photo_id=?", (photo_id,))
        conn.execute("UPDATE photos SET removed_at=? WHERE id=?", (time.time(), photo_id))
        pending = [r["id"] for r in _set_aside(conn)]
    return {"ok": True, "derivatives_removed": len(clips), "original_kept": True,
            "originals_pending": len(pending), "pending_photo_ids": pending}


@app.post("/api/photos/{photo_id}/restore")
def restore_photo(photo_id: str):
    with db() as conn:
        cur = conn.execute("UPDATE photos SET removed_at=NULL WHERE id=? AND removed_at IS NOT NULL",
                           (photo_id,))
    if not cur.rowcount:
        raise HTTPException(404, "no set-aside photo with that id")
    return {"ok": True}


@app.get("/api/originals/pending")
def pending_originals():
    with db() as conn:
        rows = _set_aside(conn)
    return {"count": len(rows), "photos": [{"id": r["id"], "caption": r["caption"]} for r in rows]}


class PurgeRequest(BaseModel):
    photo_ids: list[str]
    confirm_count: int  # must equal the number of photos that will be lost


@app.post("/api/originals/purge")
def purge_originals(req: PurgeRequest):
    ids = sorted(set(req.photo_ids))
    with db() as conn:
        rows = conn.execute(
            f"SELECT * FROM photos WHERE removed_at IS NOT NULL AND id IN ({','.join('?' * len(ids))})",
            ids,
        ).fetchall() if ids else []
        if len(rows) != len(ids):
            raise HTTPException(400, "Only photos already removed from the shoebox can be deleted for good.")
        if req.confirm_count != len(ids) or not ids:
            raise HTTPException(409, f"This deletes {len(ids)} original photo{'s' if len(ids) != 1 else ''} "
                                     "for good. Confirm with that number to go ahead.")
        deleted_files = 0
        for r in rows:
            conn.execute("DELETE FROM photos WHERE id=?", (r["id"],))
            if r["original"] and not conn.execute(
                    "SELECT 1 FROM photos WHERE original=?", (r["original"],)).fetchone():
                originals.delete_original(r["original"])
                deleted_files += 1
    return {"ok": True, "photos_lost": len(ids), "files_deleted": deleted_files}


# ---------------------------------------------------------------- backup


@app.get("/api/backup")
def download_backup():
    """The whole shoebox as one zip: a database snapshot plus every original and clip.
    Built in data/backups/, sent as a download, then deleted from the server."""
    from backend import backup

    with db() as conn:
        busy = [r["filename"] or f"{r['id']}.mp4" for r in conn.execute(
            f"SELECT id, filename FROM clips WHERE status IN ({','.join('?' * len(ACTIVE))})",
            ACTIVE)]
    name = backup.backup_name()
    dest = BACKUPS_DIR / name
    try:
        manifest = backup.write_backup(DATA, DB_PATH, dest, skip=busy)
    except Exception as exc:
        raise HTTPException(500, "The backup couldn't be made, so nothing was saved. "
                                 f"Check there is free disk space, then try again. ({exc})") from exc
    return FileResponse(
        dest, media_type="application/zip", filename=name,
        headers={"X-Memoria-Photos": str(manifest["photos"]),
                 "X-Memoria-Skipped": str(len(manifest["skipped"]))},
        background=BackgroundTask(dest.unlink, missing_ok=True),
    )


# ---------------------------------------------------------------- albums
# Removing an album never removes a photo; its prints go back to being loose.


class AlbumName(BaseModel):
    name: str


class AlbumChoice(BaseModel):
    album_id: str | None = None  # None = loose in the shoebox


def _album_call(fn, *args):
    from backend import albums
    with db() as conn:
        try:
            return fn(conn, *args)
        except albums.AlbumError as e:
            raise HTTPException(e.status, e.message) from e


@app.get("/api/albums")
def list_albums():
    from backend import albums
    with db() as conn:
        rows = albums.listing(conn)
    return [{"id": a["id"], "name": a["name"], "count": a["count"],
             "cover_url": _photo_url(a["cover"]) if a["cover"] else None} for a in rows]


@app.post("/api/albums")
def create_album(req: AlbumName):
    from backend import albums
    return _album_call(albums.create, req.name)


@app.patch("/api/albums/{album_id}")
def rename_album(album_id: str, req: AlbumName):
    from backend import albums
    return _album_call(albums.rename, album_id, req.name)


@app.delete("/api/albums/{album_id}")
def delete_album(album_id: str):
    from backend import albums
    return {"ok": True, "photos_loosened": _album_call(albums.remove, album_id)}


@app.put("/api/photos/{photo_id}/album")
def set_photo_album(photo_id: str, req: AlbumChoice):
    from backend import albums
    _album_call(albums.assign, photo_id, req.album_id)
    return {"ok": True, "album_id": req.album_id}


# ------------------------------------------------------------- media + UI

app.mount("/media/photos", StaticFiles(directory=PHOTOS_DIR), name="photos")
app.mount("/media/originals", StaticFiles(directory=ORIGINALS_DIR), name="originals")
app.mount("/media/clips", StaticFiles(directory=CLIPS_DIR), name="clips")


@app.get("/")
def index():
    return FileResponse(ROOT / "frontend" / "index.html")


@app.get("/tokens.css")
def design_tokens():
    """Reverie design tokens: the one stylesheet index.html depends on."""
    return FileResponse(ROOT / "frontend" / "tokens.css", media_type="text/css")
