"""Memoria — living photo album server.

Run:  uvicorn backend.app:app --reload --port 8000
Then open http://localhost:8000
"""
import io
import os
import sqlite3
import threading
import queue
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("MEMORIA_DATA") or ROOT / "data")
PHOTOS_DIR = DATA / "photos"        # legacy uploads (pre content-addressing); read only
ORIGINALS_DIR = DATA / "originals"  # immutable, content-addressed uploads
CLIPS_DIR = DATA / "clips"          # the outputs tree: every take and era re-encode
VOICES_DIR = DATA / "voices"        # consented voice samples; never served over HTTP
DB_PATH = DATA / "memoria.db"
for d in (PHOTOS_DIR, ORIGINALS_DIR, CLIPS_DIR, VOICES_DIR):
    d.mkdir(parents=True, exist_ok=True)

from backend.originals import OriginalsStore  # noqa: E402

originals = OriginalsStore(ORIGINALS_DIR)

app = FastAPI(title="Memoria")

# Reverie has no login: it trusts whoever can reach it, so it only answers to its own
# address. Without this, a web page that re-points its hostname at 127.0.0.1 (DNS
# rebinding) could read and delete the album. Serving on a LAN on purpose means adding
# that hostname to MEMORIA_ALLOWED_HOSTS (comma-separated).
ALLOWED_HOSTS = [h.strip() for h in os.getenv("MEMORIA_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",")
                 if h.strip()]
app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)


@app.middleware("http")
async def same_origin_writes(request: Request, call_next):
    """Refuse changes sent by other web pages; tell browsers not to guess file types."""
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if origin is not None:
            from urllib.parse import urlparse
            if urlparse(origin).netloc != request.headers.get("host", ""):
                return JSONResponse({"detail": "This request came from another site, so Reverie ignored it."},
                                    status_code=403)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response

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
            CREATE TABLE IF NOT EXISTS voices (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                filename TEXT NOT NULL,
                consent TEXT NOT NULL,
                seconds REAL,
                created_at REAL NOT NULL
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
                         ("settings", "TEXT"), ("last_progress_at", "REAL"),
                         # the take's recipe: exactly what the model received
                         ("final_prompt", "TEXT"), ("negative_prompt", "TEXT"),
                         ("seed", "INTEGER"), ("source_clip_id", "TEXT")]:
            if col not in clip_cols:
                conn.execute(f"ALTER TABLE clips ADD COLUMN {col} {ddl}")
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

# Job states, in order. A take is one job.
ACTIVE = ("loading_model", "generating", "encoding", "adding_sound")
PENDING = ("queued",) + ACTIVE
# Seconds per take before any take has finished on this machine (the UI's honest ETAs).
DEFAULT_TAKE_SECONDS = {"local": 240.0, "fal": 60.0}

# Jobs left queued or in progress by a previous process died with it — requeue the
# queued ones after the worker starts; mark the interrupted ones as failed.
with db() as _conn:
    from backend.generation.errors import INTERRUPTED as _INTERRUPTED
    _interrupted = [r["id"] for r in _conn.execute(
        f"SELECT id FROM clips WHERE status IN ('running',{','.join('?' * len(ACTIVE))})", ACTIVE)]
    _conn.execute(
        f"UPDATE clips SET status='failed', error=?, error_detail='server stopped mid-job',"
        f" progress=NULL, finished_at=? WHERE status IN ('running',{','.join('?' * len(ACTIVE))})",
        (_INTERRUPTED, time.time(), *ACTIVE),
    )
    _orphaned = [r["id"] for r in _conn.execute(
        "SELECT id FROM clips WHERE status='queued' ORDER BY created_at")]

# Whatever an interrupted take had written is unfinished: clear it out of the outputs tree.
for _cid in _interrupted:
    for _name in (f"{_cid}.mp4", f"{_cid}.part.mp4", f"{_cid}.part.mp4.sound.mp4"):
        (CLIPS_DIR / _name).unlink(missing_ok=True)
for _stray in [*CLIPS_DIR.glob("*.part.mp4"), *CLIPS_DIR.glob("*.sound.mp4"), *CLIPS_DIR.glob("tmp*.mp4")]:
    _stray.unlink(missing_ok=True)

# ------------------------------------------------------------- job queue
# One GPU, one job at a time. A daemon thread drains the queue.

job_queue: "queue.Queue[str]" = queue.Queue()
BACKENDS = ("local", "fal")
# Takes asked to stop while being made. The worker notices at its next progress report.
_cancel_requested: set[str] = set()
# After an out-of-memory failure, try once more at lighter settings (OOM_STEP_DOWN=0 turns it off).
OOM_STEP_DOWN = os.getenv("OOM_STEP_DOWN", "1") != "0"
# Seconds an active take may go without reporting progress before the UI is told it looks stuck.
# The model load is slow the first time (it may be downloading), so it gets longer.
STALL_SECONDS = {"loading_model": 45 * 60.0,
                 "generating": float(os.getenv("MEMORIA_STALL_MINUTES", "10")) * 60,
                 "encoding": 10 * 60.0, "adding_sound": 20 * 60.0}
_originals_lock = threading.Lock()  # an upload must not race a purge of the same bytes


def _write(sql: str, params: tuple, attempts: int = 4) -> int:
    """A bookkeeping write that must land: retried when the database is briefly locked."""
    for i in range(attempts):
        try:
            with db() as conn:
                return conn.execute(sql, params).rowcount
        except sqlite3.OperationalError:
            if i == attempts - 1:
                raise
            time.sleep(0.5 * (i + 1))
    return 0


def _settings(row) -> dict | None:
    """A take's stored settings, or None when there are none or they can't be read.
    Views must keep working whatever is in that column."""
    import json
    try:
        value = json.loads(row["settings"]) if row["settings"] else None
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _voice_samples() -> dict:
    """Stored voices as {match key: sample path}; see sound.voice_key(). Empty when no
    voice backend is set up, or when the lookup fails: sound never costs a finished take."""
    from backend.generation import voice
    from backend.generation.sound import voice_key
    if voice.voice_backend() == "none":
        return {}
    try:
        with db() as conn:
            rows = conn.execute("SELECT name, filename FROM voices ORDER BY created_at").fetchall()
    except sqlite3.Error:
        return {}
    return {voice_key(r["name"]): str(VOICES_DIR / r["filename"]) for r in rows}


def _clip_files(clip_id: str, filename: str | None = None) -> list[Path]:
    """Every file a take may have left in the outputs tree, finished or not."""
    names = {f"{clip_id}.mp4", f"{clip_id}.part.mp4", f"{clip_id}.part.mp4.sound.mp4"} | ({filename} if filename else set())
    return [originals.guard_derivative(CLIPS_DIR / n) for n in names]


def run_job(clip_id: str):
    """Make one take. Every failure ends as status='failed' with a plain-language error."""
    import json
    from backend.generation import errors
    from backend.generation import video as video_gen

    # Claim the job in one statement, so a take removed (or claimed) meanwhile is never made.
    now = time.time()
    with db() as conn:
        claimed = conn.execute(
            "UPDATE clips SET status='generating', progress=NULL, started_at=?, last_progress_at=?"
            " WHERE id=? AND status='queued'", (now, now, clip_id)).rowcount
        row = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone() if claimed else None
    if not row:
        return
    backend = row["backend"] or os.getenv("VIDEO_BACKEND", "local")
    settings = None
    final = originals.guard_derivative(CLIPS_DIR / f"{clip_id}.mp4")
    part = originals.guard_derivative(CLIPS_DIR / f"{clip_id}.part.mp4")

    def set_stage(stage, progress=None):
        if clip_id in _cancel_requested:
            raise video_gen.Cancelled()
        try:  # progress is best-effort: a missed update must not cost a finished take
            with db() as conn:
                conn.execute("UPDATE clips SET status=?, progress=?, last_progress_at=? WHERE id=?",
                             (stage, progress, time.time(), clip_id))
        except sqlite3.Error:
            pass

    report = {}
    try:
        settings = _settings(row)
        if row["settings"] and settings is None:
            raise ValueError("this take's stored settings can't be read")
        backend = (settings or {}).get("backend") or backend  # the settings were made for it
        photo_path = _photo_path(row["photo_id"])
        if not photo_path.exists():
            raise FileNotFoundError(f"photo file missing: {photo_path.name}")
        exact = row["final_prompt"] is not None  # rows from before recipes were stored aren't
        while True:
            try:
                video_gen.generate(
                    image_path=str(photo_path),
                    prompt=row["final_prompt"] if exact else (row["prompt"] or ""),
                    out_path=str(part),
                    backend=backend,
                    negative_prompt=row["negative_prompt"],
                    seed=row["seed"],
                    exact=exact,
                    settings=settings,
                    on_stage=set_stage,
                    report=report,
                )
                break
            except video_gen.OutOfVRAM:
                lighter = video_gen.step_down(settings) if OOM_STEP_DOWN else None
                if not lighter:
                    raise
                # Record what is actually being made, and what was asked for.
                asked = settings.get("stepped_down_from") or {
                    k: settings.get(k) for k in ("size", "seconds", "width", "height", "num_frames")}
                settings = {**lighter, "stepped_down_from": asked}
                part.unlink(missing_ok=True)
                _write("UPDATE clips SET settings=?, progress=NULL, last_progress_at=? WHERE id=?",
                       (json.dumps(settings), time.time(), clip_id))
        if row["era"]:
            from backend.generation import style
            set_stage("encoding")
            if style.apply_era(str(part), row["era"]) is False and settings is not None:
                settings = {**settings, "era_applied": False}  # the recipe must not claim it
        # The sounds of the day (ambience, spoken lines). Off unless a backend is set up, and
        # never fatal: a take that can't get sound stays a silent take.
        from backend.generation import sound
        try:
            directions = json.loads(row["directions"]) if row["directions"] else []
        except ValueError:
            directions = []
        note = sound.add_sound(
            str(part), occasion=row["occasion"], scene=row["scene"] or "",
            directions=directions if isinstance(directions, list) else [],
            voices=_voice_samples(), video_backend=backend,
            seconds=(settings or {}).get("seconds", 5), seed=row["seed"], on_stage=set_stage)
        if note and settings is not None:
            settings = {**settings, "sound": note}
        if clip_id in _cancel_requested:
            raise video_gen.Cancelled()
        os.replace(part, final)
        landed = _write(
            "UPDATE clips SET status='done', filename=?, error=NULL, error_detail=NULL,"
            " progress=1, finished_at=?, peak_vram_gb=?, seed=COALESCE(seed, ?),"
            " settings=COALESCE(?, settings) WHERE id=?",
            (final.name, time.time(), report.get("peak_vram_gb"), report.get("seed"),
             json.dumps(settings) if settings is not None else None, clip_id),
        )
        if not landed:  # the take was removed while it was being made
            final.unlink(missing_ok=True)
    except video_gen.Cancelled:
        for f in (part, final):
            f.unlink(missing_ok=True)
        _write("UPDATE clips SET status='cancelled', error=NULL, error_detail=NULL, progress=NULL,"
               " finished_at=?, peak_vram_gb=? WHERE id=?",
               (time.time(), report.get("peak_vram_gb"), clip_id))
    except Exception as exc:  # every failure becomes a sentence the UI can show
        for f in (part, final):
            try:
                f.unlink(missing_ok=True)
            except OSError:
                pass
        _write(
            "UPDATE clips SET status='failed', error=?, error_detail=?, finished_at=?,"
            " peak_vram_gb=? WHERE id=?",
            (errors.friendly(exc, settings or {"backend": backend}),
             f"{type(exc).__name__}: {exc}"[:2000], time.time(),
             report.get("peak_vram_gb"), clip_id),
        )
    finally:
        _cancel_requested.discard(clip_id)


def worker_loop():
    while True:
        clip_id = job_queue.get()
        try:
            run_job(clip_id)
        except Exception:  # never let one bad job kill the only worker
            # run_job could not even record the failure. Don't leave the take looking busy.
            try:
                time.sleep(2)
                from backend.generation.errors import GENERIC
                _write(f"UPDATE clips SET status='failed', error=?, finished_at=?"
                       f" WHERE id=? AND status IN ({','.join('?' * len(ACTIVE))})",
                       (GENERIC, time.time(), clip_id, *ACTIVE))
            except Exception:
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
        " AND COALESCE(backend, ?)=? AND finished_at > started_at"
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
    from backend.generation import video
    try:
        return video.upright_size(str(_photo_path(photo_id)))  # as seen, EXIF rotation applied
    except Exception:
        return None


def _resolve_backend(backend: str | None, engine: str | None = None) -> str:
    """The backend a batch will use, decided once when it is queued and stored with it."""
    if engine and engine not in ("sketch", "restore"):
        raise HTTPException(400, "Choose Sketch or Restore to imagine this memory.")
    resolved = backend or {"sketch": "local", "restore": "fal"}.get(engine or "") \
        or os.getenv("VIDEO_BACKEND", "local")
    if resolved not in BACKENDS:
        raise HTTPException(400, "Reverie can make takes with 'local' or 'fal' only.")
    return resolved


def _stalled(c) -> bool:
    """An active take that has reported nothing for far longer than a step should take."""
    limit = STALL_SECONDS.get(c["status"])
    last = c["last_progress_at"] or c["started_at"]
    return bool(limit and last and time.time() - last > limit)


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

    settings = _settings(c)
    return {
        "compiled_prompt": c["prompt"] or "",
        "prompt": c["final_prompt"] if c["final_prompt"] is not None else build_prompt(c["prompt"] or ""),
        "negative_prompt": c["negative_prompt"] if c["negative_prompt"] is not None else DEFAULT_NEGATIVE_PROMPT,
        "seed": c["seed"],
        "settings": settings,
        "era": c["era"],
        "era_filter": style.ERA_FILTERS.get(c["era"]) if c["era"] else None,
        # False when the era's look could not be applied to this take (ffmpeg missing or failed)
        "era_applied": (settings or {}).get("era_applied", True) if c["era"] else None,
        # what was asked for, when the take was made lighter after running out of memory
        "stepped_down_from": (settings or {}).get("stepped_down_from"),
        # what sound the take carries, when a sound backend is set up
        "sound": (settings or {}).get("sound"),
        "occasion": c["occasion"],
        "scene": c["scene"],
        "directions": json.loads(c["directions"]) if c["directions"] else [],
        "source_clip_id": c["source_clip_id"],
        "reproducible": c["final_prompt"] is not None and c["seed"] is not None,
    }


def _clip_json(c, conn=None) -> dict:
    import json
    return {
        "id": c["id"],
        "status": c["status"],
        "progress": c["progress"],
        "eta_seconds": _eta_seconds(conn, c) if conn is not None else None,
        "stalled": _stalled(c),
        "error": c["error"],
        "settings": _settings(c),
        "url": f"/media/clips/{c['filename']}" if c["filename"] else None,
        "prompt": c["prompt"],
        "era": c["era"],
        "occasion": c["occasion"],
        "batch_id": c["batch_id"],
        "kept": bool(c["kept"]),
        "recipe": _recipe(c),
    }


@app.get("/api/photos")
def list_photos():
    with db() as conn:
        photos = conn.execute(
            "SELECT * FROM photos WHERE removed_at IS NULL ORDER BY created_at DESC"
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
                    "date": date_label,
                    "kept_clip": _clip_json(kept) if kept else None,
                    "developing": developing,
                    "occasion": (kept or latest)["occasion"] if (kept or latest) else None,
                    # legacy shape, still used by tooling
                    "clip": _clip_json(latest) if latest else None,
                }
            )
    return out


NOT_A_PHOTO = "That file isn't a photo Reverie can use. Choose a JPG, PNG or WebP."
MAX_UPLOAD_BYTES = int(float(os.getenv("MEMORIA_MAX_UPLOAD_MB", "50")) * 2**20)
MAX_PIXELS = 60_000_000
MAX_CAPTION = 300


def _check_photo(data: bytes):
    """Only store what really is a photo: the bytes become an immutable original."""
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt, (w, h) = im.format, im.size
            im.verify()
    except Exception:
        raise HTTPException(400, NOT_A_PHOTO)
    if fmt not in ("JPEG", "PNG", "WEBP"):
        raise HTTPException(400, NOT_A_PHOTO)
    if w * h > MAX_PIXELS:
        raise HTTPException(400, "That photo has more detail than Reverie can handle. "
                                 "Save a smaller copy and add that.")
    try:  # verify() misses a file cut off partway; decoding it all does not
        with Image.open(io.BytesIO(data)) as im:
            im.load()
    except Exception:
        raise HTTPException(400, "That photo file looks damaged or incomplete. "
                                 "Try another copy of it.")


@app.post("/api/photos")
async def upload_photo(file: UploadFile = File(...), caption: str = ""):
    ext = Path(file.filename or "photo.jpg").suffix.lower() or ".jpg"
    if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise HTTPException(400, NOT_A_PHOTO)
    if len(caption) > MAX_CAPTION:
        raise HTTPException(400, f"That caption is too long. Keep it under {MAX_CAPTION} characters.")
    chunks, size = [], 0
    while chunk := await file.read(1 << 20):  # never hold more than the cap in memory
        size += len(chunk)
        if size > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"That photo is too big for Reverie (over "
                                     f"{MAX_UPLOAD_BYTES // 2**20} MB). Save a smaller copy and add that.")
        chunks.append(chunk)
    data = b"".join(chunks)
    _check_photo(data)
    photo_id = uuid.uuid4().hex[:12]
    with _originals_lock:
        sha, rel = originals.put(data, ext)  # immutable from here on
        with db() as conn:
            conn.execute(
                "INSERT INTO photos (id, filename, caption, created_at, sha256, original)"
                " VALUES (?,?,?,?,?,?)",
                (photo_id, Path(rel).name, caption, time.time(), sha, rel),
            )
    return {"id": photo_id, "url": f"/media/originals/{rel}", "sha256": sha}


@app.post("/api/photos/{photo_id}/animate")
def animate(photo_id: str, req: AnimateRequest):
    from backend.generation import prompts

    with db() as conn:
        if not conn.execute("SELECT 1 FROM photos WHERE id=? AND removed_at IS NULL",
                            (photo_id,)).fetchone():
            raise HTTPException(404, "photo not found")

    backend = _resolve_backend(req.backend, req.engine)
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
    backend = _resolve_backend((recipe["settings"] or {}).get("backend") or c["backend"])
    settings = recipe["settings"] or _batch_settings(c["photo_id"], backend, "standard", 5)
    # notes about how the source take turned out are not part of the recipe
    settings = {k: v for k, v in settings.items() if k not in ("era_applied", "stepped_down_from", "sound")}
    return _queue_batch(
        c["photo_id"], backend, takes, settings,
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
            "SELECT * FROM clips WHERE batch_id=? ORDER BY created_at, rowid", (batch_id,)
        ).fetchall()
        if not rows:
            raise HTTPException(404, "batch not found")
        takes = [_clip_json(r, conn) for r in rows]
    etas = [t["eta_seconds"] for t in takes if t["eta_seconds"] is not None]
    return {"batch_id": batch_id, "takes": takes, "eta_seconds": max(etas) if etas else None}


def _cancel(conn, rows) -> dict:
    """Stop takes that are waiting or being made. A waiting take stops at once; one being
    made stops at its next progress report (a model that is still loading finishes loading)."""
    cancelled, stopping = [], []
    for r in rows:
        if r["status"] == "queued" and conn.execute(
                "UPDATE clips SET status='cancelled', finished_at=? WHERE id=? AND status='queued'",
                (time.time(), r["id"])).rowcount:
            cancelled.append(r["id"])
        elif r["status"] in PENDING:  # being made, or claimed by the worker this instant
            _cancel_requested.add(r["id"])
            stopping.append(r["id"])
    return {"ok": True, "cancelled": cancelled, "stopping": stopping}


@app.post("/api/clips/{clip_id}/cancel")
def cancel_clip(clip_id: str):
    with db() as conn:
        rows = conn.execute("SELECT id, status FROM clips WHERE id=?", (clip_id,)).fetchall()
        if not rows:
            raise HTTPException(404, "clip not found")
        return _cancel(conn, rows)


@app.post("/api/batches/{batch_id}/cancel")
def cancel_batch(batch_id: str):
    with db() as conn:
        rows = conn.execute("SELECT id, status FROM clips WHERE batch_id=? ORDER BY created_at, rowid",
                            (batch_id,)).fetchall()
        if not rows:
            raise HTTPException(404, "batch not found")
        return _cancel(conn, rows)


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

    backend = _resolve_backend(req.backend, req.engine)
    settings = _batch_settings(req.photo_id, backend, req.size, req.seconds)
    takes = max(1, min(3, req.takes))
    with db() as conn:
        per_take = _take_seconds(conn, backend)
        observed = None
        if backend == "local":
            r = conn.execute(
                "SELECT MAX(peak_vram_gb) AS peak FROM clips WHERE peak_vram_gb IS NOT NULL"
                " AND status='done'"
                " AND json_extract(settings,'$.width')*json_extract(settings,'$.height')=?"
                " AND json_extract(settings,'$.num_frames')=?",
                (settings["width"] * settings["height"], settings["num_frames"]),
            ).fetchone()
            observed = r["peak"] if r else None
    result = preflight.check(settings, takes, per_take, observed_peak_gb=observed)
    return {**result, "takes": takes, "settings": settings,
            "eta_seconds": round(per_take * takes)}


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
        p = conn.execute("SELECT filename FROM photos WHERE id=? AND removed_at IS NULL",
                         (photo_id,)).fetchone()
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
            raise HTTPException(400, "This take is still being made. Wait for it to finish, then discard it.")
        conn.execute("DELETE FROM clips WHERE id=?", (clip_id,))
    for f in _clip_files(clip_id, row["filename"]):  # after the row is gone for good
        f.unlink(missing_ok=True)
    return {"ok": True}


@app.get("/api/photos/{photo_id}/faces")
def photo_faces(photo_id: str):
    """Detected faces as % boxes. Cached in the faces table. Empty list when
    InsightFace isn't installed — the Direct screen degrades to scene-only."""
    with db() as conn:
        p = conn.execute("SELECT filename FROM photos WHERE id=? AND removed_at IS NULL",
                         (photo_id,)).fetchone()
        if not p:
            raise HTTPException(404, "photo not found")
        cached = conn.execute(
            "SELECT * FROM faces WHERE photo_id=? ORDER BY idx", (photo_id,)
        ).fetchall()
    if cached:  # idx -1 marks "looked, found nobody", so detection isn't repeated
        return [{"name": f["name"], "l": f["l"], "t": f["t"], "w": f["w"], "h": f["h"]}
                for f in cached if f["idx"] >= 0]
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
        if not faces:
            conn.execute("INSERT OR REPLACE INTO faces (photo_id, idx) VALUES (?, -1)", (photo_id,))
        for i, f in enumerate(faces):
            conn.execute(
                "INSERT OR REPLACE INTO faces (photo_id, idx, name, l, t, w, h) VALUES (?,?,?,?,?,?,?)",
                (photo_id, i, f["name"], f["l"], f["t"], f["w"], f["h"]),
            )
    return faces


_fa_cache = {}
_fa_lock = threading.Lock()


def _face_analyzer():
    """Face detection runs on the CPU: the graphics card belongs to the one take being made."""
    with _fa_lock:
        if "fa" not in _fa_cache:
            from insightface.app import FaceAnalysis
            fa = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
            fa.prepare(ctx_id=-1, det_size=(640, 640))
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
        "progress": row["progress"],
        "eta_seconds": eta,
        "stalled": _stalled(row),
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
        row = conn.execute("SELECT * FROM photos WHERE id=? AND removed_at IS NULL",
                           (photo_id,)).fetchone()
        if not row:
            raise HTTPException(404, "photo not found")
        busy = conn.execute(
            f"SELECT 1 FROM clips WHERE photo_id=? AND status IN ({','.join('?' * len(ACTIVE))})",
            (photo_id, *ACTIVE),
        ).fetchone()
        if busy:
            raise HTTPException(400, "A take of this photo is still being made. "
                                     "Wait for it to finish, then remove the photo.")
        clips = conn.execute("SELECT id, filename FROM clips WHERE photo_id=?", (photo_id,)).fetchall()
        conn.execute("DELETE FROM clips WHERE photo_id=?", (photo_id,))
        conn.execute("DELETE FROM faces WHERE photo_id=?", (photo_id,))
        conn.execute("UPDATE photos SET removed_at=? WHERE id=?", (time.time(), photo_id))
        pending = [r["id"] for r in _set_aside(conn)]
    # Files go only after the rows are committed, so no row ever points at a missing clip.
    for c in clips:
        for f in _clip_files(c["id"], c["filename"]):
            try:
                f.unlink(missing_ok=True)
            except OSError:
                pass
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
    if not ids:
        raise HTTPException(400, "No photos were chosen, so nothing was deleted.")
    doomed, legacy = [], []
    with _originals_lock:  # an upload of the same bytes must not land between check and delete
        with db() as conn:
            rows = conn.execute(
                f"SELECT * FROM photos WHERE removed_at IS NOT NULL AND id IN ({','.join('?' * len(ids))})",
                ids,
            ).fetchall()
            if len(rows) != len(ids):
                raise HTTPException(400, "Only photos already removed from the shoebox can be deleted for good.")
            if req.confirm_count != len(ids):
                raise HTTPException(409, f"This deletes {len(ids)} original photo{'s' if len(ids) != 1 else ''} "
                                         "for good. Confirm with that number to go ahead.")
            for r in rows:
                conn.execute("DELETE FROM photos WHERE id=?", (r["id"],))
            for r in rows:
                if r["original"] and r["original"] not in doomed and not conn.execute(
                        "SELECT 1 FROM photos WHERE original=?", (r["original"],)).fetchone():
                    doomed.append(r["original"])
                # a photo from before content addressing also has its first copy in data/photos
                if r["filename"] and not conn.execute(
                        "SELECT 1 FROM photos WHERE filename=?", (r["filename"],)).fetchone():
                    legacy.append(PHOTOS_DIR / Path(r["filename"]).name)
        # The rows are committed. Only now delete files, so a failure here can leave a
        # stray file behind but never a photo that points at nothing.
        deleted_files, leftover = 0, 0
        for rel in doomed:
            try:
                originals.delete_original(rel)
                deleted_files += 1
            except OSError:
                leftover += 1
        for f in legacy:
            try:
                f.unlink(missing_ok=True)
            except OSError:
                leftover += 1
    return {"ok": True, "photos_lost": len(ids), "files_deleted": deleted_files,
            "files_left_behind": leftover}


# ------------------------------------------------------------------ voices
# A voice is a short recording of one person, used to speak a directed line in their
# voice (generation/voice.py). It is only stored with a statement of who agreed to it,
# and it is never served back over HTTP.

VOICE_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}
MAX_VOICE_BYTES = 20 * 2**20
VOICE_SECONDS = (5.0, 60.0)


def _voice_json(r) -> dict:
    return {"id": r["id"], "name": r["name"], "consent": r["consent"],
            "seconds": r["seconds"], "created_at": r["created_at"]}


@app.get("/api/voices")
def list_voices():
    from backend.generation import voice
    with db() as conn:
        rows = conn.execute("SELECT * FROM voices ORDER BY created_at").fetchall()
    return {"backend": voice.voice_backend(), "voices": [_voice_json(r) for r in rows]}


@app.post("/api/voices")
async def add_voice(file: UploadFile = File(...), name: str = Form(...), consent: str = Form("")):
    """Store a voice sample. `consent` is a sentence saying who agreed, e.g.
    "Mom said yes, 3 Dec 2026" — required, kept with the sample, shown in the list."""
    import tempfile
    from backend.generation import audio
    from backend.generation.sound import voice_key

    name, consent = " ".join(name.split()), " ".join(consent.split())
    if not voice_key(name) or len(name) > 80:
        raise HTTPException(400, "Give the voice the person's name, as it appears on their face in the photo.")
    if len(consent) < 8 or len(consent) > 500:
        raise HTTPException(400, "A voice is only kept with a note of who agreed to it. "
                                 "Write who said yes and when, then try again.")
    ext = Path(file.filename or "").suffix.lower()
    if ext not in VOICE_EXTS:
        raise HTTPException(400, "That file isn't a recording Reverie can use. Choose a WAV, MP3, M4A or FLAC.")
    chunks, size = [], 0
    while chunk := await file.read(1 << 20):
        size += len(chunk)
        if size > MAX_VOICE_BYTES:
            raise HTTPException(413, "That recording is too big. A clip of 10 to 30 seconds is plenty.")
        chunks.append(chunk)
    with db() as conn:
        if any(voice_key(r["name"]) == voice_key(name)
               for r in conn.execute("SELECT name FROM voices").fetchall()):
            raise HTTPException(409, f"There is already a voice for {name.split(',')[0]}. "
                                     "Remove it first to replace it.")
    voice_id = uuid.uuid4().hex[:12]
    target = VOICES_DIR / f"{voice_id}.wav"
    with tempfile.TemporaryDirectory(prefix="reverie-voice-") as tmp:
        raw = Path(tmp) / f"upload{ext}"
        raw.write_bytes(b"".join(chunks))
        try:  # decoding to plain WAV is also the check that it really is a recording
            audio.to_wav(str(raw), str(target))
            seconds = audio.wav_seconds(str(target))
        except RuntimeError as exc:
            target.unlink(missing_ok=True)
            raise HTTPException(503, "Reverie can't read recordings on this computer yet "
                                     "(ffmpeg is missing).") from exc
        except Exception:
            target.unlink(missing_ok=True)
            raise HTTPException(400, "That file isn't a recording Reverie can use. "
                                     "Choose a WAV, MP3, M4A or FLAC.")
    if not VOICE_SECONDS[0] <= seconds <= VOICE_SECONDS[1]:
        target.unlink(missing_ok=True)
        raise HTTPException(400, "The recording should be between 5 seconds and a minute of "
                                 "the person speaking.")
    row = (voice_id, name, target.name, consent, round(seconds, 2), time.time())
    with db() as conn:
        conn.execute("INSERT INTO voices (id, name, filename, consent, seconds, created_at)"
                     " VALUES (?,?,?,?,?,?)", row)
        return _voice_json(conn.execute("SELECT * FROM voices WHERE id=?", (voice_id,)).fetchone())


@app.delete("/api/voices/{voice_id}")
def remove_voice(voice_id: str):
    """Withdraw a voice: the recording is deleted. Takes already made keep their sound."""
    with db() as conn:
        row = conn.execute("SELECT filename FROM voices WHERE id=?", (voice_id,)).fetchone()
        if not row:
            raise HTTPException(404, "voice not found")
        conn.execute("DELETE FROM voices WHERE id=?", (voice_id,))
    (VOICES_DIR / Path(row["filename"]).name).unlink(missing_ok=True)
    return {"ok": True}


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
