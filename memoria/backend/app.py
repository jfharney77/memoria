"""Memoria — living photo album server.

Run:  uvicorn backend.app:app --reload --port 8000
Then open http://localhost:8000
"""
import io
import os
import re
import sqlite3
import threading
import queue
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("MEMORIA_DATA") or ROOT / "data")
PHOTOS_DIR = DATA / "photos"        # legacy uploads (pre content-addressing); read only
ORIGINALS_DIR = DATA / "originals"  # immutable, content-addressed uploads
CLIPS_DIR = DATA / "clips"          # the outputs tree: every take and era re-encode
EXPORTS_DIR = CLIPS_DIR / "exports"  # labelled copies made for downloading; safe to delete
THUMBS_DIR = DATA / "thumbs"        # small album copies of the originals; safe to delete
VOICES_DIR = DATA / "voices"        # consented voice samples; never served over HTTP
DB_PATH = DATA / "memoria.db"
for d in (PHOTOS_DIR, ORIGINALS_DIR, CLIPS_DIR, THUMBS_DIR, VOICES_DIR):
    d.mkdir(parents=True, exist_ok=True)

from backend import albums  # noqa: E402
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


FRONTEND = ROOT / "frontend"
FONTS_DIR = FRONTEND / "fonts"

# The page needs nothing from outside this server, and the policy says so: a browser that
# is shown this header will not load or contact anything else, whatever ends up in the page.
# - script-src lists the sha256 of the page's own inline <script> and nothing more, so no
#   other script runs: not an injected one, not an inline onclick="" attribute.
# - style-src needs 'unsafe-inline' because the page sets style="" attributes throughout
#   (print rotation, era filters, face boxes). Styles can't run code, and with img-src,
#   font-src and connect-src held to this server they can't send anything out either.
# - blob: and data: cover the empty favicon and any locally made preview.
CSP_TEMPLATE = ("default-src 'none'; script-src {scripts}; style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data: blob:; media-src 'self' blob:; font-src 'self'; "
                "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
# FastAPI's own /docs and /redoc pages load their script from a CDN and so can't run under
# the policy. They are a developer's tool with no album content in them; they keep the
# other headers.
CSP_EXEMPT = ("/docs", "/redoc")
_page_cache: dict = {}


def _script_hashes(html: bytes) -> list[str]:
    """CSP hash sources for every inline <script> in the page, hashed as a browser does:
    the bytes between the tags, with line endings as the HTML parser leaves them."""
    import base64
    import hashlib
    import re
    out = []
    for m in re.finditer(rb"<script(?![^>]*\ssrc\s*=)[^>]*>(.*?)</script\s*>", html, re.S | re.I):
        body = m.group(1).replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        out.append("'sha256-" + base64.b64encode(hashlib.sha256(body).digest()).decode() + "'")
    return out


def _page() -> tuple[bytes, str]:
    """index.html and the policy that matches it. Read again whenever the file changes (it
    is edited while the server runs in development); the bytes served are always the bytes
    that were hashed, so the two can't disagree."""
    path = FRONTEND / "index.html"
    st = path.stat()
    stamp = (str(path), st.st_mtime_ns, st.st_size)
    if _page_cache.get("stamp") != stamp:
        html = path.read_bytes()
        scripts = " ".join(_script_hashes(html)) or "'none'"
        _page_cache.update(stamp=stamp, html=html, csp=CSP_TEMPLATE.format(scripts=scripts))
    return _page_cache["html"], _page_cache["csp"]


@app.middleware("http")
async def same_origin_writes(request: Request, call_next):
    """Refuse changes sent by other web pages; tell browsers not to guess file types, not
    to say where a link was followed from, and to load nothing the page doesn't use."""
    response = None
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if origin is not None:
            from urllib.parse import urlparse
            if urlparse(origin).netloc != request.headers.get("host", ""):
                response = JSONResponse({"detail": "This request came from another site, so Reverie ignored it."},
                                        status_code=403)
    if response is None:
        response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    path = request.url.path
    if not any(path == p or path.startswith(p + "/") for p in CSP_EXEMPT):
        try:
            response.headers["Content-Security-Policy"] = _page()[1]
        except OSError:  # the page file is missing: allow nothing at all
            response.headers["Content-Security-Policy"] = CSP_TEMPLATE.format(scripts="'none'")
    return response

# ---------------------------------------------------------------- database


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db() as conn:
        counting = conn.execute("SELECT 1 FROM sqlite_master WHERE name='cloud_takes'").fetchone()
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
            -- one row per take sent to fal.ai, kept when the take is discarded: it was paid for
            CREATE TABLE IF NOT EXISTS cloud_takes (
                clip_id TEXT PRIMARY KEY,
                model TEXT,
                sent_at REAL NOT NULL,
                made INTEGER NOT NULL DEFAULT 0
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
        # read from the photo itself: when it was taken and its upright size. meta_checked
        # records that the file has been looked at, so startup never reads it twice.
        for col, ddl in [("taken_at", "REAL"), ("width", "INTEGER"), ("height", "INTEGER"),
                         ("meta_checked", "INTEGER DEFAULT 0")]:
            if col not in photo_cols:
                conn.execute(f"ALTER TABLE photos ADD COLUMN {col} {ddl}")
        # albums (SPEC.md §4): one album per photo, none means loose in the shoebox
        albums.migrate(conn)
        clip_cols = cols("clips")
        for col, ddl in [("era", "TEXT"), ("occasion", "TEXT"), ("scene", "TEXT"),
                         ("directions", "TEXT"), ("batch_id", "TEXT"),
                         ("kept", "INTEGER DEFAULT 0"),
                         # job tracking: explicit states, progress, timing, VRAM
                         ("progress", "REAL"), ("started_at", "REAL"), ("finished_at", "REAL"),
                         ("error_detail", "TEXT"), ("peak_vram_gb", "REAL"),
                         ("settings", "TEXT"), ("last_progress_at", "REAL"),
                         # seconds spent in each job state, so model loading is never
                         # mistaken for generation: {"stages": {...}, "stage", "stage_at"}
                         ("timings", "TEXT"),
                         # the take's recipe: exactly what the model received
                         ("final_prompt", "TEXT"), ("negative_prompt", "TEXT"),
                         ("seed", "INTEGER"), ("source_clip_id", "TEXT")]:
            if col not in clip_cols:
                conn.execute(f"ALTER TABLE clips ADD COLUMN {col} {ddl}")
        if not counting:  # the first start that counts: the Restore takes still in the album
            conn.execute(
                "INSERT OR IGNORE INTO cloud_takes (clip_id, model, sent_at, made)"
                " SELECT id, CASE WHEN json_valid(settings) THEN json_extract(settings, '$.model') END,"
                " COALESCE(started_at, created_at), 1 FROM clips WHERE backend='fal' AND status='done'")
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
            try:
                if not legacy.is_file():
                    continue
                sha, rel = originals.put(legacy.read_bytes(), legacy.suffix.lower())
            except (OSError, RuntimeError):
                continue  # unreadable today: the album still starts, and the next start tries again
            conn.execute("UPDATE photos SET sha256=?, original=? WHERE id=?", (sha, rel, r["id"]))


adopt_legacy_photos()

# ------------------------------------------------- what a photo says about itself
HEIF_EXTS = {".heic", ".heif"}


def _heif_ready() -> bool:
    """HEIC photos can be read only when pillow_heif is installed. Looked up when needed."""
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
        return True
    except Exception:
        return False


def _parse_exif_date(value) -> float | None:
    """An EXIF date ("1998:12:25 09:30:00", the camera's local time) as epoch seconds.
    None for anything that is not a believable date: blank, zeros, garbage, the future."""
    import re
    from datetime import datetime
    if isinstance(value, bytes):
        value = value.decode("latin-1", "replace")
    if not isinstance(value, str):
        return None
    m = re.match(r"\s*(\d{4})\D(\d{1,2})\D(\d{1,2})(?:\D+(\d{1,2})\D(\d{1,2})(?:\D(\d{1,2}))?)?(?!\d)", value)
    if not m:
        return None
    y, mo, d, h, mi, sec = (int(g) if g else 0 for g in m.groups())
    try:
        if y < 1826:  # before the first photograph
            return None
        ts = datetime(y, mo, d, h, mi, sec).timestamp()
    except (ValueError, OverflowError, OSError):
        return None
    return ts if ts <= time.time() + 86400 else None


def _photo_meta(source, ext: str = "") -> tuple[float | None, int | None, int | None]:
    """(taken_at, width, height) read from a photo's header: when the camera says it was
    taken, and its size as it is meant to be seen. Each is None when it can't be told."""
    from PIL import Image
    if ext in HEIF_EXTS:
        _heif_ready()
    try:
        with Image.open(source) as im:
            w, h = im.size
            try:
                exif = im.getexif()
                if exif.get(0x0112) in (5, 6, 7, 8):  # rotated a quarter turn
                    w, h = h, w
            except Exception:
                return None, w, h
            try:
                sub = exif.get_ifd(0x8769)
            except Exception:
                sub = {}
            # DateTimeOriginal, then DateTimeDigitized, then the plain DateTime
            for raw in (sub.get(0x9003), sub.get(0x9004), exif.get(0x0132)):
                taken = _parse_exif_date(raw)
                if taken is not None:
                    return taken, w, h
            return None, w, h
    except Exception:
        return None, None, None


def backfill_photo_meta():
    """Once per photo: read its taken date and size. meta_checked is set whatever the file
    says, so each file is opened on one start only. A photo whose file is missing is left
    for a later start (that costs one stat)."""
    with db() as conn:
        rows = conn.execute("SELECT id, original FROM photos"
                            " WHERE COALESCE(meta_checked, 0)=0 AND original IS NOT NULL").fetchall()
        for r in rows:
            try:
                path = originals.path(r["original"])
                if not path.is_file():
                    continue
                taken, w, h = _photo_meta(path, path.suffix.lower())
            except Exception:
                continue
            conn.execute("UPDATE photos SET taken_at=COALESCE(taken_at, ?), width=?, height=?,"
                         " meta_checked=1 WHERE id=?", (taken, w, h, r["id"]))


backfill_photo_meta()

# Job states, in order. A take is one job.
ACTIVE = ("loading_model", "generating", "encoding", "adding_sound")
PENDING = ("queued",) + ACTIVE
# Seconds per take before any take has finished on this machine (the UI's honest ETAs),
# not counting the model load, which only the first local take after a start pays.
DEFAULT_TAKE_SECONDS = {"local": 240.0, "fal": 60.0}
DEFAULT_LOAD_SECONDS = 60.0
TAKE_WINDOW = 5          # an estimate is the median of this many recent takes
MIN_TAKE_SECONDS = 5.0   # a take that is still to come never counts for less than this
ETA_BASES = ("observed", "scaled", "guess")  # from most to least sure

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
    for _name in (f"{_cid}.mp4", f"{_cid}.part.mp4", f"{_cid}.part.mp4.sound.mp4", f"{_cid}.plain.mp4"):
        (CLIPS_DIR / _name).unlink(missing_ok=True)
for _stray in [*CLIPS_DIR.glob("*.part.mp4"), *CLIPS_DIR.glob("*.sound.mp4"), *CLIPS_DIR.glob("tmp*.mp4"),
               *THUMBS_DIR.glob("*/*.part"), *EXPORTS_DIR.glob("*.part")]:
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
    names = {f"{clip_id}.mp4", f"{clip_id}.part.mp4", f"{clip_id}.part.mp4.sound.mp4",
             f"{clip_id}.plain.mp4", f"{clip_id}.look.part.mp4"} | ({filename} if filename else set())
    return [originals.guard_derivative(f) for f in [*(CLIPS_DIR / n for n in names), *_export_copies(clip_id)]]


def _plain_path(clip_id: str) -> Path:
    """A take's picture as the model made it, before its era's look: what another look is laid
    over. Only takes that carry a look have one; any other take is its own plain picture."""
    return originals.guard_derivative(CLIPS_DIR / f"{clip_id}.plain.mp4")


def _keep_plain(part: Path, clip_id: str) -> Path | None:
    """Set the plain picture by before the look goes on. Never fails a take."""
    import shutil
    plain = _plain_path(clip_id)
    try:
        shutil.copyfile(part, plain)
        return plain
    except OSError:
        plain.unlink(missing_ok=True)
        return None


def _export_copies(clip_id: str) -> list[Path]:
    """Downloads made from a clip; they go whenever it does. Films of an album go too: one
    may hold this clip, and making it again costs nothing but a moment."""
    return [*EXPORTS_DIR.glob(f"{_export_stem(clip_id)}-*"), *EXPORTS_DIR.glob("film-*")]


def _export_stem(clip_id: str) -> str:
    """The start of every export file made from this clip (letters and digits only)."""
    return re.sub(r"[^A-Za-z0-9]", "", clip_id)[:40] or "clip"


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

    # How long each state lasted, so the time spent loading the model is known apart from
    # the time spent making the take (see _take_estimate).
    timing = {"stage": "generating", "at": now, "stages": {}}

    def enter_stage(stage, restart=False):
        t = time.time()
        if stage != timing["stage"] or restart:
            spent = timing["stages"].get(timing["stage"], 0.0) + max(t - timing["at"], 0.0)
            timing["stages"][timing["stage"]] = round(spent, 3)
            timing["stage"], timing["at"] = stage, t

    def timings_json(final=False):
        if final:
            enter_stage(timing["stage"], restart=True)  # close the state the take ended in
            return json.dumps({"stages": timing["stages"]})
        return json.dumps({"stages": timing["stages"], "stage": timing["stage"],
                           "stage_at": timing["at"]})

    def count_cloud_take():
        """Once fal.ai has the take it is on the bill, whatever becomes of it here."""
        if report.get("cloud_model") and not report.get("cloud_counted"):
            _write("INSERT OR IGNORE INTO cloud_takes (clip_id, model, sent_at) VALUES (?,?,?)",
                   (clip_id, report["cloud_model"], time.time()))
            report["cloud_counted"] = True

    def set_stage(stage, progress=None):
        try:
            count_cloud_take()
        except sqlite3.Error:
            pass  # tried again at the next report, and when the take ends
        if clip_id in _cancel_requested:
            raise video_gen.Cancelled()
        enter_stage(stage)
        try:  # progress is best-effort: a missed update must not cost a finished take
            with db() as conn:
                conn.execute("UPDATE clips SET status=?, progress=?, last_progress_at=?, timings=?"
                             " WHERE id=?", (stage, progress, time.time(), timings_json(), clip_id))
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
                enter_stage("generating", restart=True)  # the lighter attempt is timed from here
                _write("UPDATE clips SET settings=?, progress=NULL, last_progress_at=?, timings=?"
                       " WHERE id=?", (json.dumps(settings), time.time(), timings_json(), clip_id))
        if row["era"]:
            from backend.generation import style
            set_stage("encoding")
            plain = _keep_plain(part, clip_id)
            if style.apply_era(str(part), row["era"]) is False:
                if plain:
                    plain.unlink(missing_ok=True)  # the take itself is the plain picture
                if settings is not None:
                    # the recipe must not claim it, and says why in words
                    settings = {**settings, "era_applied": False,
                                "era_problem": style.era_problem(row["era"]) or style.ENCODE_FAILED}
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
            " settings=COALESCE(?, settings), timings=? WHERE id=?",
            (final.name, time.time(), report.get("peak_vram_gb"), report.get("seed"),
             json.dumps(settings) if settings is not None else None, timings_json(final=True), clip_id),
        )
        if report.get("cloud_model"):
            count_cloud_take()
            _write("UPDATE cloud_takes SET made=1 WHERE clip_id=?", (clip_id,))
        if not landed:  # the take was removed while it was being made
            final.unlink(missing_ok=True)
            _plain_path(clip_id).unlink(missing_ok=True)
    except video_gen.Cancelled:
        for f in (part, final, _plain_path(clip_id)):
            f.unlink(missing_ok=True)
        _write("UPDATE clips SET status='cancelled', error=NULL, error_detail=NULL, progress=NULL,"
               " finished_at=?, peak_vram_gb=?, timings=? WHERE id=?",
               (time.time(), report.get("peak_vram_gb"), timings_json(final=True), clip_id))
    except Exception as exc:  # every failure becomes a sentence the UI can show
        for f in (part, final, _plain_path(clip_id)):
            try:
                f.unlink(missing_ok=True)
            except OSError:
                pass
        _write(
            "UPDATE clips SET status='failed', error=?, error_detail=?, finished_at=?,"
            " peak_vram_gb=?, timings=? WHERE id=?",
            (errors.friendly(exc, settings or {"backend": backend}),
             f"{type(exc).__name__}: {exc}"[:2000], time.time(),
             report.get("peak_vram_gb"), timings_json(final=True), clip_id),
        )
    finally:
        _cancel_requested.discard(clip_id)
        try:
            count_cloud_take()
        except sqlite3.Error:
            pass


_sound_jobs: set[str] = set()   # finished takes that are having sound added right now
_look_jobs: set[str] = set()    # finished takes whose era look is being changed right now
_sound_lock = threading.Lock()
SOUND_NOT_SET_UP = ("Sound isn't set up yet. Set AMBIENCE_BACKEND in backend/.env "
                    "and restart Reverie.")
SOUND_STAYS_LOCAL = ("A Sketch take stays on this computer, so it can't be sent to the cloud "
                     "for sound. Make a Restore take, or set up sound on this computer.")


def _take_has_sound(settings: dict | None) -> bool:
    note = (settings or {}).get("sound") or {}
    return bool(note.get("ambience") or note.get("voices"))


def _take_directions(row) -> list:
    import json
    try:
        directions = json.loads(row["directions"]) if row["directions"] else []
    except ValueError:
        directions = []
    return directions if isinstance(directions, list) else []


def _sound_plan(row) -> tuple[dict, str | None]:
    """What sound could be added to this finished take, and why not when it can't be."""
    from backend.generation import sound
    settings = _settings(row) or {}
    backend = settings.get("backend") or row["backend"] or "local"
    plan = sound.planned(_take_directions(row), _voice_samples(), backend)
    if row["status"] != "done" or not row["filename"]:
        return plan, "Sound can only be added to a finished take."
    if _take_has_sound(settings):
        return plan, "This take already has sound."
    if plan["ambience"] == "none" and not plan["lines"]:
        return plan, SOUND_STAYS_LOCAL if plan["skipped"] else SOUND_NOT_SET_UP
    return plan, None


def add_sound_to_take(clip_id: str) -> dict | None:
    """Lay sound under a take that is already made, without remaking the picture.

    Works on a copy and swaps it in only when sound was really added, so a failure leaves
    the take exactly as it was. The note (what was added, or what failed) is stored in the
    take's settings like the note from a take made with sound."""
    import json
    import shutil
    from backend.generation import audio, sound
    work = CLIPS_DIR / f"{clip_id}.part.mp4"
    try:
        with db() as conn:
            row = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
        if not row or _sound_plan(row)[1]:
            return None
        settings = _settings(row) or {}
        final = CLIPS_DIR / row["filename"]
        originals.guard_derivative(work)
        shutil.copyfile(final, work)
        try:
            seconds = audio.media_seconds(str(final)) or settings.get("seconds", 5)
        except Exception:
            seconds = settings.get("seconds", 5)
        note = sound.add_sound(
            str(work), occasion=row["occasion"], scene=row["scene"] or "",
            directions=_take_directions(row), voices=_voice_samples(),
            video_backend=settings.get("backend") or row["backend"] or "local",
            seconds=seconds, seed=row["seed"])
        if not note:
            return None
        if _take_has_sound({"sound": note}):
            note["added_at"] = int(time.time())
        with _originals_lock:  # the same lock a discard takes: no swap into a take being removed
            landed = _write("UPDATE clips SET settings=? WHERE id=? AND status='done' AND filename=?",
                            (json.dumps({**settings, "sound": note}), clip_id, row["filename"]))
            if landed and note.get("added_at"):
                os.replace(work, final)
        return note if landed else None
    finally:
        work.unlink(missing_ok=True)
        Path(str(work) + ".sound.mp4").unlink(missing_ok=True)
        _sound_jobs.discard(clip_id)


def worker_loop():
    while True:
        clip_id = job_queue.get()
        if isinstance(clip_id, tuple):  # ("sound", clip id): sound for a take that already exists
            try:
                add_sound_to_take(clip_id[1])
            except Exception:
                _sound_jobs.discard(clip_id[1])
            continue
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
    path = originals.path(row["original"]) if row["original"] else PHOTOS_DIR / row["filename"]
    if path.suffix.lower() in HEIF_EXTS:
        _heif_ready()  # whatever reads it next (a take, a scene, a cloud copy) opens it with Pillow
    return path


def _photo_url(p) -> str:
    return f"/media/originals/{p['original']}" if p["original"] else f"/media/photos/{p['filename']}"


# Thumbnails: a small upright JPEG of each photo for the album grid, named from the
# original's hash so identical photos share one. They are derivatives: made at upload,
# or the first time the album is listed, and never the source for a take.
THUMB_SIDE = 640
THUMB_QUALITY = 85
THUMB_BUDGET_SECONDS = 2.0  # per album listing; photos past it show their original this once
_thumb_failed: set[str] = set()  # hashes whose thumbnail could not be made by this process


def _thumb_rel(sha: str) -> str:
    return f"{sha[:2]}/{sha}.jpg"


# A browser can't show a HEIC photo, so one gets a view copy as well: a large JPEG beside
# its thumbnail, made the same way (upright, nothing carried over). The page shows it where
# it would show the photo itself. Takes are still made from the original.
VIEW_SIDE = 2048


def _view_rel(sha: str) -> str:
    return f"{sha[:2]}/{sha}-view.jpg"


def _view_path(sha) -> Path | None:
    thumb = _thumb_path(sha)
    return originals.guard_derivative(THUMBS_DIR / _view_rel(sha)) if thumb is not None else None


def _needs_view(original: str | None) -> bool:
    return bool(original) and Path(original).suffix.lower() in HEIF_EXTS


def _thumb_path(sha) -> Path | None:
    """Where the thumbnail for an original with this hash lives, or None for a bad hash."""
    if not isinstance(sha, str) or len(sha) != 64 or set(sha) - set("0123456789abcdef"):
        return None
    return originals.guard_derivative(THUMBS_DIR / _thumb_rel(sha))


def _write_thumb(source, sha: str, ext: str = "", view: bool = False) -> bool:
    """Make the thumbnail (or with view, the view copy) from a photo (a path or a readable
    file). The source is only read. Written to a temp file and renamed, so a half-made one
    is never served."""
    import tempfile
    from PIL import Image, ImageOps
    target = _view_path(sha) if view else _thumb_path(sha)
    side = VIEW_SIDE if view else THUMB_SIDE
    if target is None:
        return False
    if ext in HEIF_EXTS:
        _heif_ready()
    tmp = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source) as im:
            im.draft("RGB", (side, side))  # lets a big JPEG decode small
            im = ImageOps.exif_transpose(im)
            im.thumbnail((side, side), Image.LANCZOS)
            if im.mode not in ("RGB", "RGBA", "L", "LA", "P"):
                im = im.convert("RGB")
            rgba = im.convert("RGBA")
        # A new image carries nothing over: no EXIF, no GPS, no colour profile.
        out = Image.new("RGB", rgba.size, (255, 255, 255))
        out.paste(rgba, mask=rgba.getchannel("A"))
        fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".part")
        with os.fdopen(fd, "wb") as f:
            out.save(f, format="JPEG", quality=THUMB_QUALITY, optimize=True)
        os.chmod(tmp, 0o644)
        os.replace(tmp, target)
        return True
    except Exception:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        return False


def _ensure_thumb(sha: str, original: str) -> bool:
    """Make a missing thumbnail from the stored original. Under the originals lock, so
    one can never be written for a photo that is being purged."""
    target = _thumb_path(sha)
    if target is None:
        return False
    with _originals_lock:
        if target.is_file():
            return True
        try:
            source = originals.path(original)
        except PermissionError:
            source = None
        ok = bool(source and source.is_file()
                  and _write_thumb(source, sha, source.suffix.lower()))
        if not ok:
            _thumb_failed.add(sha)
        return ok


def _ensure_view(sha: str, original: str) -> bool:
    """Make a missing view copy from the stored original, under the originals lock."""
    target = _view_path(sha)
    if target is None:
        return False
    with _originals_lock:
        if target.is_file():
            return True
        try:
            source = originals.path(original)
        except PermissionError:
            return False
        return source.is_file() and _write_thumb(source, sha, source.suffix.lower(), view=True)


def _view_url(p, thumb: str, deadline: float | None = None) -> str:
    """What the page shows for the whole photo: the photo itself, or for a HEIC its view
    copy (made now if need be), else its thumbnail."""
    if not _needs_view(p["original"]):
        return _photo_url(p)
    target = _view_path(p["sha256"])
    if target is not None and (target.is_file() or (
            p["sha256"] not in _thumb_failed and (deadline is None or time.monotonic() < deadline)
            and _ensure_view(p["sha256"], p["original"]))):
        return f"/media/thumbs/{_view_rel(p['sha256'])}"
    return thumb


def _thumb_url(p, deadline: float | None = None) -> str:
    """The photo's thumbnail, made now if need be; its original when there can't be one."""
    sha, target = p["sha256"], _thumb_path(p["sha256"])
    if target is not None and p["original"]:
        if target.is_file() or (sha not in _thumb_failed
                                and (deadline is None or time.monotonic() < deadline)
                                and _ensure_thumb(sha, p["original"])):
            return f"/media/thumbs/{_thumb_rel(sha)}"
    return _photo_url(p)


def _date_label(p) -> str:
    """The tape label: month and year the photo was taken, else when it was added."""
    for ts in (p["taken_at"], p["created_at"]):
        if ts is None:
            continue
        try:
            return time.strftime("%b '%y", time.localtime(ts)).upper()
        except (OverflowError, OSError, ValueError):
            continue
    return ""


if not os.getenv("MEMORIA_NO_WORKER"):  # tests drive run_job() directly
    threading.Thread(target=worker_loop, daemon=True).start()
    for _cid in _orphaned:
        job_queue.put(_cid)


# ---------------------------------------------------------- how long it will take
# An estimate is only as good as what it is drawn from, so every one says which it is:
#   observed — the median of recent finished takes with this backend and these settings
#   scaled   — no take at these settings yet: the nearest settings that have been made,
#              scaled by the amount of work (latent tokens x steps)
#   guess    — nothing to go on: DEFAULT_TAKE_SECONDS
# Takes that were made lighter after running out of memory, and takes that failed or were
# stopped, are never learned from. Loading the model is timed apart from making the take
# (clips.timings) and is added only for the take that will actually pay it.

def _timings(row) -> dict:
    """What a take recorded about its own states: {"stages": {state: seconds}} plus, while
    it is being made, "stage" and "stage_at". Empty for rows from before this was kept."""
    import json
    try:
        value = json.loads(row["timings"]) if row["timings"] else None
    except (IndexError, KeyError, TypeError, ValueError):
        return {}
    if not isinstance(value, dict) or not isinstance(value.get("stages", {}), dict):
        return {}
    return value


def _stage_seconds(timings: dict, stage: str) -> float:
    value = (timings.get("stages") or {}).get(stage)
    return float(value) if isinstance(value, (int, float)) and value > 0 else 0.0


def _take_key(settings: dict | None) -> tuple | None:
    """What makes two takes cost the same: the model, and how much it is asked to make."""
    if not settings:
        return None
    try:
        if settings.get("backend") == "fal":
            return ("fal", settings.get("model"), int(settings.get("seconds") or 5))
        return ("local", settings.get("model"), int(settings["width"]) * int(settings["height"]),
                int(settings["num_frames"]), int(settings["num_inference_steps"]))
    except (KeyError, TypeError, ValueError):
        return None


def _take_work(settings: dict) -> float | None:
    """A number that grows with how long a take should take: latent tokens x steps for a
    local take (the same count the VRAM estimate uses), clip seconds for a cloud one."""
    from backend.generation import preflight
    try:
        if settings.get("backend") == "fal":
            work = float(settings.get("seconds") or 5)
        else:
            work = float(preflight.latent_tokens(settings) * int(settings["num_inference_steps"]))
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    return work if work > 0 else None


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def _observed_takes(conn, backend: str) -> list[tuple]:
    """(settings key, settings, seconds) for finished takes worth learning from, newest
    first. Seconds leave out the model load."""
    rows = conn.execute(
        "SELECT started_at, finished_at, settings, timings FROM clips WHERE status='done'"
        " AND COALESCE(backend, ?)=? AND finished_at > started_at"
        " ORDER BY finished_at DESC LIMIT 200",
        (os.getenv("VIDEO_BACKEND", "local"), backend),
    ).fetchall()
    out = []
    for r in rows:
        settings = _settings(r)
        if settings and settings.get("stepped_down_from"):
            continue  # it ran out of memory first: neither the time nor the settings are typical
        secs = r["finished_at"] - r["started_at"] - _stage_seconds(_timings(r), "loading_model")
        if secs > 0:
            out.append((_take_key(settings), settings, secs))
    return out


def _take_estimate(conn, backend: str, settings: dict | None = None) -> tuple[float, str]:
    """(seconds, basis) for one take with these settings, model already loaded."""
    import math
    observed = _observed_takes(conn, backend)
    key = _take_key(settings)
    # A take with no readable settings (an old row) is compared with everything on its backend.
    same = [secs for k, _s, secs in observed if key is None or k == key]
    if same:
        return _median(same[:TAKE_WINDOW]), "observed"
    work = _take_work(settings) if key is not None else None
    if work:
        groups: dict = {}
        for k, s, secs in observed:
            if k is None or k[:2] != key[:2]:  # another model's pace says nothing about this one
                continue
            other = _take_work(s)
            if other:
                groups.setdefault(k, (other, []))[1].append(secs)
        if groups:
            other, times = min(groups.values(), key=lambda g: abs(math.log(g[0] / work)))
            return _median(times[:TAKE_WINDOW]) * work / other, "scaled"
    return DEFAULT_TAKE_SECONDS.get(backend, 240.0), "guess"


def _take_seconds(conn, backend: str) -> float:
    """Seconds per take with this backend whatever its settings: the median of the most
    recent finished takes, else a default."""
    return _take_estimate(conn, backend)[0]


def _load_estimate(conn) -> tuple[float, str]:
    """(seconds, basis) for loading the local model, from the takes that had to."""
    rows = conn.execute(
        "SELECT timings FROM clips WHERE status='done' AND timings IS NOT NULL"
        " ORDER BY finished_at DESC LIMIT 200").fetchall()
    loads = [secs for secs in (_stage_seconds(_timings(r), "loading_model") for r in rows) if secs > 0]
    if loads:
        return _median(loads[:TAKE_WINDOW]), "observed"
    return DEFAULT_LOAD_SECONDS, "guess"


def _model_cold() -> bool:
    """True when the next local take has to load the model before it can start."""
    try:
        from backend.generation import video
        return not video.pipeline_loaded()
    except Exception:
        return False


def _eta(conn, c) -> dict | None:
    """When this take will be done: {"seconds", "basis", "load_seconds"}, or None once it
    has ended. Seconds are what's left of the take in progress ahead of it, a full take for
    each queued one ahead, and itself; load_seconds is the part of that spent loading the
    model. The basis is the least sure of the estimates that went into it."""
    if c["status"] not in PENDING:
        return None
    default_backend = os.getenv("VIDEO_BACKEND", "local")
    now = time.time()
    ahead = conn.execute(
        f"SELECT * FROM clips WHERE status IN ({','.join('?' * len(PENDING))})"
        " AND (created_at < ? OR (created_at = ? AND id < ?)) ORDER BY created_at",
        (*PENDING, c["created_at"], c["created_at"], c["id"]),
    ).fetchall()
    line = list(ahead) + [c]
    # Only the first local take in line can be the one that loads the model.
    first_local = next((r["id"] for r in line if (r["backend"] or default_backend) == "local"), None)
    cold = first_local is not None and _model_cold()
    total, load_total, basis = 0.0, 0.0, "observed"
    for r in line:
        per, how = _take_estimate(conn, r["backend"] or default_backend, _settings(r))
        load = 0.0
        if r["status"] in ACTIVE and r["started_at"]:
            timings = _timings(r)
            stage_at = timings.get("stage_at") if timings.get("stage") == r["status"] else None
            stage_at = stage_at if isinstance(stage_at, (int, float)) else r["started_at"]
            if r["status"] == "loading_model":
                # nothing of the take itself is made yet; the load is whatever is left of it
                load = max(_load_estimate(conn)[0] - (now - stage_at), MIN_TAKE_SECONDS)
                left = per
            elif r["status"] == "generating" and r["progress"]:
                # count down at this take's own pace once it reports one
                left = (now - stage_at) * (1 - r["progress"]) / r["progress"]
                how = "observed"
            else:
                left = per - (now - r["started_at"] - _stage_seconds(timings, "loading_model"))
        else:
            left = per
            if cold and r["id"] == first_local:
                load = _load_estimate(conn)[0]
        total += max(left, MIN_TAKE_SECONDS) + load
        load_total += load
        basis = max(basis, how, key=ETA_BASES.index)
    return {"seconds": round(total), "basis": basis, "load_seconds": round(load_total)}


def _eta_seconds(conn, c) -> float | None:
    eta = _eta(conn, c)
    return eta["seconds"] if eta else None


def _eta_json(conn, c) -> dict:
    """The three ETA fields every take and job carries. All None once it has ended."""
    eta = _eta(conn, c) if conn is not None else None
    return {"eta_seconds": eta["seconds"] if eta else None,
            # "observed", "scaled" or "guess": how much the number deserves to be believed
            "eta_basis": eta["basis"] if eta else None,
            # seconds of eta_seconds that are the model loading (only the first take pays it)
            "eta_load_seconds": eta["load_seconds"] if eta else None}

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
        "era_problem": (settings or {}).get("era_problem") if c["era"] else None,
        # the look it was made with, when the look has been changed since ("" = none)
        "made_with_era": (settings or {}).get("made_with_era"),
        # what was asked for, when the take was made lighter after running out of memory
        "stepped_down_from": (settings or {}).get("stepped_down_from"),
        # what sound the take carries, when a sound backend is set up
        "sound": (settings or {}).get("sound"),
        # whether another era's look can be laid over it (see change_era)
        "look_changeable": c["status"] == "done" and (_look_now(c) is None or _plain_path(c["id"]).is_file()),
        "occasion": c["occasion"],
        "scene": c["scene"],
        "directions": json.loads(c["directions"]) if c["directions"] else [],
        "source_clip_id": c["source_clip_id"],
        "reproducible": c["final_prompt"] is not None and c["seed"] is not None,
    }


def _subtitles(c) -> list[dict]:
    """The lines this take was directed to say, timed as fractions of the clip."""
    from backend.generation import subtitles
    return subtitles.cues(_take_directions(c), c["prompt"], (_settings(c) or {}).get("sound"))


def _clip_url(c) -> str | None:
    """Where a take plays from. Sound added or a look changed afterwards changes the file under
    the same name, so those cases carry a version for the browser to notice."""
    if not c["filename"]:
        return None
    settings = _settings(c) or {}
    version = int((settings.get("sound") or {}).get("added_at") or 0) + int(settings.get("look_at") or 0)
    return f"/media/clips/{c['filename']}" + (f"?v={version}" if version else "")


def _clip_json(c, conn=None) -> dict:
    import json
    return {
        "id": c["id"],
        "status": c["status"],
        "progress": c["progress"],
        **_eta_json(conn, c),
        "stalled": _stalled(c),
        "error": c["error"],
        "settings": _settings(c),
        "url": _clip_url(c),
        "prompt": c["prompt"],
        "era": c["era"],
        "occasion": c["occasion"],
        "batch_id": c["batch_id"],
        "kept": bool(c["kept"]),
        "subtitles": _subtitles(c),
        "recipe": _recipe(c),
    }


ALBUM_ORDERS = {
    # newest added first: the album's own order
    "added": "created_at DESC",
    # oldest taken first, the way the years went by; photos whose camera gave no date
    # follow, newest added first
    "taken": "taken_at IS NULL, taken_at ASC, created_at DESC",
}


@app.get("/api/photos")
def list_photos(order: str = "added", album: str | None = None):
    """Every print, or one album's (album=<id>), or those in no album (album=loose)."""
    if order not in ALBUM_ORDERS:
        raise HTTPException(400, "The album can be ordered by the date added or the date taken.")
    in_album, args = albums.filter_sql(album)
    with db() as conn:
        photos = conn.execute(
            f"SELECT * FROM photos WHERE removed_at IS NULL{in_album} ORDER BY {ALBUM_ORDERS[order]}, id",
            args,
        ).fetchall()
        out = []
        deadline = time.monotonic() + THUMB_BUDGET_SECONDS
        for p in photos:
            thumb = _thumb_url(p, deadline)
            clips = conn.execute(
                "SELECT * FROM clips WHERE photo_id=? ORDER BY created_at DESC",
                (p["id"],),
            ).fetchall()
            kept = next((c for c in clips if c["kept"] and c["status"] == "done"), None)
            developing = any(c["status"] in PENDING for c in clips)
            latest = clips[0] if clips else None
            out.append(
                {
                    "id": p["id"],
                    "url": _photo_url(p),
                    "thumb": thumb,
                    "view": _view_url(p, thumb, deadline),
                    "width": p["width"],
                    "height": p["height"],
                    "caption": p["caption"],
                    "tender": bool(p["tender"]),
                    "album_id": p["album_id"],
                    "date": _date_label(p),
                    "taken_at": p["taken_at"],
                    "date_known": p["taken_at"] is not None,
                    "kept_clip": _clip_json(kept) if kept else None,
                    "developing": developing,
                    "takes": sum(c["status"] == "done" for c in clips),  # finished ones, kept included
                    "occasion": (kept or latest)["occasion"] if (kept or latest) else None,
                    # legacy shape, still used by tooling
                    "clip": _clip_json(latest) if latest else None,
                }
            )
    return out


NOT_A_PHOTO = "That file isn't a photo Reverie can use. Choose a JPG, PNG or WebP."
NO_HEIC = ("Reverie can't open HEIC photos on this computer. "
           "Save the photo as a JPG first, then add that.")
NOT_SAVED = "Reverie couldn't save that photo just now. Check the disk has room, then try again."
PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_UPLOAD_BYTES = int(float(os.getenv("MEMORIA_MAX_UPLOAD_MB", "50")) * 2**20)
MAX_PIXELS = 60_000_000
MIN_SIDE = 32  # smaller than this is an icon or a tracking pixel, not a photo
NOT_STILL = "That file is an animation, not a photo. Choose a still photo."
TOO_SMALL = (f"That picture is too small to be a photo Reverie can use. "
             f"Choose one at least {MIN_SIDE} pixels on each side.")
# What a stored original is called follows what it really is, whatever its name said.
FORMAT_EXTS = {"JPEG": (".jpg", ".jpeg"), "MPO": (".jpg", ".jpeg"), "PNG": (".png",),
               "WEBP": (".webp",), "HEIF": (".heic", ".heif")}
MAX_CAPTION = 300
MAX_BULK_FILES = 200


def _check_photo(data: bytes, ext: str = ".jpg") -> str:
    """Only store what really is a photo: the bytes become an immutable original. Returns
    the extension to store it under: the name's, unless the bytes are another format."""
    from PIL import Image
    # MPO is what phones write when a JPEG carries a second picture (a depth or brightness
    # map). It is a normal JPEG to every browser and to the video models, which use the first.
    allowed = ("HEIF",) if ext in HEIF_EXTS else ("JPEG", "MPO", "PNG", "WEBP")
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt, (w, h) = im.format, im.size
            # an MPO's second picture is a depth or brightness map, not another frame
            frames = 1 if fmt == "MPO" else getattr(im, "n_frames", 1)
            im.verify()
    except Exception:
        raise HTTPException(400, NOT_A_PHOTO)
    if fmt not in allowed:
        raise HTTPException(400, NOT_A_PHOTO)
    if frames > 1:
        raise HTTPException(400, NOT_STILL)
    if min(w, h) < MIN_SIDE:
        raise HTTPException(400, TOO_SMALL)
    if w * h > MAX_PIXELS:
        raise HTTPException(400, "That photo has more detail than Reverie can handle. "
                                 "Save a smaller copy and add that.")
    try:  # verify() misses a file cut off partway; decoding it all does not
        with Image.open(io.BytesIO(data)) as im:
            im.load()
    except Exception:
        raise HTTPException(400, "That photo file looks damaged or incomplete. "
                                 "Try another copy of it.")
    fits = FORMAT_EXTS[fmt]
    return ext if ext in fits else fits[0]


def _photo_ext(filename: str | None) -> str:
    """The extension a photo will be stored under, or a 400 saying why it can't be."""
    ext = Path(filename or "photo.jpg").suffix.lower() or ".jpg"
    if ext in HEIF_EXTS:
        if not _heif_ready():
            raise HTTPException(400, NO_HEIC)
    elif ext not in PHOTO_EXTS:
        raise HTTPException(400, NOT_A_PHOTO)
    return ext


def _check_caption(caption: str):
    if len(caption) > MAX_CAPTION:
        raise HTTPException(400, f"That caption is too long. Keep it under {MAX_CAPTION} characters.")


async def _read_capped(file: UploadFile) -> bytes:
    chunks, size = [], 0
    while chunk := await file.read(1 << 20):  # never hold more than the cap in memory
        size += len(chunk)
        if size > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"That photo is too big for Reverie (over "
                                     f"{MAX_UPLOAD_BYTES // 2**20} MB). Save a smaller copy and add that.")
        chunks.append(chunk)
    return b"".join(chunks)


def _store_photo(data: bytes, ext: str, caption: str, skip_duplicate: bool = False,
                 album_id: str | None = None) -> dict:
    """Check the bytes, store them as an immutable original, add the photo (to album_id,
    if given) and make its thumbnail. With skip_duplicate, bytes already in the album are
    reported, not added, and the photo that is there stays in whatever album it is in."""
    import hashlib
    ext = _check_photo(data, ext)
    taken_at, width, height = _photo_meta(io.BytesIO(data), ext)
    photo_id = uuid.uuid4().hex[:12]
    with _originals_lock:
        if skip_duplicate:
            with db() as conn:
                same = conn.execute(
                    "SELECT id FROM photos WHERE sha256=? AND removed_at IS NULL"
                    " ORDER BY created_at LIMIT 1", (hashlib.sha256(data).hexdigest(),)).fetchone()
            if same:
                return {"duplicate_of": same["id"]}
        sha, rel = originals.put(data, ext)  # immutable from here on
        with db() as conn:
            conn.execute(
                "INSERT INTO photos (id, filename, caption, created_at, sha256, original,"
                " taken_at, width, height, meta_checked, album_id) VALUES (?,?,?,?,?,?,?,?,?,1,?)",
                (photo_id, Path(rel).name, caption, time.time(), sha, rel, taken_at, width, height,
                 album_id),
            )
        target = _thumb_path(sha)
        made = bool(target) and (target.is_file() or _write_thumb(io.BytesIO(data), sha, ext))
        if ext in HEIF_EXTS and (view := _view_path(sha)) and not view.is_file():
            _write_thumb(io.BytesIO(data), sha, ext, view=True)
    url = f"/media/originals/{rel}"
    return {"id": photo_id, "url": url, "sha256": sha, "album_id": album_id,
            "thumb": f"/media/thumbs/{_thumb_rel(sha)}" if made else url}


def _check_album(album_id: str | None) -> str | None:
    """The album an upload goes into, or None for loose; a 404 before anything is stored."""
    if not album_id:
        return None
    with db() as conn:
        try:
            albums.get(conn, album_id)
        except albums.AlbumError as e:
            raise HTTPException(e.status, e.message) from e
    return album_id


@app.post("/api/photos")
async def upload_photo(file: UploadFile = File(...), caption: str = "", again: bool = False,
                       album_id: str | None = None):
    """Add one photo, loose or into album_id. A photo whose bytes are already in the album
    is not added a second time: the answer names the photo that is there, with
    `duplicate: true`, and leaves it in its own album. Pass `again=1` to keep a second
    print of it on purpose (it still shares one original)."""
    ext = _photo_ext(file.filename)
    _check_caption(caption)
    album_id = _check_album(album_id)
    data = await _read_capped(file)
    stored = await run_in_threadpool(_store_photo, data, ext, caption, not again, album_id)
    if "duplicate_of" in stored:
        with db() as conn:
            p = conn.execute("SELECT * FROM photos WHERE id=?", (stored["duplicate_of"],)).fetchone()
        return {"id": p["id"], "url": _photo_url(p), "sha256": p["sha256"], "duplicate": True,
                "caption": p["caption"], "album_id": p["album_id"]}
    return {"id": stored["id"], "url": stored["url"], "sha256": stored["sha256"], "duplicate": False,
            "album_id": album_id}


class PhotoEdit(BaseModel):
    caption: str


@app.patch("/api/photos/{photo_id}")
def edit_photo(photo_id: str, req: PhotoEdit):
    """Change a photo's caption after it was added. Only the album's record changes: the
    original file is never touched, and a take already made keeps its recipe."""
    caption = req.caption.strip()
    _check_caption(caption)
    with db() as conn:
        done = conn.execute("UPDATE photos SET caption=? WHERE id=? AND removed_at IS NULL",
                            (caption, photo_id)).rowcount
    if not done:
        raise HTTPException(404, "photo not found")
    return {"id": photo_id, "caption": caption}


@app.post("/api/photos/bulk")
async def upload_photos(request: Request):
    """Add several photos at once: multipart field `files` (repeated), optional `caption`
    shared by all of them, optional `album_id` they all go into (form field or query).
    Each file gets the same checks as a single upload; one bad file is skipped with a
    reason and never costs the rest. A photo already in the album is reported as a
    duplicate and not added again (nor moved into this album)."""
    too_many = HTTPException(400, f"That's more photos than Reverie can take in one go. "
                                  f"Add up to {MAX_BULK_FILES} at a time.")
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_BULK_FILES * MAX_UPLOAD_BYTES + 2**20:
        raise too_many
    try:
        form = await request.form(max_files=MAX_BULK_FILES + 1, max_fields=20)
    except Exception as exc:  # Starlette reports the file limit, and a body it can't parse, this way
        if "Too many files" in str(getattr(exc, "message", "") or getattr(exc, "detail", "")):
            raise too_many
        raise HTTPException(400, "No photos arrived. Choose the photos and try again.")
    try:
        caption = form.get("caption") or request.query_params.get("caption") or ""
        caption = caption if isinstance(caption, str) else ""
        _check_caption(caption)
        album_id = form.get("album_id") or request.query_params.get("album_id") or None
        album_id = _check_album(album_id if isinstance(album_id, str) else None)
        files = form.getlist("files")
        if not files:
            raise HTTPException(400, "No photos arrived. Choose the photos and try again.")
        if len(files) > MAX_BULK_FILES:
            raise too_many
        added, skipped, duplicates = [], [], []
        for f in files:  # one at a time: only one photo's bytes are ever held in memory
            name = "" if isinstance(f, str) else Path((f.filename or "").replace("\\", "/")).name[:200]
            try:
                if isinstance(f, str):
                    raise HTTPException(400, NOT_A_PHOTO)
                ext = _photo_ext(f.filename)
                data = await _read_capped(f)
                stored = await run_in_threadpool(_store_photo, data, ext, caption, True, album_id)
                del data
            except HTTPException as exc:
                skipped.append({"filename": name, "reason": str(exc.detail)})
            except Exception:
                skipped.append({"filename": name, "reason": NOT_SAVED})
            else:
                if "duplicate_of" in stored:
                    duplicates.append({"filename": name, "photo_id": stored["duplicate_of"]})
                else:
                    added.append({**stored, "filename": name})
            finally:
                if not isinstance(f, str):
                    await f.close()  # frees this file's spooled copy before the next one
    finally:
        await form.close()
    return {"added": added, "skipped": skipped, "duplicates": duplicates}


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
    settings = {k: v for k, v in settings.items()
                if k not in ("era_applied", "era_problem", "stepped_down_from", "sound", "look_at", "made_with_era")}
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
    # The batch is done when its last pending take is: that take's estimate is the batch's.
    last = max((t for t in takes if t["eta_seconds"] is not None),
               key=lambda t: t["eta_seconds"], default=None)
    return {"batch_id": batch_id, "takes": takes,
            **{k: last[k] if last else None for k in ("eta_seconds", "eta_basis", "eta_load_seconds")}}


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


def _sound_status(clip_id: str) -> dict:
    with db() as conn:
        c = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
        if not c or not conn.execute("SELECT 1 FROM photos WHERE id=? AND removed_at IS NULL",
                                     (c["photo_id"],)).fetchone():
            raise HTTPException(404, "clip not found")
        adding = clip_id in _sound_jobs
        _plan, why_not = _sound_plan(c)
        return {"clip_id": clip_id, "adding": adding, "has_sound": _take_has_sound(_settings(c)),
                "can_add": not adding and why_not is None,
                "reason": None if adding else why_not, "clip": _clip_json(c, conn)}


@app.get("/api/clips/{clip_id}/sound")
def sound_status(clip_id: str):
    """Whether sound can be added to this finished take, or is being added now."""
    return _sound_status(clip_id)


@app.post("/api/clips/{clip_id}/sound")
def add_sound_later(clip_id: str):
    """Add sound to a take that is already made. The picture is not remade."""
    with _sound_lock:
        status = _sound_status(clip_id)
        if status["adding"]:
            raise HTTPException(409, "Sound is already being added to this take.")
        if clip_id in _look_jobs:
            raise HTTPException(409, "This take's look is being changed. Try again in a moment.")
        if not status["can_add"]:
            raise HTTPException(409, status["reason"])
        _sound_jobs.add(clip_id)
    job_queue.put(("sound", clip_id))
    return {**status, "adding": True, "can_add": False}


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
    era: str | None = None


@app.post("/api/preflight")
def preflight_check(req: PreflightRequest):
    """Before a batch: will it fit on this GPU, and how long will it take?"""
    from backend.generation import preflight

    backend = _resolve_backend(req.backend, req.engine)
    settings = _batch_settings(req.photo_id, backend, req.size, req.seconds)
    takes = max(1, min(3, req.takes))
    with db() as conn:
        # The same estimate the takes will show once queued: this batch's own takes, plus
        # the model load when this batch would be the one to pay it.
        per_take, basis = _take_estimate(conn, backend, settings)
        per_take = max(per_take, MIN_TAKE_SECONDS)
        load = 0.0
        if backend == "local" and _model_cold() and not conn.execute(
                f"SELECT 1 FROM clips WHERE status IN ({','.join('?' * len(PENDING))})"
                " AND COALESCE(backend, ?)='local' LIMIT 1",
                (*PENDING, os.getenv("VIDEO_BACKEND", "local"))).fetchone():
            load = _load_estimate(conn)[0]
        total = per_take * takes + load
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
    result = preflight.check(settings, takes, per_take, observed_peak_gb=observed,
                             total_seconds=total, basis=basis, load_seconds=load)
    from backend.generation import style
    # the takes still develop without the look, so this is said beside the verdict, not in it
    return {**result, "era_problem": style.era_problem(req.era, ahead=True), "takes": takes, "settings": settings,
            "eta_seconds": round(total), "eta_basis": basis, "eta_load_seconds": round(load)}


@app.get("/api/cloud/month")
def cloud_month():
    """How many takes were sent to fal.ai this month (local time), and how many came back.
    Takes, not money: prices differ by model, and fal.ai's own bill has the amount."""
    now = time.localtime()
    first = time.mktime((now.tm_year, now.tm_mon, 1, 0, 0, 0, 0, 0, -1))
    with db() as conn:
        r = conn.execute("SELECT COUNT(*) AS sent, COALESCE(SUM(made), 0) AS made FROM cloud_takes"
                         " WHERE sent_at >= ?", (first,)).fetchone()
    return {"month": time.strftime("%Y-%m", now), "sent": r["sent"], "made": r["made"]}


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


# ------------------------------------------------------- another look for a clip
LOOK_BAKED_IN = ("This one was made before Reverie kept the picture without its look, so the look "
                 "can't be changed. Imagine it again to choose another.")
LOOK_FAILED = "Reverie couldn't change the look just now, so the clip is as it was. Try again in a moment."


class EraChoice(BaseModel):
    era: str | None = None  # None = no look: the plain picture


def _look_now(c) -> str | None:
    """The era whose look is on the clip, or None when it has none."""
    return c["era"] if c["era"] and (_settings(c) or {}).get("era_applied", True) else None


@app.post("/api/clips/{clip_id}/era")
def change_era(clip_id: str, req: EraChoice):
    """Lay another era's look over a finished clip, or take the look off. The take is not made
    again: the look goes over its plain picture, and its sound is carried across."""
    import json
    import shutil
    import subprocess
    from backend.generation import style

    era = req.era or None
    if era and era not in style.ERA_FILTERS:
        raise HTTPException(400, "Reverie has no look by that name.")
    with db() as conn:
        c = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
        if not c or not conn.execute("SELECT 1 FROM photos WHERE id=? AND removed_at IS NULL",
                                     (c["photo_id"],)).fetchone():
            raise HTTPException(404, "clip not found")
    if c["status"] != "done" or not c["filename"]:
        raise HTTPException(409, "This take isn't finished yet, so its look can't be changed.")
    with _sound_lock:
        if clip_id in _sound_jobs:
            raise HTTPException(409, "Sound is being added to this take. Try again in a moment.")
        if clip_id in _look_jobs:
            raise HTTPException(409, "This take's look is already being changed.")
        _look_jobs.add(clip_id)
    final, plain = CLIPS_DIR / Path(c["filename"]).name, _plain_path(clip_id)
    work = originals.guard_derivative(CLIPS_DIR / f"{clip_id}.look.part.mp4")
    try:
        with db() as conn:  # read again now that nothing else can change it
            c = conn.execute("SELECT * FROM clips WHERE id=? AND status='done'", (clip_id,)).fetchone()
        if not c:
            raise HTTPException(404, "clip not found")
        now = _look_now(c)
        if era == now:
            return _clip_json(c)
        if not final.is_file():
            raise HTTPException(404, "This clip's file is missing from this computer, so its look can't be changed.")
        if now and not plain.is_file():
            raise HTTPException(409, LOOK_BAKED_IN)
        if not style._ffmpeg_exe():
            raise HTTPException(503, "The look is added by ffmpeg, which isn't on this computer. "
                                     "Install ffmpeg, then try again.")
        try:
            if not now:  # no look on it: the clip as it stands is the plain picture
                shutil.copyfile(final, work)
                os.replace(work, plain)
            style.restyle(str(plain), str(final), str(work), era)
        except (subprocess.SubprocessError, OSError, RuntimeError) as exc:
            style.log.warning("look %r not laid over %s: %s %s", era, clip_id, exc,
                              (getattr(exc, "stderr", b"") or b"")[-800:])
            if not now:
                plain.unlink(missing_ok=True)
            raise HTTPException(500, LOOK_FAILED)
        settings = {k: v for k, v in (_settings(c) or {}).items() if k not in ("era_applied", "era_problem")}
        settings.setdefault("made_with_era", now or "")
        settings["look_at"] = int(time.time() * 1000)
        if settings["made_with_era"] == (era or ""):
            del settings["made_with_era"]  # back to the look it was made with
        with _originals_lock:  # the same lock a removal takes: no swap into a clip being removed
            landed = _write("UPDATE clips SET era=?, settings=? WHERE id=? AND status='done' AND filename=?",
                            (era, json.dumps(settings), clip_id, c["filename"]))
            if landed:
                os.replace(work, final)
                if not era:
                    plain.unlink(missing_ok=True)  # the clip is its own plain picture again
                for copy in _export_copies(clip_id):  # they show the look it had
                    copy.unlink(missing_ok=True)
        if not landed:
            plain.unlink(missing_ok=True)
            raise HTTPException(404, "clip not found")
        with db() as conn:
            return _clip_json(conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone())
    finally:
        work.unlink(missing_ok=True)
        _look_jobs.discard(clip_id)


# ------------------------------------------------------- a labelled copy to keep
# An imagining that leaves the album says what it is (see generation/export.py). Copies are
# made on demand into data/clips/exports/ (written to a temp file, then renamed) and kept
# for a day so asking again is instant; older ones are swept whenever a copy is asked for,
# and a clip's copies are removed with the clip. The stored clip is only ever read.
EXPORT_KEEP_SECONDS = 24 * 3600.0
_export_locks: dict[str, threading.Lock] = {}
_export_locks_guard = threading.Lock()


def _sweep_exports(now: float | None = None):
    now = time.time() if now is None else now
    for f in EXPORTS_DIR.glob("*"):
        try:
            if f.is_file() and now - f.stat().st_mtime > EXPORT_KEEP_SECONDS:
                f.unlink()
        except OSError:
            pass


def _saved_copy(target: Path, make, still_wanted=lambda: True):
    """Have `target` in the exports folder: the copy made earlier if it is there, else the one
    make(temporary path) writes. Every failure leaves nothing behind and is a plain sentence."""
    import subprocess
    import tempfile
    from backend.generation import export, subtitles

    with _export_locks_guard:
        lock = _export_locks.setdefault(target.name, threading.Lock())
    try:
        with lock:  # two requests for the same copy: the second waits and is given the first's
            _sweep_exports()
            if target.is_file():
                try:
                    os.utime(target)  # in use: keep it another day
                except OSError:
                    pass
                return
            tmp = None
            try:
                EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
                fd, tmp = tempfile.mkstemp(dir=EXPORTS_DIR, suffix=".part")
                os.close(fd)
                make(tmp)
                os.chmod(tmp, 0o644)
                with _originals_lock:  # a removal can't slip in between the question and the rename
                    if not still_wanted():
                        raise HTTPException(409, "The album changed while that was being made. Try again.")
                    os.replace(tmp, target)
            except export.Unavailable:
                raise HTTPException(503, "Reverie can't make copies on this computer yet (ffmpeg is missing).")
            except subtitles.CannotDraw as exc:
                raise HTTPException(500, str(exc))
            except (subprocess.SubprocessError, OSError, RuntimeError, ValueError):
                raise HTTPException(500, "Reverie couldn't make that copy just now. Try again in a moment.")
            finally:
                if tmp and os.path.exists(tmp):
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
    finally:
        with _export_locks_guard:
            _export_locks.pop(target.name, None)


@app.get("/api/clips/{clip_id}/export")
def export_clip(clip_id: str, format: str = "mp4", mark: str = "1"):
    """Download a finished clip as an MP4 or a looping GIF that says it is AI-generated:
    in its metadata always, and in a small visible line unless mark=0 (a GIF always has it).
    A line somebody was directed to say is drawn in as a subtitle either way."""
    import hashlib
    from backend.generation import export

    fmt = format.strip().lower()
    if fmt not in export.FORMATS:
        raise HTTPException(400, "A copy can be an MP4 video or a GIF. Choose one of those.")
    if mark.strip().lower() not in ("1", "0", "true", "false"):
        raise HTTPException(400, "Say mark=1 to show the line “imagined from a photograph” "
                                 "on the copy, or mark=0 to leave it off.")
    marked = fmt == "gif" or mark.strip().lower() in ("1", "true")
    with db() as conn:
        c = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
        p = conn.execute("SELECT caption FROM photos WHERE id=? AND removed_at IS NULL",
                         (c["photo_id"],)).fetchone() if c else None
    if not c or not p:
        raise HTTPException(404, "That clip isn't in the shoebox any more, so there is nothing to copy.")
    if c["status"] != "done" or not c["filename"]:
        raise HTTPException(409, "This take isn't finished, so there is nothing to save a copy of yet.")
    source = CLIPS_DIR / Path(c["filename"]).name
    try:
        stat = source.stat()
    except OSError:
        raise HTTPException(404, "This clip's file is missing from this computer, so a copy can't be made.")
    caption = (p["caption"] or "").strip()
    try:
        made_on = time.strftime("%Y-%m-%d", time.localtime(c["finished_at"] or c["created_at"]))
    except (TypeError, ValueError, OverflowError, OSError):
        made_on = ""
    media_type, ext = export.FORMATS[fmt]
    cues = _subtitles(c)
    # The name carries everything the copy depends on, so a stale one is never served.
    digest = hashlib.sha256(repr((c["id"], stat.st_mtime_ns, stat.st_size, fmt, marked, caption, made_on,
                                  export.label(made_on), export.MARK_TEXT, cues)).encode()).hexdigest()[:20]
    target = originals.guard_derivative(EXPORTS_DIR / f"{_export_stem(clip_id)}-{digest}{ext}")

    def make(tmp: str):
        if fmt == "gif":
            export.export_gif(str(source), tmp, made_on=made_on, cues=cues)
        else:
            export.export_mp4(str(source), tmp, title=caption or "An imagining made with Reverie",
                              made_on=made_on, mark=marked, cues=cues)

    _saved_copy(target, make)
    return FileResponse(target, media_type=media_type,
                        headers={"Content-Disposition": export.content_disposition(caption, ext),
                                 "Cache-Control": "no-store"})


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
    with _originals_lock, db() as conn:  # not between a look or sound landing and its file
        row = conn.execute("SELECT filename, status FROM clips WHERE id=?", (clip_id,)).fetchone()
        if not row:
            raise HTTPException(404, "clip not found")
        if row["status"] in ACTIVE:
            raise HTTPException(400, "This take is still being made. Wait for it to finish, then discard it.")
        conn.execute("DELETE FROM clips WHERE id=?", (clip_id,))
    for f in _clip_files(clip_id, row["filename"]):  # after the row is gone for good
        f.unlink(missing_ok=True)
    return {"ok": True}


@app.get("/api/photos/{photo_id}/takes")
def photo_takes(photo_id: str):
    """Every finished take of a photo, from every batch: the kept one, then newest first."""
    with db() as conn:
        if not conn.execute("SELECT 1 FROM photos WHERE id=? AND removed_at IS NULL", (photo_id,)).fetchone():
            raise HTTPException(404, "photo not found")
        rows = conn.execute("SELECT * FROM clips WHERE photo_id=? AND status='done'"
                            " ORDER BY COALESCE(kept, 0) DESC, created_at DESC, rowid DESC", (photo_id,)).fetchall()
        return [_clip_json(c) for c in rows]


# ------------------------------------------------- takes nobody kept
# A batch leaves up to three takes and one is kept; the others stay until someone clears
# them. Clearing works like a purge: the caller names the takes and the number, and it is
# all or nothing. It can never touch a kept clip, a photo or an original.


def _bytes_on_disk(clip_id: str, filename: str | None) -> int:
    total = 0
    for f in _clip_files(clip_id, filename):
        try:
            total += f.stat().st_size
        except OSError:
            pass
    return total


@app.get("/api/takes/unkept")
def unkept_takes():
    """Finished takes that were not kept: left over beside a kept clip, or on a print where
    nothing has been chosen yet. Takes whose batch is still being made are not listed."""
    with db() as conn:
        rows = conn.execute(
            f"""SELECT c.id, c.filename, EXISTS (SELECT 1 FROM clips k WHERE k.photo_id=c.photo_id
                    AND k.kept=1 AND k.status='done') AS chosen
                FROM clips c JOIN photos p ON p.id=c.photo_id AND p.removed_at IS NULL
                WHERE c.status='done' AND COALESCE(c.kept, 0)=0 AND NOT EXISTS (
                    SELECT 1 FROM clips b WHERE b.batch_id=c.batch_id
                    AND b.status IN ({','.join('?' * len(PENDING))}))
                ORDER BY c.created_at""", PENDING).fetchall()
    groups = {k: {"count": 0, "bytes": 0, "clip_ids": []} for k in ("left_over", "undecided")}
    for r in rows:
        if r["id"] in _sound_jobs or r["id"] in _look_jobs:
            continue
        g = groups["left_over" if r["chosen"] else "undecided"]
        g["count"] += 1
        g["bytes"] += _bytes_on_disk(r["id"], r["filename"])
        g["clip_ids"].append(r["id"])
    return {"count": sum(g["count"] for g in groups.values()),
            "bytes": sum(g["bytes"] for g in groups.values()), **groups}


class ClearTakes(BaseModel):
    clip_ids: list[str]
    confirm_count: int  # must equal the number of takes that will go


@app.post("/api/takes/clear")
def clear_takes(req: ClearTakes):
    ids = sorted(set(req.clip_ids))
    if not ids:
        raise HTTPException(400, "No takes were chosen, so nothing was cleared.")
    if req.confirm_count != len(ids):
        raise HTTPException(409, f"This clears {len(ids)} take{'s' if len(ids) != 1 else ''} for good. "
                                 "Confirm with that number to go ahead.")
    changed = HTTPException(409, "Some of those takes have changed since: one was kept, removed or is "
                                 "being worked on. Nothing was cleared. Look again, then choose.")
    gone = []
    with _originals_lock, _sound_lock:  # no sound may be swapped into a take being cleared
        if (_sound_jobs | _look_jobs).intersection(ids):
            raise changed
        with db() as conn:
            for cid in ids:
                row = conn.execute("SELECT filename FROM clips WHERE id=?", (cid,)).fetchone()
                if not conn.execute("DELETE FROM clips WHERE id=? AND status='done' AND COALESCE(kept, 0)=0",
                                    (cid,)).rowcount:
                    raise changed  # leaves the transaction, so nothing before it is deleted either
                gone.append((cid, row["filename"]))
    freed, left = 0, 0
    for cid, filename in gone:  # after the rows are gone for good
        for f in _clip_files(cid, filename):
            try:
                size = f.stat().st_size
                f.unlink()
                freed += size
            except FileNotFoundError:
                pass
            except OSError:
                left += 1
    return {"ok": True, "cleared": len(gone), "bytes_freed": freed, "files_left_behind": left}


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
        cached = _renumber_faces(conn, photo_id, cached)
    if cached:  # idx -1 marks "looked, found nobody", so detection isn't repeated
        return [{"idx": f["idx"], "name": f["name"], "l": f["l"], "t": f["t"], "w": f["w"], "h": f["h"]}
                for f in cached if f["idx"] >= 0]
    try:
        from insightface.app import FaceAnalysis  # noqa: F401
    except ImportError:
        return []
    img = _face_pixels(_photo_path(photo_id))
    if img is None:  # not remembered: it may open another day (pillow_heif installed since)
        return []
    fa = _face_analyzer()
    ih, iw = img.shape[:2]
    faces = []
    for i, (x1, y1, x2, y2) in enumerate(sorted(
            (f.bbox for f in fa.get(img)), key=lambda b: (b[0] + b[2], b[1] + b[3]))):  # left to right
        faces.append({"idx": i, "name": f"Person {i + 1}",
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


def _face_pixels(path: Path):
    """The photo as the detector wants it (rows x columns x blue, green, red), read the way the
    rest of the app reads photos: HEIC included, and upright, so boxes sit where faces show."""
    from PIL import Image, ImageOps
    if path.suffix.lower() in HEIF_EXTS:
        _heif_ready()
    try:
        import numpy as np
        with Image.open(path) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    except Exception:
        return None
    return np.ascontiguousarray(rgb[:, :, ::-1])


def _renumber_faces(conn, photo_id: str, faces: list) -> list:
    """Photos looked at before people were numbered from left to right are put in that order
    once, unless somebody in them has been given a name: then nothing moves."""
    found = [f for f in faces if f["idx"] >= 0]
    if not all(re.fullmatch(r"Person \d+", f["name"] or "") for f in found):
        return faces
    ordered = sorted(found, key=lambda f: (2 * f["l"] + f["w"], 2 * f["t"] + f["h"]))
    if ordered == found:
        return faces
    conn.execute("DELETE FROM faces WHERE photo_id=?", (photo_id,))
    conn.executemany("INSERT INTO faces (photo_id, idx, name, l, t, w, h) VALUES (?,?,?,?,?,?,?)",
                     [(photo_id, i, f"Person {i + 1}", f["l"], f["t"], f["w"], f["h"]) for i, f in enumerate(ordered)])
    return conn.execute("SELECT * FROM faces WHERE photo_id=? ORDER BY idx", (photo_id,)).fetchall()


class FaceName(BaseModel):
    name: str


MAX_FACE_NAME = 60


@app.patch("/api/photos/{photo_id}/faces/{idx}")
def rename_face(photo_id: str, idx: int, req: FaceName):
    """Say who a face in this photo is. The name belongs to this face in this photo only:
    nothing is recognised or linked elsewhere. Takes already made keep the name they had."""
    name = " ".join(req.name.split())
    if not name:
        raise HTTPException(400, "Write a name first.")
    if len(name) > MAX_FACE_NAME:
        raise HTTPException(400, f"Names can be up to {MAX_FACE_NAME} characters.")
    with db() as conn:
        rows = conn.execute("SELECT f.idx, f.name FROM faces f JOIN photos p ON p.id=f.photo_id"
                            " WHERE f.photo_id=? AND f.idx>=0 AND p.removed_at IS NULL", (photo_id,)).fetchall()
        if idx not in [r["idx"] for r in rows]:
            raise HTTPException(404, "There's no face there any more. Open the photo again.")
        if any(r["idx"] != idx and (r["name"] or "").casefold() == name.casefold() for r in rows):
            raise HTTPException(409, f"Somebody else in this photo is called {name}. "
                                     "Add something that tells them apart.")
        conn.execute("UPDATE faces SET name=? WHERE photo_id=? AND idx=?", (name, photo_id, idx))
    return {"idx": idx, "name": name}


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
        eta = _eta_json(conn, row)
    return {
        "id": row["id"],
        "status": row["status"],
        "progress": row["progress"],
        **eta,
        "stalled": _stalled(row),
        "error": row["error"],
        "url": f"/media/clips/{row['filename']}" if row["filename"] else None,
    }


# Removing a memory is two steps. Step one (DELETE) removes the takes nobody chose and sets
# the photo aside; its original stays on disk, and so does the clip that was kept, so a
# restore brings the print back as it was. Step two (purge) deletes originals and those
# clips, and only when the caller confirms the exact number of photos lost.


def _set_aside(conn) -> list:
    return conn.execute(
        "SELECT * FROM photos WHERE removed_at IS NOT NULL ORDER BY removed_at, id"
    ).fetchall()


@app.delete("/api/photos/{photo_id}")
def delete_photo(photo_id: str):
    with _originals_lock, db() as conn:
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
        rows = conn.execute("SELECT id, filename, kept, status FROM clips WHERE photo_id=?",
                            (photo_id,)).fetchall()
        clips = [c for c in rows if not (c["kept"] and c["status"] == "done")]
        conn.executemany("DELETE FROM clips WHERE id=?", [(c["id"],) for c in clips])
        conn.execute("UPDATE photos SET removed_at=? WHERE id=?", (time.time(), photo_id))
        pending = [r["id"] for r in _set_aside(conn)]
    # Files go only after the rows are committed, so no row ever points at a missing clip.
    copies = [f for c in rows for f in _export_copies(c["id"])]  # the kept clip's saved copies go too
    for f in [f for c in clips for f in _clip_files(c["id"], c["filename"])] + copies:
        try:
            f.unlink(missing_ok=True)
        except OSError:
            pass
    return {"ok": True, "derivatives_removed": len(clips), "original_kept": True,
            "clip_kept": len(rows) > len(clips),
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
    """The photos set aside, longest waiting first, with what the Set aside screen shows."""
    with db() as conn:
        rows = _set_aside(conn)
        live = {r["photo_id"] for r in conn.execute(
            "SELECT photo_id FROM clips WHERE kept=1 AND status='done'").fetchall()}
    deadline = time.monotonic() + THUMB_BUDGET_SECONDS
    return {"count": len(rows), "photos": [
        {"id": r["id"], "caption": r["caption"], "thumb": _thumb_url(r, deadline), "date": _date_label(r),
         "tender": bool(r["tender"]), "removed_at": r["removed_at"],
         "live": r["id"] in live}  # its chosen clip waits with it, and comes back with it
        for r in rows]}


class PurgeRequest(BaseModel):
    photo_ids: list[str]
    confirm_count: int  # must equal the number of photos that will be lost


@app.post("/api/originals/purge")
def purge_originals(req: PurgeRequest):
    ids = sorted(set(req.photo_ids))
    if not ids:
        raise HTTPException(400, "No photos were chosen, so nothing was deleted.")
    doomed, legacy, thumbs, clips = [], [], [], []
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
                clips += conn.execute("SELECT id, filename FROM clips WHERE photo_id=?", (r["id"],)).fetchall()
                conn.execute("DELETE FROM clips WHERE photo_id=?", (r["id"],))
                conn.execute("DELETE FROM faces WHERE photo_id=?", (r["id"],))
                conn.execute("DELETE FROM photos WHERE id=?", (r["id"],))
            for r in rows:
                if r["original"] and r["original"] not in doomed and not conn.execute(
                        "SELECT 1 FROM photos WHERE original=?", (r["original"],)).fetchone():
                    doomed.append(r["original"])
                # a photo from before content addressing also has its first copy in data/photos
                if r["filename"] and not conn.execute(
                        "SELECT 1 FROM photos WHERE filename=?", (r["filename"],)).fetchone():
                    legacy.append(PHOTOS_DIR / Path(r["filename"]).name)
                # the thumbnail is shared by every photo with the same bytes
                thumb = _thumb_path(r["sha256"])
                if thumb is not None and thumb not in thumbs and not conn.execute(
                        "SELECT 1 FROM photos WHERE sha256=?", (r["sha256"],)).fetchone():
                    thumbs.append(thumb)
                    thumbs.append(_view_path(r["sha256"]))  # a HEIC's view copy, if it has one
        # The rows are committed. Only now delete files, so a failure here can leave a
        # stray file behind but never a photo that points at nothing.
        deleted_files, leftover = 0, 0
        for rel in doomed:
            try:
                originals.delete_original(rel)
                deleted_files += 1
            except OSError:
                leftover += 1
        clip_files = [f for c in clips for f in _clip_files(c["id"], c["filename"])]
        for f in legacy + thumbs + clip_files:
            try:
                f.unlink(missing_ok=True)
            except OSError:
                leftover += 1
        _thumb_failed.difference_update(r["sha256"] for r in rows if r["sha256"])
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


# ------------------------------------------------------------------ albums
# Hand-made collections, one per photo (backend/albums.py holds the rules). Removing an
# album never removes a photo; its prints go back to being loose in the shoebox.


class AlbumName(BaseModel):
    name: str


class AlbumChoice(BaseModel):
    album_id: str | None = None  # None = loose in the shoebox


def _album_call(fn, *args):
    with db() as conn:
        try:
            return fn(conn, *args)
        except albums.AlbumError as e:
            raise HTTPException(e.status, e.message) from e


@app.get("/api/albums")
def list_albums():
    with db() as conn:
        rows = albums.listing(conn)
    return [{"id": a["id"], "name": a["name"], "count": a["count"],
             "cover_url": _thumb_url(a["cover"]) if a["cover"] else None} for a in rows]


@app.post("/api/albums")
def create_album(req: AlbumName):
    return _album_call(albums.create, req.name)


@app.patch("/api/albums/{album_id}")
def rename_album(album_id: str, req: AlbumName):
    return _album_call(albums.rename, album_id, req.name)


@app.delete("/api/albums/{album_id}")
def delete_album(album_id: str):
    return {"ok": True, "photos_loosened": _album_call(albums.remove, album_id)}


class AlbumMove(BaseModel):
    photo_ids: list[str] = Field(max_length=5000)
    album_id: str | None = None  # None = loose in the shoebox


@app.put("/api/photos/album")
def set_photos_album(req: AlbumMove):
    return {"ok": True, "moved": _album_call(albums.assign_many, req.photo_ids, req.album_id), "album_id": req.album_id}


# ------------------------------------------------------------- a film of an album

def _film_plan(album_id: str, tender: bool) -> dict:
    """What a film of this album would hold: its kept clips, oldest photo first."""
    with db() as conn:
        try:
            album = albums.get(conn, album_id)
        except albums.AlbumError as exc:
            raise HTTPException(exc.status, exc.message) from exc
        rows = conn.execute(
            "SELECT clips.*, photos.tender AS is_tender FROM photos JOIN clips ON clips.photo_id = photos.id"
            " AND clips.kept = 1 AND clips.status = 'done'"
            " WHERE photos.removed_at IS NULL AND photos.album_id = ?"
            f" ORDER BY {ALBUM_ORDERS['taken'].replace('created_at', 'photos.created_at')}, photos.id",
            (album_id,)).fetchall()
    parts, missing = [], 0
    for c in rows:
        path = CLIPS_DIR / Path(c["filename"] or "").name
        try:
            st = path.stat()
        except OSError:
            missing += 1
            continue
        parts.append({"id": c["id"], "path": str(path), "cues": _subtitles(c), "tender": bool(c["is_tender"]),
                      "stamp": (st.st_mtime_ns, st.st_size), "at": c["finished_at"] or c["created_at"]})
    held_back = sum(p["tender"] for p in parts)
    return {"name": album["name"], "parts": [p for p in parts if tender or not p["tender"]],
            "tender": held_back, "missing": missing}


@app.get("/api/albums/{album_id}/film/plan")
def film_plan(album_id: str):
    """How many kept clips a film of this album would have, and how many marked tender wait."""
    plan = _film_plan(album_id, tender=False)
    return {"clips": len(plan["parts"]), "tender": plan["tender"], "missing": plan["missing"]}


@app.get("/api/albums/{album_id}/film")
def album_film(album_id: str, tender: bool = False):
    """Download one film of the album's kept clips (generation/film.py), labelled like any copy.
    Photos marked tender are in it only when asked for."""
    import hashlib
    from backend.generation import export, film

    plan = _film_plan(album_id, tender)
    parts = plan["parts"]
    if len(parts) < 2:
        raise HTTPException(409, "A film needs at least two live prints in the album."
                            + (" The ones marked tender were left out." if plan["tender"] and not tender else ""))
    made_on = time.strftime("%Y-%m-%d", time.localtime(max(p["at"] for p in parts)))

    def digest(plan: dict) -> str:  # everything the film depends on
        return hashlib.sha256(repr((plan["name"], made_on, export.label(made_on), export.MARK_TEXT,
                                    [(p["id"], p["stamp"], p["cues"]) for p in plan["parts"]])).encode()).hexdigest()[:20]

    name = digest(plan)
    target = originals.guard_derivative(EXPORTS_DIR / f"film-{name}.mp4")
    _saved_copy(target, lambda tmp: film.make_film(parts, tmp, title=plan["name"], made_on=made_on),
                still_wanted=lambda: digest(_film_plan(album_id, tender)) == name)
    return FileResponse(target, media_type="video/mp4",
                        headers={"Content-Disposition": export.content_disposition(plan["name"], ".mp4"),
                                 "Cache-Control": "no-store"})


@app.put("/api/photos/{photo_id}/album")
def set_photo_album(photo_id: str, req: AlbumChoice):
    _album_call(albums.assign, photo_id, req.album_id)
    return {"ok": True, "album_id": req.album_id}


# ------------------------------------------------------------- album health

@app.get("/api/health/album")
def album_health(full: bool = False):
    """The report of `python scripts/album_check.py check`, from that same code. Reads
    only. Hashing every original is slow on a big album, so it happens only with ?full=1."""
    from backend import backup_download
    tool = backup_download.load_tool()  # loaded on request: nothing is added to startup
    try:
        return tool.check_album(DATA, deep=full)
    except tool.Unreadable as exc:
        raise HTTPException(503, "The album could not be checked just now.") from exc


@app.get("/api/backup/space")
def backup_space():
    """Is there room to pack a backup? Asked by the page before it starts the download."""
    from backend import backup_download
    return backup_download.space(DATA)


@app.get("/api/backup")
def download_backup(request: Request):
    """The whole album as one zip (BACK UP THE SHOEBOX): album_check's verified copy, made in
    a temporary folder outside the data dir, streamed out and then deleted. Voice
    recordings are left out, because they are never served over HTTP."""
    from fastapi.responses import StreamingResponse
    from backend import backup_download
    # A GET, so the same-origin check for writes doesn't cover it. A backup is heavy work,
    # so another site's page may not start one: only this page, or the address typed in.
    if request.headers.get("sec-fetch-site") in ("cross-site", "same-site"):
        raise HTTPException(403, "This request came from another site, so Reverie ignored it.")
    try:
        folder, summary = backup_download.stage(DATA)
    except backup_download.BackupError as exc:
        raise HTTPException(exc.status, exc.message) from exc
    counts = (summary.get("destination_check") or {}).get("totals") or {}
    return StreamingResponse(
        backup_download.stream_zip(folder), media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{backup_download.download_name()}"',
                 "Cache-Control": "no-store",
                 "X-Memoria-Photos": str(counts.get("photos_in_album", 0)),
                 "X-Memoria-Problems": str(summary["source_check"]["problem_count"])},
    )


# ------------------------------------------------------------- media + UI

app.mount("/media/photos", StaticFiles(directory=PHOTOS_DIR), name="photos")
app.mount("/media/originals", StaticFiles(directory=ORIGINALS_DIR), name="originals")
app.mount("/media/clips", StaticFiles(directory=CLIPS_DIR), name="clips")
app.mount("/media/thumbs", StaticFiles(directory=THUMBS_DIR), name="thumbs")


@app.get("/")
def index():
    html, _csp = _page()  # the middleware adds the policy computed from these same bytes
    return Response(html, media_type="text/html", headers={"Cache-Control": "no-cache"})


@app.get("/tokens.css")
def design_tokens():
    """Reverie design tokens: the one stylesheet index.html depends on."""
    return FileResponse(FRONTEND / "tokens.css", media_type="text/css")


@app.get("/fonts.css")
def font_faces():
    """The @font-face rules for the four typefaces, pointing at /fonts/ below."""
    return FileResponse(FRONTEND / "fonts.css", media_type="text/css")


FONT_NAME = re.compile(r"[a-z0-9][a-z0-9-]*\.woff2")


@app.get("/fonts/{name}")
def font_file(name: str):
    """One font file by exact name: no listing, no sub-folders, nothing but .woff2. The
    names carry the font's version, so a browser may keep them for a year."""
    path = FONTS_DIR / name
    if not FONT_NAME.fullmatch(name) or not path.is_file():
        raise HTTPException(404, "font not found")
    return FileResponse(path, media_type="font/woff2",
                        headers={"Cache-Control": "public, max-age=31536000, immutable"})
