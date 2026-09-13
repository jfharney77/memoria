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
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("MEMORIA_DATA") or ROOT / "data")
PHOTOS_DIR = DATA / "photos"
CLIPS_DIR = DATA / "clips"
DB_PATH = DATA / "memoria.db"
for d in (PHOTOS_DIR, CLIPS_DIR):
    d.mkdir(parents=True, exist_ok=True)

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
        if "tender" not in cols("photos"):
            conn.execute("ALTER TABLE photos ADD COLUMN tender INTEGER DEFAULT 0")
        clip_cols = cols("clips")
        for col, ddl in [("era", "TEXT"), ("occasion", "TEXT"), ("scene", "TEXT"),
                         ("directions", "TEXT"), ("batch_id", "TEXT"),
                         ("kept", "INTEGER DEFAULT 0"),
                         # job tracking: explicit states, progress, timing, VRAM
                         ("progress", "REAL"), ("started_at", "REAL"), ("finished_at", "REAL"),
                         ("error_detail", "TEXT"), ("peak_vram_gb", "REAL"),
                         ("settings", "TEXT")]:
            if col not in clip_cols:
                conn.execute(f"ALTER TABLE clips ADD COLUMN {col} {ddl}")
        conn.execute("UPDATE clips SET status='failed' WHERE status='error'")


init_db()

# Job states, in order. A take is one job.
ACTIVE = ("loading_model", "generating", "encoding")
PENDING = ("queued",) + ACTIVE
# Seconds per take before any take has finished on this machine (the UI's honest ETAs).
DEFAULT_TAKE_SECONDS = {"local": 240.0, "fal": 60.0}

# Jobs left queued or in progress by a previous process died with it — requeue the
# queued ones after the worker starts; mark the interrupted ones as failed.
with db() as _conn:
    from backend.generation.errors import INTERRUPTED as _INTERRUPTED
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
    """Make one take. Every failure ends as status='failed' with a plain-language error."""
    import json
    from backend.generation import errors
    from backend.generation import video as video_gen

    with db() as conn:
        row = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
    if not row or row["status"] != "queued":
        return
    backend = row["backend"] or os.getenv("VIDEO_BACKEND", "local")
    settings = json.loads(row["settings"]) if row["settings"] else None

    def set_stage(stage, progress=None):
        with db() as conn:
            conn.execute("UPDATE clips SET status=?, progress=? WHERE id=?",
                         (stage, progress, clip_id))

    with db() as conn:
        conn.execute("UPDATE clips SET status='generating', progress=NULL, started_at=? WHERE id=?",
                     (time.time(), clip_id))
    report = {}
    try:
        photo_path = PHOTOS_DIR / _photo_filename(row["photo_id"])
        if not photo_path.exists():
            raise FileNotFoundError(f"photo file missing: {photo_path.name}")
        out_path = CLIPS_DIR / f"{clip_id}.mp4"
        video_gen.generate(
            image_path=str(photo_path),
            prompt=row["prompt"] or "",
            out_path=str(out_path),
            backend=backend,
            settings=settings,
            on_stage=set_stage,
            report=report,
        )
        if row["era"]:
            from backend.generation import style
            set_stage("encoding")
            style.apply_era(str(out_path), row["era"])
        with db() as conn:
            conn.execute(
                "UPDATE clips SET status='done', filename=?, error=NULL, error_detail=NULL,"
                " progress=1, finished_at=?, peak_vram_gb=? WHERE id=?",
                (out_path.name, time.time(), report.get("peak_vram_gb"), clip_id),
            )
    except Exception as exc:  # every failure becomes a sentence the UI can show
        with db() as conn:
            conn.execute(
                "UPDATE clips SET status='failed', error=?, error_detail=?, finished_at=?,"
                " peak_vram_gb=? WHERE id=?",
                (errors.friendly(exc, settings or {"backend": backend}),
                 f"{type(exc).__name__}: {exc}"[:2000], time.time(),
                 report.get("peak_vram_gb"), clip_id),
            )


def worker_loop():
    while True:
        clip_id = job_queue.get()
        try:
            run_job(clip_id)
        except Exception:  # never let one bad job kill the only worker
            pass


def _photo_filename(photo_id: str) -> str:
    with db() as conn:
        row = conn.execute("SELECT filename FROM photos WHERE id=?", (photo_id,)).fetchone()
    if not row:
        raise RuntimeError(f"photo {photo_id} not found")
    return row["filename"]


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
        with Image.open(PHOTOS_DIR / _photo_filename(photo_id)) as im:
            return im.size
    except Exception:
        return None


def _batch_settings(photo_id: str | None, backend: str | None, size: str, seconds: int) -> dict:
    from backend.generation import video
    backend = backend or os.getenv("VIDEO_BACKEND", "local")
    return video.resolve_settings(_image_size(photo_id) if photo_id else None, backend,
                                  size=size if size in video.SIZES else "standard",
                                  seconds=seconds if seconds in video.FRAMES_FOR_SECONDS else 5)


def _clip_json(c, conn=None) -> dict:
    import json
    return {
        "id": c["id"],
        "status": c["status"],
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
    }


@app.get("/api/photos")
def list_photos():
    with db() as conn:
        photos = conn.execute(
            "SELECT * FROM photos ORDER BY created_at DESC"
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
                    "url": f"/media/photos/{p['filename']}",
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


@app.post("/api/photos")
async def upload_photo(file: UploadFile = File(...), caption: str = ""):
    ext = Path(file.filename or "photo.jpg").suffix.lower() or ".jpg"
    if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise HTTPException(400, "That file isn't a photo Reverie can use. Choose a JPG, PNG or WebP.")
    photo_id = uuid.uuid4().hex[:12]
    fname = f"{photo_id}{ext}"
    (PHOTOS_DIR / fname).write_bytes(await file.read())
    with db() as conn:
        conn.execute(
            "INSERT INTO photos (id, filename, caption, created_at) VALUES (?,?,?,?)",
            (photo_id, fname, caption, time.time()),
        )
    return {"id": photo_id, "url": f"/media/photos/{fname}"}


@app.post("/api/photos/{photo_id}/animate")
def animate(photo_id: str, req: AnimateRequest):
    from backend.generation import prompts
    import json

    with db() as conn:
        if not conn.execute("SELECT 1 FROM photos WHERE id=?", (photo_id,)).fetchone():
            raise HTTPException(404, "photo not found")

    backend = req.backend or {"sketch": "local", "restore": "fal"}.get(req.engine or "", None)
    directions = [d.model_dump() for d in req.directions]
    prompt = prompts.compile(req.scene, directions, req.occasion, req.era) or req.prompt
    takes = max(1, min(3, req.takes))
    settings = _batch_settings(photo_id, backend, req.size, req.seconds)

    batch_id = uuid.uuid4().hex[:12]
    clip_ids = []
    with db() as conn:
        for _ in range(takes):
            clip_id = uuid.uuid4().hex[:12]
            conn.execute(
                "INSERT INTO clips (id, photo_id, prompt, backend, status, created_at,"
                " era, occasion, scene, directions, batch_id, settings)"
                " VALUES (?,?,?,?, 'queued', ?,?,?,?,?,?,?)",
                (clip_id, photo_id, prompt, backend, time.time(),
                 req.era, req.occasion, req.scene, json.dumps(directions), batch_id,
                 json.dumps(settings)),
            )
            clip_ids.append(clip_id)
    for cid in clip_ids:
        job_queue.put(cid)
    return {"batch_id": batch_id, "clip_ids": clip_ids, "clip_id": clip_ids[0], "status": "queued"}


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
        scene = describe.suggest_scene(str(PHOTOS_DIR / p["filename"]), req.occasion, req.era)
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
    if row["filename"]:
        (CLIPS_DIR / row["filename"]).unlink(missing_ok=True)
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
    img = cv2.imread(str(PHOTOS_DIR / p["filename"]))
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
        "progress": row["progress"],
        "eta_seconds": eta,
        "error": row["error"],
        "url": f"/media/clips/{row['filename']}" if row["filename"] else None,
    }


@app.delete("/api/photos/{photo_id}")
def delete_photo(photo_id: str):
    with db() as conn:
        row = conn.execute("SELECT filename FROM photos WHERE id=?", (photo_id,)).fetchone()
        if not row:
            raise HTTPException(404, "photo not found")
        for c in conn.execute("SELECT filename FROM clips WHERE photo_id=?", (photo_id,)):
            if c["filename"]:
                (CLIPS_DIR / c["filename"]).unlink(missing_ok=True)
        conn.execute("DELETE FROM clips WHERE photo_id=?", (photo_id,))
        conn.execute("DELETE FROM faces WHERE photo_id=?", (photo_id,))
        conn.execute("DELETE FROM photos WHERE id=?", (photo_id,))
    (PHOTOS_DIR / row["filename"]).unlink(missing_ok=True)
    return {"ok": True}


# ------------------------------------------------------------- media + UI

app.mount("/media/photos", StaticFiles(directory=PHOTOS_DIR), name="photos")
app.mount("/media/clips", StaticFiles(directory=CLIPS_DIR), name="clips")


@app.get("/")
def index():
    return FileResponse(ROOT / "frontend" / "index.html")
