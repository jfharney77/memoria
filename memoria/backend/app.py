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
DATA = ROOT / "data"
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
                         ("kept", "INTEGER DEFAULT 0")]:
            if col not in clip_cols:
                conn.execute(f"ALTER TABLE clips ADD COLUMN {col} {ddl}")


init_db()

# Jobs left 'queued'/'running' by a previous process died with it — requeue the
# queued ones after the worker starts; mark the interrupted one as an error.
with db() as _conn:
    _conn.execute(
        "UPDATE clips SET status='error', error='interrupted — the server stopped mid-develop'"
        " WHERE status='running'"
    )
    _orphaned = [r["id"] for r in _conn.execute("SELECT id FROM clips WHERE status='queued'")]

# ------------------------------------------------------------- job queue
# One GPU, one job at a time. A daemon thread drains the queue.

job_queue: "queue.Queue[str]" = queue.Queue()


def worker_loop():
    from backend.generation import video as video_gen

    while True:
        clip_id = job_queue.get()
        with db() as conn:
            row = conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()
        if not row:
            continue
        with db() as conn:
            conn.execute("UPDATE clips SET status='running' WHERE id=?", (clip_id,))
        try:
            photo_path = PHOTOS_DIR / _photo_filename(row["photo_id"])
            out_path = CLIPS_DIR / f"{clip_id}.mp4"
            video_gen.generate(
                image_path=str(photo_path),
                prompt=row["prompt"] or "",
                out_path=str(out_path),
                backend=row["backend"] or os.getenv("VIDEO_BACKEND", "local"),
            )
            if row["era"]:
                from backend.generation import style
                style.apply_era(str(out_path), row["era"])
            with db() as conn:
                conn.execute(
                    "UPDATE clips SET status='done', filename=?, error=NULL WHERE id=?",
                    (out_path.name, clip_id),
                )
        except Exception as exc:  # surface errors to the UI
            with db() as conn:
                conn.execute(
                    "UPDATE clips SET status='error', error=? WHERE id=?",
                    (str(exc)[:2000], clip_id),
                )


def _photo_filename(photo_id: str) -> str:
    with db() as conn:
        row = conn.execute("SELECT filename FROM photos WHERE id=?", (photo_id,)).fetchone()
    if not row:
        raise RuntimeError(f"photo {photo_id} not found")
    return row["filename"]


threading.Thread(target=worker_loop, daemon=True).start()
for _cid in _orphaned:
    job_queue.put(_cid)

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


def _clip_json(c) -> dict:
    return {
        "id": c["id"],
        "status": c["status"],
        "error": c["error"],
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
            developing = any(c["status"] in ("queued", "running") for c in clips)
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
        raise HTTPException(400, "unsupported image type")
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

    batch_id = uuid.uuid4().hex[:12]
    clip_ids = []
    with db() as conn:
        for _ in range(takes):
            clip_id = uuid.uuid4().hex[:12]
            conn.execute(
                "INSERT INTO clips (id, photo_id, prompt, backend, status, created_at,"
                " era, occasion, scene, directions, batch_id)"
                " VALUES (?,?,?,?, 'queued', ?,?,?,?,?,?)",
                (clip_id, photo_id, prompt, backend, time.time(),
                 req.era, req.occasion, req.scene, json.dumps(directions), batch_id),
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
    return {"batch_id": batch_id, "takes": [_clip_json(r) for r in rows]}


@app.post("/api/clips/{clip_id}/keep")
def keep_clip(clip_id: str):
    with db() as conn:
        row = conn.execute("SELECT photo_id, status FROM clips WHERE id=?", (clip_id,)).fetchone()
        if not row:
            raise HTTPException(404, "clip not found")
        if row["status"] != "done":
            raise HTTPException(400, "clip is not finished")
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
        raise HTTPException(503, f"the vision model isn't answering: {str(exc)[:160]}")
    if not scene:
        raise HTTPException(503, "the vision model returned nothing")
    return {"scene": scene}


@app.delete("/api/clips/{clip_id}")
def delete_clip(clip_id: str):
    with db() as conn:
        row = conn.execute("SELECT filename, status FROM clips WHERE id=?", (clip_id,)).fetchone()
        if not row:
            raise HTTPException(404, "clip not found")
        if row["status"] == "running":
            raise HTTPException(400, "clip is still developing")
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
    return {
        "id": row["id"],
        "status": row["status"],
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
