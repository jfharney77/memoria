"""Albums: hand-made collections of prints (SPEC.md §4 gives each photo one album_id).

Kept free of FastAPI so the rules can be tested on a bare SQLite connection. Removing an
album never removes a photo: its prints just go back to being loose in the shoebox.
"""
import time
import uuid

MAX_NAME = 60

SCHEMA = """
CREATE TABLE IF NOT EXISTS albums (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS albums_name_nocase ON albums (name COLLATE NOCASE);
"""


class AlbumError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def migrate(conn) -> None:
    conn.executescript(SCHEMA)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(photos)")}
    if "album_id" not in cols:
        conn.execute("ALTER TABLE photos ADD COLUMN album_id TEXT")


def _clean(name) -> str:
    name = " ".join(str(name or "").split())
    if not name:
        raise AlbumError(400, "Give the album a name.")
    if len(name) > MAX_NAME:
        raise AlbumError(400, f"Album names can be up to {MAX_NAME} characters.")
    return name


def _taken(conn, name: str, except_id: str | None = None) -> bool:
    row = conn.execute("SELECT id FROM albums WHERE name = ? COLLATE NOCASE", (name,)).fetchone()
    return bool(row) and row[0] != except_id


def get(conn, album_id: str):
    row = conn.execute("SELECT * FROM albums WHERE id=?", (album_id,)).fetchone()
    if not row:
        raise AlbumError(404, "There's no album with that id.")
    return row


def create(conn, name) -> dict:
    name = _clean(name)
    if _taken(conn, name):
        raise AlbumError(409, f"There's already an album called {name}.")
    album_id = uuid.uuid4().hex[:12]
    conn.execute("INSERT INTO albums (id, name, created_at) VALUES (?,?,?)",
                 (album_id, name, time.time()))
    return {"id": album_id, "name": name}


def rename(conn, album_id: str, name) -> dict:
    get(conn, album_id)
    name = _clean(name)
    if _taken(conn, name, except_id=album_id):
        raise AlbumError(409, f"There's already an album called {name}.")
    conn.execute("UPDATE albums SET name=? WHERE id=?", (name, album_id))
    return {"id": album_id, "name": name}


def remove(conn, album_id: str) -> int:
    """Delete the album, not its photos. Returns how many photos became loose."""
    get(conn, album_id)
    cur = conn.execute("UPDATE photos SET album_id=NULL WHERE album_id=?", (album_id,))
    conn.execute("DELETE FROM albums WHERE id=?", (album_id,))
    return cur.rowcount


def assign(conn, photo_id: str, album_id: str | None) -> None:
    if not conn.execute("SELECT 1 FROM photos WHERE id=?", (photo_id,)).fetchone():
        raise AlbumError(404, "There's no photo with that id.")
    if album_id is not None:
        get(conn, album_id)
    conn.execute("UPDATE photos SET album_id=? WHERE id=?", (album_id, photo_id))


def listing(conn) -> list[dict]:
    """Albums by name, with how many prints are in each and the newest one's row."""
    out = []
    for a in conn.execute("SELECT * FROM albums ORDER BY name COLLATE NOCASE").fetchall():
        photos = conn.execute(
            "SELECT * FROM photos WHERE album_id=? AND removed_at IS NULL ORDER BY created_at DESC",
            (a["id"],)).fetchall()
        out.append({"id": a["id"], "name": a["name"], "count": len(photos),
                    "cover": photos[0] if photos else None})
    return out
