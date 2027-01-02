"""Albums: hand-made collections of prints (SPEC.md §4 gives each photo one album_id).

Kept free of FastAPI so the rules can be tested on a bare SQLite connection. Removing an
album never removes a photo: its prints just go back to being loose in the shoebox, and
no clip or original is touched. Unlike occasions, which are read off a print's takes,
an album is something the user made, so it outlives every photo in it.
"""
import time
import uuid

MAX_NAME = 60
LOOSE = "loose"  # the album filter for photos in no album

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
    """Add the albums table and photos.album_id to a database that has neither. No
    foreign key: a photo row is the thing that lasts, and album_check reads the
    database as it is."""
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
    """Delete the album, not its photos. Returns how many photos became loose (set-aside
    photos included, so restoring one never points at an album that is gone)."""
    get(conn, album_id)
    cur = conn.execute("UPDATE photos SET album_id=NULL WHERE album_id=?", (album_id,))
    conn.execute("DELETE FROM albums WHERE id=?", (album_id,))
    return cur.rowcount


def assign(conn, photo_id: str, album_id: str | None) -> None:
    """Put a photo in an album, or make it loose with None. A set-aside photo can't be
    moved: it keeps the album it had, so a restore puts it back there."""
    if not conn.execute("SELECT 1 FROM photos WHERE id=? AND removed_at IS NULL",
                        (photo_id,)).fetchone():
        raise AlbumError(404, "There's no photo with that id in the shoebox.")
    if album_id is not None:
        get(conn, album_id)
    conn.execute("UPDATE photos SET album_id=? WHERE id=?", (album_id, photo_id))


def assign_many(conn, photo_ids, album_id: str | None) -> int:
    """Put these photos in one album (None: loose), all of them or none. Returns how many."""
    ids = list(dict.fromkeys(photo_ids or []))
    if not ids:
        raise AlbumError(400, "Choose at least one photo first.")
    if album_id is not None:
        get(conn, album_id)
    moved = sum(conn.execute("UPDATE photos SET album_id=? WHERE id=? AND removed_at IS NULL",
                             (album_id, photo_id)).rowcount for photo_id in ids)
    if moved != len(ids):  # the caller's transaction is rolled back with this
        gone = len(ids) - moved
        raise AlbumError(404, f"{gone} of those photos {'is' if gone == 1 else 'are'} not in the shoebox any more, "
                              "so none of them was moved.")
    return moved


def filter_sql(album: str | None) -> tuple[str, tuple]:
    """The extra WHERE clause for GET /api/photos?album=: one album's id, or LOOSE."""
    if not album:
        return "", ()
    if album == LOOSE:
        return " AND album_id IS NULL", ()
    return " AND album_id=?", (album,)


def listing(conn) -> list[dict]:
    """Albums by name, with how many prints are in each and the newest one's row."""
    out = []
    for a in conn.execute("SELECT * FROM albums ORDER BY name COLLATE NOCASE, id").fetchall():
        photos = conn.execute(
            "SELECT * FROM photos WHERE album_id=? AND removed_at IS NULL"
            " ORDER BY created_at DESC, id", (a["id"],)).fetchall()
        out.append({"id": a["id"], "name": a["name"], "count": len(photos),
                    "cover": photos[0] if photos else None})
    return out
