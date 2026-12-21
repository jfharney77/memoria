"""Stopping a take: queued ones at once, one being made at its next progress report.

Kept free of FastAPI so the rules can be tested on a bare SQLite connection (the same
pattern as albums.py). The worker and the API meet only in the database: the API sets
`cancel_requested_at`, and every write the worker makes is conditional on it being empty,
so a stop can't be lost between a read and a write, and a stopped take can't end as done.
"""
import time

QUEUED = "queued"
ACTIVE = ("loading_model", "generating", "encoding")
CANCELLED = "cancelled"
FINISHED = ("done", "failed", CANCELLED)


class Cancelled(Exception):
    """Raised inside the worker when the take it is making has been stopped."""


class CancelError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def migrate(conn) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(clips)")}
    if "cancel_requested_at" not in cols:
        conn.execute("ALTER TABLE clips ADD COLUMN cancel_requested_at REAL")


def _q(n: int) -> str:
    return ",".join("?" * n)


def stop(conn, clip_id: str, now: float | None = None) -> str:
    """Stop one take. Returns "cancelled" (it was queued) or "stopping" (it is being made
    and will stop at its next progress report). Raises CancelError otherwise."""
    now = now or time.time()
    row = conn.execute("SELECT status, cancel_requested_at FROM clips WHERE id=?",
                       (clip_id,)).fetchone()
    if not row:
        raise CancelError(404, "That take isn't in the shoebox.")
    if _cancel_queued(conn, "id=?", (clip_id,), now):
        return CANCELLED
    if _request_active(conn, "id=?", (clip_id,), now) or _already_stopping(conn, clip_id):
        return "stopping"
    raise CancelError(409, _finished_message(conn, clip_id))


def stop_batch(conn, batch_id: str, now: float | None = None) -> dict:
    """Stop every take in a batch that hasn't finished."""
    now = now or time.time()
    if not conn.execute("SELECT 1 FROM clips WHERE batch_id=?", (batch_id,)).fetchone():
        raise CancelError(404, "Those takes aren't in the shoebox.")
    cancelled = _cancel_queued(conn, "batch_id=?", (batch_id,), now)
    _request_active(conn, "batch_id=?", (batch_id,), now)
    stopping = conn.execute(
        f"SELECT COUNT(*) FROM clips WHERE batch_id=? AND status IN ({_q(len(ACTIVE))})"
        " AND cancel_requested_at IS NOT NULL", (batch_id, *ACTIVE)).fetchone()[0]
    if not cancelled and not stopping:
        raise CancelError(409, "Every take in this batch has already finished, so there's "
                               "nothing to stop.")
    return {"cancelled": cancelled, "stopping": stopping}


def _cancel_queued(conn, where: str, args: tuple, now: float) -> int:
    cur = conn.execute(
        f"UPDATE clips SET status=?, cancel_requested_at=?, finished_at=?, progress=NULL"
        f" WHERE {where} AND status=?", (CANCELLED, now, now, *args, QUEUED))
    return cur.rowcount


def _request_active(conn, where: str, args: tuple, now: float) -> int:
    cur = conn.execute(
        f"UPDATE clips SET cancel_requested_at=? WHERE {where}"
        f" AND status IN ({_q(len(ACTIVE))}) AND cancel_requested_at IS NULL",
        (now, *args, *ACTIVE))
    return cur.rowcount


def _already_stopping(conn, clip_id: str) -> bool:
    return conn.execute(
        f"SELECT 1 FROM clips WHERE id=? AND status IN ({_q(len(ACTIVE))})"
        " AND cancel_requested_at IS NOT NULL", (clip_id, *ACTIVE)).fetchone() is not None


def _finished_message(conn, clip_id: str) -> str:
    status = conn.execute("SELECT status FROM clips WHERE id=?", (clip_id,)).fetchone()[0]
    return {
        "done": "This take has already developed, so there's nothing to stop. "
                "Discard it if you don't want it.",
        "failed": "This take already stopped because it didn't develop.",
        CANCELLED: "This take was already stopped.",
    }.get(status, "This take can't be stopped right now.")


# --------------------------------------------------------------- the worker's side

def claim(conn, clip_id: str, now: float | None = None) -> bool:
    """Move a queued take to generating, in one statement. False if it was stopped (or
    is no longer queued), and then the worker must leave it alone."""
    cur = conn.execute(
        "UPDATE clips SET status='generating', progress=NULL, started_at=?"
        " WHERE id=? AND status=? AND cancel_requested_at IS NULL",
        (now or time.time(), clip_id, QUEUED))
    return cur.rowcount == 1


def report(conn, clip_id: str, stage: str, progress: float | None) -> None:
    """Record progress, or raise Cancelled if a stop was requested."""
    cur = conn.execute(
        "UPDATE clips SET status=?, progress=? WHERE id=? AND cancel_requested_at IS NULL",
        (stage, progress, clip_id))
    if cur.rowcount != 1:
        raise Cancelled(clip_id)


def finish(conn, clip_id: str, sets: str, args: tuple) -> None:
    """Apply the worker's final 'done' update unless a stop was requested meanwhile."""
    cur = conn.execute(
        f"UPDATE clips SET {sets} WHERE id=? AND cancel_requested_at IS NULL",
        (*args, clip_id))
    if cur.rowcount != 1:
        raise Cancelled(clip_id)


def mark_cancelled(conn, clip_id: str, now: float | None = None) -> None:
    """The worker stopped this take: it ends as cancelled, with no error and no file."""
    conn.execute(
        "UPDATE clips SET status=?, error=NULL, error_detail=NULL, filename=NULL,"
        " progress=NULL, finished_at=? WHERE id=?",
        (CANCELLED, now or time.time(), clip_id))


def settle_after_restart(conn) -> int:
    """At startup, a take that was being made with a stop already requested ends as
    cancelled rather than as interrupted. Run before the interrupted-take sweep."""
    cur = conn.execute(
        f"UPDATE clips SET status=?, progress=NULL, finished_at=COALESCE(finished_at, ?)"
        f" WHERE status IN ('running',{_q(len(ACTIVE))}) AND cancel_requested_at IS NOT NULL",
        (CANCELLED, time.time(), *ACTIVE))
    return cur.rowcount


def requested(conn, clip_id: str) -> bool:
    """Whether a stop has been asked for this take."""
    row = conn.execute("SELECT cancel_requested_at FROM clips WHERE id=?",
                       (clip_id,)).fetchone()
    return bool(row and row[0] is not None)
