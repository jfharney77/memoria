"""Stopping a take: the rules in backend/cancelling.py on a bare SQLite connection."""
import sqlite3

import pytest

from backend import cancelling


@pytest.fixture()
def conn():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    # the clips table as it was before takes could be stopped
    c.execute("CREATE TABLE clips (id TEXT PRIMARY KEY, photo_id TEXT, filename TEXT,"
              " status TEXT, error TEXT, error_detail TEXT, batch_id TEXT, progress REAL,"
              " started_at REAL, finished_at REAL, created_at REAL)")
    cancelling.migrate(c)
    rows = [("q1", "queued", "b1"), ("q2", "queued", "b1"), ("g1", "generating", "b1"),
            ("d1", "done", "b1"), ("f1", "failed", "b2"), ("d2", "done", "b3"),
            ("l1", "loading_model", "b4")]
    for i, (cid, status, batch) in enumerate(rows):
        c.execute("INSERT INTO clips (id, photo_id, status, batch_id, created_at)"
                  " VALUES (?,?,?,?,?)", (cid, "p", status, batch, float(i)))
    yield c
    c.close()


def _row(conn, cid):
    return conn.execute("SELECT * FROM clips WHERE id=?", (cid,)).fetchone()


def _err(fn, *args) -> cancelling.CancelError:
    with pytest.raises(cancelling.CancelError) as e:
        fn(*args)
    return e.value


def test_migration_adds_column_once(conn):
    cancelling.migrate(conn)  # idempotent
    assert "cancel_requested_at" in {r[1] for r in conn.execute("PRAGMA table_info(clips)")}


def test_queued_take_is_cancelled_at_once_and_never_claimed(conn):
    assert cancelling.stop(conn, "q1", now=100.0) == "cancelled"
    r = _row(conn, "q1")
    assert r["status"] == "cancelled" and r["finished_at"] == 100.0 and r["error"] is None
    assert cancelling.claim(conn, "q1") is False
    assert _row(conn, "q1")["status"] == "cancelled"


def test_take_being_made_stops_at_its_next_report(conn):
    cancelling.report(conn, "g1", "generating", 0.4)  # no stop yet: recorded
    assert _row(conn, "g1")["progress"] == 0.4
    assert cancelling.stop(conn, "g1", now=50.0) == "stopping"
    assert _row(conn, "g1")["status"] == "generating"  # still winding down
    assert cancelling.requested(conn, "g1")
    with pytest.raises(cancelling.Cancelled):
        cancelling.report(conn, "g1", "generating", 0.5)
    assert _row(conn, "g1")["progress"] == 0.4  # the late report wasn't recorded
    # asking again while it winds down is fine, and keeps the first request time
    assert cancelling.stop(conn, "g1", now=60.0) == "stopping"
    assert _row(conn, "g1")["cancel_requested_at"] == 50.0


def test_stopped_take_can_never_end_as_done(conn):
    cancelling.stop(conn, "l1")
    with pytest.raises(cancelling.Cancelled):
        cancelling.finish(conn, "l1", "status='done', filename=?", ("x.mp4",))
    assert _row(conn, "l1")["status"] == "loading_model"
    cancelling.mark_cancelled(conn, "l1", now=7.0)
    r = _row(conn, "l1")
    assert r["status"] == "cancelled" and r["filename"] is None and r["finished_at"] == 7.0


def test_finish_applies_when_no_stop_was_asked(conn):
    assert cancelling.claim(conn, "q2", now=3.0) is True
    assert _row(conn, "q2")["status"] == "generating" and _row(conn, "q2")["started_at"] == 3.0
    cancelling.finish(conn, "q2", "status='done', filename=?", ("q2.mp4",))
    assert _row(conn, "q2")["status"] == "done"


def test_claim_only_takes_a_queued_take(conn):
    assert cancelling.claim(conn, "d1") is False
    assert cancelling.claim(conn, "g1") is False
    assert cancelling.claim(conn, "missing") is False


def test_finished_takes_are_409_and_unknown_is_404(conn):
    assert "already developed" in _err(cancelling.stop, conn, "d1").message
    assert _err(cancelling.stop, conn, "d1").status == 409
    assert "didn't develop" in _err(cancelling.stop, conn, "f1").message
    cancelling.stop(conn, "q1")
    assert "already stopped" in _err(cancelling.stop, conn, "q1").message
    assert _err(cancelling.stop, conn, "nope").status == 404


def test_batch_stops_queued_and_running_and_keeps_what_was_made(conn):
    out = cancelling.stop_batch(conn, "b1", now=9.0)
    assert out == {"cancelled": 2, "stopping": 1}
    assert _row(conn, "q1")["status"] == _row(conn, "q2")["status"] == "cancelled"
    assert cancelling.requested(conn, "g1")
    assert _row(conn, "d1")["status"] == "done" and not cancelling.requested(conn, "d1")
    # asking again: the running one is still winding down, so it isn't a 409 yet
    assert cancelling.stop_batch(conn, "b1") == {"cancelled": 0, "stopping": 1}


def test_batch_with_nothing_left_is_409_and_unknown_is_404(conn):
    assert _err(cancelling.stop_batch, conn, "b3").status == 409
    assert _err(cancelling.stop_batch, conn, "b2").status == 409
    assert _err(cancelling.stop_batch, conn, "nope").status == 404


def test_restart_turns_a_take_being_stopped_into_cancelled(conn):
    cancelling.stop(conn, "g1")
    assert cancelling.settle_after_restart(conn) == 1
    assert _row(conn, "g1")["status"] == "cancelled"
    assert _row(conn, "l1")["status"] == "loading_model"  # not asked to stop: left alone
