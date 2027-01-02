"""This month's Restore takes (spec 2027-01-01_2120): counted when fal.ai has them, whatever
happens to the take afterwards. fal.ai is faked; nothing here can reach the network."""
import sqlite3
import time

import pytest

from backend.generation import video
from tests.test_security import clip_row, fal, restore_take  # noqa: F401


@pytest.fixture(autouse=True)
def _clean(app_module):
    with app_module.db() as conn:
        conn.execute("DELETE FROM cloud_takes")
    yield
    with app_module.db() as conn:
        conn.execute("DELETE FROM cloud_takes")


def month(client):
    return client.get("/api/cloud/month").json()


def test_a_finished_take_counts_and_still_counts_once_discarded(app_module, client, fal, restore_take, tmp_path):  # noqa: F811
    assert month(client) == {"month": time.strftime("%Y-%m"), "sent": 0, "made": 0}
    take = restore_take(tmp_path)
    app_module.run_job(take["clip_id"])
    assert clip_row(app_module, take["clip_id"])["status"] == "done"
    assert (month(client)["sent"], month(client)["made"]) == (1, 1)
    client.delete(f"/api/clips/{take['clip_id']}")
    client.delete(f"/api/photos/{take['photo_id']}")
    assert (month(client)["sent"], month(client)["made"]) == (1, 1)


def test_a_take_that_fails_or_is_stopped_after_sending_counts_as_sent(app_module, client, fal, restore_take,  # noqa: F811
                                                                      tmp_path):
    take = restore_take(tmp_path)
    fal.done_after, fal.tick = None, 1000.0  # never finishes
    app_module.run_job(take["clip_id"])
    assert clip_row(app_module, take["clip_id"])["status"] == "failed"
    assert (month(client)["sent"], month(client)["made"]) == (1, 0)


def test_a_take_that_never_reached_the_cloud_does_not_count(app_module, client, fal, restore_take, tmp_path,  # noqa: F811
                                                            monkeypatch):
    take = restore_take(tmp_path)
    monkeypatch.delenv("FAL_KEY")
    app_module.run_job(take["clip_id"])
    assert clip_row(app_module, take["clip_id"])["status"] == "failed" and month(client)["sent"] == 0


def test_a_local_take_does_not_count(app_module, client, fal, restore_take, tmp_path, monkeypatch):  # noqa: F811
    take = restore_take(tmp_path)
    with app_module.db() as conn:
        conn.execute("UPDATE clips SET backend='local', settings=NULL WHERE id=?", (take["clip_id"],))
    monkeypatch.setattr(video, "_generate_local", lambda image, prompt, out, *a: open(out, "wb").write(b"x"))
    app_module.run_job(take["clip_id"])
    assert clip_row(app_module, take["clip_id"])["status"] == "done" and month(client)["sent"] == 0


def test_only_this_month_is_counted(app_module, client):
    now = time.localtime()
    first = time.mktime((now.tm_year, now.tm_mon, 1, 0, 0, 0, 0, 0, -1))
    with app_module.db() as conn:
        conn.executemany("INSERT INTO cloud_takes VALUES (?,?,?,?)",
                         [("a", "m", first - 1, 1), ("b", "m", first, 1), ("c", "m", time.time(), 0)])
    assert (month(client)["sent"], month(client)["made"]) == (2, 1)


def test_the_first_start_counts_the_restore_takes_still_in_the_album(app_module, tmp_path, monkeypatch):
    path = tmp_path / "memoria.db"
    monkeypatch.setattr(app_module, "DB_PATH", path)
    app_module.init_db()
    conn = sqlite3.connect(path)
    conn.execute("DROP TABLE cloud_takes")
    conn.execute("INSERT INTO photos (id, filename, created_at) VALUES ('p','p.jpg',1)")
    for cid, backend, status, settings in [("one", "fal", "done", '{"model": "wan"}'), ("odd", "fal", "done", "{not json"),
                                           ("failed", "fal", "failed", None), ("here", "local", "done", None)]:
        conn.execute("INSERT INTO clips (id, photo_id, backend, status, settings, created_at, started_at)"
                     " VALUES (?,'p',?,?,?,1,50)", (cid, backend, status, settings))
    conn.commit()
    app_module.init_db()
    rows = conn.execute("SELECT clip_id, model, sent_at, made FROM cloud_takes ORDER BY clip_id").fetchall()
    assert rows == [("odd", None, 50.0, 1), ("one", "wan", 50.0, 1)]
    conn.execute("DELETE FROM clips")  # only the first start looks: nothing is taken back or added
    conn.commit()
    app_module.init_db()
    assert conn.execute("SELECT COUNT(*) FROM cloud_takes").fetchone()[0] == 2
    conn.close()
