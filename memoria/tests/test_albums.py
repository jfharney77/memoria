"""Albums (SPEC.md §4): one album per photo; removing an album never removes a photo."""
import sqlite3

import pytest

from backend import albums
from tests.conftest import make_jpeg


@pytest.fixture()
def conn():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    # the photos table as it was before albums existed
    c.execute("CREATE TABLE photos (id TEXT PRIMARY KEY, filename TEXT, created_at REAL,"
              " removed_at REAL, original TEXT)")
    albums.migrate(c)
    for i, removed in [("p1", None), ("p2", None), ("p3", 5.0)]:
        c.execute("INSERT INTO photos (id, filename, created_at, removed_at, original)"
                  " VALUES (?,?,?,?,?)", (i, f"{i}.jpg", float(i[1]), removed, f"aa/{i}.jpg"))
    yield c
    c.close()


def _err(fn, *args) -> albums.AlbumError:
    with pytest.raises(albums.AlbumError) as e:
        fn(*args)
    return e.value


def test_migration_adds_table_and_column_once(conn):
    albums.migrate(conn)  # idempotent
    assert "album_id" in {r[1] for r in conn.execute("PRAGMA table_info(photos)")}
    assert conn.execute("SELECT COUNT(*) FROM albums").fetchone()[0] == 0


def test_names_are_trimmed_bounded_and_unique_regardless_of_case(conn):
    a = albums.create(conn, "  Summers   at  the lake ")
    assert a["name"] == "Summers at the lake"
    assert _err(albums.create, conn, "   ").status == 400
    assert _err(albums.create, conn, "x" * 61).status == 400
    assert _err(albums.create, conn, "SUMMERS AT THE LAKE").status == 409
    b = albums.create(conn, "Christmases")
    assert _err(albums.rename, conn, b["id"], "summers at the lake").status == 409
    assert albums.rename(conn, a["id"], "summers at the lake")["name"] == "summers at the lake"
    assert _err(albums.rename, conn, "nope", "x").status == 404


def test_listing_counts_visible_prints_and_picks_newest_cover(conn):
    a = albums.create(conn, "Ballgames")
    for pid in ("p1", "p2", "p3"):
        albums.assign(conn, pid, a["id"])
    albums.create(conn, "Attic")
    rows = albums.listing(conn)
    assert [r["name"] for r in rows] == ["Attic", "Ballgames"]
    assert rows[0]["count"] == 0 and rows[0]["cover"] is None
    assert rows[1]["count"] == 2  # p3 is set aside
    assert rows[1]["cover"]["id"] == "p2"


def test_assign_and_make_loose(conn):
    a = albums.create(conn, "Summers")
    albums.assign(conn, "p1", a["id"])
    assert conn.execute("SELECT album_id FROM photos WHERE id='p1'").fetchone()[0] == a["id"]
    albums.assign(conn, "p1", None)
    assert conn.execute("SELECT album_id FROM photos WHERE id='p1'").fetchone()[0] is None
    assert _err(albums.assign, conn, "nope", a["id"]).status == 404
    assert _err(albums.assign, conn, "p1", "nope").status == 404


def test_removing_an_album_keeps_every_photo(conn):
    a = albums.create(conn, "The sixties")
    for pid in ("p1", "p3"):
        albums.assign(conn, pid, a["id"])
    assert albums.remove(conn, a["id"]) == 2
    rows = conn.execute("SELECT id, album_id, original FROM photos ORDER BY id").fetchall()
    assert [(r["id"], r["album_id"]) for r in rows] == [("p1", None), ("p2", None), ("p3", None)]
    assert all(r["original"] for r in rows)
    assert _err(albums.remove, conn, a["id"]).status == 404


# ----------------------------------------------------------------- API


def _json(client, method, path, **kw):
    r = client.request(method, path, **kw)
    return r.status_code, r.json()


def test_album_api_round_trip(app_module, client, upload):
    st, a = _json(client, "POST", "/api/albums", json={"name": "Summers"})
    assert st == 200, a
    assert _json(client, "POST", "/api/albums", json={"name": "summers"})[0] == 409
    assert _json(client, "POST", "/api/albums", json={"name": ""})[0] == 400

    inside = upload(color=(1, 90, 200), caption="lake")
    assert _json(client, "PUT", f"/api/photos/{inside['id']}/album", json={"album_id": a["id"]})[0] == 200
    loose = upload(color=(200, 90, 1), caption="kitchen")
    direct = client.post(f"/api/photos?caption=dock&album_id={a['id']}",
                         files={"file": ("p.jpg", make_jpeg((3, 4, 5)), "image/jpeg")}).json()
    assert direct["album_id"] == a["id"]

    ids = {p["id"] for p in client.get(f"/api/photos?album={a['id']}").json()}
    assert ids == {inside["id"], direct["id"]}
    loose_ids = {p["id"] for p in client.get("/api/photos?album=loose").json()}
    assert loose["id"] in loose_ids and inside["id"] not in loose_ids
    assert all("album_id" in p for p in client.get("/api/photos").json())

    [listed] = [x for x in client.get("/api/albums").json() if x["id"] == a["id"]]
    assert listed["count"] == 2 and listed["cover_url"].startswith("/media/originals/")

    assert _json(client, "PATCH", f"/api/albums/{a['id']}", json={"name": "Summers at the lake"})[1]["name"] \
        == "Summers at the lake"
    assert _json(client, "PUT", f"/api/photos/{inside['id']}/album", json={"album_id": "nope"})[0] == 404
    assert client.post("/api/photos?album_id=nope",
                       files={"file": ("p.jpg", b"x", "image/jpeg")}).status_code == 404

    st, out = _json(client, "DELETE", f"/api/albums/{a['id']}")
    assert st == 200 and out["photos_loosened"] == 2
    remaining = {p["id"] for p in client.get("/api/photos").json()}
    assert {inside["id"], direct["id"], loose["id"]} <= remaining
    assert client.delete(f"/api/albums/{a['id']}").status_code == 404


def test_restored_photo_is_back_in_its_album(app_module, client, upload):
    a = client.post("/api/albums", json={"name": "Christmases"}).json()
    photo = upload(color=(9, 9, 99))
    client.put(f"/api/photos/{photo['id']}/album", json={"album_id": a["id"]})
    assert client.delete(f"/api/photos/{photo['id']}").status_code == 200
    assert photo["id"] not in {p["id"] for p in client.get(f"/api/photos?album={a['id']}").json()}
    assert client.post(f"/api/photos/{photo['id']}/restore").status_code == 200
    assert photo["id"] in {p["id"] for p in client.get(f"/api/photos?album={a['id']}").json()}
