"""API tests for albums: the album routes, the album filter on GET /api/photos, uploading
into an album, and that removing an album or a photo never loses the other.

The app and its database are shared by the whole test session, so every assertion here
is scoped to the albums and photos this file created.
"""
import hashlib
import io
import os
import sqlite3
import uuid

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


def unique_jpeg(size=(64, 48)) -> bytes:
    """A JPEG no other test has uploaded, so the duplicate check never folds two together."""
    from PIL import Image
    buf = io.BytesIO()
    Image.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3)).save(buf, format="JPEG")
    return buf.getvalue()


def new_album(client, name=None) -> dict:
    r = client.post("/api/albums", json={"name": name or f"Album {uuid.uuid4().hex[:8]}"})
    assert r.status_code == 200, r.text
    return r.json()


def add_photo(client, album_id=None, data=None, caption="test") -> dict:
    params = {"caption": caption}
    if album_id:
        params["album_id"] = album_id
    r = client.post("/api/photos", params=params,
                    files={"file": ("p.jpg", data or unique_jpeg(), "image/jpeg")})
    assert r.status_code == 200, r.text
    return r.json()


def ids(client, query="") -> list[str]:
    r = client.get("/api/photos" + query)
    assert r.status_code == 200, r.text
    return [p["id"] for p in r.json()]


def album_row(client, album_id) -> dict:
    [row] = [a for a in client.get("/api/albums").json() if a["id"] == album_id]
    return row


# ------------------------------------------------------------------ routes


def test_create_rename_list_and_errors(client):
    name = f"Summers {uuid.uuid4().hex[:6]}"
    a = new_album(client, f"  {name}  ")
    assert a["name"] == name
    r = client.post("/api/albums", json={"name": name.upper()})
    assert r.status_code == 409 and r.json()["detail"] == f"There's already an album called {name.upper()}."
    assert client.post("/api/albums", json={"name": "   "}).status_code == 400
    assert client.post("/api/albums", json={"name": "x" * 61}).status_code == 400
    assert client.post("/api/albums", json={}).status_code == 422

    row = album_row(client, a["id"])
    assert row == {"id": a["id"], "name": name, "count": 0, "cover_url": None}

    r = client.patch(f"/api/albums/{a['id']}", json={"name": name + " at the lake"})
    assert r.status_code == 200 and r.json()["name"] == name + " at the lake"
    assert album_row(client, a["id"])["name"] == name + " at the lake"
    other = new_album(client)
    assert client.patch(f"/api/albums/{other['id']}", json={"name": name + " AT THE LAKE"}).status_code == 409
    assert client.patch("/api/albums/nosuchalbum", json={"name": "x"}).status_code == 404
    assert client.delete("/api/albums/nosuchalbum").status_code == 404


def test_listing_is_by_name_with_count_and_cover(client):
    tag = uuid.uuid4().hex[:6]
    b = new_album(client, f"zz-{tag} Ballgames")
    a = new_album(client, f"ZZ-{tag} Attic")
    first = add_photo(client, b["id"])
    newest = add_photo(client, b["id"])
    mine = [x for x in client.get("/api/albums").json() if x["id"] in (a["id"], b["id"])]
    assert [x["id"] for x in mine] == [a["id"], b["id"]]
    row = album_row(client, b["id"])
    assert row["count"] == 2
    listed = {p["id"]: p for p in client.get("/api/photos").json()}
    assert row["cover_url"] == listed[newest["id"]]["thumb"] != listed[first["id"]]["thumb"]


def test_assign_filter_and_make_loose(client):
    a = new_album(client)
    inside, loose = add_photo(client), add_photo(client)
    r = client.put(f"/api/photos/{inside['id']}/album", json={"album_id": a["id"]})
    assert r.status_code == 200 and r.json() == {"ok": True, "album_id": a["id"]}

    assert ids(client, f"?album={a['id']}") == [inside["id"]]
    assert loose["id"] in ids(client, "?album=loose") and inside["id"] not in ids(client, "?album=loose")
    assert ids(client, "?album=nosuchalbum") == []
    everyone = client.get("/api/photos").json()
    assert all("album_id" in p for p in everyone)
    assert {p["id"]: p["album_id"] for p in everyone}[inside["id"]] == a["id"]

    assert client.put(f"/api/photos/{inside['id']}/album", json={"album_id": "nosuchalbum"}).status_code == 404
    assert client.put("/api/photos/nosuchphoto/album", json={"album_id": a["id"]}).status_code == 404
    assert client.put(f"/api/photos/{inside['id']}/album", json={"album_id": None}).status_code == 200
    assert ids(client, f"?album={a['id']}") == []
    assert inside["id"] in ids(client, "?album=loose")


def test_the_album_filter_combines_with_date_taken(app_module, client):
    a = new_album(client)
    late, early, undated = (add_photo(client, a["id"]) for _ in range(3))  # added in this order
    stray = add_photo(client)
    with app_module.db() as conn:
        conn.execute("UPDATE photos SET taken_at=? WHERE id=?", (2_000_000_000.0, late["id"]))
        conn.execute("UPDATE photos SET taken_at=? WHERE id=?", (100.0, early["id"]))
        conn.execute("UPDATE photos SET taken_at=? WHERE id=?", (50.0, stray["id"]))
    assert ids(client, f"?album={a['id']}&order=taken") == [early["id"], late["id"], undated["id"]]
    assert ids(client, f"?order=taken&album={a['id']}") == [early["id"], late["id"], undated["id"]]
    # without order=taken, the album's own order: newest added first
    assert ids(client, f"?album={a['id']}") == [undated["id"], early["id"], late["id"]]
    assert client.get(f"/api/photos?album={a['id']}&order=nope").status_code == 400


def test_upload_straight_into_an_album(app_module, client):
    a = new_album(client)
    one = add_photo(client, a["id"])
    assert one["album_id"] == a["id"] and one["duplicate"] is False
    assert ids(client, f"?album={a['id']}") == [one["id"]]

    # an unknown album stores nothing at all, not even the original
    data = unique_jpeg()
    sha = hashlib.sha256(data).hexdigest()
    r = client.post("/api/photos?album_id=nosuchalbum", files={"file": ("p.jpg", data, "image/jpeg")})
    assert r.status_code == 404
    with app_module.db() as conn:
        assert not conn.execute("SELECT 1 FROM photos WHERE sha256=?", (sha,)).fetchone()
    assert not list(app_module.ORIGINALS_DIR.glob(f"{sha[:2]}/{sha}*"))

    # a duplicate stays where it is: it isn't pulled out of its own album
    other = new_album(client)
    data = unique_jpeg()
    first = add_photo(client, other["id"], data=data)
    again = client.post(f"/api/photos?album_id={a['id']}",
                        files={"file": ("p.jpg", data, "image/jpeg")}).json()
    assert again["duplicate"] is True and again["id"] == first["id"] and again["album_id"] == other["id"]
    assert first["id"] not in ids(client, f"?album={a['id']}")


def test_bulk_upload_into_an_album(app_module, client):
    a = new_album(client)
    files = [("files", (f"{i}.jpg", unique_jpeg(), "image/jpeg")) for i in range(2)]
    files.append(("files", ("notes.txt", b"not a photo", "text/plain")))
    r = client.post("/api/photos/bulk", files=files, data={"album_id": a["id"]})
    assert r.status_code == 200, r.text
    out = r.json()
    assert len(out["added"]) == 2 and len(out["skipped"]) == 1
    assert all(x["album_id"] == a["id"] for x in out["added"])
    assert sorted(ids(client, f"?album={a['id']}")) == sorted(x["id"] for x in out["added"])

    # the album can come in the query too
    b = new_album(client)
    r = client.post(f"/api/photos/bulk?album_id={b['id']}",
                    files=[("files", ("p.jpg", unique_jpeg(), "image/jpeg"))])
    assert [x["album_id"] for x in r.json()["added"]] == [b["id"]]

    # an unknown album refuses the whole request before any file is stored
    data = unique_jpeg()
    sha = hashlib.sha256(data).hexdigest()
    r = client.post("/api/photos/bulk", files=[("files", ("p.jpg", data, "image/jpeg"))],
                    data={"album_id": "nosuchalbum"})
    assert r.status_code == 404
    with app_module.db() as conn:
        assert not conn.execute("SELECT 1 FROM photos WHERE sha256=?", (sha,)).fetchone()


def test_removing_an_album_keeps_its_photos_clips_and_originals(app_module, client):
    a = new_album(client)
    one, two = add_photo(client, a["id"]), add_photo(client, a["id"])
    clip_id = uuid.uuid4().hex[:12]
    with app_module.db() as conn:  # a take of the first photo (one that didn't develop: no file)
        conn.execute("INSERT INTO clips (id, photo_id, status, error, created_at)"
                     " VALUES (?,?,'failed','Test take.',0)", (clip_id, one["id"]))
        originals = [r[0] for r in conn.execute(
            "SELECT original FROM photos WHERE id IN (?,?)", (one["id"], two["id"]))]

    r = client.delete(f"/api/albums/{a['id']}")
    assert r.status_code == 200 and r.json() == {"ok": True, "photos_loosened": 2}
    assert a["id"] not in {x["id"] for x in client.get("/api/albums").json()}
    loose = ids(client, "?album=loose")
    assert one["id"] in loose and two["id"] in loose
    with app_module.db() as conn:
        assert conn.execute("SELECT photo_id FROM clips WHERE id=?", (clip_id,)).fetchone()[0] == one["id"]
    assert all((app_module.ORIGINALS_DIR / rel).is_file() for rel in originals)
    assert client.delete(f"/api/albums/{a['id']}").status_code == 404


def test_restored_photo_is_back_in_its_album(client):
    a = new_album(client)
    photo = add_photo(client, a["id"])
    assert client.delete(f"/api/photos/{photo['id']}").status_code == 200
    assert photo["id"] not in ids(client, f"?album={a['id']}")
    assert album_row(client, a["id"])["count"] == 0
    # a set-aside photo can't be moved, so it can't be lost from its album by accident
    assert client.put(f"/api/photos/{photo['id']}/album", json={"album_id": None}).status_code == 404
    assert client.post(f"/api/photos/{photo['id']}/restore").status_code == 200
    assert ids(client, f"?album={a['id']}") == [photo["id"]]
    assert album_row(client, a["id"])["count"] == 1


def test_album_writes_from_another_site_are_refused(client):
    a = new_album(client)
    evil = {"origin": "http://evil.example"}
    assert client.post("/api/albums", json={"name": "From elsewhere"}, headers=evil).status_code == 403
    assert client.patch(f"/api/albums/{a['id']}", json={"name": "x"}, headers=evil).status_code == 403
    assert client.delete(f"/api/albums/{a['id']}", headers=evil).status_code == 403
    photo = add_photo(client)
    assert client.put(f"/api/photos/{photo['id']}/album", json={"album_id": a["id"]},
                      headers=evil).status_code == 403
    assert client.get("/api/albums", headers={"host": "evil.example"}).status_code == 400
    assert album_row(client, a["id"])["count"] == 0
    assert "From elsewhere" not in {x["name"] for x in client.get("/api/albums").json()}


def test_an_old_database_gets_the_albums_table_and_column(app_module, tmp_path, monkeypatch):
    old = tmp_path / "old.db"
    conn = sqlite3.connect(old)
    conn.execute("CREATE TABLE photos (id TEXT PRIMARY KEY, filename TEXT NOT NULL,"
                 " caption TEXT DEFAULT '', created_at REAL NOT NULL)")
    conn.execute("INSERT INTO photos VALUES ('old1', 'a.jpg', '', 1.0)")
    conn.commit()
    conn.close()
    monkeypatch.setattr(app_module, "DB_PATH", old)
    app_module.init_db()
    conn = sqlite3.connect(old)
    assert "album_id" in {r[1] for r in conn.execute("PRAGMA table_info(photos)")}
    assert conn.execute("SELECT album_id FROM photos WHERE id='old1'").fetchone()[0] is None
    assert conn.execute("SELECT COUNT(*) FROM albums").fetchone()[0] == 0
    conn.close()


# --------------------------------------------------------- many photos at once

def move(client, photo_ids, album_id):
    return client.put("/api/photos/album", json={"photo_ids": photo_ids, "album_id": album_id})


def test_many_photos_move_together(client):
    one, two, new = new_album(client), new_album(client), new_album(client)
    a, b, c = add_photo(client, one["id"]), add_photo(client, two["id"]), add_photo(client)
    other = add_photo(client, one["id"])
    r = move(client, [a["id"], b["id"], c["id"], a["id"]], new["id"])    # a repeat counts once
    assert r.status_code == 200 and r.json() == {"ok": True, "moved": 3, "album_id": new["id"]}
    assert set(ids(client, f"?album={new['id']}")) == {a["id"], b["id"], c["id"]}
    assert ids(client, f"?album={one['id']}") == [other["id"]] and ids(client, f"?album={two['id']}") == []
    assert move(client, [a["id"], b["id"]], None).status_code == 200     # and back to being loose
    assert ids(client, f"?album={new['id']}") == [c["id"]]


def test_one_photo_that_is_gone_stops_the_whole_move(client):
    home, new = new_album(client), new_album(client)
    a, b = add_photo(client, home["id"]), add_photo(client, home["id"])
    for gone in ("nope", add_photo(client, home["id"])["id"]):
        client.delete(f"/api/photos/{gone}") if gone != "nope" else None
        r = move(client, [a["id"], gone, b["id"]], new["id"])
        assert r.status_code == 404
        assert r.json()["detail"] == "1 of those photos is not in the shoebox any more, so none of them was moved."
        assert set(ids(client, f"?album={home['id']}")) >= {a["id"], b["id"]} and ids(client, f"?album={new['id']}") == []


def test_a_move_to_nowhere_or_of_nothing_is_refused(client):
    a = add_photo(client)
    assert move(client, [a["id"]], "nope").status_code == 404
    assert move(client, [], None).status_code == 400
    assert client.put("/api/photos/album", json={"album_id": None}).status_code == 422
