"""API tests for the photo routes: upload, the album listing, the two-step removal
edge cases that test_originals.py leaves out, face boxes and scene suggestions.

The app and its database are shared by the whole test session, so every assertion
here is scoped to the photos this file created.
"""
import io
import os
import re
import sys
import uuid
from pathlib import Path

import pytest

from tests.conftest import make_jpeg


# ----------------------------------------------------------------- helpers

def unique_jpeg(size=(64, 48)) -> bytes:
    """A JPEG no other test has uploaded, so its original is not shared by accident."""
    from PIL import Image
    buf = io.BytesIO()
    Image.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3)).save(buf, format="JPEG")
    return buf.getvalue()


def unique_image(fmt="JPEG", size=(64, 48)) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3)).save(buf, format=fmt)
    return buf.getvalue()


def post_photo(client, data=None, name="p.jpg", caption=None, again=False):
    params = {} if caption is None else {"caption": caption}
    if again:
        params["again"] = "1"
    return client.post("/api/photos", params=params,
                       files={"file": (name, unique_jpeg() if data is None else data, "image/jpeg")})


def new_photo(client, data=None, name="p.jpg", caption=None, again=False) -> dict:
    r = post_photo(client, data, name, caption, again)
    assert r.status_code == 200, r.text
    return r.json()


def photo_row(app_module, photo_id):
    with app_module.db() as conn:
        return conn.execute("SELECT * FROM photos WHERE id=?", (photo_id,)).fetchone()


def clip_rows(app_module, photo_id):
    with app_module.db() as conn:
        return conn.execute("SELECT * FROM clips WHERE photo_id=? ORDER BY created_at",
                            (photo_id,)).fetchall()


def set_status(app_module, clip_id, status):
    with app_module.db() as conn:
        conn.execute("UPDATE clips SET status=? WHERE id=?", (status, clip_id))


def listed(client, photo_id):
    return next((p for p in client.get("/api/photos").json() if p["id"] == photo_id), None)


def original_path(app_module, photo_id) -> Path:
    return app_module.originals.path(photo_row(app_module, photo_id)["original"])


def animate(client, photo_id, **body) -> dict:
    body.setdefault("engine", "sketch")
    r = client.post(f"/api/photos/{photo_id}/animate", json=body)
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture(autouse=True)
def _finished_takes_look_like_real_ones(app_module):
    """Faked takes finish in milliseconds, and the app's ETAs are the mean of recent
    take times. Give the takes made here a real-looking duration afterwards so tests
    that run later still see ETAs in whole seconds."""
    import time
    start = time.time()
    yield
    with app_module.db() as conn:
        conn.execute("UPDATE clips SET started_at = finished_at - 240 WHERE status='done'"
                     " AND created_at >= ? AND finished_at - started_at < 1", (start,))


@pytest.fixture()
def fake_video(monkeypatch):
    """Replace the generator with one that writes a small file."""
    from backend.generation import video

    def fake(image_path, prompt, out_path, backend="local", **_):
        Path(out_path).write_bytes(b"fake mp4")
        return out_path

    monkeypatch.setattr(video, "generate", fake)


def purge(client, ids, confirm_count):
    return client.post("/api/originals/purge", json={"photo_ids": ids, "confirm_count": confirm_count})


# ------------------------------------------------------- POST /api/photos

@pytest.mark.parametrize("name,stored_ext", [
    ("a.jpg", ".jpg"), ("a.jpeg", ".jpeg"), ("a.png", ".png"), ("a.webp", ".webp"),
    ("SHOUTY.JPG", ".jpg"), ("Mixed.PnG", ".png"),
    ("two.dots.jpeg", ".jpeg"),
    ("no_extension", ".jpg"),  # a file with no extension is taken as a JPEG
])
def test_upload_accepts_photo_extensions(app_module, client, name, stored_ext):
    fmt = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}[stored_ext]
    data = unique_image(fmt)
    r = post_photo(client, data, name)
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {"id", "url", "sha256", "duplicate", "album_id"} and body["duplicate"] is False
    assert body["album_id"] is None  # loose in the shoebox
    row = photo_row(app_module, body["id"])
    assert row["original"].endswith(stored_ext)
    assert body["url"] == f"/media/originals/{row['original']}"
    assert row["filename"] == Path(row["original"]).name
    assert row["removed_at"] is None and not row["tender"]
    assert original_path(app_module, body["id"]).read_bytes() == data


@pytest.mark.parametrize("name", [
    "anim.gif", "doc.pdf", "clip.mp4", "photo.bmp", "photo.tiff", "vector.svg",
    "photo.jpg.exe", "notes.txt",
])
def test_upload_rejects_other_extensions_with_a_plain_message(app_module, client, name):
    data = unique_jpeg()
    with app_module.db() as conn:
        before = conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]
    r = post_photo(client, data, name)
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert detail == "That file isn't a photo Reverie can use. Choose a JPG, PNG or WebP."
    # nothing was stored for the rejected file
    import hashlib
    sha = hashlib.sha256(data).hexdigest()
    with app_module.db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0] == before
        assert not conn.execute("SELECT 1 FROM photos WHERE sha256=?", (sha,)).fetchone()
    assert not list(app_module.ORIGINALS_DIR.rglob(f"{sha}*"))


def test_upload_without_a_file_is_a_validation_error(client):
    assert client.post("/api/photos").status_code == 422
    assert client.post("/api/photos?caption=x").status_code == 422
    # a form field with the wrong name is not the file either
    r = client.post("/api/photos", files={"photo": ("p.jpg", unique_jpeg(), "image/jpeg")})
    assert r.status_code == 422


def test_uploaded_original_is_served_back_byte_for_byte(client):
    data = unique_jpeg()
    photo = new_photo(client, data)
    r = client.get(photo["url"])
    assert r.status_code == 200 and r.content == data


def test_upload_ids_are_distinct(client):
    ids = {new_photo(client)["id"] for _ in range(5)}
    assert len(ids) == 5
    assert all(re.fullmatch(r"[0-9a-f]{12}", i) for i in ids)


def test_caption_defaults_to_empty(app_module, client):
    photo = new_photo(client)
    assert photo_row(app_module, photo["id"])["caption"] == ""
    assert listed(client, photo["id"])["caption"] == ""


@pytest.mark.parametrize("caption", [
    "Gran at the lake",
    "Mum & Dad, '74",
    "naïve café — été 1988 ☀",
    "<b>not markup</b>",
    "  padded  ",
    "x" * 300,  # MAX_CAPTION: the longest caption that is accepted
])
def test_caption_is_stored_as_given(app_module, client, caption):
    photo = new_photo(client, caption=caption)
    assert photo_row(app_module, photo["id"])["caption"] == caption
    assert listed(client, photo["id"])["caption"] == caption


def test_the_same_photo_twice_is_not_stored_twice(app_module, client):
    data = unique_jpeg()
    a = new_photo(client, data, "first.jpg", caption="first")
    with app_module.db() as conn:
        before = conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]
    b = new_photo(client, data, "renamed.png", caption="second")
    assert b == {"id": a["id"], "url": a["url"], "sha256": a["sha256"], "duplicate": True,
                 "caption": "first", "album_id": None}
    with app_module.db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0] == before
    assert photo_row(app_module, a["id"])["caption"] == "first"  # the first one is left as it was
    assert len(list(app_module.ORIGINALS_DIR.rglob(f"{a['sha256']}*"))) == 1


def test_a_set_aside_photo_added_again_comes_back_as_a_new_print(app_module, client):
    data = unique_jpeg()
    a = new_photo(client, data)
    client.delete(f"/api/photos/{a['id']}")
    b = new_photo(client, data)
    assert b["duplicate"] is False and b["id"] != a["id"]
    assert listed(client, b["id"]) and not listed(client, a["id"])


def test_identical_bytes_again_on_purpose_make_two_photos_sharing_one_original(app_module, client):
    data = unique_jpeg()
    a = new_photo(client, data, caption="first")
    b = new_photo(client, data, caption="second", again=True)
    assert a["id"] != b["id"]
    assert a["sha256"] == b["sha256"] and a["url"] == b["url"]
    ra, rb = photo_row(app_module, a["id"]), photo_row(app_module, b["id"])
    assert ra["original"] == rb["original"]
    assert (ra["caption"], rb["caption"]) == ("first", "second")
    # one file on disk for that content
    assert len(list(app_module.ORIGINALS_DIR.rglob(f"{a['sha256']}*"))) == 1
    # and both show up in the album as separate prints
    ids = [p["id"] for p in client.get("/api/photos").json()]
    assert a["id"] in ids and b["id"] in ids


def test_same_bytes_under_another_extension_is_a_separate_original(app_module, client):
    data = unique_jpeg()
    a = new_photo(client, data, "p.jpg")
    b = new_photo(client, data, "p.jpeg", again=True)
    assert a["sha256"] == b["sha256"] and a["url"] != b["url"]
    assert original_path(app_module, a["id"]).read_bytes() == original_path(app_module, b["id"]).read_bytes()


@pytest.mark.parametrize("data", [b"", b"this is not an image at all"])
def test_upload_rejects_a_file_that_is_not_an_image(app_module, client, data):
    with app_module.db() as conn:
        before = conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]
    r = post_photo(client, data, "holiday.jpg")
    assert r.status_code == 400
    assert r.json()["detail"] == app_module.NOT_A_PHOTO
    assert "JPG, PNG or WebP" in r.json()["detail"]
    with app_module.db() as conn:  # nothing was stored
        assert conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0] == before


# -------------------------------------------------------- GET /api/photos

def test_album_lists_newest_first(client):
    first, second, third = (new_photo(client, caption=f"order {i}") for i in range(3))
    ids = [p["id"] for p in client.get("/api/photos").json()]
    assert ids.index(third["id"]) < ids.index(second["id"]) < ids.index(first["id"])


def test_album_order_follows_created_at(app_module, client):
    old, new = new_photo(client), new_photo(client)
    with app_module.db() as conn:  # make the first upload the most recent one
        newest = conn.execute("SELECT MAX(created_at) FROM photos").fetchone()[0]
        conn.execute("UPDATE photos SET created_at=? WHERE id=?", (newest + 60, old["id"]))
    try:
        ids = [p["id"] for p in client.get("/api/photos").json()]
        assert ids.index(old["id"]) < ids.index(new["id"])
    finally:
        with app_module.db() as conn:
            conn.execute("UPDATE photos SET created_at=? WHERE id=?", (newest, old["id"]))


def test_photo_without_a_clip_is_just_a_photo(client):
    photo = new_photo(client, caption="plain")
    entry = listed(client, photo["id"])
    assert set(entry) == {"id", "url", "thumb", "width", "height", "caption", "tender", "date",
                          "taken_at", "date_known", "kept_clip", "developing", "occasion", "clip", "view",
                          "album_id", "takes"}
    assert entry["takes"] == 0
    assert entry["view"] == entry["url"]  # a JPEG is shown as itself
    assert entry["url"] == photo["url"]
    assert entry["caption"] == "plain"
    assert entry["kept_clip"] is None and entry["clip"] is None
    assert entry["developing"] is False
    assert entry["occasion"] is None
    assert entry["tender"] is False
    assert client.get(entry["url"]).status_code == 200


def test_album_date_label_is_month_and_year_of_upload(app_module, client):
    import time
    photo = new_photo(client)
    entry = listed(client, photo["id"])
    assert re.fullmatch(r"\S+ '\d\d", entry["date"]), entry["date"]
    created = photo_row(app_module, photo["id"])["created_at"]
    assert entry["date"] == time.strftime("%b '%y", time.localtime(created)).upper()


def test_album_reports_the_tender_flag(app_module, client):
    photo = new_photo(client)
    with app_module.db() as conn:
        conn.execute("UPDATE photos SET tender=1 WHERE id=?", (photo["id"],))
    assert listed(client, photo["id"])["tender"] is True


def test_developing_while_takes_are_pending(app_module, client, fake_video):
    photo = new_photo(client)
    batch = animate(client, photo["id"], takes=2)
    entry = listed(client, photo["id"])
    assert entry["developing"] is True
    assert entry["kept_clip"] is None
    assert entry["clip"]["status"] == "queued" and entry["clip"]["url"] is None
    assert entry["clip"]["id"] in batch["clip_ids"]

    app_module.run_job(batch["clip_ids"][0])
    assert listed(client, photo["id"])["developing"] is True  # one take still queued
    app_module.run_job(batch["clip_ids"][1])
    entry = listed(client, photo["id"])
    assert entry["developing"] is False
    # finished but not kept: the album still shows a plain photo
    assert entry["kept_clip"] is None
    assert entry["clip"]["status"] == "done"


@pytest.mark.parametrize("status", ["loading_model", "generating", "encoding"])
def test_developing_in_every_active_state(app_module, client, status):
    photo = new_photo(client)
    batch = animate(client, photo["id"])
    set_status(app_module, batch["clip_id"], status)
    try:
        assert listed(client, photo["id"])["developing"] is True
    finally:
        set_status(app_module, batch["clip_id"], "failed")
    assert listed(client, photo["id"])["developing"] is False


def test_legacy_clip_is_the_latest_take(app_module, client, fake_video):
    photo = new_photo(client)
    first = animate(client, photo["id"])
    second = animate(client, photo["id"])
    app_module.run_job(first["clip_id"])
    entry = listed(client, photo["id"])
    assert entry["clip"]["id"] == second["clip_id"]
    assert entry["clip"]["status"] == "queued"
    assert entry["clip"]["batch_id"] == second["batch_id"]
    assert entry["developing"] is True


def test_kept_clip_shape_in_album(app_module, client, fake_video):
    photo = new_photo(client)
    batch = animate(client, photo["id"], occasion="Birthday", era="90s camcorder",
                    scene="everyone leans in")
    app_module.run_job(batch["clip_id"])
    assert client.post(f"/api/clips/{batch['clip_id']}/keep").status_code == 200
    kept = listed(client, photo["id"])["kept_clip"]
    assert set(kept) == {"id", "status", "progress", "eta_seconds", "eta_basis", "eta_load_seconds",
                         "stalled", "error", "settings",
                         "url", "prompt", "era", "occasion", "batch_id", "kept", "subtitles", "recipe"}
    assert kept["stalled"] is False
    assert kept["id"] == batch["clip_id"] and kept["kept"] is True
    assert kept["status"] == "done" and kept["error"] is None
    assert kept["url"] == f"/media/clips/{batch['clip_id']}.mp4"
    assert client.get(kept["url"]).content == b"fake mp4"
    assert kept["era"] == "90s camcorder" and kept["occasion"] == "Birthday"
    assert kept["batch_id"] == batch["batch_id"]
    assert kept["eta_seconds"] is None
    assert kept["recipe"]["scene"] == "everyone leans in"


def test_occasion_comes_from_the_kept_clip_else_the_latest(app_module, client, fake_video):
    photo = new_photo(client)
    first = animate(client, photo["id"], occasion="Birthday")
    app_module.run_job(first["clip_id"])
    assert listed(client, photo["id"])["occasion"] == "Birthday"

    second = animate(client, photo["id"], occasion="Ballgame")
    app_module.run_job(second["clip_id"])
    assert listed(client, photo["id"])["occasion"] == "Ballgame"  # nothing kept: the latest

    client.post(f"/api/clips/{first['clip_id']}/keep")
    entry = listed(client, photo["id"])
    assert entry["occasion"] == "Birthday"  # the kept clip wins over a newer take
    assert entry["kept_clip"]["id"] == first["clip_id"]
    assert entry["clip"]["id"] == second["clip_id"]


def test_a_kept_flag_on_an_unfinished_take_is_not_a_kept_clip(app_module, client):
    photo = new_photo(client)
    batch = animate(client, photo["id"])
    with app_module.db() as conn:
        conn.execute("UPDATE clips SET kept=1, status='failed' WHERE id=?", (batch["clip_id"],))
    assert listed(client, photo["id"])["kept_clip"] is None


def test_set_aside_photos_are_hidden_from_the_album(client):
    stays, goes = new_photo(client), new_photo(client)
    assert client.delete(f"/api/photos/{goes['id']}").status_code == 200
    ids = [p["id"] for p in client.get("/api/photos").json()]
    assert goes["id"] not in ids and stays["id"] in ids


def test_legacy_photo_is_listed_with_its_legacy_url(app_module, client):
    pid = "lg" + uuid.uuid4().hex[:10]
    name = f"{pid}.jpg"
    (app_module.PHOTOS_DIR / name).write_bytes(make_jpeg((9, 8, 7)))
    with app_module.db() as conn:
        newest = conn.execute("SELECT MAX(created_at) FROM photos").fetchone()[0] or 0
        conn.execute("INSERT INTO photos (id, filename, caption, created_at) VALUES (?,?,?,?)",
                     (pid, name, "from before", newest + 1))
    try:
        entry = listed(client, pid)
        assert entry["url"] == f"/media/photos/{name}"
        assert entry["caption"] == "from before" and entry["clip"] is None
        assert client.get(entry["url"]).status_code == 200
    finally:
        with app_module.db() as conn:
            conn.execute("DELETE FROM photos WHERE id=?", (pid,))
        (app_module.PHOTOS_DIR / name).unlink()


# ------------------------------------------------- DELETE /api/photos/{id}

def test_delete_unknown_photo_is_404(client):
    r = client.delete("/api/photos/nosuchphoto")
    assert r.status_code == 404 and r.json()["detail"] == "photo not found"


def test_delete_photo_with_no_takes(app_module, client):
    photo = new_photo(client)
    original = original_path(app_module, photo["id"])
    r = client.delete(f"/api/photos/{photo['id']}")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"ok", "derivatives_removed", "original_kept", "clip_kept", "originals_pending",
                         "pending_photo_ids"}
    assert body["clip_kept"] is False
    assert body["ok"] is True and body["derivatives_removed"] == 0 and body["original_kept"] is True
    assert photo["id"] in body["pending_photo_ids"]
    assert body["originals_pending"] == len(body["pending_photo_ids"])
    assert original.exists()
    assert photo_row(app_module, photo["id"])["removed_at"] is not None


@pytest.mark.parametrize("status", ["loading_model", "generating", "encoding"])
def test_delete_photo_is_refused_while_a_take_is_being_made(app_module, client, status):
    photo = new_photo(client)
    batch = animate(client, photo["id"], takes=2)
    set_status(app_module, batch["clip_ids"][0], status)
    try:
        r = client.delete(f"/api/photos/{photo['id']}")
        assert r.status_code == 400
        assert r.json()["detail"] == ("A take of this photo is still being made. "
                                      "Wait for it to finish, then remove the photo.")
        # nothing happened: still in the album, both takes still there
        assert photo_row(app_module, photo["id"])["removed_at"] is None
        assert listed(client, photo["id"]) is not None
        assert len(clip_rows(app_module, photo["id"])) == 2
        pending = client.get("/api/originals/pending").json()
        assert photo["id"] not in [p["id"] for p in pending["photos"]]
    finally:
        set_status(app_module, batch["clip_ids"][0], "failed")
    # once the take has ended the photo can go
    assert client.delete(f"/api/photos/{photo['id']}").status_code == 200


def test_delete_photo_from_inside_a_running_job_is_refused(app_module, client, monkeypatch):
    from backend.generation import video

    photo = new_photo(client)
    responses = []

    def fake(image_path, prompt, out_path, backend="local", **_):
        responses.append(client.delete(f"/api/photos/{photo['id']}"))
        Path(out_path).write_bytes(b"fake mp4")
        return out_path

    monkeypatch.setattr(video, "generate", fake)
    batch = animate(client, photo["id"])
    app_module.run_job(batch["clip_id"])
    assert [r.status_code for r in responses] == [400]
    assert client.get(f"/api/jobs/{batch['clip_id']}").json()["status"] == "done"
    assert listed(client, photo["id"]) is not None
    assert (app_module.CLIPS_DIR / f"{batch['clip_id']}.mp4").exists()


def test_delete_photo_with_queued_takes_drops_them(app_module, client, monkeypatch):
    from backend.generation import video

    photo = new_photo(client)
    batch = animate(client, photo["id"], takes=3)
    r = client.delete(f"/api/photos/{photo['id']}")
    assert r.status_code == 200 and r.json()["derivatives_removed"] == 3
    assert clip_rows(app_module, photo["id"]) == []
    assert client.get(f"/api/batches/{batch['batch_id']}").status_code == 404
    for cid in batch["clip_ids"]:
        assert client.get(f"/api/jobs/{cid}").status_code == 404

    # the worker still holds the ids; running them makes nothing
    called = []
    monkeypatch.setattr(video, "generate", lambda *a, **k: called.append(a))
    for cid in batch["clip_ids"]:
        app_module.run_job(cid)
        assert not (app_module.CLIPS_DIR / f"{cid}.mp4").exists()
    assert called == []
    assert clip_rows(app_module, photo["id"]) == []


def test_delete_photo_removes_every_unkept_take_and_keeps_the_faces(app_module, client, fake_video):
    photo = new_photo(client)
    other = new_photo(client)
    done = animate(client, photo["id"], takes=2)
    for cid in done["clip_ids"]:
        app_module.run_job(cid)
    queued = animate(client, photo["id"])
    untouched = animate(client, other["id"])
    app_module.run_job(untouched["clip_id"])
    with app_module.db() as conn:
        for pid in (photo["id"], other["id"]):
            conn.execute("INSERT INTO faces (photo_id, idx, name, l, t, w, h) VALUES (?,?,?,?,?,?,?)",
                         (pid, 0, "Person 1", 10, 10, 20, 20))
    files = [app_module.CLIPS_DIR / f"{cid}.mp4" for cid in done["clip_ids"]]
    assert all(f.exists() for f in files)

    r = client.delete(f"/api/photos/{photo['id']}").json()
    assert r["derivatives_removed"] == 3
    assert not any(f.exists() for f in files)
    assert clip_rows(app_module, photo["id"]) == []
    assert client.get(f"/api/clips/{queued['clip_id']}").status_code == 404
    with app_module.db() as conn:
        # the faces wait with the photo, with any names they were given
        assert conn.execute("SELECT 1 FROM faces WHERE photo_id=?", (photo["id"],)).fetchone()
    # the other photo's take is untouched
    assert (app_module.CLIPS_DIR / f"{untouched['clip_id']}.mp4").exists()
    assert client.get(f"/api/clips/{untouched['clip_id']}").json()["status"] == "done"
    assert original_path(app_module, photo["id"]).exists()


def test_delete_photo_survives_a_clip_file_that_is_already_gone(app_module, client, fake_video):
    photo = new_photo(client)
    batch = animate(client, photo["id"])
    app_module.run_job(batch["clip_id"])
    (app_module.CLIPS_DIR / f"{batch['clip_id']}.mp4").unlink()
    assert client.delete(f"/api/photos/{photo['id']}").status_code == 200


def test_deleting_a_set_aside_photo_again_never_loses_the_original(app_module, client):
    photo = new_photo(client)
    original = original_path(app_module, photo["id"])
    client.delete(f"/api/photos/{photo['id']}")
    r = client.delete(f"/api/photos/{photo['id']}")
    assert r.status_code == 404 and r.json()["detail"] == "photo not found"
    assert original.exists()
    assert photo_row(app_module, photo["id"])["removed_at"] is not None
    pending = [p["id"] for p in client.get("/api/originals/pending").json()["photos"]]
    assert pending.count(photo["id"]) == 1


def test_delete_photo_commits_the_rows_even_when_a_clip_file_will_not_go(app_module, client, fake_video,
                                                                         monkeypatch):
    photo = new_photo(client)
    batch = animate(client, photo["id"])
    app_module.run_job(batch["clip_id"])
    clip = app_module.CLIPS_DIR / f"{batch['clip_id']}.mp4"
    seen = []
    real_unlink = Path.unlink

    def stuck(self, *a, **k):
        if self.parent == app_module.CLIPS_DIR:
            # by the time any file is touched, the rows are already gone for good
            seen.append((len(clip_rows(app_module, photo["id"])),
                         photo_row(app_module, photo["id"])["removed_at"] is not None))
            raise PermissionError(13, "file is in use")
        return real_unlink(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", stuck)
    r = client.delete(f"/api/photos/{photo['id']}")
    monkeypatch.undo()
    try:
        assert r.status_code == 200 and r.json()["derivatives_removed"] == 1
        assert seen and set(seen) == {(0, True)}
        assert clip_rows(app_module, photo["id"]) == []
        assert listed(client, photo["id"]) is None
    finally:
        clip.unlink(missing_ok=True)


# ------------------------------------------ restore / pending / purge edges

def test_restore_unknown_id_is_404(client):
    r = client.post("/api/photos/nosuchphoto/restore")
    assert r.status_code == 404 and r.json()["detail"] == "no set-aside photo with that id"


def test_restore_a_photo_that_was_never_removed_is_404(app_module, client):
    photo = new_photo(client)
    assert client.post(f"/api/photos/{photo['id']}/restore").status_code == 404
    assert photo_row(app_module, photo["id"])["removed_at"] is None
    assert listed(client, photo["id"]) is not None


def test_restore_twice_is_404_the_second_time(client):
    photo = new_photo(client)
    client.delete(f"/api/photos/{photo['id']}")
    assert client.post(f"/api/photos/{photo['id']}/restore").json() == {"ok": True}
    assert client.post(f"/api/photos/{photo['id']}/restore").status_code == 404


def test_restored_photo_with_nothing_kept_comes_back_as_a_plain_photo(app_module, client, fake_video):
    photo = new_photo(client, caption="back again")
    batch = animate(client, photo["id"])
    app_module.run_job(batch["clip_id"])
    client.delete(f"/api/photos/{photo['id']}")
    client.post(f"/api/photos/{photo['id']}/restore")

    entry = listed(client, photo["id"])
    assert entry["caption"] == "back again" and entry["url"] == photo["url"]
    assert entry["kept_clip"] is None and entry["clip"] is None and entry["developing"] is False
    pending = client.get("/api/originals/pending").json()
    assert photo["id"] not in [p["id"] for p in pending["photos"]]
    # it can no longer be purged, and it can be animated again
    assert purge(client, [photo["id"]], 1).status_code == 400
    assert client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch"}).status_code == 200


def test_pending_lists_set_aside_photos_in_removal_order(client):
    a, b, live = (new_photo(client, caption=c) for c in ("pending a", "pending b", "live"))
    client.delete(f"/api/photos/{b['id']}")
    client.delete(f"/api/photos/{a['id']}")
    body = client.get("/api/originals/pending").json()
    assert set(body) == {"count", "photos"}
    assert body["count"] == len(body["photos"])
    assert all(set(p) == {"id", "caption", "thumb", "date", "tender", "removed_at", "live"} for p in body["photos"])
    ids = [p["id"] for p in body["photos"]]
    assert live["id"] not in ids
    assert ids.index(b["id"]) < ids.index(a["id"])  # the order they were set aside
    captions = {p["id"]: p["caption"] for p in body["photos"]}
    assert captions[a["id"]] == "pending a" and captions[b["id"]] == "pending b"


def test_delete_response_counts_match_the_pending_list(client):
    photo = new_photo(client)
    body = client.delete(f"/api/photos/{photo['id']}").json()
    pending = client.get("/api/originals/pending").json()
    assert body["pending_photo_ids"] == [p["id"] for p in pending["photos"]]
    assert body["originals_pending"] == pending["count"]


def test_purge_with_no_ids_is_refused(client):
    for count in (0, 1):
        r = purge(client, [], count)
        assert r.status_code == 400, r.text
        assert r.json()["detail"] == "No photos were chosen, so nothing was deleted."


def test_purge_requires_both_fields(app_module, client):
    photo = new_photo(client)
    client.delete(f"/api/photos/{photo['id']}")
    assert client.post("/api/originals/purge", json={"photo_ids": [photo["id"]]}).status_code == 422
    assert client.post("/api/originals/purge", json={"confirm_count": 1}).status_code == 422
    assert client.post("/api/originals/purge", json={}).status_code == 422
    assert photo_row(app_module, photo["id"]) is not None
    assert original_path(app_module, photo["id"]).exists()


def test_purge_counts_duplicate_ids_once(app_module, client):
    photo = new_photo(client)
    original = original_path(app_module, photo["id"])
    client.delete(f"/api/photos/{photo['id']}")
    dup = [photo["id"], photo["id"], photo["id"]]

    r = purge(client, dup, 3)  # three ids, but only one photo would be lost
    assert r.status_code == 409 and "1 original photo for good" in r.json()["detail"]
    assert original.exists() and photo_row(app_module, photo["id"]) is not None

    r = purge(client, dup, 1)
    assert r.status_code == 200
    assert r.json() == {"ok": True, "photos_lost": 1, "files_deleted": 1,
                        "files_left_behind": 0}
    assert not original.exists() and photo_row(app_module, photo["id"]) is None


def test_purge_wrong_count_names_the_real_number_and_deletes_nothing(app_module, client):
    a, b = new_photo(client), new_photo(client)
    paths = [original_path(app_module, p["id"]) for p in (a, b)]
    for p in (a, b):
        client.delete(f"/api/photos/{p['id']}")
    for bad in (-1, 0, 1, 3):
        r = purge(client, [a["id"], b["id"]], bad)
        assert r.status_code == 409
        assert "This deletes 2 original photos for good" in r.json()["detail"]
        assert all(p.exists() for p in paths)
        assert photo_row(app_module, a["id"]) and photo_row(app_module, b["id"])
    r = purge(client, [a["id"], b["id"]], 2)
    assert r.status_code == 200 and r.json() == {"ok": True, "photos_lost": 2, "files_deleted": 2,
                        "files_left_behind": 0}
    assert not any(p.exists() for p in paths)
    pending = [p["id"] for p in client.get("/api/originals/pending").json()["photos"]]
    assert a["id"] not in pending and b["id"] not in pending


def test_purge_refuses_the_whole_request_if_any_id_is_not_set_aside(app_module, client):
    gone, live = new_photo(client), new_photo(client)
    client.delete(f"/api/photos/{gone['id']}")
    gone_path, live_path = original_path(app_module, gone["id"]), original_path(app_module, live["id"])

    for ids in ([gone["id"], live["id"]], [gone["id"], "nosuchphoto"], ["nosuchphoto"], [live["id"]]):
        for count in (len(ids), 1):
            r = purge(client, ids, count)
            assert r.status_code == 400, (ids, count, r.text)
            assert r.json()["detail"] == ("Only photos already removed from the shoebox "
                                          "can be deleted for good.")
    assert gone_path.exists() and live_path.exists()
    assert photo_row(app_module, gone["id"])["removed_at"] is not None  # still only set aside
    assert listed(client, live["id"]) is not None


def test_purged_photo_cannot_be_restored_or_purged_again(client):
    photo = new_photo(client)
    client.delete(f"/api/photos/{photo['id']}")
    assert purge(client, [photo["id"]], 1).status_code == 200
    assert client.post(f"/api/photos/{photo['id']}/restore").status_code == 404
    assert purge(client, [photo["id"]], 1).status_code == 400
    assert client.delete(f"/api/photos/{photo['id']}").status_code == 404
    assert client.get(photo["url"]).status_code == 404


def test_shared_original_survives_until_the_last_photo_is_purged(app_module, client):
    data = unique_jpeg()
    a, b = new_photo(client, data), new_photo(client, data, again=True)
    shared = original_path(app_module, a["id"])
    client.delete(f"/api/photos/{a['id']}")
    client.delete(f"/api/photos/{b['id']}")

    r = purge(client, [a["id"]], 1)
    assert r.json() == {"ok": True, "photos_lost": 1, "files_deleted": 0,
                        "files_left_behind": 0}
    assert shared.exists()  # b is only set aside: it can still be restored
    assert shared.stat().st_mode & 0o222 == 0  # and is still read-only

    r = purge(client, [b["id"]], 1)
    assert r.json() == {"ok": True, "photos_lost": 1, "files_deleted": 1,
                        "files_left_behind": 0}
    assert not shared.exists()


def test_shared_original_purged_together_is_one_file(app_module, client):
    data = unique_jpeg()
    a, b = new_photo(client, data), new_photo(client, data, again=True)
    shared = original_path(app_module, a["id"])
    client.delete(f"/api/photos/{a['id']}")
    client.delete(f"/api/photos/{b['id']}")
    r = purge(client, [b["id"], a["id"]], 2)
    assert r.status_code == 200
    assert r.json() == {"ok": True, "photos_lost": 2, "files_deleted": 1,
                        "files_left_behind": 0}
    assert not shared.exists()
    assert photo_row(app_module, a["id"]) is None and photo_row(app_module, b["id"]) is None


def test_shared_original_restored_sibling_keeps_working_after_purge(app_module, client):
    data = unique_jpeg()
    a, b = new_photo(client, data), new_photo(client, data, again=True)
    client.delete(f"/api/photos/{a['id']}")
    client.delete(f"/api/photos/{b['id']}")
    client.post(f"/api/photos/{b['id']}/restore")
    assert purge(client, [a["id"]], 1).json()["files_deleted"] == 0
    r = client.get(listed(client, b["id"])["url"])
    assert r.status_code == 200 and r.content == data


# ------------------------------------------- GET /api/photos/{id}/faces

@pytest.fixture()
def no_insightface(monkeypatch):
    """Make `from insightface.app import FaceAnalysis` fail, installed or not."""
    monkeypatch.setitem(sys.modules, "insightface", None)
    monkeypatch.setitem(sys.modules, "insightface.app", None)


def test_faces_unknown_photo_is_404(client):
    r = client.get("/api/photos/nosuchphoto/faces")
    assert r.status_code == 404 and r.json()["detail"] == "photo not found"


def test_faces_is_empty_without_insightface(app_module, client, no_insightface):
    photo = new_photo(client)
    r = client.get(f"/api/photos/{photo['id']}/faces")
    assert r.status_code == 200 and r.json() == []
    with app_module.db() as conn:  # an empty result is not cached as rows
        assert not conn.execute("SELECT 1 FROM faces WHERE photo_id=?", (photo["id"],)).fetchone()


def test_faces_returns_cached_rows_in_index_order(app_module, client, no_insightface):
    photo, other = new_photo(client), new_photo(client)
    with app_module.db() as conn:
        for row in [(photo["id"], 2, "Person 3", 70.0, 12.5, 10.0, 15.0),
                    (photo["id"], 0, "Gran", 5.0, 10.0, 20.5, 30.25),
                    (photo["id"], 1, None, 40.0, 11.0, 18.0, 28.0),
                    (other["id"], 0, "Someone else", 1.0, 2.0, 3.0, 4.0)]:
            conn.execute("INSERT INTO faces (photo_id, idx, name, l, t, w, h) VALUES (?,?,?,?,?,?,?)", row)
    r = client.get(f"/api/photos/{photo['id']}/faces")
    assert r.status_code == 200
    assert r.json() == [
        {"idx": 0, "name": "Gran", "l": 5.0, "t": 10.0, "w": 20.5, "h": 30.25},
        {"idx": 1, "name": None, "l": 40.0, "t": 11.0, "w": 18.0, "h": 28.0},
        {"idx": 2, "name": "Person 3", "l": 70.0, "t": 12.5, "w": 10.0, "h": 15.0},
    ]
    assert client.get(f"/api/photos/{other['id']}/faces").json() == [
        {"idx": 0, "name": "Someone else", "l": 1.0, "t": 2.0, "w": 3.0, "h": 4.0}]


def test_names_given_to_faces_come_back_with_a_restored_photo_and_go_with_a_purge(app_module, client, no_insightface):
    photo = new_photo(client)
    with app_module.db() as conn:
        conn.execute("INSERT INTO faces (photo_id, idx, name, l, t, w, h) VALUES (?,?,?,?,?,?,?)",
                     (photo["id"], 0, "Gran", 10, 10, 20, 20))
    client.delete(f"/api/photos/{photo['id']}")
    client.post(f"/api/photos/{photo['id']}/restore")
    assert [f["name"] for f in client.get(f"/api/photos/{photo['id']}/faces").json()] == ["Gran"]
    client.delete(f"/api/photos/{photo['id']}")
    purge(client, [photo["id"]], 1)
    with app_module.db() as conn:
        assert not conn.execute("SELECT 1 FROM faces WHERE photo_id=?", (photo["id"],)).fetchone()


def test_faces_for_a_set_aside_photo_is_404(app_module, client, no_insightface):
    photo = new_photo(client)
    with app_module.db() as conn:
        conn.execute("INSERT INTO faces (photo_id, idx, name, l, t, w, h) VALUES (?,?,?,?,?,?,?)",
                     (photo["id"], 0, "Person 1", 10, 10, 20, 20))
        conn.execute("UPDATE photos SET removed_at=1.0 WHERE id=?", (photo["id"],))
    r = client.get(f"/api/photos/{photo['id']}/faces")
    assert r.status_code == 404 and r.json()["detail"] == "photo not found"


@pytest.fixture()
def fake_insightface(app_module, monkeypatch):
    """A stand-in face detector (neither insightface nor OpenCV is needed): `found`
    holds the boxes it reports; `made` and `looked` record how it was used."""
    import types
    state = types.SimpleNamespace(found=[], made=[], looked=[])

    class FaceAnalysis:
        def __init__(self, name=None, providers=None):
            self.made = {"name": name, "providers": providers}
            state.made.append(self.made)

        def prepare(self, ctx_id, det_size=None):
            self.made.update(ctx_id=ctx_id, det_size=det_size)

        def get(self, img):
            state.looked.append(img.path)
            return [types.SimpleNamespace(bbox=b) for b in state.found]

    def imread(path):
        return types.SimpleNamespace(shape=(200, 400, 3), path=path)

    monkeypatch.setitem(sys.modules, "insightface", types.ModuleType("insightface"))
    monkeypatch.setitem(sys.modules, "insightface.app",
                        types.SimpleNamespace(FaceAnalysis=FaceAnalysis))
    monkeypatch.setitem(sys.modules, "cv2", types.SimpleNamespace(imread=imread))
    monkeypatch.setattr(app_module, "_fa_cache", {})
    return state


def test_faces_are_detected_once_then_served_from_the_cache(app_module, client, fake_insightface):
    photo = new_photo(client)
    fake_insightface.found = [(40, 20, 120, 100), (200, 50, 300, 150)]
    expected = [{"idx": 0, "name": "Person 1", "l": 10.0, "t": 10.0, "w": 20.0, "h": 40.0},
                {"idx": 1, "name": "Person 2", "l": 50.0, "t": 25.0, "w": 25.0, "h": 50.0}]
    assert client.get(f"/api/photos/{photo['id']}/faces").json() == expected
    assert fake_insightface.looked == [str(original_path(app_module, photo["id"]))]
    assert client.get(f"/api/photos/{photo['id']}/faces").json() == expected
    assert len(fake_insightface.looked) == 1  # the second answer came from the faces table


def test_a_photo_with_no_faces_is_remembered_and_not_searched_again(app_module, client, fake_insightface):
    photo = new_photo(client)
    assert client.get(f"/api/photos/{photo['id']}/faces").json() == []
    with app_module.db() as conn:
        cached = [tuple(r) for r in conn.execute(
            "SELECT idx, name, l, t, w, h FROM faces WHERE photo_id=?", (photo["id"],))]
    assert cached == [(-1, None, None, None, None, None)]  # the "looked, found nobody" marker
    fake_insightface.found = [(0, 0, 40, 20)]  # even if a detector would now find someone
    assert client.get(f"/api/photos/{photo['id']}/faces").json() == []  # the marker is never returned
    assert len(fake_insightface.looked) == 1


def test_face_detection_runs_on_the_cpu_with_one_shared_detector(app_module, client, fake_insightface):
    a, b = new_photo(client), new_photo(client)
    client.get(f"/api/photos/{a['id']}/faces")
    client.get(f"/api/photos/{b['id']}/faces")
    assert len(fake_insightface.looked) == 2
    # one detector for both photos, kept off the graphics card
    assert fake_insightface.made == [{"name": "buffalo_l", "providers": ["CPUExecutionProvider"],
                                      "ctx_id": -1, "det_size": (640, 640)}]


# ----------------------------------------- POST /api/photos/{id}/suggest

def test_suggest_for_a_set_aside_photo_is_404(app_module, client, monkeypatch):
    from backend.generation import describe
    called = []
    monkeypatch.setattr(describe, "suggest_scene", lambda *a, **k: called.append(a) or "x")
    photo = new_photo(client)
    client.delete(f"/api/photos/{photo['id']}")
    r = client.post(f"/api/photos/{photo['id']}/suggest", json={})
    assert r.status_code == 404 and r.json()["detail"] == "photo not found"
    assert called == []
    client.post(f"/api/photos/{photo['id']}/restore")
    assert client.post(f"/api/photos/{photo['id']}/suggest", json={}).json() == {"scene": "x"}


@pytest.mark.parametrize("reply,scene", [
    ({"response": ""}, ""),
    ({"response": "   \n  \n"}, ""),
    ({"response": '""'}, ""),
    ({"response": None}, ""),
    ({}, ""),
    ({"response": "\n\n  She turns and waves.  \nSecond line"}, "She turns and waves."),
    ({"response": '"The dog trots past."'}, "The dog trots past."),
])
def test_suggest_scene_reads_the_helper_reply(app_module, client, monkeypatch, reply, scene):
    """describe.suggest_scene itself, with Ollama's HTTP reply faked."""
    import json as _json
    from backend.generation import describe
    photo = new_photo(client)
    sent = []

    class Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        sent.append((_json.loads(req.data), timeout))
        return Reply(_json.dumps(reply).encode())

    monkeypatch.setattr(describe.urllib.request, "urlopen", fake_urlopen)
    path = str(original_path(app_module, photo["id"]))
    assert describe.suggest_scene(path, "Birthday", None) == scene
    assert sent[0][0]["keep_alive"] == 0 and sent[0][1] is not None
    # and the route turns an empty suggestion into its plain 503, not a crash
    r = client.post(f"/api/photos/{photo['id']}/suggest", json={})
    if scene:
        assert r.status_code == 200 and r.json() == {"scene": scene}
    else:
        assert r.status_code == 503
        assert r.json()["detail"].startswith("The photo-reading helper had no suggestion this time.")

def test_suggest_unknown_photo_is_404(client, monkeypatch):
    from backend.generation import describe
    called = []
    monkeypatch.setattr(describe, "suggest_scene", lambda *a, **k: called.append(a) or "x")
    r = client.post("/api/photos/nosuchphoto/suggest", json={})
    assert r.status_code == 404 and r.json()["detail"] == "photo not found"
    assert called == []


def test_suggest_returns_the_scene_and_passes_the_photo_and_hints(app_module, client, monkeypatch):
    from backend.generation import describe
    photo = new_photo(client)
    calls = []

    def fake(image_path, occasion=None, era=None):
        calls.append((image_path, occasion, era))
        return "Gran laughs and reaches for her tea"

    monkeypatch.setattr(describe, "suggest_scene", fake)
    r = client.post(f"/api/photos/{photo['id']}/suggest",
                    json={"occasion": "Birthday", "era": "Faded 80s print"})
    assert r.status_code == 200
    assert r.json() == {"scene": "Gran laughs and reaches for her tea"}
    assert calls == [(str(original_path(app_module, photo["id"])), "Birthday", "Faded 80s print")]


def test_suggest_without_hints(client, monkeypatch):
    from backend.generation import describe
    photo = new_photo(client)
    calls = []
    monkeypatch.setattr(describe, "suggest_scene",
                        lambda path, occasion=None, era=None: calls.append((occasion, era)) or "a wave")
    r = client.post(f"/api/photos/{photo['id']}/suggest", json={})
    assert r.status_code == 200 and r.json() == {"scene": "a wave"}
    assert calls == [(None, None)]
    # the body itself is required
    assert client.post(f"/api/photos/{photo['id']}/suggest").status_code == 422


@pytest.mark.parametrize("exc", [
    ConnectionRefusedError("connection refused"),
    TimeoutError("timed out"),
    RuntimeError("model 'qwen2.5vl:3b' not found"),
    ValueError("Expecting value: line 1 column 1 (char 0)"),
])
def test_suggest_helper_failure_is_a_plain_503(client, monkeypatch, exc):
    from backend.generation import describe
    photo = new_photo(client)

    def boom(*a, **k):
        raise exc

    monkeypatch.setattr(describe, "suggest_scene", boom)
    r = client.post(f"/api/photos/{photo['id']}/suggest", json={})
    assert r.status_code == 503
    detail = r.json()["detail"]
    assert detail == ("Couldn't reach the photo-reading helper (Ollama). "
                      "Check that Ollama is running, then try again.")
    assert str(exc) not in detail  # the raw error stays out of the message


@pytest.mark.parametrize("empty", ["", None])
def test_suggest_with_nothing_to_say_is_a_plain_503(client, monkeypatch, empty):
    from backend.generation import describe
    photo = new_photo(client)
    monkeypatch.setattr(describe, "suggest_scene", lambda *a, **k: empty)
    r = client.post(f"/api/photos/{photo['id']}/suggest", json={})
    assert r.status_code == 503
    assert r.json()["detail"] == ("The photo-reading helper had no suggestion this time. "
                                  "Try again, or write the scene yourself.")


def test_suggest_does_not_touch_the_original(app_module, client, monkeypatch):
    from backend.generation import describe
    from backend.originals import sha256_file
    photo = new_photo(client)
    path = original_path(app_module, photo["id"])
    before = (sha256_file(path), path.stat().st_mtime_ns)
    # the real helper up to the network call: it reads and re-encodes the image in memory
    monkeypatch.setattr(describe.urllib.request, "urlopen",
                        lambda *a, **k: (_ for _ in ()).throw(ConnectionRefusedError("no ollama")))
    assert client.post(f"/api/photos/{photo['id']}/suggest", json={}).status_code == 503
    assert (sha256_file(path), path.stat().st_mtime_ns) == before


# ------------------------------------------------- GET /api/photos?order=

def test_album_orders_by_date_taken_oldest_first_with_undated_photos_last(app_module, client):
    a, b, c, d = (new_photo(client) for _ in range(4))
    with app_module.db() as conn:
        added = conn.execute("SELECT MAX(created_at) FROM photos").fetchone()[0] + 10
        for n, (photo, taken) in enumerate(((a, 2_000_000.0), (b, None), (c, 1_000_000.0), (d, None))):
            conn.execute("UPDATE photos SET taken_at=?, created_at=? WHERE id=?",
                         (taken, added + n, photo["id"]))  # added a, b, c, d in that order
    mine = {a["id"], b["id"], c["id"], d["id"]}

    def ids(url):
        return [p["id"] for p in client.get(url).json() if p["id"] in mine]

    assert ids("/api/photos") == [d["id"], c["id"], b["id"], a["id"]]  # newest added first
    assert ids("/api/photos?order=added") == ids("/api/photos")
    assert ids("/api/photos?order=taken") == [c["id"], a["id"], d["id"], b["id"]]


def test_album_order_must_be_one_it_knows(client):
    r = client.get("/api/photos?order=caption; DROP TABLE photos")
    assert r.status_code == 400
    assert r.json()["detail"] == "The album can be ordered by the date added or the date taken."


# ----------------------------------------------- PATCH /api/photos/{id}

def test_a_caption_can_be_changed_after_upload_and_the_original_is_untouched(app_module, client):
    data = unique_jpeg()
    photo = new_photo(client, data, caption="first try")
    path = original_path(app_module, photo["id"])
    r = client.patch(f"/api/photos/{photo['id']}", json={"caption": "  grandma's kitchen, 1974  "})
    assert r.status_code == 200, r.text
    assert r.json() == {"id": photo["id"], "caption": "grandma's kitchen, 1974"}
    assert listed(client, photo["id"])["caption"] == "grandma's kitchen, 1974"
    assert path.read_bytes() == data and path.stat().st_mode & 0o222 == 0
    assert client.patch(f"/api/photos/{photo['id']}", json={"caption": ""}).json()["caption"] == ""
    assert listed(client, photo["id"])["caption"] == ""


def test_a_caption_edit_is_checked_like_an_upload(app_module, client):
    photo = new_photo(client, caption="kept")
    r = client.patch(f"/api/photos/{photo['id']}", json={"caption": "x" * (app_module.MAX_CAPTION + 1)})
    assert r.status_code == 400 and "too long" in r.json()["detail"]
    assert client.patch(f"/api/photos/{photo['id']}", json={}).status_code == 422
    assert client.patch("/api/photos/nope", json={"caption": "a"}).status_code == 404
    client.delete(f"/api/photos/{photo['id']}")  # a set-aside photo can't be edited
    assert client.patch(f"/api/photos/{photo['id']}", json={"caption": "a"}).status_code == 404
    assert photo_row(app_module, photo["id"])["caption"] == "kept"


def test_a_caption_edit_from_another_site_is_refused(app_module, client):
    photo = new_photo(client, caption="kept")
    r = client.patch(f"/api/photos/{photo['id']}", json={"caption": "hijacked"},
                     headers={"Origin": "http://evil.example"})
    assert r.status_code == 403
    assert photo_row(app_module, photo["id"])["caption"] == "kept"


# ------------------------------------------- is it really a photo?

@pytest.mark.parametrize("fmt", ["WEBP", "PNG"])
def test_an_animation_is_not_a_photo(app_module, client, fmt):
    from PIL import Image
    frames = [Image.new("RGB", (64, 48), (i * 60, 10, 10)) for i in range(3)]
    buf = io.BytesIO()
    frames[0].save(buf, format=fmt, save_all=True, append_images=frames[1:])
    r = post_photo(client, buf.getvalue(), f"moving.{fmt.lower()}")
    assert r.status_code == 400
    assert r.json()["detail"] == "That file is an animation, not a photo. Choose a still photo."


@pytest.mark.parametrize("size", [(1, 1), (31, 400), (20000, 2)])
def test_a_picture_too_small_to_be_a_photo_is_refused(app_module, client, size):
    r = post_photo(client, unique_image("PNG", size), "pixel.png")
    assert r.status_code == 400
    assert r.json()["detail"] == app_module.TOO_SMALL and "32 pixels" in app_module.TOO_SMALL


def test_the_smallest_allowed_photo_is_taken(app_module, client):
    assert post_photo(client, unique_image("JPEG", (32, 32))).status_code == 200


@pytest.mark.parametrize("name,fmt,stored_ext", [
    ("holiday.jpg", "PNG", ".png"), ("holiday.png", "JPEG", ".jpg"),
    ("holiday.webp", "JPEG", ".jpg"), ("holiday.jpeg", "WEBP", ".webp"),
])
def test_an_original_is_stored_under_what_it_really_is(app_module, client, name, fmt, stored_ext):
    data = unique_image(fmt)
    photo = new_photo(client, data, name)
    row = photo_row(app_module, photo["id"])
    assert row["original"].endswith(stored_ext) and photo["url"].endswith(stored_ext)
    assert original_path(app_module, photo["id"]).read_bytes() == data  # the bytes as they came


def test_bulk_import_skips_animations_and_tiny_pictures_with_the_same_reasons(app_module, client):
    from PIL import Image
    frames = [Image.new("RGB", (64, 48), (i * 60, 10, 10)) for i in range(2)]
    buf = io.BytesIO()
    frames[0].save(buf, format="WEBP", save_all=True, append_images=frames[1:])
    r = client.post("/api/photos/bulk", files=[
        ("files", ("moving.webp", buf.getvalue(), "image/webp")),
        ("files", ("pixel.png", unique_image("PNG", (1, 1)), "image/png")),
        ("files", ("fine.jpg", unique_image(), "image/jpeg"))])
    body = r.json()
    assert [a["filename"] for a in body["added"]] == ["fine.jpg"]
    assert body["skipped"] == [
        {"filename": "moving.webp", "reason": app_module.NOT_STILL},
        {"filename": "pixel.png", "reason": app_module.TOO_SMALL}]
