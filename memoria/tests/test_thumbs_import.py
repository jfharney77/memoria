"""Thumbnails, taken dates and bulk import.

- Thumbnails: a small upright JPEG per original, named from its hash, with nothing carried
  over from the photo's metadata. Made at upload or the first time the album lists the
  photo; the album still lists a photo whose thumbnail can't be made.
- Taken date: read from EXIF at upload, and once at startup for photos already there.
- Bulk import: several files in one request, each checked like a single upload; one bad
  file never costs the rest, and a photo already in the album is not added twice.
- HEIC: accepted only when pillow_heif can be imported. It is not installed here, so the
  "installed" tests fake the module; see the note above them for what that does and does
  not prove.

The database is shared by the session, so assertions are scoped to the photos each test
creates. The startup tests run the app in a fresh interpreter against their own directory.
"""
import hashlib
import io
import os
import sqlite3
import sys
import time
import types
import uuid
from datetime import datetime
from pathlib import Path

import pytest
from PIL import Image

from backend.originals import OriginalsStore
from tests.test_startup import FIRST_SCHEMA, columns, dump, file_state, rows, start_app

OTHER_SITE = "This request came from another site, so Reverie ignored it."
NOT_A_PHOTO = "That file isn't a photo Reverie can use. Choose a JPG, PNG or WebP."
NO_HEIC = "Reverie can't open HEIC photos on this computer. Save the photo as a JPG first, then add that."
DAMAGED = "That photo file looks damaged or incomplete. Try another copy of it."
TOO_MANY = "That's more photos than Reverie can take in one go. Add up to {} at a time."


# ----------------------------------------------------------------- helpers

def picture(size=(64, 48), fmt="JPEG", exif=None, mode="RGB", **save) -> bytes:
    """A photo no other test has made: random blocks, so it is unique but compresses."""
    seed = Image.frombytes("RGB", (8, 6), os.urandom(8 * 6 * 3))
    im = seed.resize(size, Image.NEAREST).convert(mode)
    buf = io.BytesIO()
    if exif is not None:
        save["exif"] = exif.tobytes()  # as bytes: an Exif with only sub-tags is "empty" to the PNG writer
    im.save(buf, format=fmt, **save)
    return buf.getvalue()


def exif_with(orientation=None, original=None, digitized=None, plain=None, gps=False) -> Image.Exif:
    exif = Image.Exif()
    if orientation is not None:
        exif[0x0112] = orientation
    if plain is not None:
        exif[0x0132] = plain
    sub = {}
    if original is not None:
        sub[0x9003] = original
    if digitized is not None:
        sub[0x9004] = digitized
    if sub:
        exif._ifds[0x8769] = sub
    if gps:
        exif._ifds[0x8825] = {1: "N", 2: (51.0, 30.0, 0.0), 3: "W", 4: (0.0, 7.0, 0.0)}
    return exif


def local_ts(*parts) -> float:
    return datetime(*parts).timestamp()


def post_one(client, data, name="p.jpg", headers=None, again=False):
    return client.post("/api/photos" + ("?again=1" if again else ""),
                       files={"file": (name, data, "image/jpeg")}, headers=headers or {})


def add(client, data, name="p.jpg", again=False) -> dict:
    r = post_one(client, data, name, again=again)
    assert r.status_code == 200, r.text
    return r.json()


def post_bulk(client, files, caption=None, headers=None):
    """files: [(filename, bytes), ...]"""
    return client.post("/api/photos/bulk",
                       files=[("files", (name, data, "application/octet-stream")) for name, data in files],
                       data={} if caption is None else {"caption": caption}, headers=headers or {})


def listed(client, photo_id):
    r = client.get("/api/photos")
    assert r.status_code == 200, r.text
    return next((p for p in r.json() if p["id"] == photo_id), None)


def row(app_module, photo_id):
    with app_module.db() as conn:
        return conn.execute("SELECT * FROM photos WHERE id=?", (photo_id,)).fetchone()


def photo_count(app_module) -> int:
    with app_module.db() as conn:
        return conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]


def thumb_file(app_module, sha) -> Path:
    return app_module.THUMBS_DIR / sha[:2] / f"{sha}.jpg"


def insert_row(app_module, data: bytes, ext=".jpg", **cols) -> str:
    """A photo as an older version of the app left it: stored, but never looked at."""
    sha, rel = app_module.originals.put(data, ext)
    photo_id = "t_" + uuid.uuid4().hex[:10]
    values = {"id": photo_id, "filename": Path(rel).name, "caption": "by hand",
              "created_at": time.time(), "sha256": sha, "original": rel, **cols}
    with app_module.db() as conn:
        conn.execute(f"INSERT INTO photos ({','.join(values)}) VALUES ({','.join('?' * len(values))})",
                     tuple(values.values()))
    return photo_id


def forget(app_module, *photo_ids):
    """Take a hand-made row back out, so a broken photo doesn't sit in the shared album."""
    with app_module.db() as conn:
        for pid in photo_ids:
            conn.execute("DELETE FROM photos WHERE id=?", (pid,))


def purge(client, *photo_ids):
    for pid in photo_ids:
        assert client.delete(f"/api/photos/{pid}").status_code == 200
    r = client.post("/api/originals/purge", json={"photo_ids": list(photo_ids), "confirm_count": len(photo_ids)})
    assert r.status_code == 200, r.text
    return r.json()


# -------------------------------------------------------------- thumbnails

def test_thumbnail_is_made_at_upload_and_served(app_module, client):
    data = picture((1600, 1200))
    photo = add(client, data)
    path = thumb_file(app_module, photo["sha256"])
    assert path.is_file()  # before the album was ever listed
    entry = listed(client, photo["id"])
    assert entry["thumb"] == f"/media/thumbs/{photo['sha256'][:2]}/{photo['sha256']}.jpg"
    assert entry["url"] == photo["url"] != entry["thumb"]
    assert (entry["width"], entry["height"]) == (1600, 1200)
    r = client.get(entry["thumb"])
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert r.headers["x-content-type-options"] == "nosniff"
    with Image.open(io.BytesIO(r.content)) as im:
        assert im.format == "JPEG" and im.mode == "RGB"
        assert im.size == (640, 480)  # longest side 640, shape kept
    assert len(r.content) < len(data)


def test_thumbnail_of_a_tall_photo_has_its_long_side_at_640(app_module, client):
    photo = add(client, picture((900, 1800)))
    with Image.open(thumb_file(app_module, photo["sha256"])) as im:
        assert im.size == (320, 640)


def test_small_photo_is_not_enlarged(app_module, client):
    photo = add(client, picture((200, 100)))
    with Image.open(thumb_file(app_module, photo["sha256"])) as im:
        assert im.size == (200, 100)


def test_thumbnail_lives_in_the_outputs_tree_not_the_originals_store(app_module, client):
    photo = add(client, picture())
    path = thumb_file(app_module, photo["sha256"])
    assert app_module._thumb_path(photo["sha256"]) == path
    assert not app_module.originals.contains(path)
    assert not [p for p in app_module.ORIGINALS_DIR.rglob("*") if "thumb" in p.name or p.suffix == ".part"]
    assert not list(app_module.THUMBS_DIR.rglob("*.part"))  # nothing half-written left behind


def test_thumbnail_path_is_guarded_like_every_derivative(app_module, monkeypatch):
    sha = "ab" * 32
    monkeypatch.setattr(app_module, "THUMBS_DIR", app_module.ORIGINALS_DIR / "thumbs")
    with pytest.raises(PermissionError):
        app_module._thumb_path(sha)


@pytest.mark.parametrize("bad", [None, "", "../../etc/passwd", "AB" * 32, "ab" * 31, "zz" * 32, 7])
def test_thumbnail_path_refuses_anything_that_is_not_a_hash(app_module, bad):
    assert app_module._thumb_path(bad) is None


def test_exif_rotation_is_applied(app_module, client):
    """Stored on its side (orientation 6: turn clockwise to see it upright)."""
    im = Image.new("RGB", (800, 400), (220, 20, 20))
    im.paste((20, 20, 220), (400, 0, 800, 400))  # red on the left, blue on the right
    im.putpixel((0, 0), tuple(os.urandom(3)))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=95, exif=exif_with(orientation=6))
    photo = add(client, buf.getvalue())
    entry = listed(client, photo["id"])
    assert (entry["width"], entry["height"]) == (400, 800)  # upright size of the original
    with Image.open(thumb_file(app_module, photo["sha256"])) as thumb:
        assert thumb.size == (320, 640)
        top, bottom = thumb.getpixel((160, 100)), thumb.getpixel((160, 540))
    assert top[0] > 150 and top[2] < 100, top        # what was the left edge is now the top
    assert bottom[2] > 150 and bottom[0] < 100, bottom


def test_thumbnail_carries_no_metadata(app_module, client):
    from PIL import ImageCms
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    exif = exif_with(original="2001:07:04 12:00:00", plain="2001:07:04 12:00:00", gps=True)
    exif[0x010F] = "SecretCameraMaker"
    data = picture((900, 600), exif=exif, icc_profile=icc, comment=b"a private note")
    assert b"SecretCameraMaker" in data and b"Exif" in data  # the input really carries them
    photo = add(client, data)
    raw = thumb_file(app_module, photo["sha256"]).read_bytes()
    assert b"Exif" not in raw and b"SecretCameraMaker" not in raw
    assert b"ICC_PROFILE" not in raw and b"a private note" not in raw
    with Image.open(io.BytesIO(raw)) as thumb:
        assert not dict(thumb.getexif())
        assert not {"exif", "icc_profile", "comment"} & set(thumb.info)
    # and the original still has all of it, byte for byte
    assert app_module.originals.path(row(app_module, photo["id"])["original"]).read_bytes() == data


def test_png_with_transparency_gets_a_jpeg_thumbnail(app_module, client):
    photo = add(client, picture((300, 200), fmt="PNG", mode="RGBA"), "a.png")
    with Image.open(thumb_file(app_module, photo["sha256"])) as im:
        assert im.format == "JPEG" and im.mode == "RGB" and im.size == (300, 200)
    assert listed(client, photo["id"])["thumb"].endswith(".jpg")


def test_duplicates_share_one_thumbnail(app_module, client):
    data = picture()
    a = add(client, data)
    path = thumb_file(app_module, a["sha256"])
    before = path.stat()
    b = add(client, data, again=True)  # a second print on purpose
    assert a["id"] != b["id"] and a["sha256"] == b["sha256"]
    assert listed(client, a["id"])["thumb"] == listed(client, b["id"])["thumb"]
    after = path.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)  # not remade
    assert [p.name for p in path.parent.iterdir() if a["sha256"] in p.name] == [path.name]


def test_thumbnail_is_made_lazily_for_a_photo_from_before_thumbnails(app_module, client):
    data = picture((1000, 500))
    photo_id = insert_row(app_module, data)  # as adopt_legacy_photos leaves a row: no thumbnail
    sha = hashlib.sha256(data).hexdigest()
    try:
        assert not thumb_file(app_module, sha).exists()
        entry = listed(client, photo_id)
        assert entry["thumb"] == f"/media/thumbs/{sha[:2]}/{sha}.jpg"
        with Image.open(thumb_file(app_module, sha)) as im:
            assert im.size == (640, 320)
        assert client.get(entry["thumb"]).status_code == 200
        # width/height are read at startup or upload, so a row slipped in meanwhile has none yet
        assert entry["width"] is None and entry["height"] is None
        assert entry["date_known"] is False and entry["taken_at"] is None
    finally:
        forget(app_module, photo_id)


def test_lazy_thumbnail_is_made_once(app_module, client, monkeypatch):
    photo_id = insert_row(app_module, picture())
    calls = []
    real = app_module._write_thumb
    monkeypatch.setattr(app_module, "_write_thumb", lambda *a, **k: calls.append(a[1]) or real(*a, **k))
    try:
        first = listed(client, photo_id)
        second = listed(client, photo_id)
        assert first["thumb"] == second["thumb"] and first["thumb"].startswith("/media/thumbs/")
        assert calls == [row(app_module, photo_id)["sha256"]]
    finally:
        forget(app_module, photo_id)


def test_lazy_thumbnail_is_made_under_the_originals_lock(app_module, client, monkeypatch):
    """So a thumbnail can never be written for a photo that is being purged."""
    photo_id = insert_row(app_module, picture())
    held = []
    real = app_module._write_thumb
    monkeypatch.setattr(app_module, "_write_thumb",
                        lambda *a, **k: held.append(app_module._originals_lock.locked()) or real(*a, **k))
    try:
        listed(client, photo_id)
        assert held == [True] and not app_module._originals_lock.locked()
    finally:
        forget(app_module, photo_id)


def test_photo_whose_file_is_unreadable_still_lists(app_module, client, monkeypatch):
    garbage = b"this was a photo once " + os.urandom(16)
    photo_id = insert_row(app_module, garbage)  # the store holds bytes that are not a picture
    sha = hashlib.sha256(garbage).hexdigest()
    try:
        entry = listed(client, photo_id)
        assert entry is not None
        assert entry["thumb"] == entry["url"] == f"/media/originals/{sha[:2]}/{sha}.jpg"
        assert entry["caption"] == "by hand" and entry["date"]
        assert not thumb_file(app_module, sha).exists()
        assert not list(app_module.THUMBS_DIR.rglob("*.part"))
        # the broken file is not decoded again on every listing
        calls = []
        monkeypatch.setattr(app_module, "_write_thumb", lambda *a, **k: calls.append(a) or False)
        assert listed(client, photo_id)["thumb"] == entry["url"]
        assert calls == []
    finally:
        forget(app_module, photo_id)
        app_module._thumb_failed.discard(sha)


def test_photo_whose_file_is_missing_still_lists(app_module, client):
    """A legacy row that was never adopted: no hash, no original, and the file is gone."""
    photo_id = "t_" + uuid.uuid4().hex[:10]
    with app_module.db() as conn:
        conn.execute("INSERT INTO photos (id, filename, caption, created_at) VALUES (?,?,?,?)",
                     (photo_id, "gone.jpg", "lost", time.time()))
    try:
        entry = listed(client, photo_id)
        assert entry["thumb"] == entry["url"] == "/media/photos/gone.jpg"
        assert entry["width"] is None and entry["height"] is None
    finally:
        forget(app_module, photo_id)


def test_original_deleted_behind_the_apps_back_still_lists(app_module, client):
    data = picture()
    photo_id = insert_row(app_module, data)
    sha = hashlib.sha256(data).hexdigest()
    path = app_module.originals.path(row(app_module, photo_id)["original"])
    os.chmod(path, 0o600)
    path.unlink()  # the test's own temp store; the app never does this
    try:
        entry = listed(client, photo_id)
        assert entry["thumb"] == entry["url"]
    finally:
        forget(app_module, photo_id)
        app_module._thumb_failed.discard(sha)


def test_listing_spends_a_bounded_time_on_thumbnails(app_module, client, monkeypatch):
    """Past the budget a photo shows its original this once, and gets its thumbnail later."""
    photo_id = insert_row(app_module, picture())
    sha = row(app_module, photo_id)["sha256"]
    try:
        monkeypatch.setattr(app_module, "THUMB_BUDGET_SECONDS", -1.0)
        entry = listed(client, photo_id)
        assert entry["thumb"] == entry["url"] and not thumb_file(app_module, sha).exists()
        assert sha not in app_module._thumb_failed  # not given up on
        monkeypatch.setattr(app_module, "THUMB_BUDGET_SECONDS", 2.0)
        assert listed(client, photo_id)["thumb"].startswith("/media/thumbs/")
        assert app_module.THUMB_BUDGET_SECONDS > 0
    finally:
        forget(app_module, photo_id)


def test_a_failed_write_leaves_no_partial_thumbnail_and_the_upload_still_succeeds(app_module, client, monkeypatch):
    data = picture((700, 500))
    sha = hashlib.sha256(data).hexdigest()

    def broken_save(self, fp, format=None, **params):
        fp.write(b"half a thumb")
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(Image.Image, "save", broken_save)
        r = post_bulk(client, [("a.jpg", data)])
    assert r.status_code == 200, r.text
    [added] = r.json()["added"]
    assert added["thumb"] == added["url"]  # falls back to the original
    assert not thumb_file(app_module, sha).exists()
    assert not list(app_module.THUMBS_DIR.rglob("*.part"))
    # the next listing makes it
    assert listed(client, added["id"])["thumb"] == f"/media/thumbs/{sha[:2]}/{sha}.jpg"
    assert thumb_file(app_module, sha).is_file()


def test_setting_a_photo_aside_keeps_its_thumbnail(app_module, client):
    photo = add(client, picture())
    path = thumb_file(app_module, photo["sha256"])
    assert client.delete(f"/api/photos/{photo['id']}").status_code == 200
    assert path.is_file()
    assert client.post(f"/api/photos/{photo['id']}/restore").status_code == 200
    entry = listed(client, photo["id"])
    assert entry["thumb"].startswith("/media/thumbs/") and client.get(entry["thumb"]).status_code == 200


def test_purge_removes_the_thumbnail_only_when_no_other_photo_shares_it(app_module, client):
    data = picture()
    a, b = add(client, data), add(client, data, again=True)
    path = thumb_file(app_module, a["sha256"])
    url = listed(client, a["id"])["thumb"]
    purge(client, a["id"])
    assert path.is_file()  # b still shows it
    assert listed(client, b["id"])["thumb"] == url and client.get(url).status_code == 200
    result = purge(client, b["id"])
    assert result == {"ok": True, "photos_lost": 1, "files_deleted": 1, "files_left_behind": 0}
    assert not path.exists()
    assert client.get(url).status_code == 404
    assert client.get(a["url"]).status_code == 404


def test_purge_keeps_the_thumbnail_while_a_set_aside_photo_shares_it(app_module, client):
    data = picture()
    a, b = add(client, data), add(client, data, again=True)
    path = thumb_file(app_module, a["sha256"])
    assert client.delete(f"/api/photos/{b['id']}").status_code == 200  # b is set aside, not purged
    purge(client, a["id"])
    assert path.is_file()
    assert client.post(f"/api/photos/{b['id']}/restore").status_code == 200
    assert client.get(listed(client, b["id"])["thumb"]).status_code == 200


def test_purging_both_copies_at_once_removes_the_shared_thumbnail(app_module, client):
    data = picture()
    a, b = add(client, data), add(client, data, again=True)
    path = thumb_file(app_module, a["sha256"])
    purge(client, a["id"], b["id"])
    assert not path.exists()


def test_thumbnail_is_never_the_source_for_generation(app_module, client):
    photo = add(client, picture((1600, 1200)))
    source = app_module._photo_path(photo["id"])
    assert app_module.originals.contains(source)
    assert not source.is_relative_to(app_module.THUMBS_DIR.resolve())
    with Image.open(source) as im:
        assert im.size == (1600, 1200)


def test_wrong_host_cannot_read_a_thumbnail(app_module, client):
    photo = add(client, picture())
    url = listed(client, photo["id"])["thumb"]
    assert client.get(url, headers={"Host": "evil.example"}).status_code == 400
    assert client.get(url).status_code == 200


# -------------------------------------------------------------- taken date

@pytest.mark.parametrize("value,expected", [
    ("1998:12:25 09:30:00", (1998, 12, 25, 9, 30, 0)),
    ("1998:12:25 09:30:00\x00", (1998, 12, 25, 9, 30, 0)),    # padded, as some cameras write it
    (b"1998:12:25 09:30:00\x00", (1998, 12, 25, 9, 30, 0)),
    ("  2004:02:29 23:59:59", (2004, 2, 29, 23, 59, 59)),      # a real leap day
    ("1998-12-25T09:30:00", (1998, 12, 25, 9, 30, 0)),         # other separators
    ("1998:12:25 09:30", (1998, 12, 25, 9, 30, 0)),
    ("1998:12:25", (1998, 12, 25, 0, 0, 0)),
    ("1955:06:01 00:00:00", (1955, 6, 1, 0, 0, 0)),            # a scan dated before 1970
])
def test_exif_dates_are_read_as_local_time(app_module, value, expected):
    assert app_module._parse_exif_date(value) == local_ts(*expected)


@pytest.mark.parametrize("value", [
    None, "", "   ", 0, 19981225, 3.5, ("1998:12:25 09:30:00",), b"", b"\xff\xfe\x00",
    "0000:00:00 00:00:00",          # what a camera with no clock writes
    "    :  :     :  :  ",
    "garbage", "yesterday", "25/12/1998", "98:12:25 09:30:00", "19981225",
    "2023:13:01 10:00:00",          # month 13
    "2023:02:30 10:00:00",          # 30 February
    "2023:00:10 10:00:00", "2023:10:00 10:00:00",
    "2023:10:10 24:00:00", "2023:10:10 10:60:00", "2023:10:10 10:00:61",
    "1998:12:255 09:30:00",
    "1700:01:01 00:00:00",          # before photography
    "9999:12:31 23:59:59",          # the future
])
def test_bad_exif_dates_mean_unknown(app_module, value):
    assert app_module._parse_exif_date(value) is None


def test_a_date_later_than_tomorrow_is_not_believed(app_module):
    ahead = datetime.fromtimestamp(time.time() + 3 * 86400).strftime("%Y:%m:%d %H:%M:%S")
    now = datetime.fromtimestamp(time.time() - 60).strftime("%Y:%m:%d %H:%M:%S")
    assert app_module._parse_exif_date(ahead) is None
    assert app_module._parse_exif_date(now) is not None


@pytest.mark.parametrize("tags,expected", [
    (dict(original="1998:12:25 09:30:00", digitized="2005:01:01 00:00:00", plain="2010:01:01 00:00:00"),
     (1998, 12, 25, 9, 30, 0)),
    (dict(digitized="2005:03:04 05:06:07", plain="2010:01:01 00:00:00"), (2005, 3, 4, 5, 6, 7)),
    (dict(plain="2010:08:09 10:11:12"), (2010, 8, 9, 10, 11, 12)),
    # a bad value is skipped, not taken as the answer
    (dict(original="0000:00:00 00:00:00", digitized="2005:03:04 05:06:07"), (2005, 3, 4, 5, 6, 7)),
    (dict(original="garbage", digitized="", plain="2010:08:09 10:11:12"), (2010, 8, 9, 10, 11, 12)),
    (dict(original="0000:00:00 00:00:00", plain="0000:00:00 00:00:00"), None),
    (dict(orientation=1), None),
    (None, None),
])
def test_taken_date_is_stored_at_upload(app_module, client, tags, expected):
    data = picture(exif=None if tags is None else exif_with(**tags))
    photo = add(client, data)
    stored = row(app_module, photo["id"])
    assert stored["taken_at"] == (None if expected is None else local_ts(*expected))
    assert stored["meta_checked"] == 1
    assert (stored["width"], stored["height"]) == (64, 48)
    entry = listed(client, photo["id"])
    assert entry["taken_at"] == stored["taken_at"]
    assert entry["date_known"] is (expected is not None)


@pytest.mark.parametrize("fmt,name", [("PNG", "a.png"), ("WEBP", "a.webp")])
def test_taken_date_is_read_from_png_and_webp_too(app_module, client, fmt, name):
    photo = add(client, picture(fmt=fmt, exif=exif_with(original="2012:05:06 07:08:09")), name)
    assert row(app_module, photo["id"])["taken_at"] == local_ts(2012, 5, 6, 7, 8, 9)


def test_album_label_shows_when_the_photo_was_taken(app_module, client):
    photo = add(client, picture(exif=exif_with(original="1998:12:25 09:30:00")))
    entry = listed(client, photo["id"])
    assert entry["date"] == "DEC '98"
    assert entry["date_known"] is True
    assert entry["taken_at"] == local_ts(1998, 12, 25, 9, 30, 0)


def test_album_label_falls_back_to_when_the_photo_was_added(app_module, client):
    photo = add(client, picture())
    entry = listed(client, photo["id"])
    created = row(app_module, photo["id"])["created_at"]
    assert entry["date"] == time.strftime("%b '%y", time.localtime(created)).upper()
    assert entry["date_known"] is False and entry["taken_at"] is None


def test_album_label_for_a_photo_taken_before_1970(app_module, client):
    photo = add(client, picture(exif=exif_with(original="1955:06:01 12:00:00")))
    assert listed(client, photo["id"])["date"] == "JUN '55"


def test_album_stays_newest_added_first_whatever_the_taken_dates(app_module, client):
    recent = add(client, picture(exif=exif_with(original="2020:01:01 00:00:00")))
    time.sleep(0.01)
    old = add(client, picture(exif=exif_with(original="1960:01:01 00:00:00")))
    ids = [p["id"] for p in client.get("/api/photos").json()]
    assert ids.index(old["id"]) < ids.index(recent["id"])  # added last, listed first


def test_taken_date_and_size_follow_exif_rotation_for_a_bulk_import(app_module, client):
    data = picture((80, 40), exif=exif_with(orientation=8, digitized="2003:03:03 03:03:03"))
    [added] = post_bulk(client, [("side.jpg", data)]).json()["added"]
    entry = listed(client, added["id"])
    assert (entry["width"], entry["height"]) == (40, 80)
    assert entry["date"] == "MAR '03" and entry["date_known"] is True


# ------------------------------------------------- taken date: startup backfill

DATED = picture(exif=exif_with(original="1998:12:25 09:30:00"))
DATED_SIDEWAYS = picture((80, 40), exif=exif_with(orientation=6, plain="2007:07:07 07:07:07"))
UNDATED = picture((48, 64))
LEGACY_DATED = picture(exif=exif_with(digitized="1989:11:09 18:00:00"))
NOT_A_PICTURE = b"not a picture at all"


def set_columns(data: Path, photo_id: str, **cols):
    conn = sqlite3.connect(data / "memoria.db")
    with conn:
        conn.execute(f"UPDATE photos SET {','.join(f'{c}=?' for c in cols)} WHERE id=?",
                     (*cols.values(), photo_id))
    conn.close()


@pytest.fixture(scope="module")
def backfilled(tmp_path_factory):
    """An install from before taken dates: four stored photos, one legacy upload still in
    data/photos, one photo whose file is missing. Started three times."""
    data = tmp_path_factory.mktemp("before-taken-dates")
    (data / "photos").mkdir()
    (data / "photos" / "wall.jpg").write_bytes(LEGACY_DATED)
    store = OriginalsStore(data / "originals")
    conn = sqlite3.connect(data / "memoria.db")
    conn.executescript(FIRST_SCHEMA + """
        ALTER TABLE photos ADD COLUMN tender INTEGER DEFAULT 0;
        ALTER TABLE photos ADD COLUMN sha256 TEXT;
        ALTER TABLE photos ADD COLUMN original TEXT;
        ALTER TABLE photos ADD COLUMN removed_at REAL;
    """)
    for pid, blob, created in [("b_dated", DATED, 100.0), ("b_side", DATED_SIDEWAYS, 200.0),
                               ("b_undated", UNDATED, 300.0), ("b_broken", NOT_A_PICTURE, 400.0)]:
        sha, rel = store.put(blob, ".jpg")
        conn.execute("INSERT INTO photos (id, filename, caption, created_at, sha256, original)"
                     " VALUES (?,?,?,?,?,?)", (pid, Path(rel).name, pid, created, sha, rel))
    conn.execute("INSERT INTO photos (id, filename, caption, created_at, sha256, original)"
                 " VALUES ('b_missing', 'x.jpg', '', 500.0, ?, ?)", ("cd" * 32, f"cd/{'cd' * 32}.jpg"))
    conn.execute("INSERT INTO photos (id, filename, caption, created_at) VALUES ('b_legacy', 'wall.jpg', '', 600.0)")
    conn.execute("INSERT INTO photos (id, filename, caption, created_at) VALUES ('b_lost', 'lost.jpg', '', 700.0)")
    conn.commit()
    conn.close()

    assert not {"taken_at", "meta_checked", "width", "height"} & columns(data, "photos")
    first_probe = start_app(data)
    first = {"rows": rows(data, "photos"), "db": dump(data), "files": file_state(data), "probe": first_probe}
    second_probe = start_app(data)
    second = {"db": dump(data), "files": file_state(data), "probe": second_probe}
    # Would a later start read the files again? Blank what was found and see if it comes back.
    set_columns(data, "b_dated", taken_at=None, width=None, height=None)
    start_app(data)
    third = {"rows": rows(data, "photos")}
    return {"data": data, "first": first, "second": second, "third": third}


def test_startup_adds_the_new_columns(backfilled, tmp_path):
    assert {"taken_at", "meta_checked", "width", "height"} <= columns(backfilled["data"], "photos")
    fresh = tmp_path / "fresh"
    start_app(fresh)
    assert columns(backfilled["data"], "photos") == columns(fresh, "photos")
    assert (fresh / "thumbs").is_dir()


def test_startup_reads_the_taken_date_and_size_of_existing_photos(backfilled):
    after = backfilled["first"]["rows"]
    assert after["b_dated"]["taken_at"] == local_ts(1998, 12, 25, 9, 30, 0)
    assert (after["b_dated"]["width"], after["b_dated"]["height"]) == (64, 48)
    assert after["b_side"]["taken_at"] == local_ts(2007, 7, 7, 7, 7, 7)
    assert (after["b_side"]["width"], after["b_side"]["height"]) == (40, 80)  # upright
    assert after["b_undated"]["taken_at"] is None
    assert (after["b_undated"]["width"], after["b_undated"]["height"]) == (48, 64)
    assert all(after[p]["meta_checked"] == 1 for p in ("b_dated", "b_side", "b_undated"))


def test_startup_backfills_a_legacy_upload_on_the_start_that_adopts_it(backfilled):
    legacy = backfilled["first"]["rows"]["b_legacy"]
    assert legacy["original"] and legacy["sha256"] == hashlib.sha256(LEGACY_DATED).hexdigest()
    assert legacy["taken_at"] == local_ts(1989, 11, 9, 18, 0, 0) and legacy["meta_checked"] == 1


def test_startup_survives_an_unreadable_photo_and_does_not_try_it_again(backfilled):
    broken = backfilled["first"]["rows"]["b_broken"]
    assert broken["meta_checked"] == 1  # the attempt is recorded
    assert broken["taken_at"] is None and broken["width"] is None and broken["height"] is None


def test_startup_survives_missing_files_and_leaves_them_for_later(backfilled):
    after = backfilled["first"]["rows"]
    for pid in ("b_missing", "b_lost"):
        assert not after[pid]["meta_checked"] and after[pid]["taken_at"] is None


def test_backfilled_album_shows_taken_dates_and_thumbnails(backfilled):
    album = {p["id"]: p for p in backfilled["first"]["probe"]["photos"]}
    assert [p["id"] for p in backfilled["first"]["probe"]["photos"]] == [
        "b_lost", "b_legacy", "b_missing", "b_broken", "b_undated", "b_side", "b_dated"]  # newest added first
    assert album["b_dated"]["date"] == "DEC '98" and album["b_dated"]["date_known"] is True
    assert album["b_legacy"]["date"] == "NOV '89"
    assert album["b_undated"]["date"] == time.strftime("%b '%y", time.localtime(300.0)).upper()
    assert album["b_undated"]["date_known"] is False
    for pid in ("b_dated", "b_side", "b_undated", "b_legacy"):  # made on the first listing
        assert album[pid]["thumb"].startswith("/media/thumbs/"), pid
        assert (backfilled["data"] / "thumbs" / album[pid]["thumb"].removeprefix("/media/thumbs/")).is_file()
    for pid in ("b_broken", "b_missing", "b_lost"):  # nothing to make one from: still listed
        assert album[pid]["thumb"] == album[pid]["url"], pid


def test_second_start_changes_nothing(backfilled):
    assert backfilled["second"]["db"] == backfilled["first"]["db"]
    assert backfilled["second"]["files"] == backfilled["first"]["files"]  # same bytes, inode, mtime
    assert backfilled["second"]["probe"]["photos"] == backfilled["first"]["probe"]["photos"]


def test_later_starts_do_not_read_checked_files_again(backfilled):
    again = backfilled["third"]["rows"]["b_dated"]
    assert again["meta_checked"] == 1
    assert again["taken_at"] is None and again["width"] is None  # the blanked values stayed blank


def test_originals_are_untouched_by_backfill_and_thumbnails(backfilled):
    data = backfilled["data"]
    for blob in (DATED, DATED_SIDEWAYS, UNDATED, NOT_A_PICTURE, LEGACY_DATED):
        sha = hashlib.sha256(blob).hexdigest()
        path = data / "originals" / sha[:2] / f"{sha}.jpg"
        assert path.read_bytes() == blob
        assert not path.stat().st_mode & 0o222  # still read-only
    assert (data / "photos" / "wall.jpg").read_bytes() == LEGACY_DATED


def test_startup_survives_a_legacy_file_that_cannot_be_read(tmp_path):
    data = tmp_path / "data"
    (data / "photos" / "locked.jpg").mkdir(parents=True)  # a directory where a photo should be
    blocked = data / "photos" / "blocked.jpg"
    blocked.write_bytes(DATED)
    blocked.chmod(0)
    conn = sqlite3.connect(data / "memoria.db")
    conn.executescript(FIRST_SCHEMA)
    conn.execute("INSERT INTO photos VALUES ('s_dir', 'locked.jpg', '', 1.0)")
    conn.execute("INSERT INTO photos VALUES ('s_blocked', 'blocked.jpg', '', 2.0)")
    conn.commit()
    conn.close()
    try:
        probe = start_app(data)
    finally:
        blocked.chmod(0o644)
    assert {p["id"] for p in probe["photos"]} == {"s_dir", "s_blocked"}
    assert rows(data, "photos")["s_dir"]["original"] is None


# -------------------------------------------------------------- bulk import

def test_bulk_import_adds_the_good_files_and_explains_the_rest(app_module, client):
    jpg = picture((1200, 800), exif=exif_with(original="2015:05:05 05:05:05"))
    png = picture((90, 60), fmt="PNG")
    webp = picture((70, 50), fmt="WEBP")
    cut_off = picture((400, 300), quality=95)[:-2000]
    gif = picture(fmt="GIF", mode="P")
    before = photo_count(app_module)
    r = post_bulk(client, [
        ("beach.jpg", jpg), ("notes.jpg", b"just some text"), ("porch.PNG", png),
        ("anim.gif", gif), ("cut.jpg", cut_off), ("really-a-gif.jpg", gif),
        ("lake.webp", webp), ("letter.pdf", b"%PDF-1.4"),
    ], caption="Summer")
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {"added", "skipped", "duplicates"}
    assert [a["filename"] for a in body["added"]] == ["beach.jpg", "porch.PNG", "lake.webp"]
    assert body["duplicates"] == []
    assert body["skipped"] == [
        {"filename": "notes.jpg", "reason": NOT_A_PHOTO},
        {"filename": "anim.gif", "reason": NOT_A_PHOTO},
        {"filename": "cut.jpg", "reason": DAMAGED},
        {"filename": "really-a-gif.jpg", "reason": NOT_A_PHOTO},
        {"filename": "letter.pdf", "reason": NOT_A_PHOTO},
    ]
    assert photo_count(app_module) == before + 3
    for added, blob, ext in zip(body["added"], (jpg, png, webp), (".jpg", ".png", ".webp")):
        assert set(added) == {"id", "url", "thumb", "sha256", "filename", "album_id"}
        sha = hashlib.sha256(blob).hexdigest()
        assert added["sha256"] == sha
        assert added["url"] == f"/media/originals/{sha[:2]}/{sha}{ext}"
        assert added["thumb"] == f"/media/thumbs/{sha[:2]}/{sha}.jpg"
        assert client.get(added["url"]).content == blob  # stored byte for byte
        assert client.get(added["thumb"]).status_code == 200
        stored = row(app_module, added["id"])
        assert stored["caption"] == "Summer" and stored["removed_at"] is None
        path = app_module.originals.path(stored["original"])
        assert not path.stat().st_mode & 0o222  # read-only like every original
        entry = listed(client, added["id"])
        assert entry["caption"] == "Summer" and entry["thumb"] == added["thumb"]
    first = listed(client, body["added"][0]["id"])
    assert first["date"] == "MAY '15" and (first["width"], first["height"]) == (1200, 800)
    with Image.open(thumb_file(app_module, body["added"][0]["sha256"])) as im:
        assert im.size == (640, 427)


def test_bulk_import_keeps_the_order_the_files_were_sent_in(app_module, client):
    files = [(f"{i}.jpg", picture()) for i in range(5)]
    added = post_bulk(client, files).json()["added"]
    assert [a["filename"] for a in added] == [name for name, _ in files]
    ids = [p["id"] for p in client.get("/api/photos").json()]
    positions = [ids.index(a["id"]) for a in added]
    assert positions == sorted(positions, reverse=True)  # newest added first, as ever


def test_bulk_import_of_a_single_file(app_module, client):
    r = post_bulk(client, [("one.jpg", picture())])
    assert r.status_code == 200 and len(r.json()["added"]) == 1
    assert row(app_module, r.json()["added"][0]["id"])["caption"] == ""


def test_bulk_import_reports_duplicates_and_does_not_add_them(app_module, client):
    known, fresh = picture(), picture()
    existing = add(client, known)
    before = photo_count(app_module)
    r = post_bulk(client, [("again.jpg", known), ("new.jpg", fresh), ("new-copy.jpg", fresh)])
    assert r.status_code == 200, r.text
    body = r.json()
    [added] = body["added"]
    assert added["filename"] == "new.jpg"
    assert body["duplicates"] == [
        {"filename": "again.jpg", "photo_id": existing["id"]},   # already in the album
        {"filename": "new-copy.jpg", "photo_id": added["id"]},   # twice in the same batch
    ]
    assert body["skipped"] == []
    assert photo_count(app_module) == before + 1
    with app_module.db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM photos WHERE sha256=?",
                            (existing["sha256"],)).fetchone()[0] == 1
    # sending the whole batch again adds nothing
    again = post_bulk(client, [("again.jpg", known), ("new.jpg", fresh)]).json()
    assert again["added"] == [] and len(again["duplicates"]) == 2
    assert photo_count(app_module) == before + 1


def test_bulk_import_adds_a_photo_whose_only_copy_was_set_aside(app_module, client):
    data = picture()
    gone = add(client, data)
    assert client.delete(f"/api/photos/{gone['id']}").status_code == 200
    body = post_bulk(client, [("back.jpg", data)]).json()
    assert body["duplicates"] == [] and len(body["added"]) == 1
    assert body["added"][0]["id"] != gone["id"] and body["added"][0]["sha256"] == gone["sha256"]
    assert row(app_module, gone["id"])["removed_at"] is not None  # the set-aside one is left alone


def test_single_upload_reports_a_duplicate_like_bulk_does(app_module, client):
    data = picture()
    a = add(client, data)
    b = add(client, data)
    assert a["duplicate"] is False and b["duplicate"] is True and a["id"] == b["id"]
    body = post_bulk(client, [("again.jpg", data)]).json()
    assert body["duplicates"] == [{"filename": "again.jpg", "photo_id": a["id"]}]


def test_bulk_import_size_cap_is_per_file(app_module, client, monkeypatch):
    small, big = picture((64, 48)), picture((64, 48)) + b"\x00" * 4096
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", len(small) + 100)
    assert len(small) <= app_module.MAX_UPLOAD_BYTES < len(big)
    before = photo_count(app_module)
    r = post_bulk(client, [("big.jpg", big), ("small.jpg", small)])
    assert r.status_code == 200, r.text
    body = r.json()
    assert [a["filename"] for a in body["added"]] == ["small.jpg"]
    [skipped] = body["skipped"]
    assert skipped["filename"] == "big.jpg"
    assert skipped["reason"].startswith("That photo is too big for Reverie (over ")
    assert skipped["reason"].endswith("Save a smaller copy and add that.")
    assert photo_count(app_module) == before + 1
    assert not app_module.originals.path(app_module.originals.relpath_for(
        hashlib.sha256(big).hexdigest(), ".jpg")).exists()


def test_bulk_import_pixel_budget_is_per_file(app_module, client, monkeypatch):
    monkeypatch.setattr(app_module, "MAX_PIXELS", 64 * 48)
    body = post_bulk(client, [("huge.jpg", picture((65, 48))), ("fine.jpg", picture((64, 48)))]).json()
    assert [a["filename"] for a in body["added"]] == ["fine.jpg"]
    assert body["skipped"] == [{"filename": "huge.jpg", "reason":
                                "That photo has more detail than Reverie can handle. "
                                "Save a smaller copy and add that."}]


def test_bulk_import_caption_cap(app_module, client):
    before = photo_count(app_module)
    r = post_bulk(client, [("a.jpg", picture())], caption="x" * 301)
    assert r.status_code == 400
    assert r.json()["detail"] == "That caption is too long. Keep it under 300 characters."
    assert photo_count(app_module) == before
    ok = post_bulk(client, [("a.jpg", picture())], caption="é" * 300)
    assert ok.status_code == 200
    assert row(app_module, ok.json()["added"][0]["id"])["caption"] == "é" * 300


def test_bulk_import_file_count_cap(app_module, client, monkeypatch):
    assert app_module.MAX_BULK_FILES == 200
    monkeypatch.setattr(app_module, "MAX_BULK_FILES", 3)
    before = photo_count(app_module)
    for count in (4, 9):  # one over, and far over
        r = post_bulk(client, [(f"{i}.jpg", picture()) for i in range(count)])
        assert r.status_code == 400, count
        assert r.json()["detail"] == TOO_MANY.format(3)
    assert photo_count(app_module) == before  # none of them, not the first three
    ok = post_bulk(client, [(f"{i}.jpg", picture()) for i in range(3)])
    assert ok.status_code == 200 and len(ok.json()["added"]) == 3


def test_bulk_import_refuses_a_request_too_large_to_be_a_batch(app_module, client, monkeypatch):
    monkeypatch.setattr(app_module, "MAX_BULK_FILES", 1)
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 1024)
    before = photo_count(app_module)
    r = post_bulk(client, [("a.jpg", picture() + b"\x00" * (3 << 20))])
    assert r.status_code == 400 and r.json()["detail"] == TOO_MANY.format(1)
    assert photo_count(app_module) == before


@pytest.mark.parametrize("send", [
    lambda c: c.post("/api/photos/bulk"),
    lambda c: c.post("/api/photos/bulk", data={"caption": "no files"}),
    lambda c: c.post("/api/photos/bulk", json={"files": ["a.jpg"]}),
    lambda c: c.post("/api/photos/bulk", files={"file": ("a.jpg", picture(), "image/jpeg")}),  # wrong field
    lambda c: c.post("/api/photos/bulk", content=b"\xff\xd8 not multipart",
                     headers={"Content-Type": "multipart/form-data; boundary=x"}),
])
def test_bulk_import_with_no_files_is_refused_plainly(app_module, client, send):
    before = photo_count(app_module)
    r = send(client)
    assert r.status_code == 400
    assert r.json()["detail"] == "No photos arrived. Choose the photos and try again."
    assert photo_count(app_module) == before


def test_bulk_import_text_field_named_files_is_skipped(app_module, client):
    r = client.post("/api/photos/bulk", data={"files": "hello"},
                    files=[("files", ("a.jpg", picture(), "image/jpeg"))])
    body = r.json()
    assert r.status_code == 200 and len(body["added"]) == 1
    assert body["skipped"] == [{"filename": "", "reason": NOT_A_PHOTO}]


def test_bulk_import_filename_is_reported_without_its_folder(app_module, client):
    body = post_bulk(client, [("C:\\Users\\gran\\Pictures\\tea.jpg", picture()),
                              ("../../etc/passwd", b"root")]).json()
    assert body["added"][0]["filename"] == "tea.jpg"
    assert body["skipped"] == [{"filename": "passwd", "reason": NOT_A_PHOTO}]
    # the name a file arrives under never decides where it is stored
    stored = row(app_module, body["added"][0]["id"])
    assert stored["original"] == f"{stored['sha256'][:2]}/{stored['sha256']}.jpg"


def test_bulk_import_from_another_site_is_refused(app_module, client):
    data = picture()
    before = photo_count(app_module)
    r = post_bulk(client, [("a.jpg", data)], headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    assert r.json() == {"detail": OTHER_SITE}
    assert photo_count(app_module) == before
    sha = hashlib.sha256(data).hexdigest()
    assert not app_module.originals.path(app_module.originals.relpath_for(sha, ".jpg")).exists()
    assert not thumb_file(app_module, sha).exists()
    # the page itself (same origin) and scripts (no Origin) are fine
    assert post_bulk(client, [("a.jpg", data)], headers={"Origin": "http://testserver"}).status_code == 200


def test_bulk_import_with_the_wrong_host_is_refused(app_module, client):
    data = picture()
    before = photo_count(app_module)
    for headers in ({"Host": "evil.example"},
                    {"Host": "evil.example", "Origin": "http://evil.example"}):  # DNS rebinding
        r = post_bulk(client, [("a.jpg", data)], headers=headers)
        assert r.status_code == 400
        assert "Invalid host" in r.text
    assert photo_count(app_module) == before
    sha = hashlib.sha256(data).hexdigest()
    assert not app_module.originals.path(app_module.originals.relpath_for(sha, ".jpg")).exists()


def test_bulk_import_stores_under_the_lock_shared_with_purge(app_module, client, monkeypatch):
    held = []
    real_put = app_module.originals.put
    monkeypatch.setattr(app_module.originals, "put",
                        lambda data, ext: held.append(app_module._originals_lock.locked()) or real_put(data, ext))
    r = post_bulk(client, [("a.jpg", picture()), ("bad.jpg", b"nope"), ("b.jpg", picture())])
    assert len(r.json()["added"]) == 2
    assert held == [True, True]
    assert not app_module._originals_lock.locked()


def test_bulk_import_holds_one_photo_at_a_time(app_module, client, monkeypatch):
    """Each file is read, checked and stored before the next is read."""
    events = []
    real_read, real_store = app_module._read_capped, app_module._store_photo

    async def read(f):
        events.append(("read", f.filename))
        return await real_read(f)

    def store(data, ext, caption, skip_duplicate=False, album_id=None):
        events.append(("store", skip_duplicate))
        return real_store(data, ext, caption, skip_duplicate, album_id)

    monkeypatch.setattr(app_module, "_read_capped", read)
    monkeypatch.setattr(app_module, "_store_photo", store)
    post_bulk(client, [("a.jpg", picture()), ("b.jpg", picture())])
    assert events == [("read", "a.jpg"), ("store", True), ("read", "b.jpg"), ("store", True)]


def test_bulk_import_survives_a_failure_while_saving_one_file(app_module, client, monkeypatch):
    real_put = app_module.originals.put
    doomed = picture()

    def put(data, ext):
        if data == doomed:
            raise OSError("No space left on device")
        return real_put(data, ext)

    monkeypatch.setattr(app_module.originals, "put", put)
    before = photo_count(app_module)
    body = post_bulk(client, [("a.jpg", picture()), ("b.jpg", doomed), ("c.jpg", picture())]).json()
    assert [a["filename"] for a in body["added"]] == ["a.jpg", "c.jpg"]
    assert body["skipped"] == [{"filename": "b.jpg", "reason":
                                "Reverie couldn't save that photo just now. "
                                "Check the disk has room, then try again."}]
    assert "No space" not in str(body)  # the raw error is not shown
    assert photo_count(app_module) == before + 2
    assert not app_module._originals_lock.locked()


# -------------------------------------------------------------------- HEIC

FAKE_HEIC_HEADER = b"\x00\x00\x00\x18ftypheic"


@pytest.fixture()
def no_pillow_heif(monkeypatch):
    """Importing pillow_heif fails, as on this machine, even if it is installed one day."""
    monkeypatch.setitem(sys.modules, "pillow_heif", None)


def test_heic_is_refused_with_a_plain_message_when_it_cannot_be_read(app_module, client, no_pillow_heif):
    before = photo_count(app_module)
    for name in ("IMG_0001.heic", "IMG_0002.HEIC", "IMG_0003.heif"):
        r = post_one(client, FAKE_HEIC_HEADER + picture(fmt="PNG"), name)
        assert r.status_code == 400, name
        assert r.json()["detail"] == NO_HEIC
    assert "JPG" in NO_HEIC
    assert photo_count(app_module) == before


def test_heic_in_a_bulk_import_is_skipped_with_the_same_message(app_module, client, no_pillow_heif):
    body = post_bulk(client, [("IMG_0001.heic", FAKE_HEIC_HEADER + b"x" * 64), ("ok.jpg", picture())]).json()
    assert [a["filename"] for a in body["added"]] == ["ok.jpg"]
    assert body["skipped"] == [{"filename": "IMG_0001.heic", "reason": NO_HEIC}]


def test_a_jpeg_renamed_heic_is_not_let_in_by_the_missing_reader(app_module, client, no_pillow_heif):
    assert post_one(client, picture(), "really.heic").json()["detail"] == NO_HEIC


# pillow_heif is not installed here, so the tests below put a stand-in in sys.modules. The
# stand-in does what the real package does to Pillow (register_heif_opener() adds an opener
# whose images report format "HEIF"), but the "HEIC" it reads is a PNG behind a 12-byte
# HEIC-style header. So these tests prove the app's own branch: the opener is registered
# only when a .heic arrives, .heic/.heif are then accepted, the original is stored byte for
# byte under its own extension, and the thumbnail and metadata are read through the opener.
# They do NOT prove that real HEIC files decode, or how the real package reports EXIF and
# rotation: that needs pillow_heif itself and a real photo.

@pytest.fixture()
def fake_pillow_heif(monkeypatch):
    registered = []

    def accept(prefix):
        return prefix[:12] == FAKE_HEIC_HEADER

    def factory(fp, filename=None):
        im = Image.open(io.BytesIO(fp.read()[len(FAKE_HEIC_HEADER):]), formats=["PNG"])
        im.format = "HEIF"
        return im

    def register_heif_opener():
        registered.append(True)
        Image.register_open("HEIF", factory, accept)

    module = types.ModuleType("pillow_heif")
    module.register_heif_opener = register_heif_opener
    monkeypatch.setitem(sys.modules, "pillow_heif", module)
    yield registered
    Image.OPEN.pop("HEIF", None)
    if "HEIF" in Image.ID:
        Image.ID.remove("HEIF")


def fake_heic(size=(1000, 500), **png) -> bytes:
    return FAKE_HEIC_HEADER + picture(size, fmt="PNG", **png)


def test_heic_reader_is_registered_only_when_a_heic_arrives(app_module, client, fake_pillow_heif):
    add(client, picture())
    post_bulk(client, [("a.jpg", picture()), ("b.png", picture(fmt="PNG"))])
    client.get("/api/photos")
    assert fake_pillow_heif == []  # nothing has needed it yet
    add(client, fake_heic(), "IMG_0001.heic")
    assert fake_pillow_heif


def test_the_face_detector_can_read_a_heic(app_module, tmp_path, fake_pillow_heif):
    pytest.importorskip("numpy")
    path = tmp_path / "IMG_0001.heic"
    path.write_bytes(fake_heic((40, 20)))
    assert app_module._face_pixels(path).shape == (20, 40, 3)


def test_heic_is_accepted_and_stored_untouched_when_the_reader_is_there(app_module, client, fake_pillow_heif):
    data = fake_heic(exif=exif_with(original="2021:09:10 11:12:13"))
    photo = add(client, data, "IMG_0001.HEIC")
    stored = row(app_module, photo["id"])
    sha = hashlib.sha256(data).hexdigest()
    assert stored["sha256"] == sha and stored["original"] == f"{sha[:2]}/{sha}.heic"
    path = app_module.originals.path(stored["original"])
    assert path.read_bytes() == data  # the original bytes, not a conversion
    assert not path.stat().st_mode & 0o222
    assert (stored["width"], stored["height"]) == (1000, 500)
    assert stored["taken_at"] == local_ts(2021, 9, 10, 11, 12, 13)
    entry = listed(client, photo["id"])
    assert entry["url"].endswith(".heic") and entry["thumb"] == f"/media/thumbs/{sha[:2]}/{sha}.jpg"
    with Image.open(thumb_file(app_module, sha)) as im:
        assert im.format == "JPEG" and im.size == (640, 320)


def test_heif_extension_and_bulk_import_take_the_same_path(app_module, client, fake_pillow_heif):
    data = fake_heic((120, 80))
    body = post_bulk(client, [("IMG_0002.heif", data), ("IMG_0002 copy.heif", data)]).json()
    [added] = body["added"]
    assert added["url"].endswith(".heif") and added["thumb"].endswith(".jpg")
    assert body["duplicates"] == [{"filename": "IMG_0002 copy.heif", "photo_id": added["id"]}]
    assert client.get(added["url"]).content == data


def test_lazy_thumbnail_for_a_stored_heic(app_module, client, fake_pillow_heif):
    data = fake_heic((800, 400))
    photo_id = insert_row(app_module, data, ext=".heic")
    sha = hashlib.sha256(data).hexdigest()
    try:
        assert listed(client, photo_id)["thumb"] == f"/media/thumbs/{sha[:2]}/{sha}.jpg"
        with Image.open(thumb_file(app_module, sha)) as im:
            assert im.size == (640, 320)
    finally:
        forget(app_module, photo_id)


def test_extension_and_contents_must_agree_about_heic(app_module, client, fake_pillow_heif):
    add(client, fake_heic((60, 40)), "first.heic")  # the reader is registered from here on
    before = photo_count(app_module)
    for data, name in [(picture(), "really-a-jpeg.heic"), (fake_heic((60, 41)), "really-heic.jpg"),
                       (b"not a photo", "junk.heic")]:
        r = post_one(client, data, name)
        assert r.status_code == 400, name
        assert r.json()["detail"] == NOT_A_PHOTO
    assert photo_count(app_module) == before



def _mpo_bytes(size=(320, 240)) -> bytes:
    """A phone-style JPEG with a second picture inside (Pillow calls the format MPO)."""
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, (200, 120, 60)).save(
        buf, format="MPO", save_all=True, append_images=[Image.new("RGB", (80, 60), (10, 10, 10))])
    data = buf.getvalue()
    assert Image.open(io.BytesIO(data)).format == "MPO"
    return data


@pytest.mark.parametrize("name", ["IMG_9542.jpeg", "IMG_9542.jpg", "IMG_9542.JPEG"])
def test_a_phone_jpeg_with_a_second_picture_inside_is_a_photo(client, app_module, name):
    """iPhones and others write these; they were refused as 'not a photo' (found 2026-12-05)."""
    import io
    from PIL import Image
    data = _mpo_bytes()
    r = client.post("/api/photos", files={"file": (name, data, "image/jpeg")})
    assert r.status_code == 200, r.text
    stored = app_module.DATA / "originals" / r.json()["url"].split("/media/originals/")[1]
    assert stored.read_bytes() == data                       # kept exactly as it came
    entry = next(p for p in client.get("/api/photos").json() if p["id"] == r.json()["id"])
    assert (entry["width"], entry["height"]) == (320, 240)
    thumb = client.get(entry["thumb"])
    assert thumb.status_code == 200 and Image.open(io.BytesIO(thumb.content)).format == "JPEG"
    bulk = client.post("/api/photos/bulk", files=[("files", ("other.jpeg", _mpo_bytes((300, 200)), "image/jpeg"))])
    assert [a["filename"] for a in bulk.json()["added"]] == ["other.jpeg"] and bulk.json()["skipped"] == []
    client.delete(f"/api/photos/{r.json()['id']}"); client.delete(f"/api/photos/{bulk.json()['added'][0]['id']}")


# HEIC view copies. A browser can't show HEIC, so the page is given a large JPEG instead of
# the original wherever it shows the whole photo. Same stand-in reader as above.

def view_file(app_module, sha) -> Path:
    return app_module.THUMBS_DIR / sha[:2] / f"{sha}-view.jpg"


def test_a_heic_gets_a_view_copy_the_browser_can_show(app_module, client, fake_pillow_heif):
    data = fake_heic((3000, 1500), exif=exif_with(original="2021:09:10 11:12:13", gps=True))
    photo = add(client, data, "IMG_0100.HEIC")
    sha = photo["sha256"]
    entry = listed(client, photo["id"])
    assert entry["view"] == f"/media/thumbs/{sha[:2]}/{sha}-view.jpg"
    assert entry["url"].endswith(".heic")  # the original is still what it was
    r = client.get(entry["view"])
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    with Image.open(io.BytesIO(r.content)) as im:
        assert im.format == "JPEG" and im.size == (2048, 1024)
        assert not im.getexif()  # nothing carried over, GPS included
    assert app_module.originals.path(row(app_module, photo["id"])["original"]).read_bytes() == data


def test_a_jpeg_is_its_own_view(app_module, client):
    photo = add(client, picture())
    entry = listed(client, photo["id"])
    assert entry["view"] == entry["url"]
    assert not view_file(app_module, photo["sha256"]).exists()


def test_a_stored_heic_gets_its_view_copy_lazily(app_module, client, fake_pillow_heif):
    data = fake_heic((900, 600))
    photo_id = insert_row(app_module, data, ext=".heic")
    sha = hashlib.sha256(data).hexdigest()
    try:
        assert listed(client, photo_id)["view"] == f"/media/thumbs/{sha[:2]}/{sha}-view.jpg"
        with Image.open(view_file(app_module, sha)) as im:
            assert im.size == (900, 600)  # never made bigger than the photo
    finally:
        forget(app_module, photo_id)


def test_a_heic_whose_view_copy_cant_be_made_shows_its_thumbnail(app_module, client, no_pillow_heif):
    data = FAKE_HEIC_HEADER + picture(fmt="PNG")
    photo_id = insert_row(app_module, data, ext=".heic")
    try:
        entry = listed(client, photo_id)
        assert entry["view"] == entry["thumb"]  # the original itself, as nothing better can be made
    finally:
        forget(app_module, photo_id)


def test_reading_a_stored_heic_for_a_take_registers_the_reader(app_module, client, fake_pillow_heif):
    """After a restart nothing has registered the reader; a take must still open the photo."""
    data = fake_heic((320, 160))
    photo_id = insert_row(app_module, data, ext=".heic")
    try:
        assert fake_pillow_heif == []
        path = app_module._photo_path(photo_id)
        assert fake_pillow_heif
        with Image.open(path) as im:
            assert im.size == (320, 160)
    finally:
        forget(app_module, photo_id)


def test_purge_removes_a_heic_view_copy_with_its_thumbnail(app_module, client, fake_pillow_heif):
    photo = add(client, fake_heic((400, 200)), "IMG_0200.heic")
    sha = photo["sha256"]
    assert view_file(app_module, sha).is_file() and thumb_file(app_module, sha).is_file()
    assert purge(client, photo["id"])["files_left_behind"] == 0
    assert not view_file(app_module, sha).exists() and not thumb_file(app_module, sha).exists()
