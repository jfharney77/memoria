"""What Reverie refuses, and what it never lets out.

- Requests: only its own host names are answered, other sites cannot make changes, and
  browsers are told not to guess file types.
- Uploads: only real photos within the size, pixel and caption limits are stored.
- The cloud path: fal.ai gets a re-encoded, upright, metadata-free copy, never the
  original file; polling has a deadline; only an https video is downloaded, with a cap.
- Purge: rows are deleted before files, so a failure can leave a stray file but never
  a photo that points at nothing.

No network is used: `fal_client` is faked through sys.modules and the video module's
clock and download are replaced. The database is shared by the session, so assertions
are scoped to the photos each test creates.
"""
import io
import os
import sys
import types
import uuid
from pathlib import Path

import pytest
from PIL import Image

from backend.generation import errors, video

OTHER_SITE = "This request came from another site, so Reverie ignored it."


# ----------------------------------------------------------------- helpers

def unique_jpeg(size=(64, 48)) -> bytes:
    """A JPEG no other test has uploaded, so its original is not shared by accident."""
    buf = io.BytesIO()
    Image.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3)).save(buf, format="JPEG")
    return buf.getvalue()


def encoded(fmt, size=(64, 48), **save) -> bytes:
    buf = io.BytesIO()
    Image.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3)).save(buf, format=fmt, **save)
    return buf.getvalue()


def post_photo(client, data, name="p.jpg", caption=None, headers=None, again=False):
    params = {} if caption is None else {"caption": caption}
    if again:
        params["again"] = "1"
    return client.post("/api/photos", params=params,
                       files={"file": (name, data, "image/jpeg")}, headers=headers or {})


def new_photo(client, data=None, again=False) -> dict:
    r = post_photo(client, unique_jpeg() if data is None else data, again=again)
    assert r.status_code == 200, r.text
    return r.json()


def photo_row(app_module, photo_id):
    with app_module.db() as conn:
        return conn.execute("SELECT * FROM photos WHERE id=?", (photo_id,)).fetchone()


def photo_count(app_module) -> int:
    with app_module.db() as conn:
        return conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]


def original_path(app_module, photo_id) -> Path:
    return app_module.originals.path(photo_row(app_module, photo_id)["original"])


def purge(client, ids, confirm_count):
    return client.post("/api/originals/purge", json={"photo_ids": ids, "confirm_count": confirm_count})


# ------------------------------------------------------------------ Host header

@pytest.mark.parametrize("host", ["evil.example", "evil.example:8000", "testserver.evil.example",
                                  "192.168.1.20", "localhost.evil.example"])
def test_wrong_host_is_refused_for_api_page_and_media(app_module, client, host):
    photo = new_photo(client)
    for url in ("/api/photos", "/api/originals/pending", "/", "/tokens.css", photo["url"],
                f"/api/photos/{photo['id']}/faces"):
        r = client.get(url, headers={"host": host})
        assert r.status_code == 400, (url, host)
        assert photo["id"] not in r.text  # nothing about the album leaks into the refusal
    r = client.delete(f"/api/photos/{photo['id']}", headers={"host": host})
    assert r.status_code == 400
    assert photo_row(app_module, photo["id"])["removed_at"] is None  # and nothing was done


@pytest.mark.parametrize("host", ["testserver", "localhost", "127.0.0.1", "localhost:8000",
                                  "127.0.0.1:8000"])
def test_own_host_names_are_answered_with_or_without_a_port(client, host):
    photo = new_photo(client)
    for url in ("/api/photos", "/", photo["url"]):
        assert client.get(url, headers={"host": host}).status_code == 200, (url, host)


def test_allowed_hosts_come_from_the_environment(app_module):
    # tests/conftest.py sets MEMORIA_ALLOWED_HOSTS before the app is imported
    assert app_module.ALLOWED_HOSTS == ["testserver", "localhost", "127.0.0.1"]
    assert "*" not in app_module.ALLOWED_HOSTS


# ------------------------------------------------------------ same-origin writes

CROSS_ORIGINS = ["http://evil.example", "https://evil.example", "http://testserver.evil.example",
                 "http://testserver:9999", "null"]


@pytest.mark.parametrize("origin", CROSS_ORIGINS)
def test_cross_origin_post_is_refused_and_changes_nothing(app_module, client, origin):
    photo = new_photo(client)
    headers = {"origin": origin}
    before = photo_count(app_module)

    r = post_photo(client, unique_jpeg(), headers=headers)
    assert r.status_code == 403 and r.json() == {"detail": OTHER_SITE}
    assert photo_count(app_module) == before

    r = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch"}, headers=headers)
    assert r.status_code == 403 and r.json() == {"detail": OTHER_SITE}
    with app_module.db() as conn:
        assert not conn.execute("SELECT 1 FROM clips WHERE photo_id=?", (photo["id"],)).fetchone()

    for url, body in (("/api/preflight", {}), ("/api/clips/nosuchclip/cancel", None),
                      ("/api/originals/purge", {"photo_ids": [photo["id"]], "confirm_count": 1})):
        assert client.post(url, json=body, headers=headers).status_code == 403, url


@pytest.mark.parametrize("origin", CROSS_ORIGINS)
def test_cross_origin_delete_is_refused_and_changes_nothing(app_module, client, origin):
    photo = new_photo(client)
    batch = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch"}).json()
    try:
        r = client.delete(f"/api/photos/{photo['id']}", headers={"origin": origin})
        assert r.status_code == 403 and r.json() == {"detail": OTHER_SITE}
        assert photo_row(app_module, photo["id"])["removed_at"] is None
        r = client.delete(f"/api/clips/{batch['clip_id']}", headers={"origin": origin})
        assert r.status_code == 403 and r.json() == {"detail": OTHER_SITE}
        with app_module.db() as conn:
            assert conn.execute("SELECT 1 FROM clips WHERE id=?", (batch["clip_id"],)).fetchone()
    finally:
        assert client.delete(f"/api/clips/{batch['clip_id']}").status_code == 200


@pytest.mark.parametrize("method", ["PUT", "PATCH"])
def test_other_writing_methods_are_refused_cross_origin_too(client, method):
    r = client.request(method, "/api/photos", headers={"origin": "http://evil.example"})
    assert r.status_code == 403 and r.json() == {"detail": OTHER_SITE}


def test_same_origin_writes_pass(app_module, client):
    headers = {"origin": "http://testserver"}
    r = post_photo(client, unique_jpeg(), headers=headers)
    assert r.status_code == 200, r.text
    pid = r.json()["id"]
    assert client.post("/api/preflight", json={"engine": "restore"}, headers=headers).status_code == 200
    assert client.delete(f"/api/photos/{pid}", headers=headers).status_code == 200
    assert client.post(f"/api/photos/{pid}/restore", headers=headers).status_code == 200


def test_same_origin_is_judged_against_the_host_header_port_included(client):
    ok = client.post("/api/preflight", json={"engine": "restore"},
                     headers={"host": "localhost:8000", "origin": "http://localhost:8000"})
    assert ok.status_code == 200
    other_port = client.post("/api/preflight", json={"engine": "restore"},
                             headers={"host": "localhost:8000", "origin": "http://localhost:3000"})
    assert other_port.status_code == 403


def test_writes_without_an_origin_header_pass(app_module, client):
    """Scripts and curl send no Origin; only browsers on another site are turned away."""
    photo = new_photo(client)  # new_photo sends no Origin
    assert client.delete(f"/api/photos/{photo['id']}").status_code == 200
    assert photo_row(app_module, photo["id"])["removed_at"] is not None
    assert purge(client, [photo["id"]], 1).status_code == 200


def test_cross_origin_reads_are_not_blocked_by_the_origin_check(client):
    """Reads are protected by the Host check and the browser's own same-origin policy
    (the app sends no CORS headers), not by this check."""
    for url in ("/api/photos", "/", "/tokens.css"):
        r = client.get(url, headers={"origin": "http://evil.example"})
        assert r.status_code == 200, url
        assert "access-control-allow-origin" not in r.headers
    assert client.head("/", headers={"origin": "http://evil.example"}).status_code != 403


def test_a_rebound_host_cannot_write_by_matching_its_own_origin(app_module, client):
    """DNS rebinding: the page's Origin and Host agree, so only the Host check stops it."""
    photo = new_photo(client)
    r = client.delete(f"/api/photos/{photo['id']}",
                      headers={"host": "evil.example", "origin": "http://evil.example"})
    assert r.status_code == 400
    assert photo_row(app_module, photo["id"])["removed_at"] is None


# ----------------------------------------------------------------------- nosniff

def test_nosniff_is_sent_on_api_page_and_media_responses(app_module, client):
    photo = new_photo(client)
    clip = app_module.CLIPS_DIR / f"sniff{uuid.uuid4().hex[:8]}.mp4"
    clip.write_bytes(b"not really an mp4")
    try:
        for url in ("/api/photos", "/api/originals/pending", "/", "/tokens.css", photo["url"],
                    f"/media/clips/{clip.name}"):
            r = client.get(url)
            assert r.status_code == 200, url
            assert r.headers["x-content-type-options"] == "nosniff", url
    finally:
        clip.unlink()
    r = post_photo(client, unique_jpeg())
    assert r.status_code == 200 and r.headers["x-content-type-options"] == "nosniff"


def test_nosniff_is_sent_on_error_responses_too(client):
    for r in (client.get("/api/clips/nosuchclip"),                       # 404 from a route
              client.get("/media/clips/nosuchfile.mp4"),                 # 404 from a mount
              client.get("/api/photos", headers={"host": "evil.example"}),  # 400 wrong host
              client.post("/api/photos"),                                # 422 no file
              post_photo(client, b"not an image")):                      # 400 not a photo
        assert r.status_code >= 400
        assert r.headers["x-content-type-options"] == "nosniff", r.status_code


# ------------------------------------------------------------- upload validation

def gif_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("P", (64, 48)).save(buf, format="GIF")
    return buf.getvalue()


def bmp_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (9, 9, 9)).save(buf, format="BMP")
    return buf.getvalue()


@pytest.mark.parametrize("label,data", [
    ("empty", b""),
    ("text", b"this is plain text, whatever the file name says\n" * 20),
    ("gif renamed", gif_bytes()),
    ("bmp renamed", bmp_bytes()),
    ("html", b"<html><script>alert(1)</script></html>"),
    ("jpeg magic only", b"\xff\xd8\xff\xe0" + b"\x00" * 64),
    ("png magic only", b"\x89PNG\r\n\x1a\n" + b"\x00" * 64),
])
@pytest.mark.parametrize("name", ["holiday.jpg", "holiday.png", "holiday.webp"])
def test_upload_rejects_content_that_is_not_a_photo(app_module, client, label, data, name):
    before = photo_count(app_module)
    stored_before = sum(1 for p in app_module.ORIGINALS_DIR.rglob("*") if p.is_file())
    r = post_photo(client, data, name)
    assert r.status_code == 400, label
    assert r.json()["detail"] == "That file isn't a photo Reverie can use. Choose a JPG, PNG or WebP."
    assert photo_count(app_module) == before
    assert sum(1 for p in app_module.ORIGINALS_DIR.rglob("*") if p.is_file()) == stored_before


@pytest.mark.parametrize("fmt,name", [("JPEG", "a.jpg"), ("PNG", "a.png"), ("WEBP", "a.webp")])
def test_upload_accepts_each_real_photo_format(app_module, client, fmt, name):
    data = encoded(fmt)
    r = post_photo(client, data, name)
    assert r.status_code == 200, r.text
    assert original_path(app_module, r.json()["id"]).read_bytes() == data  # stored byte for byte


def test_upload_size_cap(app_module, client, monkeypatch):
    data = unique_jpeg()
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", len(data) - 1)
    before = photo_count(app_module)
    r = post_photo(client, data)
    assert r.status_code == 413
    assert r.json()["detail"].startswith("That photo is too big for Reverie (over ")
    assert r.json()["detail"].endswith("Save a smaller copy and add that.")
    assert photo_count(app_module) == before

    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", len(data))  # exactly at the cap is fine
    assert post_photo(client, data).status_code == 200


def test_upload_size_cap_stops_reading_a_far_larger_body(app_module, client, monkeypatch):
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 1024)
    before = photo_count(app_module)
    r = post_photo(client, unique_jpeg() + b"\x00" * (3 << 20))
    assert r.status_code == 413
    assert photo_count(app_module) == before


def test_upload_size_cap_default_and_message(app_module, client, monkeypatch):
    if "MEMORIA_MAX_UPLOAD_MB" not in os.environ:
        assert app_module.MAX_UPLOAD_BYTES == 50 * 2**20
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 2 * 2**20)
    r = post_photo(client, unique_jpeg() + b"\x00" * (2 * 2**20))
    assert r.status_code == 413
    assert r.json()["detail"] == ("That photo is too big for Reverie (over 2 MB). "
                                  "Save a smaller copy and add that.")


def test_upload_pixel_budget(app_module, client, monkeypatch):
    assert app_module.MAX_PIXELS == 60_000_000
    data = unique_jpeg((64, 48))
    monkeypatch.setattr(app_module, "MAX_PIXELS", 64 * 48 - 1)
    before = photo_count(app_module)
    r = post_photo(client, data)
    assert r.status_code == 400
    assert r.json()["detail"] == ("That photo has more detail than Reverie can handle. "
                                  "Save a smaller copy and add that.")
    assert photo_count(app_module) == before

    monkeypatch.setattr(app_module, "MAX_PIXELS", 64 * 48)  # exactly on budget is fine
    assert post_photo(client, data).status_code == 200


def test_upload_caption_cap(app_module, client):
    assert app_module.MAX_CAPTION == 300
    before = photo_count(app_module)
    r = post_photo(client, unique_jpeg(), caption="x" * 301)
    assert r.status_code == 400
    assert r.json()["detail"] == "That caption is too long. Keep it under 300 characters."
    assert photo_count(app_module) == before
    ok = post_photo(client, unique_jpeg(), caption="é" * 300)  # counted in characters, not bytes
    assert ok.status_code == 200
    assert photo_row(app_module, ok.json()["id"])["caption"] == "é" * 300


def test_upload_stores_and_inserts_under_the_lock_shared_with_purge(app_module, client, monkeypatch):
    held = []
    real_put = app_module.originals.put

    def put(data, ext):
        held.append(app_module._originals_lock.locked())
        return real_put(data, ext)

    monkeypatch.setattr(app_module.originals, "put", put)
    assert post_photo(client, unique_jpeg()).status_code == 200
    assert held == [True]
    assert not app_module._originals_lock.locked()


def test_a_refused_upload_does_not_keep_the_lock(app_module, client):
    assert post_photo(client, b"not an image").status_code == 400
    assert not app_module._originals_lock.locked()
    assert post_photo(client, unique_jpeg()).status_code == 200


# ---------------------------------------------- upright size, fit, the cloud copy

def exif_jpeg(path: Path, size=(64, 48), orientation=6, paint=None, **save) -> Path:
    """A JPEG as a phone writes it: stored sideways, with an orientation tag and the
    camera's name in its EXIF."""
    im = Image.new("RGB", size, (128, 128, 128))
    if paint:
        paint(im)
    exif = Image.Exif()
    if orientation is not None:
        exif[0x0112] = orientation
    exif[0x010F] = "ReverieTestCam"       # Make
    exif[0x0110] = "Model-With-Serial-42"  # Model
    im.save(path, format="JPEG", exif=exif, quality=95, **save)
    return path


def red_left_blue_right(im):
    w, h = im.size
    im.paste((255, 0, 0), (0, 0, w // 2, h))
    im.paste((0, 0, 255), (w // 2, 0, w, h))


@pytest.mark.parametrize("orientation,expected", [
    (None, (64, 48)), (1, (64, 48)), (2, (64, 48)), (3, (64, 48)), (4, (64, 48)),
    (5, (48, 64)), (6, (48, 64)), (7, (48, 64)), (8, (48, 64)),
])
def test_upright_size_applies_the_exif_rotation(tmp_path, orientation, expected):
    path = exif_jpeg(tmp_path / "p.jpg", orientation=orientation)
    assert video.upright_size(str(path)) == expected


def test_upright_size_of_something_unreadable_is_none(tmp_path):
    (tmp_path / "junk.jpg").write_bytes(b"not an image")
    assert video.upright_size(str(tmp_path / "junk.jpg")) is None
    assert video.upright_size(str(tmp_path / "missing.jpg")) is None


def test_a_sideways_phone_photo_gets_portrait_settings(app_module, client, tmp_path, monkeypatch):
    """Stored landscape, meant to be seen portrait: the take must be portrait too."""
    from backend.generation import preflight
    monkeypatch.setattr(preflight, "gpu_memory_gb", lambda: (100.0, 100.0))  # never probe a real GPU
    data = exif_jpeg(tmp_path / "p.jpg", size=(64, 48), orientation=6,
                     paint=lambda im: im.putdata([tuple(os.urandom(3)) for _ in range(64 * 48)])
                     ).read_bytes()
    photo = new_photo(client, data)
    assert app_module._image_size(photo["id"]) == (48, 64)
    s = client.post("/api/preflight", json={"engine": "sketch", "photo_id": photo["id"]}).json()["settings"]
    assert (s["width"], s["height"]) == (480, 704)
    batch = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch"}).json()
    try:
        assert client.get(f"/api/clips/{batch['clip_id']}").json()["settings"]["height"] == 704
    finally:
        client.delete(f"/api/clips/{batch['clip_id']}")


def test_fit_image_centre_crops_instead_of_stretching():
    # a wide photo: green middle third, red thirds either side
    im = Image.new("RGB", (300, 100), (255, 0, 0))
    im.paste((0, 255, 0), (100, 0, 200, 100))
    out = video.fit_image(im, 100, 100)
    assert out.size == (100, 100)
    for xy in ((2, 2), (97, 2), (50, 50), (2, 97), (97, 97)):
        r, g, b = out.getpixel(xy)
        assert g > 240 and r < 15, xy  # only the middle survives; the sides were cut, not squeezed in
    assert im.size == (300, 100)  # the source image is not changed


def test_fit_image_crops_a_tall_photo_top_and_bottom():
    im = Image.new("RGB", (100, 300), (255, 0, 0))
    im.paste((0, 255, 0), (0, 100, 100, 200))
    out = video.fit_image(im, 100, 100)
    assert out.size == (100, 100) and out.getpixel((50, 3))[1] > 240 and out.getpixel((50, 96))[1] > 240


@pytest.mark.parametrize("size,target", [((64, 48), (704, 480)), ((48, 64), (480, 704)),
                                         ((1000, 1000), (512, 352)), ((30, 20), (352, 512))])
def test_fit_image_always_returns_the_exact_size(size, target):
    assert video.fit_image(Image.new("RGB", size), *target).size == target


def test_cloud_copy_has_no_exif(tmp_path):
    src = exif_jpeg(tmp_path / "in.jpg")
    assert b"ReverieTestCam" in src.read_bytes()  # the test photo really carries it
    out = tmp_path / "out.jpg"
    assert video.cloud_copy(str(src), str(out)) == str(out)
    raw = out.read_bytes()
    assert b"ReverieTestCam" not in raw and b"Model-With-Serial-42" not in raw and b"Exif" not in raw
    with Image.open(out) as copy:
        assert copy.format == "JPEG" and copy.mode == "RGB"
        assert len(copy.getexif()) == 0
        assert "exif" not in copy.info and "icc_profile" not in copy.info


def test_cloud_copy_drops_an_embedded_colour_profile(tmp_path):
    src = exif_jpeg(tmp_path / "in.jpg", icc_profile=b"REVERIE-TEST-PROFILE" * 8)
    assert b"REVERIE-TEST-PROFILE" in src.read_bytes()
    out = tmp_path / "out.jpg"
    video.cloud_copy(str(src), str(out))
    assert b"REVERIE-TEST-PROFILE" not in out.read_bytes()


def test_cloud_copy_drops_an_embedded_comment(tmp_path):
    src = exif_jpeg(tmp_path / "in.jpg", comment=b"taken at 12 Home Street")
    assert b"12 Home Street" in src.read_bytes()
    out = tmp_path / "out.jpg"
    video.cloud_copy(str(src), str(out))
    assert b"12 Home Street" not in out.read_bytes()


def test_cloud_copy_is_upright_for_an_orientation_6_photo(tmp_path):
    # stored 64x48 with red on the left; orientation 6 means "turn a quarter clockwise to view",
    # which puts the stored left edge at the top
    src = exif_jpeg(tmp_path / "in.jpg", size=(64, 48), orientation=6, paint=red_left_blue_right)
    out = tmp_path / "out.jpg"
    video.cloud_copy(str(src), str(out))
    with Image.open(out) as copy:
        assert copy.size == (48, 64) == video.upright_size(str(src))
        assert copy.getexif().get(0x0112) is None  # and no tag that would turn it again
        top, bottom = copy.getpixel((24, 5)), copy.getpixel((24, 58))
    assert top[0] > 200 and top[2] < 60, top
    assert bottom[2] > 200 and bottom[0] < 60, bottom


def test_cloud_copy_is_capped_at_cloud_max_side(tmp_path):
    assert video.CLOUD_MAX_SIDE == 2048
    wide, tall, small = tmp_path / "wide.png", tmp_path / "tall.png", tmp_path / "small.png"
    Image.new("RGB", (2560, 640)).save(wide)
    Image.new("RGB", (640, 2560)).save(tall)
    Image.new("RGBA", (640, 480)).save(small)
    out = tmp_path / "out.jpg"
    for src, expected in ((wide, (2048, 512)), (tall, (512, 2048)), (small, (640, 480))):
        video.cloud_copy(str(src), str(out))
        with Image.open(out) as copy:
            assert copy.size == expected and copy.format == "JPEG"  # scaled, never enlarged


def test_cloud_copy_cap_applies_after_turning_the_photo_upright(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "CLOUD_MAX_SIDE", 32)
    src = exif_jpeg(tmp_path / "in.jpg", size=(64, 48), orientation=6)
    out = tmp_path / "out.jpg"
    video.cloud_copy(str(src), str(out))
    with Image.open(out) as copy:
        assert copy.size == (24, 32)


def test_cloud_copy_never_touches_the_source_file(tmp_path):
    src = exif_jpeg(tmp_path / "in.jpg")
    before = (src.read_bytes(), src.stat().st_mtime_ns)
    video.cloud_copy(str(src), str(tmp_path / "out.jpg"))
    assert (src.read_bytes(), src.stat().st_mtime_ns) == before


# -------------------------------------------------- the fal.ai path, no network

HTTPS_VIDEO = "https://fal.example/files/take.mp4"


@pytest.fixture()
def fal(monkeypatch):
    """A fake fal_client (through sys.modules), a fake clock for the polling loop and a
    fake download. Nothing here can reach the network."""
    state = types.SimpleNamespace(
        uploads=[], submitted=[], polls=0, done_after=0, result={"video": {"url": HTTPS_VIDEO}},
        cancels=0, got=0, downloads=[], sleeps=[], now=1000.0, tick=2.0)

    class Completed:
        pass

    class InProgress:
        pass

    class Handle:
        def status(self):
            state.polls += 1
            done = state.done_after is not None and state.polls > state.done_after
            return Completed() if done else InProgress()

        def cancel(self):
            state.cancels += 1

        def get(self):
            state.got += 1
            return state.result

    def upload_file(path):
        # the temporary copy is gone as soon as the upload returns, so look at it now
        state.uploads.append({"path": path, "bytes": Path(path).read_bytes()})
        return "https://fal.example/uploads/photo.jpg"

    def submit(model, arguments=None):
        state.submitted.append({"model": model, "arguments": arguments})
        return Handle()

    def sleep(seconds):
        state.sleeps.append(seconds)
        state.now += state.tick

    def download(url, out_path, timeout=60.0):
        state.downloads.append((url, out_path))
        Path(out_path).write_bytes(b"video from the cloud")

    client_mod = types.ModuleType("fal_client.client")
    client_mod.Completed = Completed
    mod = types.ModuleType("fal_client")
    mod.upload_file, mod.submit, mod.client = upload_file, submit, client_mod
    monkeypatch.setitem(sys.modules, "fal_client", mod)
    monkeypatch.setitem(sys.modules, "fal_client.client", client_mod)
    monkeypatch.setattr(video, "time", types.SimpleNamespace(monotonic=lambda: state.now, sleep=sleep))
    monkeypatch.setattr(video, "_download", download)
    monkeypatch.setenv("FAL_KEY", "test-key-not-real")
    monkeypatch.delenv("FAL_TIMEOUT_SECONDS", raising=False)
    monkeypatch.delenv("FAL_MODEL", raising=False)
    return state


@pytest.fixture()
def phone_photo(tmp_path) -> Path:
    return exif_jpeg(tmp_path / "original.jpg", size=(64, 48), orientation=6, paint=red_left_blue_right)


def run_fal(image, out, on_stage=None, settings=None, **kw):
    stages = []

    def record(stage, progress=None):
        stages.append((stage, progress))
        if on_stage:
            on_stage(stage, progress)

    result = video._generate_fal(str(image), "she waves", str(out),
                                 settings if settings is not None else {"model": "fal-ai/wan/v2.2-a14b/image-to-video"},
                                 record, kw.get("negative_prompt", "blurry"), kw.get("seed", 77))
    return result, stages


def test_fal_take_end_to_end_with_everything_faked(fal, phone_photo, tmp_path):
    out = tmp_path / "take.part.mp4"
    fal.done_after = 2
    result, stages = run_fal(phone_photo, out)
    assert result == str(out) and out.read_bytes() == b"video from the cloud"
    assert fal.submitted == [{"model": "fal-ai/wan/v2.2-a14b/image-to-video", "arguments": {
        "image_url": "https://fal.example/uploads/photo.jpg", "prompt": "she waves",
        "negative_prompt": "blurry", "seed": 77, "resolution": "720p",
        "aspect_ratio": fal.submitted[0]["arguments"]["aspect_ratio"]}}]
    assert fal.submitted[0]["arguments"]["aspect_ratio"] in ("16:9", "9:16", "1:1")
    assert fal.sleeps == [2, 2] and fal.cancels == 0 and fal.got == 1
    assert fal.downloads == [(HTTPS_VIDEO, str(out))]
    assert stages == [("generating", None)] * 3 + [("encoding", None)]


def test_fal_model_comes_from_the_settings_then_the_environment(fal, phone_photo, tmp_path, monkeypatch):
    monkeypatch.setenv("FAL_MODEL", "fal-ai/from-env")
    run_fal(phone_photo, tmp_path / "a.mp4", settings={"model": "fal-ai/from-settings"})
    run_fal(phone_photo, tmp_path / "b.mp4", settings={})
    assert [s["model"] for s in fal.submitted] == ["fal-ai/from-settings", "fal-ai/from-env"]


def test_fal_is_sent_a_clean_copy_not_the_original_file(fal, phone_photo, tmp_path):
    original = phone_photo.read_bytes()
    run_fal(phone_photo, tmp_path / "take.mp4")
    assert len(fal.uploads) == 1
    sent = fal.uploads[0]
    assert Path(sent["path"]).resolve() != phone_photo.resolve()
    assert phone_photo.parent.resolve() not in Path(sent["path"]).resolve().parents
    assert sent["bytes"] != original
    assert b"ReverieTestCam" not in sent["bytes"] and b"Exif" not in sent["bytes"]
    with Image.open(io.BytesIO(sent["bytes"])) as copy:
        assert copy.format == "JPEG" and copy.size == (48, 64)  # upright
        assert len(copy.getexif()) == 0
    assert not Path(sent["path"]).exists()  # the temporary copy is removed after the upload
    assert phone_photo.read_bytes() == original


def test_fal_without_a_key_sends_nothing(fal, phone_photo, tmp_path, monkeypatch):
    monkeypatch.delenv("FAL_KEY")
    with pytest.raises(RuntimeError, match="FAL_KEY"):
        run_fal(phone_photo, tmp_path / "take.mp4")
    assert fal.uploads == [] and fal.submitted == [] and fal.downloads == []


def test_fal_polling_times_out_past_the_deadline_and_cancels_the_request(fal, phone_photo, tmp_path):
    fal.done_after = None  # the cloud queue never finishes
    fal.tick = 400.0       # each wait moves the clock on 400 s; the default deadline is 900 s
    out = tmp_path / "take.mp4"
    with pytest.raises(TimeoutError, match="did not finish the take in time"):
        run_fal(phone_photo, out)
    assert fal.sleeps == [2, 2, 2]  # 400, 800, 1200 s: the fourth look is past the deadline
    assert fal.cancels == 1 and fal.got == 0
    assert fal.downloads == [] and not out.exists()


def test_fal_deadline_follows_fal_timeout_seconds(fal, phone_photo, tmp_path, monkeypatch):
    monkeypatch.setenv("FAL_TIMEOUT_SECONDS", "5")
    fal.done_after = None
    with pytest.raises(TimeoutError):
        run_fal(phone_photo, tmp_path / "take.mp4")
    assert fal.sleeps == [2, 2, 2] and fal.cancels == 1  # 2, 4, 6 s on the fake clock


@pytest.mark.parametrize("bad", ["soon", "", "0"])
def test_fal_deadline_falls_back_to_the_default_for_a_bad_value(fal, phone_photo, tmp_path, monkeypatch, bad):
    monkeypatch.setenv("FAL_TIMEOUT_SECONDS", bad)
    fal.done_after = None
    fal.tick = 400.0
    with pytest.raises(TimeoutError):
        run_fal(phone_photo, tmp_path / "take.mp4")
    assert len(fal.sleeps) == 3  # 900 s, as when the variable is not set


def test_fal_take_that_finishes_just_inside_the_deadline_is_kept(fal, phone_photo, tmp_path):
    fal.done_after, fal.tick = 2, 400.0
    result, _ = run_fal(phone_photo, tmp_path / "take.mp4")
    assert result and fal.cancels == 0 and len(fal.downloads) == 1


@pytest.mark.parametrize("result", [
    {"video": {"url": "http://fal.example/files/take.mp4"}},   # not https
    {"video": {"url": "file:///etc/passwd"}},
    {"video": {"url": "ftp://fal.example/take.mp4"}},
    {"video": {"url": " https://fal.example/take.mp4"}},
    {"video": {"url": ""}},
    {"video": {"url": None}},
    {"video": {"url": ["https://fal.example/take.mp4"]}},
    {"video": {}},
    {"video": None},
    {"video": "https://fal.example/take.mp4"},
    {"images": [{"url": "https://fal.example/still.png"}]},
    {},
    None,
    ["https://fal.example/take.mp4"],
])
def test_fal_result_without_an_https_video_url_is_rejected(fal, phone_photo, tmp_path, result):
    fal.result = result
    out = tmp_path / "take.mp4"
    with pytest.raises(RuntimeError, match="fal.ai returned no video for this model"):
        run_fal(phone_photo, out)
    assert fal.downloads == [] and not out.exists()


def test_fal_stops_on_cancel_and_cancels_the_cloud_request(fal, phone_photo, tmp_path):
    fal.done_after = None
    calls = []

    def on_stage(stage, progress):
        calls.append(stage)
        if len(calls) == 3:  # the second look at the queue: a stop request has arrived
            raise video.Cancelled()

    out = tmp_path / "take.mp4"
    with pytest.raises(video.Cancelled):
        run_fal(phone_photo, out, on_stage=on_stage)
    assert fal.cancels == 1 and fal.got == 0
    assert fal.sleeps == [2]  # it did not wait again after being told to stop
    assert fal.downloads == [] and not out.exists()


def test_fal_cancel_before_anything_is_sent_uploads_nothing(fal, phone_photo, tmp_path):
    def on_stage(stage, progress):
        raise video.Cancelled()

    with pytest.raises(video.Cancelled):
        run_fal(phone_photo, tmp_path / "take.mp4", on_stage=on_stage)
    assert fal.uploads == [] and fal.submitted == []


def test_fal_a_failing_cancel_call_does_not_hide_the_timeout(fal, phone_photo, tmp_path, monkeypatch):
    fal.done_after, fal.tick = None, 1000.0
    real_submit = sys.modules["fal_client"].submit

    def submit(model, arguments=None):
        handle = real_submit(model, arguments=arguments)

        def cancel():
            fal.cancels += 1
            raise ConnectionError("fal.ai unreachable")

        handle.cancel = cancel
        return handle

    monkeypatch.setattr(sys.modules["fal_client"], "submit", submit)
    with pytest.raises(TimeoutError):
        run_fal(phone_photo, tmp_path / "take.mp4")
    assert fal.cancels == 1


class FakeReply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_download_uses_a_timeout_and_writes_the_file(tmp_path, monkeypatch):
    import urllib.request
    asked = []

    def urlopen(url, timeout=None):
        asked.append((url, timeout))
        return FakeReply(b"v" * 5000)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    out = tmp_path / "take.mp4"
    video._download(HTTPS_VIDEO, str(out))
    assert asked == [(HTTPS_VIDEO, 60.0)]
    assert out.read_bytes() == b"v" * 5000


def test_download_stops_at_the_size_cap(tmp_path, monkeypatch):
    import urllib.request
    assert video.MAX_VIDEO_BYTES == 500 * 2**20
    monkeypatch.setattr(video, "MAX_VIDEO_BYTES", 1000)
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=None: FakeReply(b"v" * 1001))
    with pytest.raises(RuntimeError, match="larger than expected"):
        video._download(HTTPS_VIDEO, str(tmp_path / "big.mp4"))
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=None: FakeReply(b"v" * 1000))
    video._download(HTTPS_VIDEO, str(tmp_path / "ok.mp4"))  # exactly at the cap is fine
    assert (tmp_path / "ok.mp4").stat().st_size == 1000


# ------------------------------------------ the fal.ai path through the job runner

@pytest.fixture()
def restore_take(app_module, client):
    """A queued cloud take of a sideways phone photo; its rows and files go afterwards."""
    made = {}

    def _make(tmp_path):
        data = exif_jpeg(tmp_path / "p.jpg", size=(64, 48), orientation=6,
                         paint=lambda im: im.putdata([tuple(os.urandom(3)) for _ in range(64 * 48)])
                         ).read_bytes()
        photo = new_photo(client, data)
        r = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "restore"})
        assert r.status_code == 200, r.text
        made.update(photo_id=photo["id"], clip_id=r.json()["clip_id"])
        return made

    yield _make
    app_module._cancel_requested.clear()
    if made:
        with app_module.db() as conn:
            conn.execute("DELETE FROM clips WHERE photo_id=?", (made["photo_id"],))
        for f in app_module.CLIPS_DIR.glob(f"{made['clip_id']}*"):
            f.unlink()


def clip_row(app_module, clip_id):
    with app_module.db() as conn:
        return conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()


def test_cloud_take_through_run_job_never_sends_the_stored_original(app_module, fal, restore_take, tmp_path):
    take = restore_take(tmp_path)
    original = original_path(app_module, take["photo_id"])
    before = original.read_bytes()
    app_module.run_job(take["clip_id"])
    row = clip_row(app_module, take["clip_id"])
    assert row["status"] == "done", row["error_detail"]
    assert row["filename"] == f"{take['clip_id']}.mp4"
    sent = fal.uploads[0]
    assert not app_module.originals.contains(sent["path"])
    assert sent["bytes"] != before and b"ReverieTestCam" not in sent["bytes"]
    assert b"ReverieTestCam" in before and original.read_bytes() == before
    # the download went to the part file, which was then renamed
    assert fal.downloads == [(HTTPS_VIDEO, str(app_module.CLIPS_DIR / f"{take['clip_id']}.part.mp4"))]
    assert (app_module.CLIPS_DIR / f"{take['clip_id']}.mp4").read_bytes() == b"video from the cloud"
    # finished in no time on the fake clock: keep later tests' observed pace realistic
    with app_module.db() as conn:
        conn.execute("UPDATE clips SET started_at = finished_at - 60 WHERE id=?", (take["clip_id"],))


def test_cloud_take_that_times_out_fails_with_a_plain_sentence(app_module, fal, restore_take, tmp_path):
    take = restore_take(tmp_path)
    fal.done_after, fal.tick = None, 1000.0
    app_module.run_job(take["clip_id"])
    row = clip_row(app_module, take["clip_id"])
    assert row["status"] == "failed"
    assert row["error"].startswith("fal.ai took too long over this take, so Reverie stopped waiting")
    assert "fal.ai may still charge for it" in row["error"]
    assert row["error_detail"] == "CloudTooSlow: fal.ai did not finish the take in time"
    # a connection that timed out is still about the connection
    assert errors.friendly(TimeoutError("x"), {"backend": "fal"}).startswith("Reverie couldn't reach fal.ai.")
    assert fal.cancels == 1
    assert list(app_module.CLIPS_DIR.glob(f"{take['clip_id']}*")) == []


def test_cloud_take_with_an_insecure_video_url_fails_and_downloads_nothing(app_module, fal, restore_take,
                                                                          tmp_path):
    take = restore_take(tmp_path)
    fal.result = {"video": {"url": "http://fal.example/files/take.mp4"}}
    app_module.run_job(take["clip_id"])
    row = clip_row(app_module, take["clip_id"])
    assert row["status"] == "failed" and row["error"] == errors.GENERIC
    assert fal.downloads == []
    assert list(app_module.CLIPS_DIR.glob(f"{take['clip_id']}*")) == []


def test_cloud_take_cancelled_while_waiting_ends_cancelled(app_module, client, fal, restore_take, tmp_path,
                                                           monkeypatch):
    take = restore_take(tmp_path)
    fal.done_after = None
    real_sleep = video.time.sleep

    def sleep(seconds):  # the person presses Stop while the worker waits on the cloud queue
        real_sleep(seconds)
        if len(fal.sleeps) == 1:
            r = client.post(f"/api/clips/{take['clip_id']}/cancel")
            assert r.json() == {"ok": True, "cancelled": [], "stopping": [take["clip_id"]]}

    monkeypatch.setattr(video.time, "sleep", sleep)
    app_module.run_job(take["clip_id"])
    row = clip_row(app_module, take["clip_id"])
    assert row["status"] == "cancelled" and row["error"] is None
    # it stopped at the very next look at the queue, without waiting again
    assert fal.cancels == 1 and fal.downloads == [] and fal.sleeps == [2]
    assert list(app_module.CLIPS_DIR.glob(f"{take['clip_id']}*")) == []
    assert app_module._cancel_requested == set()


# --------------------------------------------------- purge: rows first, then files

def set_aside(client, *photos):
    for p in photos:
        assert client.delete(f"/api/photos/{p['id']}").status_code == 200


def test_purge_deletes_rows_before_any_file(app_module, client, monkeypatch):
    a, b = new_photo(client), new_photo(client)
    paths = {p["id"]: original_path(app_module, p["id"]) for p in (a, b)}
    set_aside(client, a, b)
    real_delete = app_module.originals.delete_original
    seen = []

    def watching(rel):
        # a separate connection: it sees only what has been committed
        seen.append({"rows": [photo_row(app_module, p["id"]) is not None for p in (a, b)],
                     "files": sum(p.exists() for p in paths.values()),
                     "locked": app_module._originals_lock.locked()})
        return real_delete(rel)

    monkeypatch.setattr(app_module.originals, "delete_original", watching)
    r = purge(client, [a["id"], b["id"]], 2)
    assert r.status_code == 200
    assert r.json() == {"ok": True, "photos_lost": 2, "files_deleted": 2, "files_left_behind": 0}
    assert seen == [{"rows": [False, False], "files": 2, "locked": True},
                    {"rows": [False, False], "files": 1, "locked": True}]
    assert not any(p.exists() for p in paths.values())
    assert not app_module._originals_lock.locked()


def test_purge_file_failure_leaves_a_stray_file_but_no_row_pointing_at_nothing(app_module, client,
                                                                              monkeypatch):
    a, b, c = new_photo(client), new_photo(client), new_photo(client)
    rels = {p["id"]: photo_row(app_module, p["id"])["original"] for p in (a, b, c)}
    paths = {pid: app_module.originals.path(rel) for pid, rel in rels.items()}
    set_aside(client, a, b, c)
    real_delete = app_module.originals.delete_original
    stuck = rels[sorted(rels)[1]]  # the purge works through the ids in sorted order

    def failing(rel):
        if rel == stuck:
            raise PermissionError(13, "Permission denied")
        return real_delete(rel)

    monkeypatch.setattr(app_module.originals, "delete_original", failing)
    r = purge(client, list(rels), 3)
    monkeypatch.undo()
    try:
        assert r.status_code == 200
        assert r.json() == {"ok": True, "photos_lost": 3, "files_deleted": 2, "files_left_behind": 1}
        # every row is gone, including the one whose file would not go ...
        assert [photo_row(app_module, pid) for pid in rels] == [None, None, None]
        # ... so no remaining photo points at a file that was deleted
        with app_module.db() as conn:
            for row in conn.execute("SELECT id, original FROM photos WHERE original IS NOT NULL"):
                assert app_module.originals.path(row["original"]).exists(), row["id"]
        left = [pid for pid, p in paths.items() if p.exists()]
        assert left == [pid for pid, rel in rels.items() if rel == stuck]
        pending = [p["id"] for p in client.get("/api/originals/pending").json()["photos"]]
        assert not set(rels) & set(pending)
        assert all(client.post(f"/api/photos/{pid}/restore").status_code == 404 for pid in rels)
    finally:
        real_delete(stuck)  # tidy the stray file


def test_purge_that_is_refused_deletes_no_row_and_no_file(app_module, client, monkeypatch):
    gone, live = new_photo(client), new_photo(client)
    set_aside(client, gone)
    called = []
    monkeypatch.setattr(app_module.originals, "delete_original", called.append)
    assert purge(client, [gone["id"], live["id"]], 2).status_code == 400  # one is not set aside
    assert purge(client, [gone["id"]], 2).status_code == 409             # wrong count
    assert purge(client, [], 0).status_code == 400                       # nothing chosen
    assert called == []
    assert photo_row(app_module, gone["id"]) is not None and photo_row(app_module, live["id"]) is not None
    assert original_path(app_module, gone["id"]).exists()
    assert not app_module._originals_lock.locked()


def test_an_original_still_used_by_another_photo_is_not_deleted_or_counted(app_module, client, monkeypatch):
    data = unique_jpeg()
    a, b = new_photo(client, data), new_photo(client, data, again=True)
    shared = original_path(app_module, a["id"])
    set_aside(client, a)
    called = []
    monkeypatch.setattr(app_module.originals, "delete_original", called.append)
    r = purge(client, [a["id"]], 1)
    assert r.json() == {"ok": True, "photos_lost": 1, "files_deleted": 0, "files_left_behind": 0}
    assert called == [] and shared.exists()
    assert client.get(b["url"]).status_code == 200


# ----------------------------------------------- purge: an adopted legacy photo

@pytest.fixture()
def legacy(app_module):
    """Photos uploaded before content addressing: a file in data/photos and a row with
    no original, adopted the way startup does it."""
    files, ids = [], []

    def _make(count=1):
        name = f"lg{uuid.uuid4().hex[:10]}.jpg"
        path = app_module.PHOTOS_DIR / name
        path.write_bytes(unique_jpeg())
        files.append(path)
        made = []
        with app_module.db() as conn:
            for _ in range(count):
                pid = "lg" + uuid.uuid4().hex[:10]
                conn.execute("INSERT INTO photos (id, filename, caption, created_at) VALUES (?,?,?,?)",
                             (pid, name, "from the old days", 1.0))
                made.append(pid)
        ids.extend(made)
        app_module.adopt_legacy_photos()
        return path, made

    yield _make
    with app_module.db() as conn:
        for pid in ids:
            row = conn.execute("SELECT original FROM photos WHERE id=?", (pid,)).fetchone()
            conn.execute("DELETE FROM photos WHERE id=?", (pid,))
            if row and row["original"] and not conn.execute(
                    "SELECT 1 FROM photos WHERE original=?", (row["original"],)).fetchone():
                app_module.originals.delete_original(row["original"])
    for f in files:
        f.unlink(missing_ok=True)


def test_purge_removes_an_adopted_legacy_photos_first_copy_too(app_module, client, legacy):
    legacy_file, (pid,) = legacy()
    row = photo_row(app_module, pid)
    adopted = app_module.originals.path(row["original"])
    assert adopted.read_bytes() == legacy_file.read_bytes()  # adoption copied it; both exist
    assert client.get(f"/media/photos/{legacy_file.name}").status_code == 200

    assert client.delete(f"/api/photos/{pid}").status_code == 200
    assert legacy_file.exists() and adopted.exists()  # setting aside deletes neither
    r = purge(client, [pid], 1)
    assert r.status_code == 200
    assert r.json() == {"ok": True, "photos_lost": 1, "files_deleted": 1, "files_left_behind": 0}
    assert photo_row(app_module, pid) is None
    assert not adopted.exists()
    assert not legacy_file.exists()  # no copy of a purged photo is left on disk
    assert client.get(f"/media/photos/{legacy_file.name}").status_code == 404


def test_purge_keeps_a_legacy_copy_another_photo_row_still_uses(app_module, client, legacy):
    legacy_file, (first, second) = legacy(count=2)
    adopted = app_module.originals.path(photo_row(app_module, first)["original"])
    for pid in (first, second):
        assert client.delete(f"/api/photos/{pid}").status_code == 200

    r = purge(client, [first], 1)
    assert r.json() == {"ok": True, "photos_lost": 1, "files_deleted": 0, "files_left_behind": 0}
    assert legacy_file.exists() and adopted.exists()  # the second row can still be restored
    assert client.post(f"/api/photos/{second}/restore").status_code == 200
    assert client.get(f"/media/originals/{photo_row(app_module, second)['original']}").status_code == 200

    assert client.delete(f"/api/photos/{second}").status_code == 200
    r = purge(client, [second], 1)
    assert r.json() == {"ok": True, "photos_lost": 1, "files_deleted": 1, "files_left_behind": 0}
    assert not legacy_file.exists() and not adopted.exists()


def test_purge_reports_a_legacy_copy_it_could_not_delete(app_module, client, legacy, monkeypatch):
    legacy_file, (pid,) = legacy()
    adopted = app_module.originals.path(photo_row(app_module, pid)["original"])
    assert client.delete(f"/api/photos/{pid}").status_code == 200
    real_unlink = Path.unlink

    def stuck(self, *a, **k):
        if self == legacy_file:
            raise PermissionError(13, "Permission denied")
        return real_unlink(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", stuck)
    r = purge(client, [pid], 1)
    monkeypatch.undo()
    assert r.status_code == 200
    assert r.json() == {"ok": True, "photos_lost": 1, "files_deleted": 1, "files_left_behind": 1}
    assert photo_row(app_module, pid) is None and not adopted.exists()
    assert legacy_file.exists()  # the stray the response told the caller about


def test_purging_an_ordinary_photo_touches_nothing_in_the_legacy_folder(app_module, client, legacy):
    legacy_file, _ = legacy()
    photo = new_photo(client)
    before = sorted(p.name for p in app_module.PHOTOS_DIR.iterdir())
    set_aside(client, photo)
    assert purge(client, [photo["id"]], 1).json()["files_left_behind"] == 0
    assert sorted(p.name for p in app_module.PHOTOS_DIR.iterdir()) == before
    assert legacy_file.exists()


def test_each_cloud_model_gets_the_inputs_it_accepts(monkeypatch):
    """Shapes read from fal.ai's published schemas on 2026-12-05: Wan has no duration field,
    Kling wants duration as a string and has no seed."""
    from backend.generation import video
    monkeypatch.delenv("FAL_RESOLUTION", raising=False)
    wan = video._fal_arguments(video.DEFAULT_FAL_MODEL, "https://x/p.jpg", "she waves", "blurry", 7)
    assert wan == {"image_url": "https://x/p.jpg", "prompt": "she waves", "negative_prompt": "blurry",
                   "seed": 7, "resolution": "720p"}
    monkeypatch.setenv("FAL_RESOLUTION", "480p")
    assert video._fal_arguments(video.DEFAULT_FAL_MODEL, "u", "p", "", 7) == {
        "image_url": "u", "prompt": "p", "seed": 7, "resolution": "480p"}
    kling = video._fal_arguments("fal-ai/kling-video/v2.1/standard/image-to-video", "u", "p", "n", 7)
    assert kling == {"image_url": "u", "prompt": "p", "negative_prompt": "n", "duration": "5"}
    assert video._fal_arguments("someone/other-model", "u", "p", "n", 7) == {
        "image_url": "u", "prompt": "p", "negative_prompt": "n", "seed": 7}


def test_a_retired_cloud_model_gets_a_plain_sentence():
    from backend.generation import errors
    class FalClientHTTPError(Exception):
        pass
    said = errors.friendly(FalClientHTTPError('Application "wan-i2v" not found'), {"backend": "fal"})
    assert said.startswith("The cloud model Restore is set to use is no longer offered by fal.ai.")
    assert "FAL_MODEL" in said and "Sketch" in said


def test_a_take_the_cloud_checker_refuses_gets_a_plain_sentence():
    from backend.generation import errors
    class FalClientHTTPError(Exception):
        pass
    raw = ("[{'loc': ['body', 'prompt'], 'msg': 'The content could not be processed because it "
           "contained material flagged by a content checker.', 'type': 'value_error'}]")
    said = errors.friendly(FalClientHTTPError(raw), {"backend": "fal"})
    assert said.startswith("fal.ai's content checker turned this one down")
    assert "Sketch" in said and "value_error" not in said


@pytest.mark.parametrize("size, want", [((1536, 2048), "9:16"), ((4284, 5712), "9:16"), ((2048, 1536), "16:9"),
                                        ((1408, 960), "16:9"), ((1000, 1000), "1:1"), ((1100, 1000), "1:1"),
                                        ((900, 1000), "1:1"), ((2048, 870), "16:9"), ((0, 0), "16:9")])
def test_the_cloud_is_told_a_shape_it_can_make(size, want, monkeypatch):
    """'auto' failed for a 3:4 phone photo: fal.ai resolved it to 816x1104 and refused (2026-12-05)."""
    from backend.generation import video
    monkeypatch.delenv("FAL_RESOLUTION", raising=False)
    assert video._fal_aspect(*size) == want
    args = video._fal_arguments(video.DEFAULT_FAL_MODEL, "u", "p", "n", 7, size)
    assert args["aspect_ratio"] == want
    assert "aspect_ratio" not in video._fal_arguments("fal-ai/kling-video/v2.1/standard/image-to-video", "u", "p", "n", 7, size)


def test_a_request_the_cloud_rejects_gets_a_plain_sentence():
    from backend.generation import errors
    class FalClientHTTPError(Exception):
        pass
    raw = ("[{'loc': ['body', 'aspect_ratio'], 'msg': \"The resolved output size 816x1104 is not supported by "
           "this distributed GPU endpoint.\", 'type': 'value_error'}]")
    said = errors.friendly(FalClientHTTPError(raw), {"backend": "fal"})
    assert said.startswith("fal.ai didn't accept the request Reverie sent") and "Sketch" in said
    assert "value_error" not in said and "816" not in said
