"""Sideways phone photos keep the right video shape (spec 2026-12-22_0755)."""
import base64
import io
import sys
import types
from pathlib import Path

import pytest

from backend.generation import describe, upright, video

RED, BLUE = (220, 30, 30), (30, 30, 220)


def _photo(path: Path, orientation: int | None, size=(64, 48), fmt="JPEG") -> Path:
    """A photo stored as `size`, red on its stored left half, with an orientation note."""
    from PIL import Image
    im = Image.new("RGB", size, BLUE)
    im.paste(RED, (0, 0, size[0] // 2, size[1]))
    exif = Image.Exif()
    if orientation is not None:
        exif[upright.ORIENTATION] = orientation
        exif[0x010F] = "PhoneMaker"
    im.save(path, format=fmt, exif=exif, **({"quality": 95} if fmt == "JPEG" else {}))
    return path


def _is(pixel, colour):
    return all(abs(a - b) < 40 for a, b in zip(pixel, colour))


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
@pytest.mark.parametrize("orientation", [None, 1, 2, 3, 4, 5, 6, 7, 8])
def test_size_matches_what_a_person_sees(tmp_path, orientation, fmt):
    from PIL import Image, ImageOps
    p = _photo(tmp_path / "p", orientation, fmt=fmt)
    with Image.open(p) as im:
        seen = ImageOps.exif_transpose(im).size
    assert upright.size(p) == seen == upright.load(p).size
    assert upright.needs_turning(p) == (orientation not in (None, 1))


def test_nonsense_orientation_counts_as_upright(tmp_path):
    p = _photo(tmp_path / "p.jpg", 77)
    assert upright.size(p) == (64, 48) and not upright.needs_turning(p)


def test_unreadable_photo_needs_no_turning(tmp_path):
    p = tmp_path / "p.jpg"
    p.write_bytes(b"not a photo")
    assert upright.needs_turning(p) is False


@pytest.mark.parametrize("orientation,stored,standard,small", [
    (6, (64, 48), (480, 704), (352, 512)),    # held upright, stored on its side
    (8, (64, 48), (480, 704), (352, 512)),
    (6, (48, 64), (704, 480), (512, 352)),    # a landscape picture stored upright
    (3, (64, 48), (704, 480), (512, 352)),    # upside down: same shape
    (None, (64, 48), (704, 480), (512, 352)),
    (None, (48, 64), (480, 704), (352, 512)),
])
def test_video_shape_follows_the_photo_as_seen(tmp_path, orientation, stored, standard, small):
    p = _photo(tmp_path / "p.jpg", orientation, size=stored)
    for name, want in (("standard", standard), ("small", small)):
        s = video.resolve_settings(upright.size(p), "local", size=name)
        assert (s["width"], s["height"]) == want


def test_suggestion_sees_the_photo_the_right_way_up(tmp_path):
    from PIL import Image
    p = _photo(tmp_path / "p.jpg", 6)  # turning 6 clockwise puts the stored left on top
    im = Image.open(io.BytesIO(base64.b64decode(describe._image_b64(str(p)))))
    assert im.size == (48, 64)
    assert _is(im.getpixel((24, 5)), RED) and _is(im.getpixel((24, 58)), BLUE)


@pytest.fixture()
def fake_fal(monkeypatch):
    """Stands in for fal_client; records each uploaded file while it still exists."""
    from PIL import Image
    calls = types.SimpleNamespace(uploads=[], fail=False)

    def upload_file(path):
        with Image.open(path) as im:
            calls.uploads.append({"path": path, "size": im.size, "exif": dict(im.getexif()),
                                  "top": im.convert("RGB").getpixel((im.width // 2, 4))})
        if calls.fail:
            raise ConnectionError("reset")
        return "https://example.invalid/photo.jpg"

    result = {"video": {"url": "https://example.invalid/clip.mp4"}}
    monkeypatch.setitem(sys.modules, "fal_client", types.SimpleNamespace(
        upload_file=upload_file,
        submit=lambda model, arguments: types.SimpleNamespace(get=lambda: result)))
    monkeypatch.setenv("FAL_KEY", "test")
    monkeypatch.setattr("urllib.request.urlretrieve",
                        lambda url, out: Path(out).write_bytes(b"clip"))
    return calls


def test_restore_uploads_an_upright_copy(tmp_path, fake_fal):
    p = _photo(tmp_path / "p.jpg", 6)
    before = p.read_bytes()
    video.generate(str(p), "x", str(tmp_path / "out.mp4"), "fal", exact=True)
    up, = fake_fal.uploads
    assert up["size"] == (48, 64) and _is(up["top"], RED)
    assert up["exif"] == {}                       # nothing left to turn it a second time
    assert not Path(up["path"]).parent.exists()   # the copy is gone
    assert p.read_bytes() == before


def test_restore_uploads_an_upright_photo_as_stored(tmp_path, fake_fal):
    p = _photo(tmp_path / "p.jpg", None)
    video.generate(str(p), "x", str(tmp_path / "out.mp4"), "fal", exact=True)
    assert fake_fal.uploads[0]["path"] == str(p)


def test_failed_upload_leaves_no_copy(tmp_path, fake_fal):
    fake_fal.fail = True
    p = _photo(tmp_path / "p.jpg", 8)
    with pytest.raises(ConnectionError):
        video.generate(str(p), "x", str(tmp_path / "out.mp4"), "fal", exact=True)
    assert not Path(fake_fal.uploads[0]["path"]).parent.exists()


def test_sideways_upload_is_queued_and_checked_as_portrait(tmp_path, app_module, client):
    p = _photo(tmp_path / "p.jpg", 6)
    photo = client.post("/api/photos", files={"file": ("p.jpg", p.read_bytes(), "image/jpeg")}).json()
    check = client.post("/api/preflight", json={"engine": "sketch", "photo_id": photo["id"]}).json()
    assert (check["settings"]["width"], check["settings"]["height"]) == (480, 704)
    take = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch"}).json()
    s = client.get(f"/api/clips/{take['clip_id']}").json()["settings"]
    assert (s["width"], s["height"]) == (480, 704)
