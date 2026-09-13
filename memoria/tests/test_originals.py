"""Improvement 3: no code path can modify or silently delete an uploaded original."""
import hashlib
import os
import stat
import subprocess
from pathlib import Path

import pytest

from backend.originals import sha256_file
from tests.conftest import make_jpeg


def _row(app_module, photo_id):
    with app_module.db() as conn:
        return conn.execute("SELECT * FROM photos WHERE id=?", (photo_id,)).fetchone()


def _ffmpeg():
    from backend.generation import style
    return style._ffmpeg_exe()


def test_upload_is_content_addressed_and_read_only(app_module, upload):
    data = make_jpeg((10, 200, 30))
    photo = upload(color=(10, 200, 30))
    row = _row(app_module, photo["id"])
    path = app_module.originals.path(row["original"])
    assert row["sha256"] == hashlib.sha256(data).hexdigest() == photo["sha256"]
    assert path.name == f"{row['sha256']}.jpg" and path.parent.name == row["sha256"][:2]
    assert path.is_relative_to(app_module.ORIGINALS_DIR.resolve())
    assert not path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
    assert photo["url"] == f"/media/originals/{row['original']}"


def test_reupload_reuses_file_without_rewriting(app_module, upload):
    a = upload(color=(1, 2, 3))
    path = app_module.originals.path(_row(app_module, a["id"])["original"])
    before = path.stat()
    b = upload(color=(1, 2, 3))
    assert _row(app_module, b["id"])["original"] == _row(app_module, a["id"])["original"]
    after = path.stat()
    assert (before.st_ino, before.st_mtime_ns) == (after.st_ino, after.st_mtime_ns)


@pytest.mark.skipif(_ffmpeg() is None, reason="ffmpeg not available")
def test_full_generation_run_leaves_original_hash_unchanged(app_module, client, upload, monkeypatch):
    """Upload -> animate with an era -> worker job (generation + ffmpeg era chain) -> keep.
    The fake backend reads the photo like a model would and renders a real mp4 from it;
    the era chain is the production ffmpeg pass."""
    from backend.generation import video

    photo = upload(color=(200, 150, 90), size=(96, 64))
    original = app_module.originals.path(_row(app_module, photo["id"])["original"])
    before = sha256_file(original)

    def render_from_photo(image_path, prompt, out_path, backend="local", *, settings=None,
                          on_stage=None, report=None, **_):
        on_stage("generating", 0.5)
        subprocess.run([_ffmpeg(), "-y", "-loop", "1", "-i", image_path, "-t", "0.5",
                        "-vf", "scale=96:64", "-pix_fmt", "yuv420p", out_path],
                       check=True, capture_output=True)
        on_stage("encoding")
        return out_path

    from backend.generation import style
    styled = []
    real_apply = style.apply_era
    monkeypatch.setattr(style, "apply_era", lambda path, era: styled.append(real_apply(path, era)) or styled[-1])
    monkeypatch.setattr(video, "generate", render_from_photo)
    batch = client.post(f"/api/photos/{photo['id']}/animate",
                        json={"engine": "sketch", "era": "Kodachrome 60s–70s", "takes": 2}).json()
    for cid in batch["clip_ids"]:
        app_module.run_job(cid)
    takes = client.get(f"/api/batches/{batch['batch_id']}").json()["takes"]
    assert [t["status"] for t in takes] == ["done", "done"], takes
    assert styled == [True, True]  # the real ffmpeg era chain ran on both takes
    for cid in batch["clip_ids"]:
        clip = app_module.CLIPS_DIR / f"{cid}.mp4"
        assert clip.stat().st_size > 0
        assert not app_module.originals.contains(clip)
    assert client.post(f"/api/clips/{batch['clip_ids'][0]}/keep").status_code == 200
    client.delete(f"/api/clips/{batch['clip_ids'][1]}")

    assert sha256_file(original) == before
    assert original.stat().st_mode & 0o222 == 0


def test_era_restyle_refuses_an_original(app_module, upload):
    from backend.generation import style

    photo = upload(color=(5, 5, 250))
    original = app_module.originals.path(_row(app_module, photo["id"])["original"])
    before = sha256_file(original)
    assert style.apply_era(str(original), "90s camcorder") is False
    assert sha256_file(original) == before


def test_derivatives_cannot_target_the_originals_store(app_module):
    with pytest.raises(PermissionError):
        app_module.originals.guard_derivative(app_module.ORIGINALS_DIR / "ab" / "x.mp4")
    with pytest.raises(PermissionError):
        app_module.originals.path("../clips/escape.mp4")
    app_module.originals.guard_derivative(app_module.CLIPS_DIR / "fine.mp4")


def test_delete_is_two_step(app_module, client, upload, monkeypatch):
    from backend.generation import video

    photo = upload(color=(90, 90, 10))
    original = app_module.originals.path(_row(app_module, photo["id"])["original"])

    def fake(image_path, prompt, out_path, backend="local", **_):
        Path(out_path).write_bytes(b"clip")
        return out_path

    monkeypatch.setattr(video, "generate", fake)
    batch = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch"}).json()
    app_module.run_job(batch["clip_id"])
    clip = app_module.CLIPS_DIR / f"{batch['clip_id']}.mp4"
    assert clip.exists()

    # step one: derivatives go now, the original stays
    r = client.delete(f"/api/photos/{photo['id']}").json()
    assert r["derivatives_removed"] == 1 and r["original_kept"] is True
    assert not clip.exists() and original.exists()
    assert photo["id"] not in [p["id"] for p in client.get("/api/photos").json()]
    pending = client.get("/api/originals/pending").json()
    assert photo["id"] in [p["id"] for p in pending["photos"]]

    # purge without the right count is refused and deletes nothing
    for bad in (0, 2, 99):
        rr = client.post("/api/originals/purge", json={"photo_ids": [photo["id"]], "confirm_count": bad})
        assert rr.status_code == 409 and "1 original photo" in rr.json()["detail"]
        assert original.exists()

    # a photo still in the shoebox can't be purged at all
    live = upload(color=(1, 99, 1))
    rr = client.post("/api/originals/purge", json={"photo_ids": [live["id"]], "confirm_count": 1})
    assert rr.status_code == 400
    assert app_module.originals.path(_row(app_module, live["id"])["original"]).exists()

    # confirmed: now it's gone
    rr = client.post("/api/originals/purge", json={"photo_ids": [photo["id"]], "confirm_count": 1})
    assert rr.status_code == 200 and rr.json()["photos_lost"] == 1
    assert not original.exists() and _row(app_module, photo["id"]) is None


def test_purge_keeps_a_file_another_photo_still_uses(app_module, client, upload):
    a = upload(color=(33, 44, 55))
    b = upload(color=(33, 44, 55))
    shared = app_module.originals.path(_row(app_module, a["id"])["original"])
    client.delete(f"/api/photos/{a['id']}")
    r = client.post("/api/originals/purge", json={"photo_ids": [a["id"]], "confirm_count": 1}).json()
    assert r["files_deleted"] == 0 and shared.exists()
    assert b["id"] in [p["id"] for p in client.get("/api/photos").json()]


def test_restore_brings_a_set_aside_photo_back(app_module, client, upload):
    photo = upload(color=(120, 7, 7))
    client.delete(f"/api/photos/{photo['id']}")
    assert client.post(f"/api/photos/{photo['id']}/restore").status_code == 200
    assert photo["id"] in [p["id"] for p in client.get("/api/photos").json()]


def test_legacy_uploads_are_copied_not_moved(app_module):
    data = make_jpeg((77, 66, 55))
    legacy = app_module.PHOTOS_DIR / "legacy123.jpg"
    legacy.write_bytes(data)
    with app_module.db() as conn:
        conn.execute("INSERT INTO photos (id, filename, caption, created_at) VALUES (?,?,?,?)",
                     ("legacy123", legacy.name, "", 0.0))
    app_module.adopt_legacy_photos()
    row = _row(app_module, "legacy123")
    assert row["sha256"] == hashlib.sha256(data).hexdigest()
    assert app_module.originals.path(row["original"]).read_bytes() == data
    assert legacy.read_bytes() == data  # the legacy file is left in place
