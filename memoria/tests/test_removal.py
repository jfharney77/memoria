"""Removing photos without losing more than was meant (specs 2027-01-01_205*):
the chosen clip waits with a set-aside photo until a purge, a purge touches only the photos
it names, and GET /api/originals/pending gives the Set aside screen what it shows."""
import time
from pathlib import Path

import pytest

from tests.test_api_photos import animate, clip_rows, fake_video, listed, new_photo, original_path, photo_row  # noqa: F401


@pytest.fixture()
def kept_photo(app_module, client, fake_video):  # noqa: F811
    """A photo with three finished takes, the second one kept."""
    def _make(caption="kept"):
        photo = new_photo(client, caption=caption)
        ids = animate(client, photo["id"], takes=3)["clip_ids"]
        for cid in ids:
            app_module.run_job(cid)
        assert client.post(f"/api/clips/{ids[1]}/keep").status_code == 200
        return photo["id"], ids
    return _make


def clip_file(app_module, cid) -> Path:
    return app_module.CLIPS_DIR / f"{cid}.mp4"


def purge(client, *ids, count=None):
    return client.post("/api/originals/purge",
                       json={"photo_ids": list(ids), "confirm_count": len(ids) if count is None else count})


def pending(client, pid):
    return next((p for p in client.get("/api/originals/pending").json()["photos"] if p["id"] == pid), None)


def test_remove_then_restore_brings_the_same_clip_back(app_module, client, kept_photo):
    pid, (a, b, c) = kept_photo()
    clip_file(app_module, b).write_bytes(b"the chosen one")
    r = client.delete(f"/api/photos/{pid}").json()
    assert r["clip_kept"] is True and r["derivatives_removed"] == 2
    assert [row["id"] for row in clip_rows(app_module, pid)] == [b]
    assert not clip_file(app_module, a).exists() and not clip_file(app_module, c).exists()
    assert clip_file(app_module, b).read_bytes() == b"the chosen one"
    assert listed(client, pid) is None

    assert client.post(f"/api/photos/{pid}/restore").status_code == 200
    back = listed(client, pid)
    assert back["kept_clip"]["id"] == b and not back["developing"]
    assert client.get(back["kept_clip"]["url"]).content == b"the chosen one"


def test_purge_removes_the_waiting_clip_with_its_copies_and_nothing_else(app_module, client, kept_photo):
    gone, (_, gone_clip, _) = kept_photo("gone")
    waits, (_, waiting_clip, _) = kept_photo("waits")
    live, live_ids = kept_photo("live")
    for pid in (gone, waits):
        client.delete(f"/api/photos/{pid}")
    app_module.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    copy = app_module.EXPORTS_DIR / f"{gone_clip}-0123.mp4"
    copy.write_bytes(b"a saved copy")
    originals = {p: original_path(app_module, p) for p in (gone, waits, live)}

    r = purge(client, gone)
    assert r.status_code == 200 and r.json()["files_left_behind"] == 0
    assert r.json()["files_deleted"] == 1  # the original; derivatives are not counted as originals
    assert clip_rows(app_module, gone) == [] and photo_row(app_module, gone) is None
    assert not clip_file(app_module, gone_clip).exists() and not copy.exists() and not originals[gone].exists()

    assert clip_file(app_module, waiting_clip).exists() and originals[waits].exists()
    assert all(clip_file(app_module, c).exists() for c in live_ids) and originals[live].exists()
    client.post(f"/api/photos/{waits}/restore")
    assert listed(client, waits)["kept_clip"]["id"] == waiting_clip


@pytest.mark.parametrize("count", [0, 2])
def test_a_refused_purge_leaves_the_clip(app_module, client, kept_photo, count):
    pid, (_, kept, _) = kept_photo()
    client.delete(f"/api/photos/{pid}")
    assert purge(client, pid, count=count).status_code == 409
    assert len(clip_rows(app_module, pid)) == 1 and clip_file(app_module, kept).exists()


def test_a_clip_that_cannot_be_deleted_is_counted(app_module, client, kept_photo, monkeypatch):
    pid, (_, kept, _) = kept_photo()
    client.delete(f"/api/photos/{pid}")
    real = Path.unlink

    def stuck(self, *a, **kw):
        if self.name == f"{kept}.mp4":
            raise PermissionError("in use")
        return real(self, *a, **kw)
    monkeypatch.setattr(Path, "unlink", stuck)
    r = purge(client, pid)
    assert r.status_code == 200 and r.json()["files_left_behind"] == 1
    assert clip_rows(app_module, pid) == [] and photo_row(app_module, pid) is None


def test_a_kept_flag_on_an_unfinished_take_keeps_nothing(app_module, client, kept_photo):
    """Only a finished take can have been chosen; anything else is cleared as before."""
    pid, (_, kept, _) = kept_photo()
    with app_module.db() as conn:
        conn.execute("UPDATE clips SET status='failed' WHERE id=?", (kept,))
    r = client.delete(f"/api/photos/{pid}").json()
    assert r["clip_kept"] is False and r["derivatives_removed"] == 3
    assert clip_rows(app_module, pid) == [] and not clip_file(app_module, kept).exists()


def test_an_album_with_a_waiting_clip_passes_the_check(app_module, client, kept_photo):
    from backend import backup_download
    pid, (_, kept, _) = kept_photo()
    client.delete(f"/api/photos/{pid}")
    report = backup_download.load_tool().check_album(app_module.DATA, deep=False)
    about = [f["code"] for f in report["findings"] for i in f["items"]
             if kept in (i.get("clip_id"), Path(i.get("path") or "x").stem)]
    assert "set_aside_clip" in about and not {"kept_clip_photo_gone", "clip_photo_gone", "orphan_clip"} & set(about)


def test_the_pending_list_has_what_the_set_aside_screen_shows(app_module, client, kept_photo):
    live, _ = kept_photo("with its clip")
    still = new_photo(client, caption="a still")["id"]
    with app_module.db() as conn:
        conn.execute("UPDATE photos SET tender=1 WHERE id=?", (still,))
    before = time.time()
    for pid in (live, still):
        client.delete(f"/api/photos/{pid}")
    a, b = pending(client, live), pending(client, still)
    assert (a["live"], a["tender"], b["live"], b["tender"]) == (True, False, False, True)
    assert before - 1 <= a["removed_at"] <= b["removed_at"] and a["caption"] == "with its clip"
    assert client.get(a["thumb"]).status_code == 200 and a["date"]
