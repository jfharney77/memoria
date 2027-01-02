"""Another era's look for a finished clip (spec 2027-01-01_2117): laid over the plain picture,
never over the old look, with the sound kept, and never costing the clip when it fails."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.test_api_photos import animate, clip_rows, listed, new_photo  # noqa: F401

EXE = __import__("backend.generation.style", fromlist=["x"])._ffmpeg_exe()
pytestmark = pytest.mark.skipif(not EXE, reason="no ffmpeg")
SEVENTIES, EIGHTIES = "Kodachrome 60s–70s", "Faded 80s print"


def ff(*args):
    subprocess.run([EXE, "-nostdin", "-y", *map(str, args)], check=True, capture_output=True)


def frame(path) -> bytes:
    """The middle frame as raw pixels."""
    return subprocess.run([EXE, "-nostdin", "-ss", "0.5", "-i", str(path), "-frames:v", "1", "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout


def apart(a: bytes, b: bytes) -> float:
    assert len(a) == len(b) > 0
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def has_audio(path) -> bool:
    return "Audio:" in subprocess.run([EXE, "-i", str(path)], capture_output=True, text=True, errors="replace").stderr


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    out = tmp_path_factory.mktemp("look") / "plain.mp4"
    ff("-f", "lavfi", "-i", "testsrc2=size=96x64:rate=12:duration=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", out)
    return out


@pytest.fixture()
def take(app_module, client, monkeypatch, sample):
    """A kept take made through run_job with the real era filter."""
    from backend.generation import video

    def fake(image_path, prompt, out_path, backend="local", **_):
        shutil.copyfile(sample, out_path)
        return out_path
    monkeypatch.setattr(video, "generate", fake)

    def _make(era=SEVENTIES):
        photo = new_photo(client)
        cid = animate(client, photo["id"], era=era)["clip_id"]
        app_module.run_job(cid)
        assert client.get(f"/api/clips/{cid}").json()["status"] == "done"
        client.post(f"/api/clips/{cid}/keep")
        return photo["id"], cid
    return _make


def final(app_module, cid):
    return app_module.CLIPS_DIR / f"{cid}.mp4"


def plain(app_module, cid):
    return app_module.CLIPS_DIR / f"{cid}.plain.mp4"


def change(client, cid, era):
    return client.post(f"/api/clips/{cid}/era", json={"era": era})


def test_a_take_with_a_look_keeps_its_plain_picture(app_module, client, take, sample):
    _, cid = take()
    assert plain(app_module, cid).read_bytes() == sample.read_bytes()
    assert final(app_module, cid).read_bytes() != sample.read_bytes()
    _, bare = take(era=None)
    assert not plain(app_module, bare).exists()


def test_a_new_look_goes_over_the_plain_picture_not_the_old_look(app_module, client, take, sample, tmp_path):
    from backend.generation import style
    pid, cid = take(SEVENTIES)
    before = listed(client, pid)["kept_clip"]["url"]
    r = change(client, cid, EIGHTIES)
    assert r.status_code == 200, r.text
    want = tmp_path / "want.mp4"
    shutil.copyfile(sample, want)
    assert style.apply_era(str(want), EIGHTIES)
    stacked = tmp_path / "stacked.mp4"
    shutil.copyfile(sample, stacked)
    assert style.apply_era(str(stacked), SEVENTIES) and style.apply_era(str(stacked), EIGHTIES)
    got = frame(final(app_module, cid))
    assert apart(got, frame(want)) < 6 < apart(got, frame(stacked))

    now = listed(client, pid)["kept_clip"]
    assert now["era"] == EIGHTIES and now["url"] != before and now["kept"]
    assert now["recipe"]["made_with_era"] == SEVENTIES and now["recipe"]["era_applied"] is True
    assert client.get(now["url"]).content == final(app_module, cid).read_bytes()
    # and back again: nothing left to explain
    assert change(client, cid, SEVENTIES).json()["recipe"]["made_with_era"] is None


def test_no_look_gives_the_plain_picture_back_and_a_look_can_return(app_module, client, take, sample):
    _, cid = take()
    r = change(client, cid, None).json()
    assert r["era"] is None and r["recipe"]["made_with_era"] == SEVENTIES and r["recipe"]["look_changeable"]
    assert frame(final(app_module, cid)) == frame(sample)
    assert not plain(app_module, cid).exists()
    assert change(client, cid, EIGHTIES).status_code == 200
    assert frame(plain(app_module, cid)) == frame(sample)


def test_a_take_made_without_a_look_can_be_given_one(app_module, client, take):
    _, cid = take(era=None)
    r = change(client, cid, SEVENTIES).json()
    assert r["era"] == SEVENTIES and r["recipe"]["made_with_era"] == "" and plain(app_module, cid).exists()


def test_sound_and_its_label_survive_a_change_of_look(app_module, client, take, tmp_path):
    from backend.generation import audio
    _, cid = take()
    tone = tmp_path / "tone.wav"
    ff("-f", "lavfi", "-i", "sine=frequency=440:duration=1", tone)
    with_sound = tmp_path / "s.mp4"
    audio.mux(str(final(app_module, cid)), [str(tone)], str(with_sound))
    shutil.copyfile(with_sound, final(app_module, cid))
    for era in (EIGHTIES, None, SEVENTIES):
        assert change(client, cid, era).status_code == 200
        assert has_audio(final(app_module, cid))
        info = subprocess.run([EXE, "-i", str(final(app_module, cid))], capture_output=True, text=True, errors="replace").stderr
        assert audio.AI_LABEL in info


def test_a_take_from_before_plain_pictures_is_refused_and_untouched(app_module, client, take):
    _, cid = take()
    plain(app_module, cid).unlink()
    before = final(app_module, cid).read_bytes()
    assert client.get(f"/api/clips/{cid}").json()["recipe"]["look_changeable"] is False
    for era in (EIGHTIES, None):
        r = change(client, cid, era)
        assert r.status_code == 409 and "Imagine it again" in r.json()["detail"]
    assert final(app_module, cid).read_bytes() == before


@pytest.mark.parametrize("start", [SEVENTIES, None])
def test_a_failed_encode_leaves_the_clip_as_it_was(app_module, client, take, monkeypatch, start):
    from backend.generation import style
    pid, cid = take(era=start)
    before, row = final(app_module, cid).read_bytes(), dict(clip_rows(app_module, pid)[0])
    monkeypatch.setitem(style.ERA_FILTERS, EIGHTIES, "nosuchfilter=1")
    r = change(client, cid, EIGHTIES)
    assert r.status_code == 500 and "the clip is as it was" in r.json()["detail"]
    assert final(app_module, cid).read_bytes() == before and dict(clip_rows(app_module, pid)[0]) == row
    assert plain(app_module, cid).exists() is (start is not None)
    assert not list(app_module.CLIPS_DIR.glob(f"{cid}*.part.mp4")) and cid not in app_module._look_jobs


def test_who_may_not_have_their_look_changed(app_module, client, take):
    pid, cid = take()
    assert change(client, cid, "The Nineties, sort of").status_code == 400
    assert change(client, "nosuchclip", EIGHTIES).status_code == 404
    app_module._sound_jobs.add(cid)
    try:
        assert change(client, cid, EIGHTIES).status_code == 409
    finally:
        app_module._sound_jobs.discard(cid)
    app_module._look_jobs.add(cid)
    try:
        assert change(client, cid, EIGHTIES).status_code == 409
        assert cid in app_module._look_jobs  # the one being done is not forgotten
    finally:
        app_module._look_jobs.discard(cid)
    queued = animate(client, pid)["clip_id"]
    assert change(client, queued, EIGHTIES).status_code == 409
    client.delete(f"/api/clips/{queued}")
    client.delete(f"/api/photos/{pid}")
    assert change(client, cid, EIGHTIES).status_code == 404


def test_choosing_the_look_it_has_does_nothing(app_module, client, take):
    _, cid = take()
    before = final(app_module, cid).stat().st_mtime_ns
    assert change(client, cid, SEVENTIES).status_code == 200
    assert final(app_module, cid).stat().st_mtime_ns == before


def test_the_plain_picture_goes_with_its_take(app_module, client, take):
    _, a = take()
    assert client.delete(f"/api/clips/{a}").status_code == 200
    assert not plain(app_module, a).exists()
    pid, b = take()  # kept: waits with its set-aside photo, goes with a purge
    client.delete(f"/api/photos/{pid}")
    assert plain(app_module, b).exists()
    client.post("/api/originals/purge", json={"photo_ids": [pid], "confirm_count": 1})
    assert not plain(app_module, b).exists() and not final(app_module, b).exists()


def test_a_full_disk_while_keeping_the_plain_picture_never_fails_the_take(app_module, client, take, monkeypatch):
    real = shutil.copyfile

    def full(src, dst, **kw):
        if str(dst).endswith(".plain.mp4"):
            Path(dst).write_bytes(b"half")
            raise OSError(28, "No space left on device")
        return real(src, dst, **kw)
    monkeypatch.setattr(shutil, "copyfile", full)
    _, cid = take()
    assert final(app_module, cid).exists() and not plain(app_module, cid).exists()


def test_regenerating_uses_the_look_it_has_now(app_module, client, take):
    _, cid = take()
    change(client, cid, EIGHTIES)
    again = client.post(f"/api/clips/{cid}/regenerate", json={}).json()["clip_id"]
    with app_module.db() as conn:
        row = conn.execute("SELECT * FROM clips WHERE id=?", (again,)).fetchone()
    assert row["era"] == EIGHTIES and not {"look_at", "made_with_era"} & set(json.loads(row["settings"]))


def test_the_album_check_knows_plain_pictures(app_module, client, take):
    from backend import backup_download
    _, cid = take()
    stray = app_module.CLIPS_DIR / "nobodys.plain.mp4"
    stray.write_bytes(final(app_module, cid).read_bytes())
    try:
        report = backup_download.load_tool().check_album(app_module.DATA, deep=False)
    finally:
        stray.unlink()
    orphans = [i["path"] for f in report["findings"] if f["code"] == "orphan_clip" for i in f["items"]]
    assert f"clips/{cid}.plain.mp4" not in orphans and "clips/nobodys.plain.mp4" in orphans
