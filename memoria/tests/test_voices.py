"""Tests for stored voices (GET/POST/DELETE /api/voices), how the job runner finds
them (_voice_samples), and the sound step inside run_job (the `adding_sound` state and
the note it leaves in a take's settings).

Generation is faked: video.generate is replaced, and so are the ambience model, the
voice engine and the mux, so no model loads and nothing leaves this computer. The app
and database are shared by the whole session: every voice and take made here is removed
again, and assertions are scoped to them.
"""
import io
import json
import os
import shutil
import sqlite3
import time
import uuid
import wave
from pathlib import Path

import numpy as np
import pytest

from backend.generation import audio, sound, style, video, voice

CONSENT = "Mom said yes on the phone, 3 Dec 2026"
NOT_A_RECORDING = "That file isn't a recording Reverie can use. Choose a WAV, MP3, M4A or FLAC."
NEEDS_CONSENT = ("A voice is only kept with a note of who agreed to it. "
                 "Write who said yes and when, then try again.")
NEEDS_NAME = "Give the voice the person's name, as it appears on their face in the photo."
WRONG_LENGTH = "The recording should be between 5 seconds and a minute of the person speaking."


# ----------------------------------------------------------------- fixtures

@pytest.fixture(autouse=True)
def _clean_slate(app_module, monkeypatch):
    """No sound backend unless a test sets one; no stop requests carried in or out."""
    for var in ("AMBIENCE_BACKEND", "VOICE_BACKEND", "VOICE_COMMAND", "VIDEO_BACKEND", "MMAUDIO_DIR",
                "FAL_KEY"):
        monkeypatch.delenv(var, raising=False)
    app_module._cancel_requested.clear()
    yield
    app_module._cancel_requested.clear()


@pytest.fixture(autouse=True)
def _finished_takes_look_like_real_ones(app_module):
    """Faked takes finish in milliseconds, and the app's ETAs are the mean of recent take
    times. Give any take made here a real-looking duration (same convention as
    tests/test_api_takes.py) so later tests still see ETAs in whole seconds."""
    start = time.time()
    yield
    with app_module.db() as conn:
        conn.execute("UPDATE clips SET started_at = finished_at - 240 WHERE status='done'"
                     " AND created_at >= ? AND finished_at - started_at < 1", (start,))


@pytest.fixture(autouse=True)
def _voices_are_removed_afterwards(app_module):
    """Whatever a test stores in the voices table or folder is gone when it ends."""
    with app_module.db() as conn:
        rows_before = {r["id"] for r in conn.execute("SELECT id FROM voices")}
    files_before = set(os.listdir(app_module.VOICES_DIR))
    yield
    with app_module.db() as conn:
        for r in conn.execute("SELECT id FROM voices").fetchall():
            if r["id"] not in rows_before:
                conn.execute("DELETE FROM voices WHERE id=?", (r["id"],))
    for name in set(os.listdir(app_module.VOICES_DIR)) - files_before:
        (app_module.VOICES_DIR / name).unlink()


@pytest.fixture()
def needs_ffmpeg():
    if not style._ffmpeg_exe():
        pytest.skip("ffmpeg is not available")


def tone(seconds, rate=8000, freq=220.0, amp=0.4):
    t = np.arange(int(seconds * rate)) / rate
    return amp * np.sin(2 * np.pi * freq * t)


def wav_bytes(tmp_path, seconds=6.0, rate=8000) -> bytes:
    path = audio.write_wav(str(tmp_path / f"rec-{uuid.uuid4().hex[:6]}.wav"), tone(seconds, rate), rate)
    return Path(path).read_bytes()


def unique_name(base="Gran") -> str:
    """A name no other voice in the shared database has."""
    return f"{base}{uuid.uuid4().hex[:8]}"


def post_voice(client, content, *, name="Mom", consent=CONSENT, filename="mom.wav", **kwargs):
    data = {}
    if name is not None:
        data["name"] = name
    if consent is not None:
        data["consent"] = consent
    return client.post("/api/voices", files={"file": (filename, content, "audio/wav")}, data=data,
                       **kwargs)


def voice_row(app_module, voice_id):
    with app_module.db() as conn:
        return conn.execute("SELECT * FROM voices WHERE id=?", (voice_id,)).fetchone()


def voice_files(app_module) -> set:
    return set(os.listdir(app_module.VOICES_DIR))


def voice_names(app_module) -> set:
    with app_module.db() as conn:
        return {r["name"] for r in conn.execute("SELECT name FROM voices")}


@pytest.fixture()
def stored_voice(app_module, tmp_path):
    """Put a voice straight into the table and folder (no ffmpeg needed). Removed by the
    autouse fixture above."""
    def _store(name):
        voice_id = uuid.uuid4().hex[:12]
        path = app_module.VOICES_DIR / f"{voice_id}.wav"
        audio.write_wav(str(path), tone(6.0), 8000)
        with app_module.db() as conn:
            conn.execute("INSERT INTO voices (id, name, filename, consent, seconds, created_at)"
                         " VALUES (?,?,?,?,?,?)", (voice_id, name, path.name, CONSENT, 6.0, time.time()))
        return {"id": voice_id, "name": name, "path": str(path)}
    return _store


# ----------------------------------------------------------- POST /api/voices

def test_add_voice_stores_a_wav_with_its_consent(app_module, client, tmp_path, needs_ffmpeg):
    name = unique_name("Mom") + ", 1967"
    before, files_before = time.time(), voice_files(app_module)
    r = post_voice(client, wav_bytes(tmp_path, 6.0), name=f"  {name}  ", consent=f"  {CONSENT}\n")
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {"id", "name", "consent", "seconds", "created_at"}  # no path, no filename
    assert body["name"] == name and body["consent"] == CONSENT
    assert body["seconds"] == pytest.approx(6.0, abs=0.05)
    assert before <= body["created_at"] <= time.time()

    stored = app_module.VOICES_DIR / f"{body['id']}.wav"
    assert voice_files(app_module) - files_before == {stored.name}
    with wave.open(str(stored), "rb") as w:  # decoded to plain mono 16-bit WAV
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 24000)
        assert w.getnframes() / w.getframerate() == pytest.approx(6.0, abs=0.05)
    row = voice_row(app_module, body["id"])
    assert (row["name"], row["filename"], row["consent"]) == (name, stored.name, CONSENT)
    assert row["seconds"] == body["seconds"]


def test_add_voice_accepts_another_container(app_module, client, tmp_path, needs_ffmpeg):
    """Whatever the upload is, what is kept is a WAV named after the voice's id."""
    import subprocess
    src = audio.write_wav(str(tmp_path / "rec.wav"), tone(7.0), 8000)
    flac = tmp_path / "rec.flac"
    subprocess.run([style._ffmpeg_exe(), "-nostdin", "-y", "-i", src, str(flac)], check=True,
                   capture_output=True, stdin=subprocess.DEVNULL, timeout=60)
    r = post_voice(client, flac.read_bytes(), name=unique_name(), filename="Gran's Voice.FLAC")
    assert r.status_code == 200, r.text
    assert r.json()["seconds"] == pytest.approx(7.0, abs=0.05)
    assert (app_module.VOICES_DIR / f"{r.json()['id']}.wav").is_file()


@pytest.mark.parametrize("seconds", [5.0, 60.0])
def test_add_voice_accepts_the_shortest_and_longest_recording(app_module, client, tmp_path,
                                                             needs_ffmpeg, seconds):
    r = post_voice(client, wav_bytes(tmp_path, seconds), name=unique_name())
    assert r.status_code == 200, r.text
    assert r.json()["seconds"] == pytest.approx(seconds, abs=0.05)


@pytest.mark.parametrize("consent", [None, "", "   ", "yes", "ok fine", "  a  b  c  ", "x" * 501])
def test_add_voice_refuses_a_missing_or_thin_consent_statement(app_module, client, tmp_path, consent):
    name, files_before = unique_name(), voice_files(app_module)
    r = post_voice(client, wav_bytes(tmp_path), name=name, consent=consent)
    assert r.status_code == 400 and r.json()["detail"] == NEEDS_CONSENT
    assert voice_files(app_module) == files_before and name not in voice_names(app_module)


@pytest.mark.parametrize("consent", ["Mom: yes!", "x" * 500])
def test_add_voice_consent_length_limits(app_module, client, tmp_path, needs_ffmpeg, consent):
    r = post_voice(client, wav_bytes(tmp_path), name=unique_name(), consent=consent)
    assert r.status_code == 200, r.text
    assert r.json()["consent"] == consent


@pytest.mark.parametrize("name", ["", "   ", ",", " , 1967", "N" * 81])
def test_add_voice_refuses_a_blank_or_overlong_name(app_module, client, tmp_path, name):
    files_before, rows_before = voice_files(app_module), voice_names(app_module)
    r = post_voice(client, wav_bytes(tmp_path), name=name)
    assert r.status_code in (400, 422), r.text  # an empty form field may be refused as missing
    if r.status_code == 400:
        assert r.json()["detail"] == NEEDS_NAME
    assert voice_files(app_module) == files_before and voice_names(app_module) == rows_before


def test_add_voice_refuses_a_request_without_a_name_or_a_file(app_module, client, tmp_path):
    files_before, rows_before = voice_files(app_module), voice_names(app_module)
    assert post_voice(client, wav_bytes(tmp_path), name=None).status_code == 422
    assert client.post("/api/voices", data={"name": "Mom", "consent": CONSENT}).status_code == 422
    assert voice_files(app_module) == files_before and voice_names(app_module) == rows_before


@pytest.mark.parametrize("filename", ["mom.txt", "mom.mp4", "mom", "mom.wav.exe", "mom.jpg", ".wav",
                                      "mom.webm"])
def test_add_voice_refuses_a_wrong_extension(app_module, client, tmp_path, filename):
    name, files_before = unique_name(), voice_files(app_module)
    r = post_voice(client, wav_bytes(tmp_path), name=name, filename=filename)  # a real recording
    assert r.status_code == 400 and r.json()["detail"] == NOT_A_RECORDING
    assert voice_files(app_module) == files_before and name not in voice_names(app_module)


@pytest.mark.parametrize("content", [b"this is a text file, whatever its name says\n" * 50, b"",
                                     b"RIFF\x00\x00\x00\x00WAVEjunk"])
def test_add_voice_refuses_a_file_that_is_not_a_recording(app_module, client, needs_ffmpeg, content):
    name, files_before = unique_name(), voice_files(app_module)
    r = post_voice(client, content, name=name)
    assert r.status_code == 400 and r.json()["detail"] == NOT_A_RECORDING
    assert "ffmpeg" not in r.text and "Traceback" not in r.text
    assert voice_files(app_module) == files_before and name not in voice_names(app_module)


@pytest.mark.parametrize("seconds", [0.5, 4.5, 61.0])
def test_add_voice_refuses_a_recording_that_is_too_short_or_too_long(app_module, client, tmp_path,
                                                                    needs_ffmpeg, seconds):
    name, files_before = unique_name(), voice_files(app_module)
    r = post_voice(client, wav_bytes(tmp_path, seconds), name=name)
    assert r.status_code == 400 and r.json()["detail"] == WRONG_LENGTH
    assert voice_files(app_module) == files_before and name not in voice_names(app_module)


def test_add_voice_refuses_an_oversized_body(app_module, client, tmp_path, monkeypatch):
    content = wav_bytes(tmp_path, 6.0)
    monkeypatch.setattr(app_module, "MAX_VOICE_BYTES", len(content) - 1)
    name, files_before = unique_name(), voice_files(app_module)
    r = post_voice(client, content, name=name)
    assert r.status_code == 413
    assert r.json()["detail"] == "That recording is too big. A clip of 10 to 30 seconds is plenty."
    assert voice_files(app_module) == files_before and name not in voice_names(app_module)


def test_add_voice_accepts_a_body_exactly_at_the_limit(app_module, client, tmp_path, monkeypatch,
                                                      needs_ffmpeg):
    content = wav_bytes(tmp_path, 6.0)
    monkeypatch.setattr(app_module, "MAX_VOICE_BYTES", len(content))
    assert post_voice(client, content, name=unique_name()).status_code == 200


def test_add_voice_refuses_a_second_voice_for_the_same_person(app_module, client, tmp_path,
                                                             needs_ffmpeg):
    base = unique_name("Mom")
    first = post_voice(client, wav_bytes(tmp_path), name=base)
    assert first.status_code == 200, first.text
    files_after_first = voice_files(app_module)
    for again in (f"{base.lower()}, 1967", base.upper(), f"  {base} , at the lake"):
        r = post_voice(client, wav_bytes(tmp_path), name=again)
        assert r.status_code == 409, again
        shown = " ".join(again.split()).split(",")[0]
        assert r.json()["detail"] == f"There is already a voice for {shown}. Remove it first to replace it."
    assert voice_files(app_module) == files_after_first
    with app_module.db() as conn:
        rows = [r["name"] for r in conn.execute("SELECT name FROM voices")
                if sound.voice_key(r["name"]) == base.lower()]
    assert rows == [base]
    # once the first is withdrawn, the name is free again
    assert client.delete(f"/api/voices/{first.json()['id']}").status_code == 200
    assert post_voice(client, wav_bytes(tmp_path), name=f"{base.lower()}, 1967").status_code == 200


def test_add_voice_duplicate_is_refused_without_ffmpeg_too(app_module, client, tmp_path, stored_voice,
                                                          monkeypatch):
    """The name check comes before any decoding, so it needs nothing installed."""
    v = stored_voice(unique_name("Mom"))
    monkeypatch.setattr(style, "_ffmpeg_exe", lambda: None)
    files_before = voice_files(app_module)
    r = post_voice(client, wav_bytes(tmp_path), name=f"{v['name'].lower()}, 1967")
    assert r.status_code == 409
    assert voice_files(app_module) == files_before


def test_add_voice_without_ffmpeg_is_503(app_module, client, tmp_path, monkeypatch):
    monkeypatch.setattr(style, "_ffmpeg_exe", lambda: None)
    name, files_before = unique_name(), voice_files(app_module)
    r = post_voice(client, wav_bytes(tmp_path), name=name)
    assert r.status_code == 503
    assert r.json()["detail"] == ("Reverie can't read recordings on this computer yet "
                                  "(ffmpeg is missing).")
    assert voice_files(app_module) == files_before and name not in voice_names(app_module)


def test_add_voice_leaves_nothing_behind_when_decoding_writes_then_fails(app_module, client, tmp_path,
                                                                        monkeypatch):
    def half_then_fail(src, out_wav, sample_rate=24000):
        Path(out_wav).write_bytes(b"RIFF half a file")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(audio, "to_wav", half_then_fail)
    name, files_before = unique_name(), voice_files(app_module)
    r = post_voice(client, wav_bytes(tmp_path), name=name)
    assert r.status_code == 400 and r.json()["detail"] == NOT_A_RECORDING
    assert voice_files(app_module) == files_before and name not in voice_names(app_module)


def test_add_voice_from_another_site_is_refused(app_module, client, tmp_path):
    name, files_before = unique_name(), voice_files(app_module)
    r = post_voice(client, wav_bytes(tmp_path), name=name, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    assert r.json()["detail"] == "This request came from another site, so Reverie ignored it."
    assert voice_files(app_module) == files_before and name not in voice_names(app_module)


def test_add_voice_from_the_page_itself_is_allowed(app_module, client, tmp_path, needs_ffmpeg):
    r = post_voice(client, wav_bytes(tmp_path), name=unique_name(),
                   headers={"Origin": "http://testserver"})
    assert r.status_code == 200, r.text


def test_the_upload_filename_never_names_the_stored_file(app_module, client, tmp_path, needs_ffmpeg):
    files_before = voice_files(app_module)
    r = post_voice(client, wav_bytes(tmp_path), name=unique_name(), filename="../../evil.wav")
    assert r.status_code == 200, r.text
    assert voice_files(app_module) - files_before == {f"{r.json()['id']}.wav"}
    assert not (app_module.DATA / "evil.wav").exists() and not (app_module.DATA.parent / "evil.wav").exists()


# ------------------------------------------------------------ GET /api/voices

def test_list_voices_shows_each_voice_and_the_backend(app_module, client, stored_voice, monkeypatch):
    a, b = stored_voice(unique_name("Gran") + ", 80"), stored_voice(unique_name("Pop"))
    body = client.get("/api/voices").json()
    assert set(body) == {"backend", "voices"} and body["backend"] == "none"
    mine = [v for v in body["voices"] if v["id"] in (a["id"], b["id"])]
    assert [v["id"] for v in mine] == [a["id"], b["id"]]  # oldest first
    assert [v["name"] for v in mine] == [a["name"], b["name"]]
    for v in mine:
        assert set(v) == {"id", "name", "consent", "seconds", "created_at"}
        assert v["consent"] == CONSENT and v["seconds"] == 6.0
    assert str(app_module.VOICES_DIR) not in json.dumps(body)  # where they are kept stays private

    for value, shown in [("f5", "f5"), ("command", "command"), (" Command ", "command"),
                         ("chatterbox", "none"), ("", "none")]:
        monkeypatch.setenv("VOICE_BACKEND", value)
        assert client.get("/api/voices").json()["backend"] == shown


def test_list_voices_includes_one_added_through_the_api(app_module, client, tmp_path, needs_ffmpeg):
    name = unique_name()
    added = post_voice(client, wav_bytes(tmp_path), name=name).json()
    listed = [v for v in client.get("/api/voices").json()["voices"] if v["id"] == added["id"]]
    assert listed == [added]


# -------------------------------------------------- DELETE /api/voices/{id}

def test_delete_voice_removes_the_row_and_the_recording(app_module, client, stored_voice):
    gone, stays = stored_voice(unique_name("Gran")), stored_voice(unique_name("Pop"))
    r = client.delete(f"/api/voices/{gone['id']}")
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert voice_row(app_module, gone["id"]) is None and not os.path.exists(gone["path"])
    assert gone["id"] not in [v["id"] for v in client.get("/api/voices").json()["voices"]]
    # the other voice is untouched
    assert voice_row(app_module, stays["id"]) is not None and os.path.isfile(stays["path"])
    r = client.delete(f"/api/voices/{gone['id']}")
    assert r.status_code == 404 and r.json()["detail"] == "voice not found"


def test_delete_unknown_voice_is_404(app_module, client):
    files_before = voice_files(app_module)
    for voice_id in ("nosuchvoice", "..", "x.wav"):
        r = client.delete(f"/api/voices/{voice_id}")
        assert r.status_code == 404
    assert voice_files(app_module) == files_before


def test_delete_voice_whose_recording_is_already_gone(app_module, client, stored_voice):
    v = stored_voice(unique_name())
    os.unlink(v["path"])
    assert client.delete(f"/api/voices/{v['id']}").status_code == 200
    assert voice_row(app_module, v["id"]) is None


def test_delete_voice_only_ever_removes_a_file_in_the_voices_folder(app_module, client, tmp_path):
    """A row whose filename points elsewhere must not take that file with it."""
    outside = app_module.DATA / f"keep-{uuid.uuid4().hex[:8]}.wav"
    outside.write_bytes(b"not a voice")
    voice_id = uuid.uuid4().hex[:12]
    with app_module.db() as conn:
        conn.execute("INSERT INTO voices (id, name, filename, consent, seconds, created_at)"
                     " VALUES (?,?,?,?,?,?)",
                     (voice_id, unique_name(), f"../{outside.name}", CONSENT, 6.0, time.time()))
    try:
        assert client.delete(f"/api/voices/{voice_id}").status_code == 200
        assert outside.read_bytes() == b"not a voice"
    finally:
        outside.unlink(missing_ok=True)


def test_delete_voice_from_another_site_is_refused(app_module, client, stored_voice):
    v = stored_voice(unique_name())
    r = client.delete(f"/api/voices/{v['id']}", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    assert voice_row(app_module, v["id"]) is not None and os.path.isfile(v["path"])


# ------------------------------------------- voices are never served over HTTP

def test_voice_samples_are_not_reachable_over_http(app_module, client, stored_voice):
    v = stored_voice(unique_name())
    recording = Path(v["path"]).read_bytes()
    name = f"{v['id']}.wav"
    urls = [f"/media/voices/{name}", f"/voices/{name}", f"/media/{name}", f"/data/voices/{name}",
            f"/api/voices/{v['id']}", f"/api/voices/{v['id']}/sample", f"/api/voices/{name}",
            f"/api/voices/{v['id']}/file", f"/media/clips/{name}", f"/media/originals/{name}",
            f"/media/photos/{name}", f"/media/clips/../voices/{name}",
            f"/media/clips/%2e%2e/voices/{name}", f"/media/clips/..%2fvoices%2f{name}",
            f"/media/originals/%2e%2e%2fvoices%2f{name}", f"/media/photos/....//voices/{name}",
            f"/{name}"]
    for url in urls:
        r = client.get(url)
        assert r.status_code in (404, 405), (url, r.status_code)
        assert r.content != recording and b"RIFF" not in r.content[:4], url


def test_no_route_or_mount_serves_the_voices_folder(app_module):
    voices = app_module.VOICES_DIR.resolve()
    for route in app_module.app.routes:
        directory = getattr(getattr(route, "app", None), "directory", None)
        if directory is not None:
            served = Path(directory).resolve()
            assert served != voices and served not in voices.parents, route.path


# -------------------------------------------------------------- _voice_samples

def test_voice_samples_is_empty_without_a_voice_backend(app_module, stored_voice, monkeypatch):
    stored_voice(unique_name())
    assert app_module._voice_samples() == {}
    monkeypatch.setenv("VOICE_BACKEND", "bogus")
    assert app_module._voice_samples() == {}


@pytest.mark.parametrize("backend", ["command", "f5"])
def test_voice_samples_are_keyed_by_voice_key(app_module, stored_voice, monkeypatch, backend):
    base = unique_name("Mom")
    a, b = stored_voice(f"{base}, 1967"), stored_voice(unique_name("Aunt Jo "))
    monkeypatch.setenv("VOICE_BACKEND", backend)
    samples = app_module._voice_samples()
    assert samples[base.lower()] == a["path"] == str(app_module.VOICES_DIR / f"{a['id']}.wav")
    assert samples[b["name"].lower()] == b["path"]
    assert f"{base}, 1967" not in samples and base not in samples
    assert all(Path(p).parent == app_module.VOICES_DIR for p in samples.values())


def test_voice_samples_is_empty_when_the_database_cannot_be_read(app_module, stored_voice, monkeypatch):
    stored_voice(unique_name())
    monkeypatch.setenv("VOICE_BACKEND", "command")
    assert app_module._voice_samples() != {}

    def locked():
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as m:  # undone before the fixtures above tidy the database
        m.setattr(app_module, "db", locked)
        assert app_module._voice_samples() == {}
    assert app_module._voice_samples() != {}


# ---------------------------------------------------- run_job: the sound step

def unique_jpeg(size=(64, 48)) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3)).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture()
def photo(app_module, client) -> dict:
    """A photo whose takes (rows and files) are removed again afterwards."""
    r = client.post("/api/photos", files={"file": ("p.jpg", unique_jpeg(), "image/jpeg")})
    assert r.status_code == 200, r.text
    yield r.json()
    with app_module.db() as conn:
        ids = [c["id"] for c in conn.execute("SELECT id FROM clips WHERE photo_id=?", (r.json()["id"],))]
        conn.execute("DELETE FROM clips WHERE photo_id=?", (r.json()["id"],))
    for cid in ids:
        for name in (f"{cid}.mp4", f"{cid}.part.mp4", f"{cid}.part.mp4.sound.mp4"):
            (app_module.CLIPS_DIR / name).unlink(missing_ok=True)


def animate(client, photo_id, **body) -> dict:
    body.setdefault("engine", "sketch")
    r = client.post(f"/api/photos/{photo_id}/animate", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def clip_row(app_module, clip_id):
    with app_module.db() as conn:
        return conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()


def clip_file(app_module, clip_id) -> Path:
    return app_module.CLIPS_DIR / f"{clip_id}.mp4"


def part_file(app_module, clip_id) -> Path:
    return app_module.CLIPS_DIR / f"{clip_id}.part.mp4"


def files_of(app_module, clip_id) -> list:
    return sorted(p.name for p in app_module.CLIPS_DIR.iterdir() if p.name.startswith(clip_id))


def recipe_sound(client, clip_id):
    return client.get(f"/api/clips/{clip_id}").json()["recipe"]["sound"]


@pytest.fixture()
def generator(monkeypatch):
    """Stands in for video.generate: records each call and writes a small file."""
    calls = []

    def generate(image_path, prompt, out_path, backend="local", *, on_stage=None, report=None, **kwargs):
        calls.append(dict(image_path=image_path, prompt=prompt, out_path=out_path, backend=backend,
                          **kwargs))
        Path(out_path).write_bytes(b"fake mp4 " + Path(out_path).name.split(".")[0].encode())
        return out_path

    monkeypatch.setattr(video, "generate", generate)
    return calls


class Studio:
    """Fakes for the sound models and the mux, as run_job reaches them through
    sound.add_sound. Each one reads the take's row, to show the state it ran in."""

    def __init__(self, app_module, monkeypatch):
        self.app = app_module
        self.ambience_calls, self.speak_calls, self.mux_calls = [], [], []
        self.statuses = []            # (who, status of the take's row at that moment)
        self.ambience_error = None
        self.speak_errors = {}
        self.mux_error = None
        self.during_ambience = None   # called with the take's id
        monkeypatch.setattr(audio, "generate_ambience", self.generate_ambience)
        monkeypatch.setattr(voice, "speak", self.speak)
        monkeypatch.setattr(audio, "to_wav", self.to_wav)
        monkeypatch.setattr(audio, "mux", self.mux)

    def _observe(self, who, clip_path):
        clip_id = Path(clip_path).name.split(".")[0]
        row = clip_row(self.app, clip_id)
        self.statuses.append((who, row["status"] if row else None))
        return clip_id

    def generate_ambience(self, video_path, prompt, out_dir, backend=None, *, seconds=5.0, seed=None):
        clip_id = self._observe("ambience", video_path)
        self.ambience_calls.append(dict(video_path=video_path, prompt=prompt, backend=backend,
                                        seconds=seconds, seed=seed,
                                        clip_bytes=Path(video_path).read_bytes()))
        self.current = video_path
        if self.during_ambience:
            self.during_ambience(clip_id)
        if self.ambience_error is not None:
            raise self.ambience_error
        return audio.write_wav(os.path.join(out_dir, "ambience.wav"), tone(0.2), 8000)

    def speak(self, text, sample, out_wav, backend=None):
        self.speak_calls.append(dict(text=text, sample=sample, sample_exists=os.path.isfile(sample)))
        if text in self.speak_errors:
            raise self.speak_errors[text]
        return audio.write_wav(out_wav, tone(0.5), 8000)

    def to_wav(self, src, out_wav, sample_rate=24000):
        shutil.copyfile(src, out_wav)
        return out_wav

    def mux(self, video_path, tracks, out_path, label=audio.AI_LABEL):
        self._observe("mux", video_path)
        self.mux_calls.append(dict(video_path=video_path, tracks=list(tracks), out_path=out_path))
        if self.mux_error is not None:
            Path(out_path).write_bytes(b"half a mix")
            raise self.mux_error
        Path(out_path).write_bytes(Path(video_path).read_bytes() + b" +sound")
        return out_path


@pytest.fixture()
def studio(app_module, monkeypatch):
    return Studio(app_module, monkeypatch)


def test_run_job_without_a_sound_backend_is_unchanged(app_module, client, photo, generator, studio,
                                                     stored_voice):
    stored_voice("Gran")  # a stored voice alone changes nothing
    batch = animate(client, photo["id"], occasion="Birthday", scene="the cake arrives",
                    directions=[{"name": "Gran", "action": "waves", "line": "hello"}])
    cid = batch["clip_id"]
    queued_settings = json.loads(clip_row(app_module, cid)["settings"])
    app_module.run_job(cid)

    row = clip_row(app_module, cid)
    assert row["status"] == "done" and row["progress"] == 1 and row["error"] is None
    settings = json.loads(row["settings"])
    assert "sound" not in settings and settings == queued_settings
    assert clip_file(app_module, cid).read_bytes() == b"fake mp4 " + cid.encode()
    assert files_of(app_module, cid) == [f"{cid}.mp4"]
    assert studio.ambience_calls == [] and studio.speak_calls == [] and studio.mux_calls == []
    assert studio.statuses == []
    clip = client.get(f"/api/clips/{cid}").json()
    assert clip["recipe"]["sound"] is None and "sound" not in clip["settings"]


def test_run_job_adds_ambience_and_passes_through_adding_sound(app_module, client, photo, generator,
                                                              studio, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    batch = animate(client, photo["id"], occasion="Beach vacation", scene="Danny chases the zebra",
                    size="small", seconds=3)
    cid = batch["clip_id"]
    queued = clip_row(app_module, cid)
    seen = []
    studio.during_ambience = lambda clip_id: seen.append(
        (client.get(f"/api/jobs/{clip_id}").json(), client.get(f"/api/batches/{batch['batch_id']}").json()))
    app_module.run_job(cid)

    # while the sound was being made the job said so, and had nothing to play yet
    assert studio.statuses == [("ambience", "adding_sound"), ("mux", "adding_sound")]
    job, shown_batch = seen[0]
    assert job["status"] == "adding_sound" and job["url"] is None and job["progress"] is None
    assert job["eta_seconds"] is not None and job["stalled"] is False
    assert shown_batch["takes"][0]["status"] == "adding_sound"

    # the ambience was made for this take: its clip, its occasion, its length, its seed
    call = studio.ambience_calls[0]
    prompt = audio.ambience_prompt("Beach vacation", "Danny chases the zebra")
    assert call["video_path"] == str(part_file(app_module, cid))
    assert call["clip_bytes"] == b"fake mp4 " + cid.encode()
    assert (call["backend"], call["seconds"], call["seed"]) == ("stable-audio", 3, queued["seed"])
    assert call["prompt"] == prompt and prompt.startswith("Danny chases the zebra. Ambient sound")
    assert studio.mux_calls[0]["video_path"] == str(part_file(app_module, cid))

    row = clip_row(app_module, cid)
    assert row["status"] == "done" and row["progress"] == 1 and row["filename"] == f"{cid}.mp4"
    assert row["error"] is None and row["error_detail"] is None
    note = {"ambience": "stable-audio", "ambience_prompt": prompt, "voices": [], "failed": [],
            "skipped": []}
    assert json.loads(row["settings"]) == {**json.loads(queued["settings"]), "sound": note}
    assert recipe_sound(client, cid) == note
    takes = client.get(f"/api/batches/{batch['batch_id']}").json()["takes"]
    assert takes[0]["recipe"]["sound"] == note and takes[0]["status"] == "done"
    # the finished take is the mixed one, and nothing else is left under its id
    assert clip_file(app_module, cid).read_bytes() == b"fake mp4 " + cid.encode() + b" +sound"
    assert client.get(f"/media/clips/{cid}.mp4").content.endswith(b" +sound")
    assert files_of(app_module, cid) == [f"{cid}.mp4"]


def test_run_job_sound_comes_after_the_era_is_applied(app_module, client, photo, generator, studio,
                                                     monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    order = []
    monkeypatch.setattr(style, "apply_era", lambda path, era: order.append("era") or True)
    studio.during_ambience = lambda clip_id: order.append("sound")
    batch = animate(client, photo["id"], era="90s camcorder")
    app_module.run_job(batch["clip_id"])
    assert order == ["era", "sound"]  # the era re-encodes the picture; the mux only copies it
    assert clip_row(app_module, batch["clip_id"])["status"] == "done"


def test_regenerating_a_take_with_sound_does_not_copy_the_sound_note(app_module, client, photo,
                                                                    generator, studio, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    batch = animate(client, photo["id"], occasion="Birthday")
    cid = batch["clip_id"]
    queued_settings = json.loads(clip_row(app_module, cid)["settings"])
    app_module.run_job(cid)
    assert recipe_sound(client, cid)["ambience"] == "stable-audio"

    r = client.post(f"/api/clips/{cid}/regenerate", json={})
    assert r.status_code == 200, r.text
    again = r.json()["clip_id"]
    settings = json.loads(clip_row(app_module, again)["settings"])
    assert "sound" not in settings and settings == queued_settings
    assert recipe_sound(client, again) is None  # not made yet, so it claims no sound

    # made again with sound switched off, it stays silent and says nothing about sound
    monkeypatch.delenv("AMBIENCE_BACKEND")
    app_module.run_job(again)
    assert clip_row(app_module, again)["status"] == "done"
    assert "sound" not in json.loads(clip_row(app_module, again)["settings"])
    assert recipe_sound(client, again) is None
    assert clip_file(app_module, again).read_bytes() == b"fake mp4 " + again.encode()
    # and the source take still has its own note
    assert recipe_sound(client, cid)["ambience"] == "stable-audio"


def test_regenerated_take_gets_its_own_sound_note(app_module, client, photo, generator, studio,
                                                 monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    batch = animate(client, photo["id"], occasion="Birthday")
    app_module.run_job(batch["clip_id"])
    again = client.post(f"/api/clips/{batch['clip_id']}/regenerate", json={}).json()["clip_id"]
    studio.ambience_error = RuntimeError("model not downloaded")
    app_module.run_job(again)
    assert recipe_sound(client, batch["clip_id"])["failed"] == []
    assert [f["part"] for f in recipe_sound(client, again)["failed"]] == ["ambience"]


def test_run_job_a_sound_failure_still_ends_done(app_module, client, photo, generator, studio,
                                                monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    studio.ambience_error = RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    batch = animate(client, photo["id"], occasion="Birthday")
    cid = batch["clip_id"]
    app_module.run_job(cid)

    row = clip_row(app_module, cid)
    assert row["status"] == "done" and row["error"] is None and row["error_detail"] is None
    note = recipe_sound(client, cid)
    assert note["ambience"] is None and note["ambience_prompt"] is None and note["voices"] == []
    assert note["failed"] == [{"part": "ambience",
                               "detail": "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB"}]
    assert studio.mux_calls == []
    # a silent take, exactly as the video model made it
    assert clip_file(app_module, cid).read_bytes() == b"fake mp4 " + cid.encode()
    assert files_of(app_module, cid) == [f"{cid}.mp4"]
    assert client.get(f"/api/jobs/{cid}").json()["error"] is None


def test_run_job_a_failed_mix_still_ends_done_with_the_silent_take(app_module, client, photo, generator,
                                                                  studio, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    studio.mux_error = RuntimeError("ffmpeg is not available, so sound can't be added")
    batch = animate(client, photo["id"], occasion="Birthday")
    cid = batch["clip_id"]
    app_module.run_job(cid)
    assert clip_row(app_module, cid)["status"] == "done"
    note = recipe_sound(client, cid)
    assert note["ambience"] is None and [f["part"] for f in note["failed"]] == ["mix"]
    assert clip_file(app_module, cid).read_bytes() == b"fake mp4 " + cid.encode()
    assert files_of(app_module, cid) == [f"{cid}.mp4"]  # no .sound.mp4 left beside it


def test_run_job_speaks_a_line_for_a_person_with_a_stored_voice(app_module, client, photo, generator,
                                                               studio, stored_voice, monkeypatch):
    monkeypatch.setenv("VOICE_BACKEND", "command")
    gran, pop = unique_name("Gran"), unique_name("Pop")
    v = stored_voice(gran)
    directions = [{"name": f"{gran.upper()}, 80", "action": "waves", "line": "Hello, my loves"},
                  {"name": pop, "action": "nods", "line": "Nobody recorded me"},
                  {"name": gran, "action": "smiles", "line": ""}]
    batch = animate(client, photo["id"], directions=directions)
    cid = batch["clip_id"]
    app_module.run_job(cid)

    assert studio.speak_calls == [{"text": "Hello, my loves", "sample": v["path"], "sample_exists": True}]
    assert studio.ambience_calls == []
    assert studio.statuses == [("mux", "adding_sound")]
    tracks = studio.mux_calls[0]["tracks"]
    assert [(t[1], t[2]) for t in tracks] == [(1.0, sound.LINE_START)]

    row = clip_row(app_module, cid)
    assert row["status"] == "done"
    note = recipe_sound(client, cid)
    assert note == {"ambience": None, "ambience_prompt": None, "voices": [f"{gran.upper()}, 80"],
                    "failed": [], "skipped": [], "spoken": [{"line": "Hello, my loves", "start": 0.12}]}
    assert pop not in json.dumps(note)
    assert clip_file(app_module, cid).read_bytes() == b"fake mp4 " + cid.encode() + b" +sound"
    assert str(app_module.VOICES_DIR) not in json.dumps(client.get(f"/api/clips/{cid}").json())


def test_run_job_with_ambience_and_a_line_ducks_the_room(app_module, client, photo, generator, studio,
                                                        stored_voice, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "mmaudio")
    monkeypatch.setenv("VOICE_BACKEND", "f5")
    gran = unique_name("Gran")
    stored_voice(gran)
    batch = animate(client, photo["id"], occasion="Birthday",
                    directions=[{"name": gran, "action": "", "line": "Make a wish"}])
    app_module.run_job(batch["clip_id"])
    note = recipe_sound(client, batch["clip_id"])
    assert note["ambience"] == "mmaudio" and note["voices"] == [gran] and note["failed"] == []
    tracks = studio.mux_calls[0]["tracks"]
    assert [(t[1], t[2]) for t in tracks] == [(sound.AMBIENCE_UNDER_SPEECH, 0.0), (1.0, sound.LINE_START)]


def test_run_job_does_not_speak_when_the_voice_backend_is_off(app_module, client, photo, generator,
                                                            studio, stored_voice, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    gran = unique_name("Gran")
    stored_voice(gran)
    batch = animate(client, photo["id"], directions=[{"name": gran, "action": "", "line": "hello"}])
    app_module.run_job(batch["clip_id"])
    assert studio.speak_calls == []
    assert recipe_sound(client, batch["clip_id"])["voices"] == []


def test_run_job_does_not_speak_for_a_withdrawn_voice(app_module, client, photo, generator, studio,
                                                     stored_voice, monkeypatch):
    monkeypatch.setenv("VOICE_BACKEND", "command")
    gran = unique_name("Gran")
    v = stored_voice(gran)
    batch = animate(client, photo["id"], directions=[{"name": gran, "action": "", "line": "hello"}])
    assert client.delete(f"/api/voices/{v['id']}").status_code == 200  # consent withdrawn while queued
    app_module.run_job(batch["clip_id"])
    assert studio.speak_calls == [] and studio.mux_calls == []
    row = clip_row(app_module, batch["clip_id"])
    assert row["status"] == "done" and "sound" not in json.loads(row["settings"])


def test_run_job_a_failed_voice_is_listed_and_the_take_is_kept(app_module, client, photo, generator,
                                                              studio, stored_voice, monkeypatch):
    monkeypatch.setenv("VOICE_BACKEND", "command")
    gran, pop = unique_name("Gran"), unique_name("Pop")
    stored_voice(gran), stored_voice(pop)
    studio.speak_errors = {"first": RuntimeError("the voice command finished without writing a sound file")}
    batch = animate(client, photo["id"], directions=[{"name": gran, "action": "", "line": "first"},
                                                    {"name": pop, "action": "", "line": "second"}])
    cid = batch["clip_id"]
    app_module.run_job(cid)
    note = recipe_sound(client, cid)
    assert clip_row(app_module, cid)["status"] == "done"
    assert note["voices"] == [pop]
    assert note["failed"] == [{"part": f"voice:{gran}", "detail": "RuntimeError: the voice command "
                                                                  "finished without writing a sound file"}]
    assert clip_file(app_module, cid).read_bytes().endswith(b" +sound")


def test_run_job_with_the_real_voice_engine_unconfigured_keeps_a_silent_take(app_module, client, photo,
                                                                            generator, stored_voice,
                                                                            monkeypatch):
    """Nothing faked in the sound path: VOICE_BACKEND=command without VOICE_COMMAND."""
    monkeypatch.setenv("VOICE_BACKEND", "command")
    gran = unique_name("Gran")
    stored_voice(gran)
    batch = animate(client, photo["id"], directions=[{"name": gran, "action": "", "line": "hello"}])
    cid = batch["clip_id"]
    app_module.run_job(cid)
    row = clip_row(app_module, cid)
    assert row["status"] == "done" and row["error"] is None
    note = recipe_sound(client, cid)
    assert note["voices"] == [] and note["ambience"] is None
    assert note["failed"] == [{"part": f"voice:{gran}",
                               "detail": "RuntimeError: Set VOICE_COMMAND to use the command voice backend."}]
    assert clip_file(app_module, cid).read_bytes() == b"fake mp4 " + cid.encode()
    assert files_of(app_module, cid) == [f"{cid}.mp4"]


def test_cancelling_during_adding_sound_ends_cancelled_with_no_files(app_module, client, photo,
                                                                    generator, studio, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    batch = animate(client, photo["id"], occasion="Birthday")
    cid = batch["clip_id"]
    answers = []
    studio.during_ambience = lambda clip_id: answers.append(
        client.post(f"/api/clips/{clip_id}/cancel").json())
    app_module.run_job(cid)

    assert studio.statuses[0] == ("ambience", "adding_sound")
    assert answers == [{"ok": True, "cancelled": [], "stopping": [cid]}]
    row = clip_row(app_module, cid)
    assert row["status"] == "cancelled" and row["filename"] is None and row["progress"] is None
    assert row["error"] is None and row["finished_at"] is not None
    assert files_of(app_module, cid) == []  # no take, no part file, no half-made mix
    assert client.get(f"/api/jobs/{cid}").json()["url"] is None
    assert client.get(f"/media/clips/{cid}.mp4").status_code == 404
    assert app_module._cancel_requested == set()


def test_cancelling_between_spoken_lines_stops_before_the_next_one(app_module, client, photo, generator,
                                                                  studio, stored_voice, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    monkeypatch.setenv("VOICE_BACKEND", "command")
    gran, pop = unique_name("Gran"), unique_name("Pop")
    stored_voice(gran), stored_voice(pop)
    batch = animate(client, photo["id"], directions=[{"name": gran, "action": "", "line": "first"},
                                                    {"name": pop, "action": "", "line": "second"}])
    cid = batch["clip_id"]
    studio.during_ambience = lambda clip_id: client.post(f"/api/clips/{clip_id}/cancel")
    app_module.run_job(cid)
    assert studio.speak_calls == [] and studio.mux_calls == []  # stopped at the next stage report
    assert clip_row(app_module, cid)["status"] == "cancelled"
    assert files_of(app_module, cid) == []
    assert app_module._cancel_requested == set()


def test_a_take_cancelled_before_sound_never_reaches_the_sound_step(app_module, client, photo, studio,
                                                                   monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    batch = animate(client, photo["id"])
    cid = batch["clip_id"]

    def generate(image_path, prompt, out_path, backend="local", **kwargs):
        Path(out_path).write_bytes(b"fake mp4")
        client.post(f"/api/clips/{cid}/cancel")  # asked to stop as the video finishes
        return out_path

    monkeypatch.setattr(video, "generate", generate)
    app_module.run_job(cid)
    assert studio.ambience_calls == [] and studio.mux_calls == []
    assert clip_row(app_module, cid)["status"] == "cancelled" and files_of(app_module, cid) == []
    assert app_module._cancel_requested == set()


def test_a_local_take_never_uses_cloud_ambience(app_module, client, photo, generator, studio,
                                               monkeypatch):
    """A Sketch take is promised to stay on this computer: fal ambience would upload it."""
    monkeypatch.setenv("AMBIENCE_BACKEND", "fal")
    monkeypatch.setenv("FAL_KEY", "test-key")
    batch = animate(client, photo["id"], engine="sketch", occasion="Birthday")
    cid = batch["clip_id"]
    queued_settings = json.loads(clip_row(app_module, cid)["settings"])
    app_module.run_job(cid)

    assert studio.ambience_calls == [] and studio.mux_calls == [] and studio.statuses == []
    row = clip_row(app_module, cid)
    assert row["status"] == "done" and generator[0]["backend"] == "local"
    note = {"ambience": None, "voices": [], "failed": [], "skipped": ["ambience"]}
    assert json.loads(row["settings"]) == {**queued_settings, "sound": note}
    assert recipe_sound(client, cid) == note
    assert clip_file(app_module, cid).read_bytes() == b"fake mp4 " + cid.encode()
    assert files_of(app_module, cid) == [f"{cid}.mp4"]


def test_a_local_take_with_cloud_ambience_is_never_shown_as_adding_sound(app_module, client, photo,
                                                                        studio, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "fal")
    batch = animate(client, photo["id"])
    cid = batch["clip_id"]
    statuses = []
    real_add_sound = sound.add_sound

    def watching(*args, **kwargs):
        note = real_add_sound(*args, **kwargs)
        statuses.append(clip_row(app_module, cid)["status"])
        return note

    def generate(image_path, prompt, out_path, backend="local", **kwargs):
        Path(out_path).write_bytes(b"fake mp4")
        return out_path

    monkeypatch.setattr(video, "generate", generate)
    monkeypatch.setattr(sound, "add_sound", watching)
    app_module.run_job(cid)
    assert statuses == ["generating"] and clip_row(app_module, cid)["status"] == "done"


def test_a_cloud_take_may_use_cloud_ambience(app_module, client, photo, generator, studio, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "fal")
    batch = animate(client, photo["id"], engine="restore", occasion="Ballgame")
    cid = batch["clip_id"]
    app_module.run_job(cid)
    assert generator[0]["backend"] == "fal"
    assert studio.ambience_calls[0]["backend"] == "fal"
    assert studio.ambience_calls[0]["seconds"] == 5
    note = recipe_sound(client, cid)
    assert note["ambience"] == "fal" and note["skipped"] == []
    assert note["ambience_prompt"] == audio.ambience_prompt("Ballgame")
    assert clip_row(app_module, cid)["status"] == "done"


def test_run_job_does_not_add_sound_to_a_failed_take(app_module, client, photo, studio, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(video, "generate", boom)
    batch = animate(client, photo["id"])
    app_module.run_job(batch["clip_id"])
    row = clip_row(app_module, batch["clip_id"])
    assert row["status"] == "failed" and studio.ambience_calls == []
    assert "sound" not in json.loads(row["settings"])


def test_adding_sound_counts_as_being_made(app_module, client, photo):
    """A take in the sound step is active: it can't be kept or discarded, and the photo
    still shows as developing."""
    assert "adding_sound" in app_module.ACTIVE and "adding_sound" in app_module.STALL_SECONDS
    batch = animate(client, photo["id"])
    cid = batch["clip_id"]
    with app_module.db() as conn:
        conn.execute("UPDATE clips SET status='adding_sound', started_at=?, last_progress_at=?"
                     " WHERE id=?", (time.time(), time.time(), cid))
    try:
        assert client.post(f"/api/clips/{cid}/keep").status_code == 400
        assert client.delete(f"/api/clips/{cid}").status_code == 400
        entry = next(p for p in client.get("/api/photos").json() if p["id"] == photo["id"])
        assert entry["developing"] is True
        job = client.get(f"/api/jobs/{cid}").json()
        assert job["status"] == "adding_sound" and job["eta_seconds"] is not None
        assert job["stalled"] is False
        with app_module.db() as conn:  # silent for longer than the sound step is allowed
            conn.execute("UPDATE clips SET last_progress_at=? WHERE id=?",
                         (time.time() - app_module.STALL_SECONDS["adding_sound"] - 5, cid))
        assert client.get(f"/api/jobs/{cid}").json()["stalled"] is True
    finally:
        with app_module.db() as conn:
            conn.execute("UPDATE clips SET status='failed' WHERE id=?", (cid,))


def test_discarding_a_take_removes_a_half_made_sound_mix(app_module, client, photo):
    """A server stopped during the mux leaves <id>.part.mp4.sound.mp4 behind. The take is
    marked failed on restart; discarding it should take every file it left with it."""
    batch = animate(client, photo["id"])
    cid = batch["clip_id"]
    with app_module.db() as conn:
        conn.execute("UPDATE clips SET status='failed' WHERE id=?", (cid,))
    mix = app_module.CLIPS_DIR / f"{cid}.part.mp4.sound.mp4"
    mix.write_bytes(b"half a mix")
    try:
        assert client.delete(f"/api/clips/{cid}").status_code == 200
        assert clip_row(app_module, cid) is None
        assert not mix.exists()
    finally:
        mix.unlink(missing_ok=True)


# ------------------------------------------------- sound for a take that already exists

def _silent_take(app_module, client, photo, engine="sketch", **kwargs):
    batch = animate(client, photo["id"], scene="the dog barks", engine=engine, **kwargs)
    cid = batch["clip_id"]
    app_module.run_job(cid)
    assert clip_row(app_module, cid)["status"] == "done" and recipe_sound(client, cid) is None
    return cid


def test_sound_is_added_to_a_finished_take_without_remaking_it(app_module, client, photo, generator,
                                                               studio, monkeypatch):
    cid = _silent_take(app_module, client, photo)          # made while sound was off
    before = clip_file(app_module, cid).read_bytes()
    assert client.get(f"/api/clips/{cid}/sound").json()["can_add"] is False
    assert client.post(f"/api/clips/{cid}/sound").json()["detail"] == app_module.SOUND_NOT_SET_UP

    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    status = client.get(f"/api/clips/{cid}/sound").json()
    assert status["can_add"] is True and status["adding"] is False and status["has_sound"] is False
    assert status["reason"] is None and status["clip"]["id"] == cid

    r = client.post(f"/api/clips/{cid}/sound")
    assert r.status_code == 200 and r.json()["adding"] is True and r.json()["can_add"] is False
    assert client.get(f"/api/clips/{cid}/sound").json()["adding"] is True
    again = client.post(f"/api/clips/{cid}/sound")
    assert again.status_code == 409 and again.json()["detail"] == "Sound is already being added to this take."
    assert len(generator) == 1                              # the picture is never remade

    waiting = []
    while not app_module.job_queue.empty():
        waiting.append(app_module.job_queue.get_nowait())
    assert waiting[-1] == ("sound", cid)                    # what the worker would pick up
    note = app_module.add_sound_to_take(cid)
    assert note["ambience"] == "stable-audio" and note["added_at"]
    assert note["ambience_prompt"].startswith("The dog barks. Ambient sound")
    assert clip_file(app_module, cid).read_bytes() == before + b" +sound"
    assert files_of(app_module, cid) == [f"{cid}.mp4"]      # no working copy left behind
    assert [who for who, _ in studio.statuses] == ["ambience", "mux"]
    assert {st for _, st in studio.statuses} == {"done"}    # the take stayed usable throughout
    assert studio.ambience_calls[0]["clip_bytes"] == before and len(generator) == 1

    after = client.get(f"/api/clips/{cid}/sound").json()
    assert after["adding"] is False and after["has_sound"] is True and after["can_add"] is False
    assert after["reason"] == "This take already has sound."
    clip = client.get(f"/api/clips/{cid}").json()
    assert clip["status"] == "done" and clip["url"] == f"/media/clips/{cid}.mp4?v={note['added_at']}"
    assert clip["recipe"]["sound"]["ambience"] == "stable-audio"
    assert client.get(clip["url"]).content == before + b" +sound"
    assert client.post(f"/api/clips/{cid}/sound").status_code == 409


def test_a_sketch_take_is_never_sent_to_cloud_sound_afterwards_either(app_module, client, photo,
                                                                      generator, studio, monkeypatch):
    cid = _silent_take(app_module, client, photo)
    monkeypatch.setenv("AMBIENCE_BACKEND", "fal")
    status = client.get(f"/api/clips/{cid}/sound").json()
    assert status["can_add"] is False and status["reason"] == app_module.SOUND_STAYS_LOCAL
    r = client.post(f"/api/clips/{cid}/sound")
    assert r.status_code == 409 and r.json()["detail"] == app_module.SOUND_STAYS_LOCAL
    assert app_module.add_sound_to_take(cid) is None and studio.ambience_calls == []
    assert cid not in app_module._sound_jobs


def test_sound_that_fails_afterwards_leaves_the_take_as_it_was(app_module, client, photo, generator,
                                                               studio, monkeypatch):
    cid = _silent_take(app_module, client, photo)
    before = clip_file(app_module, cid).read_bytes()
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    studio.ambience_error = RuntimeError("the sound model fell over")
    assert client.post(f"/api/clips/{cid}/sound").status_code == 200
    app_module.job_queue.get_nowait()
    note = app_module.add_sound_to_take(cid)
    assert note["ambience"] is None and note["failed"][0]["part"] == "ambience" and "added_at" not in note
    assert clip_file(app_module, cid).read_bytes() == before and files_of(app_module, cid) == [f"{cid}.mp4"]
    clip = client.get(f"/api/clips/{cid}").json()
    assert clip["url"] == f"/media/clips/{cid}.mp4" and clip["recipe"]["sound"]["failed"]
    status = client.get(f"/api/clips/{cid}/sound").json()
    assert status["adding"] is False and status["has_sound"] is False and status["can_add"] is True   # try again


def test_a_take_discarded_while_sound_is_being_added_stays_gone(app_module, client, photo, generator,
                                                                studio, monkeypatch):
    cid = _silent_take(app_module, client, photo)
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    client.post(f"/api/clips/{cid}/sound"); app_module.job_queue.get_nowait()
    studio.during_ambience = lambda _cid: client.delete(f"/api/clips/{cid}")
    assert app_module.add_sound_to_take(cid) is None
    assert clip_row(app_module, cid) is None and files_of(app_module, cid) == []
    assert cid not in app_module._sound_jobs


def test_sound_can_only_be_added_to_a_finished_take_that_exists(app_module, client, photo, generator,
                                                                monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    assert client.get("/api/clips/nope/sound").status_code == 404
    assert client.post("/api/clips/nope/sound").status_code == 404
    queued = animate(client, photo["id"], scene="waiting")["clip_id"]
    r = client.post(f"/api/clips/{queued}/sound")
    assert r.status_code == 409 and r.json()["detail"] == "Sound can only be added to a finished take."
    cross = client.post(f"/api/clips/{queued}/sound", headers={"Origin": "https://evil.example"})
    assert cross.status_code == 403
    client.post(f"/api/clips/{queued}/cancel")
