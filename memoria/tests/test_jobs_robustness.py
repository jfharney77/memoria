"""The job runner under bad conditions: two workers after one take, failures half way
through a file, a locked or corrupt database row, takes removed or cancelled while they
are being made, running out of graphics memory, and takes that stop reporting progress.

Generation is faked (`video.generate` is replaced) and tests call app.run_job()
themselves. The database is shared by the whole session, so every assertion is scoped
to the takes a test queued, and every take of a photo uploaded here is deleted at
teardown together with its files: queued ones would sit "ahead" of other tests' takes
in ETA calculations, and finished fake takes (made in well under a millisecond) would
drag the observed seconds-per-take down to zero for tests that run later.
"""
import json
import sqlite3
import threading
import time
import types
from pathlib import Path

import pytest

from backend.generation import errors, style, video

STANDARD_5S = {"size": "standard", "seconds": 5, "width": 704, "height": 480, "num_frames": 121}


# ----------------------------------------------------------------- helpers

def clip_row(app_module, clip_id):
    with app_module.db() as conn:
        return conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()


def update(app_module, clip_id, **cols):
    with app_module.db() as conn:
        conn.execute(f"UPDATE clips SET {','.join(f'{c}=?' for c in cols)} WHERE id=?",
                     (*cols.values(), clip_id))


def files_of(app_module, clip_id) -> list[str]:
    """Every file in the outputs tree that belongs to this take."""
    return sorted(p.name for p in app_module.CLIPS_DIR.glob(f"{clip_id}*"))


def final(app_module, clip_id) -> Path:
    return app_module.CLIPS_DIR / f"{clip_id}.mp4"


def part(app_module, clip_id) -> Path:
    return app_module.CLIPS_DIR / f"{clip_id}.part.mp4"


@pytest.fixture(autouse=True)
def clean_slate(app_module, monkeypatch):
    for var in ("VIDEO_BACKEND", "NUM_FRAMES", "NUM_STEPS", "LTX_MODEL", "FAL_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(app_module, "OOM_STEP_DOWN", True)
    app_module._cancel_requested.clear()
    yield
    app_module._cancel_requested.clear()


@pytest.fixture()
def photos(app_module, upload):
    """Upload photos for this test; afterwards drop every take of them and its files."""
    made = []

    def _make(**kw):
        p = upload(**kw)
        made.append(p["id"])
        return p

    yield _make
    with app_module.db() as conn:
        for pid in made:
            ids = [r["id"] for r in conn.execute("SELECT id FROM clips WHERE photo_id=?", (pid,))]
            conn.execute("DELETE FROM clips WHERE photo_id=?", (pid,))
            for cid in ids:
                for f in app_module.CLIPS_DIR.glob(f"{cid}*"):
                    f.unlink()


@pytest.fixture()
def photo(photos):
    return photos()


@pytest.fixture()
def animate(client, photo):
    def _animate(photo_id=None, **body):
        body.setdefault("engine", "sketch")
        r = client.post(f"/api/photos/{photo_id or photo['id']}/animate", json=body)
        assert r.status_code == 200, r.text
        return r.json()
    return _animate


class Generator:
    """Stands in for video.generate. `script` holds one callable per call, run before
    the file is written; it gets the call (with on_stage and report) and may raise."""

    def __init__(self):
        self.calls = []
        self.script = []

    def __call__(self, image_path, prompt, out_path, backend="local", *, on_stage=None,
                 report=None, **kwargs):
        call = dict(image_path=image_path, prompt=prompt, out_path=out_path, backend=backend,
                    on_stage=on_stage, report=report, part_already_there=Path(out_path).exists(),
                    **kwargs)
        self.calls.append(call)
        if self.script:
            step = self.script.pop(0)
            if step is not None:
                step(call)
        Path(out_path).write_bytes(b"a finished take")
        return out_path


@pytest.fixture()
def generator(monkeypatch):
    gen = Generator()
    monkeypatch.setattr(video, "generate", gen)
    return gen


def raises(exc, write=None):
    """A script step that (optionally writes some of the file, then) raises."""
    def step(call):
        if write is not None:
            Path(call["out_path"]).write_bytes(write)
        raise exc
    return step


# ------------------------------------------------------------- claiming a take

def test_claim_marks_the_take_as_being_made_before_anything_else(app_module, animate, generator):
    cid = animate()["clip_id"]
    update(app_module, cid, progress=0.7)  # left over from an earlier life of the row
    seen = []
    generator.script = [lambda call: seen.append(dict(clip_row(app_module, cid)))]
    before = time.time()
    app_module.run_job(cid)
    row = seen[0]
    assert row["status"] == "generating" and row["progress"] is None
    assert before <= row["started_at"] <= time.time()
    assert row["last_progress_at"] == row["started_at"]
    assert row["filename"] is None and row["finished_at"] is None


def test_a_second_claim_while_the_take_is_being_made_is_a_no_op(app_module, animate, generator):
    cid = animate()["clip_id"]
    generator.script = [lambda call: app_module.run_job(cid)]  # another worker picks up the same id
    app_module.run_job(cid)
    assert len(generator.calls) == 1
    assert clip_row(app_module, cid)["status"] == "done"
    assert files_of(app_module, cid) == [f"{cid}.mp4"]


def test_only_one_of_several_workers_makes_a_take(app_module, animate, generator):
    cid = animate()["clip_id"]
    generator.script = [lambda call: time.sleep(0.005)]  # hold the take while the others arrive
    workers = 4
    barrier = threading.Barrier(workers)
    crashed = []

    def work():
        barrier.wait()
        try:
            app_module.run_job(cid)
        except Exception as exc:  # pragma: no cover - reported below
            crashed.append(exc)

    threads = [threading.Thread(target=work) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert crashed == []
    assert len(generator.calls) == 1
    row = clip_row(app_module, cid)
    assert row["status"] == "done" and row["filename"] == f"{cid}.mp4"
    assert files_of(app_module, cid) == [f"{cid}.mp4"]


@pytest.mark.parametrize("status", ["cancelled", "done", "failed", "generating"])
def test_a_take_that_is_no_longer_queued_is_not_claimed(app_module, animate, generator, status):
    cid = animate()["clip_id"]
    update(app_module, cid, status=status)
    before = dict(clip_row(app_module, cid))
    app_module.run_job(cid)
    assert generator.calls == []
    assert dict(clip_row(app_module, cid)) == before
    assert files_of(app_module, cid) == []
    update(app_module, cid, status="failed")  # don't leave a take that looks busy


# ------------------------------------------------- part file, rename, clean-up

def test_take_is_written_as_a_part_file_and_renamed_when_finished(app_module, client, animate, generator):
    cid = animate()["clip_id"]
    during = []

    def step(call):
        Path(call["out_path"]).write_bytes(b"half")
        during.append((files_of(app_module, cid), client.get(f"/media/clips/{cid}.mp4").status_code,
                       client.get(f"/api/clips/{cid}").json()["url"]))

    generator.script = [step]
    app_module.run_job(cid)
    assert generator.calls[0]["out_path"] == str(part(app_module, cid))
    # while it was being made, nothing was served under the take's final name
    assert during == [([f"{cid}.part.mp4"], 404, None)]
    assert files_of(app_module, cid) == [f"{cid}.mp4"]
    assert final(app_module, cid).read_bytes() == b"a finished take"
    row = clip_row(app_module, cid)
    assert row["status"] == "done" and row["filename"] == f"{cid}.mp4"
    assert client.get(f"/api/clips/{cid}").json()["url"] == f"/media/clips/{cid}.mp4"


def test_era_styling_is_applied_to_the_part_file_before_the_rename(app_module, animate, generator,
                                                                 monkeypatch):
    cid = animate(era="90s camcorder")["clip_id"]
    styled = []

    def fake_apply(path, era):
        styled.append((path, files_of(app_module, cid)))
        Path(path).write_bytes(b"styled")
        return True

    monkeypatch.setattr(style, "apply_era", fake_apply)
    app_module.run_job(cid)
    # the picture without its look is set by first, for changing the look later
    assert styled == [(str(part(app_module, cid)), [f"{cid}.part.mp4", f"{cid}.plain.mp4"])]
    assert files_of(app_module, cid) == [f"{cid}.mp4", f"{cid}.plain.mp4"]
    assert final(app_module, cid).read_bytes() == b"styled"


@pytest.mark.parametrize("exc", [OSError(28, "No space left on device"), ValueError("shape mismatch"),
                                 RuntimeError("CUDA out of memory")])
def test_a_take_that_fails_part_way_leaves_no_file(app_module, animate, generator, exc):
    cid = animate()["clip_id"]
    generator.script = [raises(exc, write=b"half an mp4")]
    app_module.run_job(cid)
    row = clip_row(app_module, cid)
    assert row["status"] == "failed" and row["filename"] is None
    assert row["error"] == errors.friendly(exc, json.loads(row["settings"]))
    assert row["error_detail"] == f"{type(exc).__name__}: {exc}"
    assert row["finished_at"] >= row["started_at"]
    assert files_of(app_module, cid) == []


def test_a_take_that_fails_while_being_styled_leaves_no_file(app_module, animate, generator, monkeypatch):
    cid = animate(era="90s camcorder")["clip_id"]

    def broken(path, era):
        raise RuntimeError("encoder crashed")

    monkeypatch.setattr(style, "apply_era", broken)
    app_module.run_job(cid)
    row = clip_row(app_module, cid)
    assert row["status"] == "failed" and row["error"] == errors.GENERIC
    assert row["error_detail"] == "RuntimeError: encoder crashed"
    assert files_of(app_module, cid) == []


def test_a_take_whose_rename_fails_is_failed_and_leaves_no_file(app_module, animate, generator, monkeypatch):
    cid = animate()["clip_id"]

    def full(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(app_module.os, "replace", full)
    app_module.run_job(cid)
    monkeypatch.undo()
    row = clip_row(app_module, cid)
    assert row["status"] == "failed" and "disk is full" in row["error"]
    assert row["filename"] is None and files_of(app_module, cid) == []


def test_error_detail_is_capped(app_module, animate, generator):
    cid = animate()["clip_id"]
    generator.script = [raises(ValueError("x" * 5000))]
    app_module.run_job(cid)
    detail = clip_row(app_module, cid)["error_detail"]
    assert len(detail) == 2000 and detail.startswith("ValueError: xxx")


# ------------------------------------------------- database trouble mid-take

def test_progress_writes_are_best_effort(app_module, animate, generator, monkeypatch):
    """A progress update that cannot be written must not cost the take."""
    cid = animate()["clip_id"]
    real_db = app_module.db
    refused = []

    def locked():
        refused.append(1)
        raise sqlite3.OperationalError("database is locked")

    def step(call):
        call["on_stage"]("generating", 0.25)
        monkeypatch.setattr(app_module, "db", locked)
        try:
            call["on_stage"]("generating", 0.5)  # must not raise
            call["on_stage"]("encoding", None)
        finally:
            monkeypatch.setattr(app_module, "db", real_db)

    generator.script = [step]
    app_module.run_job(cid)
    assert len(refused) == 2
    row = clip_row(app_module, cid)
    assert row["status"] == "done" and row["progress"] == 1 and row["filename"] == f"{cid}.mp4"
    assert files_of(app_module, cid) == [f"{cid}.mp4"]


def test_each_progress_report_refreshes_last_progress_at(app_module, animate, generator):
    cid = animate()["clip_id"]
    seen = []

    def step(call):
        update(app_module, cid, last_progress_at=1.0)
        call["on_stage"]("generating", 0.5)
        seen.append(dict(clip_row(app_module, cid)))

    generator.script = [step]
    before = time.time()
    app_module.run_job(cid)
    assert seen[0]["status"] == "generating" and seen[0]["progress"] == 0.5
    assert before <= seen[0]["last_progress_at"] <= time.time()


@pytest.fixture()
def no_naps(app_module, monkeypatch):
    """Record the retry waits instead of sleeping through them."""
    naps = []
    monkeypatch.setattr(app_module, "time", types.SimpleNamespace(
        time=time.time, sleep=naps.append, strftime=time.strftime, localtime=time.localtime))
    return naps


def flaky_db(app_module, monkeypatch, failures):
    """Make the next `failures` database connections fail as a locked database does."""
    real_db = app_module.db
    left = [failures]

    def db():
        if left[0] > 0:
            left[0] -= 1
            raise sqlite3.OperationalError("database is locked")
        return real_db()

    monkeypatch.setattr(app_module, "db", db)


def test_write_retries_while_the_database_is_locked(app_module, animate, monkeypatch, no_naps):
    cid = animate()["clip_id"]
    flaky_db(app_module, monkeypatch, 2)
    assert app_module._write("UPDATE clips SET error_detail=? WHERE id=?", ("noted", cid)) == 1
    assert no_naps == [0.5, 1.0]
    assert clip_row(app_module, cid)["error_detail"] == "noted"
    assert app_module._write("UPDATE clips SET error_detail='x' WHERE id='nosuchclip'", ()) == 0


def test_write_gives_up_after_four_attempts(app_module, animate, monkeypatch, no_naps):
    cid = animate()["clip_id"]
    flaky_db(app_module, monkeypatch, 4)
    with pytest.raises(sqlite3.OperationalError):
        app_module._write("UPDATE clips SET error_detail=? WHERE id=?", ("noted", cid))
    assert no_naps == [0.5, 1.0, 1.5]
    assert clip_row(app_module, cid)["error_detail"] is None  # the fifth connection works again


def test_a_finished_take_survives_a_locked_database_at_the_last_write(app_module, animate, generator,
                                                                      monkeypatch, no_naps):
    cid = animate()["clip_id"]
    generator.script = [lambda call: flaky_db(app_module, monkeypatch, 2)]
    app_module.run_job(cid)
    assert no_naps == [0.5, 1.0]
    row = clip_row(app_module, cid)
    assert row["status"] == "done" and row["filename"] == f"{cid}.mp4"
    assert files_of(app_module, cid) == [f"{cid}.mp4"]


def test_a_failure_is_still_recorded_when_the_database_is_briefly_locked(app_module, animate, generator,
                                                                        monkeypatch, no_naps):
    cid = animate()["clip_id"]

    def step(call):
        flaky_db(app_module, monkeypatch, 1)
        raise ValueError("shape mismatch")

    generator.script = [step]
    app_module.run_job(cid)
    assert no_naps == [0.5]
    row = clip_row(app_module, cid)
    assert row["status"] == "failed" and row["error"] == errors.GENERIC


# ----------------------------------------------------------- corrupt settings

@pytest.mark.parametrize("stored,detail", [
    ("{not json", "ValueError"),
    ('{"backend": "local"', "ValueError"),
    ('["local"]', "ValueError"),  # valid JSON, but not an object
])
def test_corrupt_settings_fail_the_take_instead_of_leaving_it_queued(app_module, client, animate,
                                                                     generator, stored, detail):
    cid = animate()["clip_id"]
    update(app_module, cid, settings=stored)
    app_module.run_job(cid)  # must not raise
    assert generator.calls == []
    row = clip_row(app_module, cid)
    assert row["status"] == "failed" and row["error"] == errors.GENERIC
    assert row["error_detail"].startswith(detail)
    assert row["started_at"] <= row["finished_at"]
    assert files_of(app_module, cid) == []
    assert client.get(f"/api/jobs/{cid}").json()["status"] == "failed"
    update(app_module, cid, settings=None)  # so the shared album listing can still parse the row


# --------------------------------------------------- row removed during a take

def test_a_take_whose_row_vanishes_mid_run_leaves_no_file(app_module, animate, generator):
    cid = animate()["clip_id"]

    def step(call):
        with app_module.db() as conn:
            conn.execute("DELETE FROM clips WHERE id=?", (cid,))

    generator.script = [step]
    app_module.run_job(cid)  # must not raise
    assert len(generator.calls) == 1
    assert clip_row(app_module, cid) is None
    assert files_of(app_module, cid) == []
    assert cid not in app_module._cancel_requested


def test_a_failing_take_whose_row_vanished_is_cleaned_up_quietly(app_module, animate, generator):
    cid = animate()["clip_id"]

    def step(call):
        Path(call["out_path"]).write_bytes(b"half")
        with app_module.db() as conn:
            conn.execute("DELETE FROM clips WHERE id=?", (cid,))
        raise ValueError("shape mismatch")

    generator.script = [step]
    app_module.run_job(cid)
    assert clip_row(app_module, cid) is None and files_of(app_module, cid) == []


# ----------------------------------------------------------------- cancelling

@pytest.mark.parametrize("url", ["/api/clips/nosuch/cancel", "/api/batches/nosuch/cancel"])
def test_cancel_unknown_id_is_404(app_module, client, url):
    r = client.post(url)
    assert r.status_code == 404
    assert r.json()["detail"] == ("clip not found" if "clips" in url else "batch not found")
    assert app_module._cancel_requested == set()


def test_cancel_a_queued_take_stops_it_at_once(app_module, client, animate, generator):
    batch = animate(takes=2)
    cid, other = batch["clip_ids"]
    before = time.time()
    r = client.post(f"/api/clips/{cid}/cancel")
    assert r.status_code == 200
    assert r.json() == {"ok": True, "cancelled": [cid], "stopping": []}
    row = clip_row(app_module, cid)
    assert row["status"] == "cancelled" and before <= row["finished_at"] <= time.time()
    assert row["error"] is None and row["filename"] is None and row["started_at"] is None
    assert app_module._cancel_requested == set()
    assert clip_row(app_module, other)["status"] == "queued"  # only the one asked for

    app_module.run_job(cid)  # the worker reaches it later: nothing is made
    assert generator.calls == []
    assert clip_row(app_module, cid)["status"] == "cancelled"
    assert files_of(app_module, cid) == []


def test_cancel_a_batch_of_queued_takes(app_module, client, animate, generator):
    batch = animate(takes=3)
    other = animate(takes=1)
    r = client.post(f"/api/batches/{batch['batch_id']}/cancel")
    assert r.status_code == 200
    assert r.json() == {"ok": True, "cancelled": batch["clip_ids"], "stopping": []}
    assert [clip_row(app_module, c)["status"] for c in batch["clip_ids"]] == ["cancelled"] * 3
    assert clip_row(app_module, other["clip_id"])["status"] == "queued"
    assert app_module._cancel_requested == set()
    for cid in batch["clip_ids"]:
        app_module.run_job(cid)
    assert generator.calls == []
    body = client.get(f"/api/batches/{batch['batch_id']}").json()
    assert [t["status"] for t in body["takes"]] == ["cancelled"] * 3
    assert body["eta_seconds"] is None


def test_cancel_a_take_in_flight_stops_it_at_the_next_progress_report(app_module, client, animate,
                                                                    generator):
    cid = animate()["clip_id"]
    answers, after_stop = [], []

    def step(call):
        call["report"]["peak_vram_gb"] = 5.5
        call["on_stage"]("generating", 0.25)
        Path(call["out_path"]).write_bytes(b"half an mp4")
        answers.append(client.post(f"/api/clips/{cid}/cancel").json())
        answers.append(dict(clip_row(app_module, cid)))
        call["on_stage"]("generating", 0.5)
        after_stop.append("the generator carried on")

    generator.script = [step]
    before = time.time()
    app_module.run_job(cid)  # video.Cancelled must not escape
    assert answers[0] == {"ok": True, "cancelled": [], "stopping": [cid]}
    # asking is not stopping: until the next report the take is still being made
    assert answers[1]["status"] == "generating" and answers[1]["progress"] == 0.25
    assert after_stop == []
    row = clip_row(app_module, cid)
    assert row["status"] == "cancelled" and row["progress"] is None
    assert row["error"] is None and row["error_detail"] is None and row["filename"] is None
    assert before <= row["finished_at"] <= time.time()
    assert row["peak_vram_gb"] == 5.5
    assert files_of(app_module, cid) == []
    assert app_module._cancel_requested == set()


def test_cancel_a_batch_stops_the_take_in_flight_and_the_ones_waiting(app_module, client, animate,
                                                                      generator):
    batch = animate(takes=3)
    first, second, third = batch["clip_ids"]
    app_module.run_job(first)
    answers = []

    def step(call):
        Path(call["out_path"]).write_bytes(b"half an mp4")
        answers.append(client.post(f"/api/batches/{batch['batch_id']}/cancel").json())
        call["on_stage"]("encoding", None)

    generator.script = [step]
    app_module.run_job(second)
    assert answers == [{"ok": True, "cancelled": [third], "stopping": [second]}]
    assert [clip_row(app_module, c)["status"] for c in batch["clip_ids"]] == \
        ["done", "cancelled", "cancelled"]
    # the finished take is untouched; the stopped ones left nothing
    assert files_of(app_module, first) == [f"{first}.mp4"]
    assert files_of(app_module, second) == [] and files_of(app_module, third) == []
    assert app_module._cancel_requested == set()
    app_module.run_job(third)
    assert len(generator.calls) == 2


def test_cancel_lands_even_if_the_generator_reports_nothing_more(app_module, client, animate, generator):
    cid = animate()["clip_id"]
    generator.script = [lambda call: client.post(f"/api/clips/{cid}/cancel")]
    app_module.run_job(cid)  # the fake then writes the whole file and returns normally
    row = clip_row(app_module, cid)
    assert row["status"] == "cancelled" and row["filename"] is None
    assert files_of(app_module, cid) == []
    assert app_module._cancel_requested == set()


def test_cancel_during_era_styling_stops_before_the_encode(app_module, client, animate, generator,
                                                           monkeypatch):
    cid = animate(era="90s camcorder")["clip_id"]
    styled = []
    monkeypatch.setattr(style, "apply_era", lambda path, era: styled.append(era) or True)
    generator.script = [lambda call: client.post(f"/api/clips/{cid}/cancel")]
    app_module.run_job(cid)
    assert styled == []
    assert clip_row(app_module, cid)["status"] == "cancelled"
    assert files_of(app_module, cid) == []


def test_cancel_requested_while_styling_discards_the_styled_take(app_module, client, animate, generator,
                                                                monkeypatch):
    cid = animate(era="90s camcorder")["clip_id"]

    def slow_encode(path, era):
        client.post(f"/api/clips/{cid}/cancel")
        return True

    monkeypatch.setattr(style, "apply_era", slow_encode)
    app_module.run_job(cid)
    assert clip_row(app_module, cid)["status"] == "cancelled"
    assert files_of(app_module, cid) == []
    assert app_module._cancel_requested == set()


@pytest.mark.parametrize("status", ["done", "failed", "cancelled"])
def test_cancel_a_take_that_has_ended_changes_nothing(app_module, client, animate, generator, status):
    cid = animate()["clip_id"]
    if status == "done":
        app_module.run_job(cid)
    elif status == "failed":
        generator.script = [raises(ValueError("x"))]
        app_module.run_job(cid)
    else:
        client.post(f"/api/clips/{cid}/cancel")
    before = dict(clip_row(app_module, cid))
    assert before["status"] == status
    r = client.post(f"/api/clips/{cid}/cancel")
    assert r.status_code == 200 and r.json() == {"ok": True, "cancelled": [], "stopping": []}
    assert dict(clip_row(app_module, cid)) == before
    assert app_module._cancel_requested == set()
    assert files_of(app_module, cid) == ([f"{cid}.mp4"] if status == "done" else [])


def test_a_cancelled_take_does_not_stop_the_next_one(app_module, client, animate, generator):
    batch = animate(takes=2)
    first, second = batch["clip_ids"]

    def step(call):
        client.post(f"/api/clips/{first}/cancel")
        call["on_stage"]("generating", 0.1)

    generator.script = [step]
    app_module.run_job(first)
    app_module.run_job(second)
    assert [clip_row(app_module, c)["status"] for c in batch["clip_ids"]] == ["cancelled", "done"]
    assert files_of(app_module, second) == [f"{second}.mp4"]


def test_a_cancelled_take_as_the_api_shows_it(app_module, client, photo, animate, generator):
    batch = animate()
    cid = batch["clip_id"]
    client.post(f"/api/clips/{cid}/cancel")
    clip = client.get(f"/api/clips/{cid}").json()
    assert clip["status"] == "cancelled" and clip["url"] is None and clip["error"] is None
    assert clip["eta_seconds"] is None and clip["stalled"] is False and clip["progress"] is None
    job = client.get(f"/api/jobs/{cid}").json()
    assert job == {"id": cid, "status": "cancelled", "progress": None, "eta_seconds": None,
                   "eta_basis": None, "eta_load_seconds": None,
                   "stalled": False, "error": None, "url": None}
    album = next(p for p in client.get("/api/photos").json() if p["id"] == photo["id"])
    assert album["developing"] is False and album["kept_clip"] is None
    # it is not a finished take, so it cannot be kept; but it can be made again or discarded
    assert client.post(f"/api/clips/{cid}/keep").status_code == 400
    again = client.post(f"/api/clips/{cid}/regenerate", json={})
    assert again.status_code == 200
    assert clip_row(app_module, again.json()["clip_id"])["seed"] == clip_row(app_module, cid)["seed"]
    assert client.delete(f"/api/clips/{cid}").status_code == 200
    assert clip_row(app_module, cid) is None


def test_cancelled_takes_are_not_counted_as_work_ahead(app_module, client, animate, monkeypatch):
    monkeypatch.setattr(app_module, "_take_estimate", lambda conn, backend, settings=None: (100.0, "observed"))
    batch = animate(takes=2)
    first, second = batch["clip_ids"]
    etas = [t["eta_seconds"] for t in client.get(f"/api/batches/{batch['batch_id']}").json()["takes"]]
    assert etas[1] - etas[0] == 100
    client.post(f"/api/clips/{first}/cancel")
    takes = client.get(f"/api/batches/{batch['batch_id']}").json()["takes"]
    assert takes[0]["eta_seconds"] is None and takes[1]["eta_seconds"] == etas[0]


# ------------------------------------------------ step-down ladder: video.step_down

def test_step_down_ladder_landscape():
    asked = video.resolve_settings((640, 480), "local")
    assert {k: asked[k] for k in STANDARD_5S} == STANDARD_5S
    first = video.step_down(asked)
    assert first == {**asked, "seconds": 3, "num_frames": 73}  # shorter first, same picture size
    second = video.step_down(first)
    assert second == {**first, "size": "small", "width": 512, "height": 352}
    assert video.step_down(second) is None  # nothing lighter is left


def test_step_down_ladder_portrait():
    asked = video.resolve_settings((480, 640), "local")
    assert (asked["width"], asked["height"]) == (480, 704)
    first = video.step_down(asked)
    assert first == {**asked, "seconds": 3, "num_frames": 73}
    second = video.step_down(first)
    assert second == {**first, "size": "small", "width": 352, "height": 512}  # still portrait
    assert video.step_down(second) is None


@pytest.mark.parametrize("image", [(640, 480), (480, 640)])
def test_step_down_from_a_short_standard_clip_goes_straight_to_small(image):
    asked = video.resolve_settings(image, "local", seconds=3)
    lighter = video.step_down(asked)
    small = video.resolve_settings(image, "local", size="small", seconds=3)
    assert lighter == small
    assert video.step_down(lighter) is None


def test_step_down_from_a_small_five_second_clip_only_shortens():
    asked = video.resolve_settings((640, 480), "local", size="small")
    lighter = video.step_down(asked)
    assert lighter == video.resolve_settings((640, 480), "local", size="small", seconds=3)
    assert video.step_down(lighter) is None


def test_step_down_returns_a_copy_and_keeps_everything_else():
    asked = video.resolve_settings((640, 480), "local")
    snapshot = dict(asked)
    lighter = video.step_down({**asked, "stepped_down_from": {"size": "standard"}})
    assert asked == snapshot
    for key in ("backend", "model", "num_inference_steps", "fps"):
        assert lighter[key] == asked[key]
    assert lighter["stepped_down_from"] == {"size": "standard"}


def test_every_rung_of_the_ladder_suits_the_model_and_gets_lighter():
    for image in ((640, 480), (480, 640)):
        s = video.resolve_settings(image, "local")
        cost = s["width"] * s["height"] * s["num_frames"]
        while (s := video.step_down(s)) is not None:
            assert s["width"] % 32 == 0 and s["height"] % 32 == 0 and (s["num_frames"] - 1) % 8 == 0
            assert s["width"] * s["height"] * s["num_frames"] < cost
            cost = s["width"] * s["height"] * s["num_frames"]


@pytest.mark.parametrize("settings", [None, {}, {"backend": "fal", "model": "fal-ai/wan/v2.2-a14b/image-to-video", "seconds": 5},
                                      {"size": "standard", "num_frames": 121, "width": 704, "height": 480}])
def test_step_down_is_only_for_local_takes(settings):
    assert video.step_down(settings) is None


# ---------------------------------------------- step-down in run_job after OOM

def oom(write=b"half"):
    return raises(video.OutOfVRAM("out of memory while generating"), write=write)


def test_out_of_memory_retries_with_a_shorter_clip(app_module, client, animate, generator):
    cid = animate()["clip_id"]
    asked = json.loads(clip_row(app_module, cid)["settings"])
    mid = []
    generator.script = [oom(), lambda call: mid.append(dict(clip_row(app_module, cid)))]
    app_module.run_job(cid)

    assert [c["settings"] for c in generator.calls] == [
        asked, {**asked, "seconds": 3, "num_frames": 73, "stepped_down_from": STANDARD_5S}]
    assert generator.calls[1]["part_already_there"] is False  # the failed attempt's file was cleared
    # during the second attempt the row already says what is really being made
    assert json.loads(mid[0]["settings"]) == generator.calls[1]["settings"]
    assert mid[0]["status"] == "generating" and mid[0]["progress"] is None

    row = clip_row(app_module, cid)
    assert row["status"] == "done" and row["error"] is None and row["error_detail"] is None
    used = json.loads(row["settings"])
    assert used == {**asked, "seconds": 3, "num_frames": 73, "stepped_down_from": STANDARD_5S}
    assert files_of(app_module, cid) == [f"{cid}.mp4"]

    clip = client.get(f"/api/clips/{cid}").json()
    assert clip["settings"] == used
    assert clip["recipe"]["stepped_down_from"] == STANDARD_5S
    assert clip["recipe"]["settings"]["seconds"] == 3


def test_out_of_memory_twice_ends_at_the_small_size_and_remembers_what_was_asked(app_module, client,
                                                                              animate, generator):
    cid = animate()["clip_id"]
    asked = json.loads(clip_row(app_module, cid)["settings"])
    generator.script = [oom(), oom()]
    app_module.run_job(cid)
    assert len(generator.calls) == 3
    used = json.loads(clip_row(app_module, cid)["settings"])
    assert used == {**asked, "seconds": 3, "num_frames": 73, "size": "small", "width": 512,
                    "height": 352, "stepped_down_from": STANDARD_5S}  # the first ask, not the 3 s one
    assert generator.calls[2]["settings"] == used
    assert clip_row(app_module, cid)["status"] == "done"
    assert client.get(f"/api/clips/{cid}").json()["recipe"]["stepped_down_from"] == STANDARD_5S


def test_out_of_memory_step_down_keeps_a_portrait_take_portrait(app_module, photos, animate, generator):
    tall = photos(size=(48, 64))
    cid = animate(tall["id"], seconds=3)["clip_id"]
    generator.script = [oom()]
    app_module.run_job(cid)
    used = json.loads(clip_row(app_module, cid)["settings"])
    assert (used["size"], used["width"], used["height"], used["num_frames"]) == ("small", 352, 512, 73)
    assert used["stepped_down_from"] == {"size": "standard", "seconds": 3, "width": 480, "height": 704,
                                         "num_frames": 73}


def test_out_of_memory_with_nothing_lighter_left_fails_plainly(app_module, client, animate, generator):
    cid = animate()["clip_id"]
    asked = json.loads(clip_row(app_module, cid)["settings"])
    generator.script = [oom(), oom(), oom()]
    app_module.run_job(cid)
    assert len(generator.calls) == 3  # standard 5 s, standard 3 s, small 3 s: then it gives up
    row = clip_row(app_module, cid)
    assert row["status"] == "failed" and row["filename"] is None
    assert row["error_detail"] == "OutOfVRAM: out of memory while generating"
    tried = json.loads(row["settings"])
    assert tried == {**asked, "seconds": 3, "num_frames": 73, "size": "small", "width": 512,
                     "height": 352, "stepped_down_from": STANDARD_5S}
    # the advice no longer suggests the settings that were already tried
    assert row["error"] == errors.friendly(video.OutOfVRAM("x"), tried)
    assert row["error"].startswith("Your graphics card ran out of memory")
    assert "3-second" not in row["error"] and "small size" not in row["error"]
    assert files_of(app_module, cid) == []
    assert client.get(f"/api/clips/{cid}").json()["recipe"]["stepped_down_from"] == STANDARD_5S


def test_a_take_already_at_the_lightest_settings_fails_on_the_first_out_of_memory(app_module, animate,
                                                                               generator):
    cid = animate(size="small", seconds=3)["clip_id"]
    asked = clip_row(app_module, cid)["settings"]
    generator.script = [oom()]
    app_module.run_job(cid)
    assert len(generator.calls) == 1
    row = clip_row(app_module, cid)
    assert row["status"] == "failed" and row["settings"] == asked  # nothing was changed


def test_step_down_can_be_turned_off(app_module, client, animate, generator, monkeypatch):
    monkeypatch.setattr(app_module, "OOM_STEP_DOWN", False)
    cid = animate()["clip_id"]
    asked = clip_row(app_module, cid)["settings"]
    generator.script = [oom()]
    app_module.run_job(cid)
    assert len(generator.calls) == 1
    row = clip_row(app_module, cid)
    assert row["status"] == "failed" and row["settings"] == asked
    assert "3-second" in row["error"] and "small size" in row["error"]  # so the person can choose
    assert files_of(app_module, cid) == []
    assert client.get(f"/api/clips/{cid}").json()["recipe"]["stepped_down_from"] is None


def test_cloud_takes_are_never_stepped_down(app_module, animate, generator):
    cid = animate(engine="restore")["clip_id"]
    asked = clip_row(app_module, cid)["settings"]
    generator.script = [oom()]
    app_module.run_job(cid)
    assert len(generator.calls) == 1
    row = clip_row(app_module, cid)
    assert row["status"] == "failed" and row["settings"] == asked


def test_only_a_real_out_of_vram_signal_is_retried(app_module, animate, generator):
    cid = animate()["clip_id"]
    generator.script = [raises(RuntimeError("CUDA out of memory"))]  # not video.OutOfVRAM
    app_module.run_job(cid)
    assert len(generator.calls) == 1 and clip_row(app_module, cid)["status"] == "failed"


def test_a_different_failure_after_stepping_down_is_reported_as_itself(app_module, animate, generator):
    cid = animate()["clip_id"]
    generator.script = [oom(), raises(OSError(28, "No space left on device"), write=b"half")]
    app_module.run_job(cid)
    row = clip_row(app_module, cid)
    assert row["status"] == "failed" and "disk is full" in row["error"]
    assert json.loads(row["settings"])["stepped_down_from"] == STANDARD_5S
    assert files_of(app_module, cid) == []


def test_cancel_between_out_of_memory_attempts_is_honoured(app_module, client, animate, generator):
    cid = animate()["clip_id"]

    def second_attempt(call):
        client.post(f"/api/clips/{cid}/cancel")
        call["on_stage"]("generating", 0.0)

    generator.script = [oom(), second_attempt]
    app_module.run_job(cid)
    assert clip_row(app_module, cid)["status"] == "cancelled"
    assert files_of(app_module, cid) == []


def test_regenerating_a_stepped_down_take_copies_the_settings_without_the_note(app_module, client,
                                                                               animate, generator):
    cid = animate()["clip_id"]
    asked = json.loads(clip_row(app_module, cid)["settings"])
    generator.script = [oom()]
    app_module.run_job(cid)
    r = client.post(f"/api/clips/{cid}/regenerate", json={})
    assert r.status_code == 200, r.text
    new = clip_row(app_module, r.json()["clip_id"])
    # the settings the take was really made with, minus the note about how it got there
    assert json.loads(new["settings"]) == {**asked, "seconds": 3, "num_frames": 73}
    assert client.get(f"/api/clips/{new['id']}").json()["recipe"]["stepped_down_from"] is None
    # the source take keeps its note
    assert json.loads(clip_row(app_module, cid)["settings"])["stepped_down_from"] == STANDARD_5S


# ------------------------------------------------------------- era_applied

def test_recipe_says_when_the_era_look_could_not_be_applied(app_module, client, animate, generator,
                                                            monkeypatch):
    monkeypatch.setattr(style, "apply_era", lambda path, era: False)  # ffmpeg missing or failed
    batch = animate(era="90s camcorder")
    cid = batch["clip_id"]
    asked = json.loads(clip_row(app_module, cid)["settings"])
    queued = client.get(f"/api/clips/{cid}").json()["recipe"]
    assert queued["era_applied"] is True  # nothing has gone wrong yet
    app_module.run_job(cid)

    row = clip_row(app_module, cid)
    assert row["status"] == "done" and files_of(app_module, cid) == [f"{cid}.mp4"]
    why = style.era_problem("90s camcorder") or style.ENCODE_FAILED  # ffmpeg there: the encode failed
    assert json.loads(row["settings"]) == {**asked, "era_applied": False, "era_problem": why}
    for shown in (client.get(f"/api/clips/{cid}").json(),
                  client.get(f"/api/batches/{batch['batch_id']}").json()["takes"][0]):
        assert shown["recipe"]["era"] == "90s camcorder" and shown["recipe"]["era_filter"]
        assert shown["recipe"]["era_applied"] is False
        assert shown["recipe"]["era_problem"] == why
        assert shown["settings"]["era_applied"] is False


def test_recipe_era_applied_is_true_when_styled_and_none_without_an_era(app_module, client, animate,
                                                                      generator, monkeypatch):
    monkeypatch.setattr(style, "apply_era", lambda path, era: True)
    styled, plain = animate(era="90s camcorder")["clip_id"], animate()["clip_id"]
    app_module.run_job(styled)
    app_module.run_job(plain)
    assert client.get(f"/api/clips/{styled}").json()["recipe"]["era_applied"] is True
    assert "era_applied" not in json.loads(clip_row(app_module, styled)["settings"])
    assert client.get(f"/api/clips/{plain}").json()["recipe"]["era_applied"] is None
    assert "era_applied" not in json.loads(clip_row(app_module, plain)["settings"])


def test_regenerate_does_not_copy_the_era_applied_note(app_module, client, animate, generator, monkeypatch):
    applied = [False, True]
    monkeypatch.setattr(style, "apply_era", lambda path, era: applied.pop(0))
    cid = animate(era="90s camcorder")["clip_id"]
    asked = json.loads(clip_row(app_module, cid)["settings"])
    app_module.run_job(cid)
    assert json.loads(clip_row(app_module, cid)["settings"])["era_applied"] is False

    r = client.post(f"/api/clips/{cid}/regenerate", json={})
    assert r.status_code == 200, r.text
    again = r.json()["clip_id"]
    assert json.loads(clip_row(app_module, again)["settings"]) == asked
    assert clip_row(app_module, again)["era"] == "90s camcorder"
    app_module.run_job(again)  # this time the look is applied
    assert generator.calls[1]["settings"] == asked
    assert json.loads(clip_row(app_module, again)["settings"]) == asked
    assert client.get(f"/api/clips/{again}").json()["recipe"]["era_applied"] is True
    # and the first take still says the truth about itself
    assert client.get(f"/api/clips/{cid}").json()["recipe"]["era_applied"] is False


def test_both_notes_are_stripped_together_on_regenerate(app_module, client, animate, generator, monkeypatch):
    monkeypatch.setattr(style, "apply_era", lambda path, era: False)
    cid = animate(era="90s camcorder")["clip_id"]
    asked = json.loads(clip_row(app_module, cid)["settings"])
    generator.script = [oom()]
    app_module.run_job(cid)
    used = json.loads(clip_row(app_module, cid)["settings"])
    assert used["era_applied"] is False and used["stepped_down_from"] == STANDARD_5S
    new = client.post(f"/api/clips/{cid}/regenerate", json={"same_seed": False, "takes": 2}).json()
    for again in new["clip_ids"]:
        assert json.loads(clip_row(app_module, again)["settings"]) == \
            {**asked, "seconds": 3, "num_frames": 73}


# ------------------------------------------------------------------ stalling

def shown(client, cid, batch_id):
    """The stalled flag everywhere the UI can read it."""
    return (client.get(f"/api/clips/{cid}").json()["stalled"],
            client.get(f"/api/jobs/{cid}").json()["stalled"],
            client.get(f"/api/batches/{batch_id}").json()["takes"][0]["stalled"])


@pytest.fixture()
def active_take(app_module, animate):
    """A take frozen in an active state; set back to failed afterwards so it never
    looks like work in progress to another test."""
    batch = animate()

    def _set(status, **cols):
        update(app_module, batch["clip_id"], status=status, **cols)
        return batch["clip_id"], batch["batch_id"]

    yield _set
    update(app_module, batch["clip_id"], status="failed")


def test_stall_thresholds(app_module):
    assert app_module.STALL_SECONDS["generating"] == 600.0   # MEMORIA_STALL_MINUTES default
    assert app_module.STALL_SECONDS["encoding"] == 600.0
    assert app_module.STALL_SECONDS["loading_model"] == 2700.0  # a first run may be downloading
    assert set(app_module.STALL_SECONDS) == set(app_module.ACTIVE)


@pytest.mark.parametrize("status", ["loading_model", "generating", "encoding"])
def test_an_active_take_with_no_recent_progress_is_flagged_stalled(app_module, client, active_take, status):
    limit = app_module.STALL_SECONDS[status]
    now = time.time()
    cid, bid = active_take(status, started_at=now - limit - 3600, last_progress_at=now - limit - 5)
    assert shown(client, cid, bid) == (True, True, True)
    update(app_module, cid, last_progress_at=now - limit + 60)  # heard from within the limit
    assert shown(client, cid, bid) == (False, False, False)


def test_stall_limit_depends_on_the_stage(app_module, client, active_take):
    quiet_for = app_module.STALL_SECONDS["generating"] + 60
    assert quiet_for < app_module.STALL_SECONDS["loading_model"]
    now = time.time()
    cid, bid = active_take("loading_model", started_at=now - quiet_for, last_progress_at=now - quiet_for)
    assert shown(client, cid, bid) == (False, False, False)  # the model load is allowed longer
    update(app_module, cid, status="generating")
    assert shown(client, cid, bid) == (True, True, True)


def test_stall_falls_back_to_the_start_time_when_no_progress_was_recorded(app_module, client, active_take):
    limit = app_module.STALL_SECONDS["generating"]
    cid, bid = active_take("generating", started_at=time.time() - limit - 5, last_progress_at=None)
    assert shown(client, cid, bid) == (True, True, True)
    update(app_module, cid, started_at=time.time() - 5)
    assert shown(client, cid, bid) == (False, False, False)
    update(app_module, cid, started_at=None)  # nothing to measure from
    assert shown(client, cid, bid) == (False, False, False)


@pytest.mark.parametrize("status", ["queued", "done", "failed", "cancelled"])
def test_only_active_takes_can_be_stalled(app_module, client, active_take, status):
    long_ago = time.time() - 10 * 24 * 3600
    cid, bid = active_take(status, started_at=long_ago, last_progress_at=long_ago)
    assert shown(client, cid, bid) == (False, False, False)


def test_a_take_that_reports_progress_is_no_longer_stalled(app_module, client, animate, generator):
    batch = animate()
    cid, bid = batch["clip_id"], batch["batch_id"]
    seen = []

    def step(call):
        long_ago = time.time() - app_module.STALL_SECONDS["generating"] - 5
        update(app_module, cid, started_at=long_ago, last_progress_at=long_ago)
        seen.append(shown(client, cid, bid))
        call["on_stage"]("generating", 0.5)
        seen.append(shown(client, cid, bid))

    generator.script = [step]
    app_module.run_job(cid)
    assert seen == [(True, True, True), (False, False, False)]
    assert shown(client, cid, bid) == (False, False, False)  # and not once it is done


def test_a_stalled_take_can_be_cancelled(app_module, client, active_take):
    limit = app_module.STALL_SECONDS["generating"]
    cid, bid = active_take("generating", started_at=time.time() - limit - 5,
                           last_progress_at=time.time() - limit - 5)
    r = client.post(f"/api/clips/{cid}/cancel")
    assert r.json() == {"ok": True, "cancelled": [], "stopping": [cid]}
    assert cid in app_module._cancel_requested  # waits for the worker's next report


# ------------------------------------------------------------- era_problem: saying why

def test_era_problem_says_why_before_and_after(monkeypatch):
    assert style.era_problem(None) is None
    assert style.era_problem("Moon landing 1890") == style.UNKNOWN_ERA[1]
    assert style.era_problem("Moon landing 1890", ahead=True) == style.UNKNOWN_ERA[0]
    monkeypatch.setattr(style, "_ffmpeg_exe", lambda: "/usr/bin/ffmpeg")
    assert style.era_problem("90s camcorder") is None
    monkeypatch.setattr(style, "_ffmpeg_exe", lambda: None)
    assert style.era_problem("90s camcorder") == style.NO_FFMPEG[1]
    assert "will come without it" in style.era_problem("90s camcorder", ahead=True)
    for words in (*style.UNKNOWN_ERA, *style.NO_FFMPEG, style.ENCODE_FAILED):
        assert "Traceback" not in words and words.endswith(".")


def test_a_failed_era_encode_is_logged_with_what_ffmpeg_said(tmp_path, monkeypatch, caplog):
    import subprocess
    clip = tmp_path / "take.mp4"
    clip.write_bytes(b"not really a video")

    def broken(cmd, **kw):
        raise subprocess.CalledProcessError(1, cmd, stderr=b"Invalid data found when processing input")
    monkeypatch.setattr(style, "_ffmpeg_exe", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(style.subprocess, "run", broken)
    with caplog.at_level("WARNING", logger="memoria.style"):
        assert style.apply_era(str(clip), "90s camcorder") is False
    assert "Invalid data found" in caplog.text and "90s camcorder" in caplog.text
    assert clip.read_bytes() == b"not really a video"  # left as it came
    assert [p.name for p in tmp_path.iterdir()] == ["take.mp4"]  # no temp file left behind


def test_a_take_made_without_ffmpeg_says_so_in_its_recipe(app_module, client, animate, generator,
                                                         monkeypatch):
    monkeypatch.setattr(style, "_ffmpeg_exe", lambda: None)  # the real apply_era, with nothing to run
    batch = animate(era="Faded 80s print")
    app_module.run_job(batch["clip_id"])
    take = client.get(f"/api/batches/{batch['batch_id']}").json()["takes"][0]
    assert take["status"] == "done"
    assert take["recipe"]["era_applied"] is False
    assert take["recipe"]["era_problem"] == style.NO_FFMPEG[1]


def test_preflight_warns_ahead_when_the_era_look_cant_be_added(app_module, client, monkeypatch):
    monkeypatch.setattr(style, "_ffmpeg_exe", lambda: None)
    out = client.post("/api/preflight", json={"engine": "restore", "era": "90s camcorder"}).json()
    assert out["era_problem"] == style.NO_FFMPEG[0]
    monkeypatch.setattr(style, "_ffmpeg_exe", lambda: "/usr/bin/ffmpeg")
    assert client.post("/api/preflight", json={"engine": "restore", "era": "90s camcorder"}).json()["era_problem"] is None
    assert client.post("/api/preflight", json={"engine": "restore"}).json()["era_problem"] is None


def test_regenerating_a_take_does_not_carry_the_old_era_problem(app_module, client, animate, generator,
                                                               monkeypatch):
    monkeypatch.setattr(style, "apply_era", lambda path, era: False)
    batch = animate(era="90s camcorder")
    app_module.run_job(batch["clip_id"])
    again = client.post(f"/api/clips/{batch['clip_id']}/regenerate", json={}).json()
    new_id = again.get("clip_id") or again["clip_ids"][0]
    settings = json.loads(clip_row(app_module, new_id)["settings"])
    assert "era_applied" not in settings and "era_problem" not in settings
