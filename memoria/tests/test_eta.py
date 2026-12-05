"""Honest time estimates: what a take's ETA is drawn from, and saying so.

Covers app._take_estimate (observed / scaled / guess), the model load kept apart from
generation (clips.timings, written by run_job), app._eta for takes in line, the fields the
API adds (eta_basis, eta_load_seconds) and the pre-flight sentence.

Isolation: every test here runs against its own database. The unit tests pass a private
in-memory connection; the route and run_job tests point the app at a private database file
(app.DB_PATH) for the length of the test, so nothing another test left queued or finished
can be in line or in the history. No GPU, no network: generation is a stub.
"""
import json
import sqlite3
import time
import types
import uuid
from pathlib import Path

import pytest

from backend.generation import preflight, video

NOW = 2_000_000_000.0
STANDARD = video.resolve_settings((640, 480), "local")                       # 704x480, 121 frames, 30 steps
SMALL_3S = video.resolve_settings((640, 480), "local", size="small", seconds=3)
STANDARD_3S = video.resolve_settings((640, 480), "local", seconds=3)
CLOUD = video.resolve_settings(None, "fal")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ("VIDEO_BACKEND", "NUM_FRAMES", "NUM_STEPS", "LTX_MODEL", "FAL_MODEL", "FAL_KEY"):
        monkeypatch.delenv(var, raising=False)


def _schema(app_module) -> list[str]:
    with app_module.db() as live:
        return [r[0] for r in live.execute("SELECT sql FROM sqlite_master WHERE type='table'")]


@pytest.fixture()
def mem(app_module):
    """An empty in-memory database with the app's schema."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    for statement in _schema(app_module):
        conn.execute(statement)
    yield conn
    conn.close()


@pytest.fixture()
def own_db(app_module, monkeypatch, tmp_path):
    """Point the whole app at an empty database of its own for this test."""
    ddl = _schema(app_module)
    path = tmp_path / "eta.db"
    conn = sqlite3.connect(path)
    for statement in ddl:
        conn.execute(statement)
    conn.commit()
    conn.close()
    monkeypatch.setattr(app_module, "DB_PATH", path)
    return path


class Clock:
    def __init__(self):
        self.now = NOW

    def time(self):
        return self.now


@pytest.fixture()
def clock(app_module, monkeypatch):
    c = Clock()
    monkeypatch.setattr(app_module, "time", types.SimpleNamespace(
        time=c.time, strftime=time.strftime, localtime=time.localtime, sleep=lambda s: None,
        monotonic=time.monotonic))
    return c


@pytest.fixture()
def warm(monkeypatch):
    monkeypatch.setattr(video, "pipeline_loaded", lambda: True)


@pytest.fixture()
def cold(monkeypatch):
    monkeypatch.setattr(video, "pipeline_loaded", lambda: False)


def add(conn, status, backend="local", settings=None, *, id=None, created_at=1000.0, started_at=None,
        finished_at=None, progress=None, timings=None, photo_id="p", batch_id=None):
    id = id or uuid.uuid4().hex[:12]
    conn.execute(
        "INSERT INTO clips (id, photo_id, backend, status, created_at, started_at, finished_at,"
        " progress, settings, timings, batch_id) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (id, photo_id, backend, status, created_at, started_at, finished_at, progress,
         json.dumps(settings) if settings is not None else None,
         json.dumps(timings) if timings is not None else None, batch_id))
    return conn.execute("SELECT * FROM clips WHERE id=?", (id,)).fetchone()


_finished = [500.0]


def done(conn, seconds, settings=STANDARD, backend="local", load=None, finished_at=None, **kw):
    """A finished take that took `seconds` in all, `load` of them loading the model."""
    if finished_at is None:
        _finished[0] += 1
        finished_at = _finished[0]
    timings = {"stages": {"loading_model": load, "generating": seconds - load}} if load is not None else None
    return add(conn, "done", backend, settings, created_at=1.0, started_at=finished_at - seconds,
               finished_at=finished_at, timings=timings, **kw)


# ----------------------------------------------------------- one take: the estimate

def test_with_nothing_to_go_on_the_estimate_is_a_guess(app_module, mem):
    assert app_module._take_estimate(mem, "local", STANDARD) == (240.0, "guess")
    assert app_module._take_estimate(mem, "fal", CLOUD) == (60.0, "guess")
    assert app_module._take_estimate(mem, "local") == (240.0, "guess")
    assert app_module._take_estimate(mem, "a-backend-from-the-future", None) == (240.0, "guess")


def test_takes_with_the_same_settings_are_observed(app_module, mem):
    for secs in (200, 210, 190):
        done(mem, secs)
    assert app_module._take_estimate(mem, "local", STANDARD) == (200.0, "observed")


def test_the_centre_is_a_median_so_one_odd_take_does_not_move_it(app_module, mem):
    for secs in (200, 202, 204, 206):
        done(mem, secs)
    done(mem, 3000)  # the machine was asleep, or the disk was busy
    secs, basis = app_module._take_estimate(mem, "local", STANDARD)
    assert (secs, basis) == (204.0, "observed")  # a mean would say 762


def test_only_the_most_recent_takes_count(app_module, mem):
    for secs in (900, 900, 900):          # an old, slower driver
        done(mem, secs)
    for secs in (100, 110, 120, 130, 140):
        done(mem, secs)
    assert app_module.TAKE_WINDOW == 5
    assert app_module._take_estimate(mem, "local", STANDARD)[0] == 120.0
    done(mem, 150)                        # pushes the 100 s one out of the window
    assert app_module._take_estimate(mem, "local", STANDARD)[0] == 130.0


def test_model_loading_is_not_counted_as_generation(app_module, mem):
    """The first take after a start took 290 s, 90 of them loading the model. Later takes
    are estimated at the 200 s it spent making the clip."""
    done(mem, 290, load=90)
    assert app_module._take_estimate(mem, "local", STANDARD) == (200.0, "observed")
    done(mem, 204, load=0)
    done(mem, 196, load=0)
    assert app_module._take_estimate(mem, "local", STANDARD) == (200.0, "observed")


def test_a_take_from_before_timings_were_kept_counts_whole(app_module, mem):
    done(mem, 250, load=None)
    assert app_module._take_estimate(mem, "local", STANDARD) == (250.0, "observed")


@pytest.mark.parametrize("timings", ["not json", "[]", '{"stages": 7}', '{"stages": {"loading_model": "long"}}',
                                     '{"stages": {"loading_model": -5}}'])
def test_unreadable_timings_are_ignored(app_module, mem, timings):
    row = done(mem, 250)
    mem.execute("UPDATE clips SET timings=? WHERE id=?", (timings, row["id"]))
    assert app_module._take_estimate(mem, "local", STANDARD) == (250.0, "observed")


def test_small_short_takes_and_standard_ones_are_not_averaged_together(app_module, mem):
    for secs in (60, 62, 64):
        done(mem, secs, SMALL_3S)
    for secs in (240, 250, 260):
        done(mem, secs, STANDARD)
    assert app_module._take_estimate(mem, "local", SMALL_3S) == (62.0, "observed")
    assert app_module._take_estimate(mem, "local", STANDARD) == (250.0, "observed")


def test_portrait_and_landscape_of_the_same_size_are_the_same_work(app_module, mem):
    portrait = video.resolve_settings((480, 640), "local")
    assert (portrait["width"], portrait["height"]) == (480, 704)
    done(mem, 222, portrait)
    assert app_module._take_estimate(mem, "local", STANDARD) == (222.0, "observed")


def test_a_different_step_count_is_a_different_take(app_module, mem):
    done(mem, 240, STANDARD)
    eight_steps = {**STANDARD, "num_inference_steps": 8}
    secs, basis = app_module._take_estimate(mem, "local", eight_steps)
    assert basis == "scaled" and secs == pytest.approx(240 * 8 / 30)


def test_no_take_at_these_settings_scales_from_the_nearest_ones(app_module, mem):
    for secs in (60, 62, 64):
        done(mem, secs, SMALL_3S)
    work = lambda s: preflight.latent_tokens(s) * s["num_inference_steps"]
    secs, basis = app_module._take_estimate(mem, "local", STANDARD)
    assert basis == "scaled"
    assert secs == pytest.approx(62 * work(STANDARD) / work(SMALL_3S))
    assert secs > 62 * 2  # more than twice the work

    # a nearer neighbour takes over: standard size, 3 seconds
    for secs in (150, 150):
        done(mem, secs, STANDARD_3S)
    secs, basis = app_module._take_estimate(mem, "local", STANDARD)
    assert basis == "scaled" and secs == pytest.approx(150 * work(STANDARD) / work(STANDARD_3S))
    # and a real take at these settings beats any scaling
    done(mem, 233, STANDARD)
    assert app_module._take_estimate(mem, "local", STANDARD) == (233.0, "observed")


def test_another_models_pace_is_not_scaled_from(app_module, mem):
    done(mem, 40, {**STANDARD, "model": "Lightricks/LTX-Video-distilled"})
    assert app_module._take_estimate(mem, "local", STANDARD) == (240.0, "guess")


def test_takes_that_were_stepped_down_stopped_or_failed_teach_nothing(app_module, mem):
    asked = {k: STANDARD[k] for k in ("size", "seconds", "width", "height", "num_frames")}
    # ran out of memory at standard, finished as a 3-second take after a long struggle
    done(mem, 900, {**STANDARD_3S, "stepped_down_from": asked})
    add(mem, "cancelled", settings=STANDARD, started_at=100.0, finished_at=130.0)
    add(mem, "failed", settings=STANDARD, started_at=100.0, finished_at=103.0)
    add(mem, "generating", settings=STANDARD, started_at=100.0)
    assert app_module._take_estimate(mem, "local", STANDARD) == (240.0, "guess")
    assert app_module._take_estimate(mem, "local", STANDARD_3S) == (240.0, "guess")
    done(mem, 150, STANDARD_3S)
    assert app_module._take_estimate(mem, "local", STANDARD_3S) == (150.0, "observed")


def test_cloud_and_local_takes_never_mix(app_module, mem):
    done(mem, 45, CLOUD, backend="fal")
    done(mem, 55, CLOUD, backend="fal")
    assert app_module._take_estimate(mem, "fal", CLOUD) == (50.0, "observed")
    assert app_module._take_estimate(mem, "local", STANDARD) == (240.0, "guess")
    done(mem, 300, STANDARD)
    assert app_module._take_estimate(mem, "fal", CLOUD) == (50.0, "observed")
    # another cloud model has been used, never this one
    assert app_module._take_estimate(mem, "fal", {**CLOUD, "model": "fal-ai/other"}) == (60.0, "guess")


def test_rows_without_settings_only_inform_takes_without_settings(app_module, mem):
    done(mem, 90, settings=None)
    assert app_module._take_estimate(mem, "local", None) == (90.0, "observed")
    assert app_module._take_seconds(mem, "local") == 90.0
    assert app_module._take_estimate(mem, "local", STANDARD) == (240.0, "guess")


def test_load_estimate_is_a_guess_then_the_median_of_real_loads(app_module, mem):
    assert app_module._load_estimate(mem) == (app_module.DEFAULT_LOAD_SECONDS, "guess")
    done(mem, 200, load=0)                # a warm take says nothing about loading
    assert app_module._load_estimate(mem) == (60.0, "guess")
    for load in (40, 44, 300):
        done(mem, 200 + load, load=load)
    assert app_module._load_estimate(mem) == (44.0, "observed")


# -------------------------------------------------------- takes in line: the ETA

def test_only_the_first_local_take_in_line_pays_the_model_load(app_module, mem, clock, cold):
    a = add(mem, "queued", settings=STANDARD, created_at=1000.0)
    b = add(mem, "queued", settings=STANDARD, created_at=1001.0)
    assert app_module._eta(mem, a) == {"seconds": 300, "basis": "guess", "load_seconds": 60}
    assert app_module._eta(mem, b) == {"seconds": 540, "basis": "guess", "load_seconds": 60}
    assert app_module._eta_seconds(mem, b) == 540


def test_a_loaded_model_costs_nothing_more(app_module, mem, clock, warm):
    a = add(mem, "queued", settings=STANDARD)
    assert app_module._eta(mem, a) == {"seconds": 240, "basis": "guess", "load_seconds": 0}


def test_cloud_takes_never_load_the_model(app_module, mem, clock, cold):
    cloud = add(mem, "queued", "fal", CLOUD, created_at=1000.0)
    assert app_module._eta(mem, cloud) == {"seconds": 60, "basis": "guess", "load_seconds": 0}
    # a local take behind it is the first local one in line, so it is the one that loads
    local = add(mem, "queued", "local", STANDARD, created_at=1001.0)
    assert app_module._eta(mem, local) == {"seconds": 60 + 240 + 60, "basis": "guess", "load_seconds": 60}


def test_the_observed_load_time_is_used_once_there_is_one(app_module, mem, clock, cold):
    done(mem, 235, load=35)
    row = add(mem, "queued", settings=STANDARD)
    assert app_module._eta(mem, row) == {"seconds": 235, "basis": "observed", "load_seconds": 35}


def test_while_the_model_loads_the_whole_take_is_still_to_come(app_module, mem, clock, cold):
    done(mem, 240, load=40)
    done(mem, 200, load=0)
    row = add(mem, "loading_model", settings=STANDARD, started_at=NOW - 10.5,
              timings={"stages": {"generating": 0.5}, "stage": "loading_model", "stage_at": NOW - 10})
    assert app_module._eta(mem, row) == {"seconds": 30 + 200, "basis": "observed", "load_seconds": 30}
    clock.now += 20
    assert app_module._eta(mem, row)["seconds"] == 10 + 200
    clock.now += 600  # far slower than usual (a first download): never a promise of nothing
    assert app_module._eta(mem, row) == {"seconds": 5 + 200, "basis": "observed", "load_seconds": 5}


def test_a_take_counts_down_at_its_own_pace_not_counting_the_load(app_module, mem, clock, warm):
    """It started 100 s ago, loaded the model for 60 of them, and is a quarter through
    after 40 s of generating: 120 s to go. Timed from started_at it would say 300."""
    row = add(mem, "generating", settings=STANDARD, started_at=NOW - 100, progress=0.25,
              timings={"stages": {"generating": 0.2, "loading_model": 59.8}, "stage": "generating",
                       "stage_at": NOW - 40})
    assert app_module._eta(mem, row) == {"seconds": 120, "basis": "observed", "load_seconds": 0}


def test_the_countdown_only_goes_down_while_a_take_keeps_its_pace(app_module, mem, clock, warm):
    row = add(mem, "generating", settings=STANDARD, id="busy", started_at=NOW, progress=None,
              timings={"stages": {}, "stage": "generating", "stage_at": NOW})
    seen = [app_module._eta(mem, row)["seconds"]]  # no progress yet: the guess
    for step in range(1, 31):                      # 30 steps, 6 s each
        clock.now = NOW + 6 * step
        mem.execute("UPDATE clips SET progress=? WHERE id='busy'", (step / 30,))
        row = mem.execute("SELECT * FROM clips WHERE id='busy'").fetchone()
        seen.append(app_module._eta(mem, row)["seconds"])
    assert seen[0] == 240 and seen[1] == 174       # 6 s a step, 29 steps to go
    assert all(a >= b for a, b in zip(seen[1:], seen[2:]))
    assert seen[-1] == 5 and min(seen) == 5        # never zero while it is still pending


def test_without_progress_a_take_under_way_has_what_is_left_of_a_usual_one(app_module, mem, clock, warm):
    for secs in (200, 200):
        done(mem, secs, load=0)
    # 150 s since it started, 60 of them loading: 90 s of a 200 s take are spent
    row = add(mem, "encoding", settings=STANDARD, started_at=NOW - 150,
              timings={"stages": {"loading_model": 60, "generating": 85}, "stage": "encoding",
                       "stage_at": NOW - 5})
    assert app_module._eta(mem, row) == {"seconds": 110, "basis": "observed", "load_seconds": 0}


def test_the_basis_of_a_wait_is_the_least_sure_part_of_it(app_module, mem, clock, warm):
    for secs in (60, 62, 64):
        done(mem, secs, SMALL_3S)
    first = add(mem, "queued", settings=SMALL_3S, created_at=1000.0)
    second = add(mem, "queued", settings=STANDARD, created_at=1001.0)
    third = add(mem, "queued", "fal", CLOUD, created_at=1002.0)
    assert app_module._eta(mem, first)["basis"] == "observed"
    assert app_module._eta(mem, second)["basis"] == "scaled"
    assert app_module._eta(mem, third)["basis"] == "guess"
    assert app_module.ETA_BASES == ("observed", "scaled", "guess")


def test_a_pending_take_never_has_a_zero_eta(app_module, mem, clock, warm):
    """The zero-second case: finished takes on record that took next to no time (a stub
    generator, or a clock that jumped). Every take still to come counts for something."""
    for _ in range(3):
        done(mem, 0.0004)
    assert app_module._take_estimate(mem, "local", STANDARD)[0] == pytest.approx(0.0004)
    rows = [add(mem, "queued", settings=STANDARD, created_at=1000.0 + i) for i in range(3)]
    assert [app_module._eta_seconds(mem, r) for r in rows] == [5, 10, 15]
    assert app_module.MIN_TAKE_SECONDS == 5.0


def test_ended_takes_have_no_eta(app_module, mem, clock, warm):
    for status in ("done", "failed", "cancelled"):
        row = add(mem, status, settings=STANDARD, started_at=NOW - 9, finished_at=NOW - 1)
        assert app_module._eta(mem, row) is None
        assert app_module._eta_json(mem, row) == {"eta_seconds": None, "eta_basis": None,
                                                  "eta_load_seconds": None}


# ------------------------------------------------- run_job: what gets written down

@pytest.fixture()
def photo(own_db, client):
    from tests.conftest import make_jpeg
    r = client.post("/api/photos", files={"file": ("p.jpg", make_jpeg((11, 99, 55)), "image/jpeg")})
    assert r.status_code == 200, r.text
    return r.json()


def _row(app_module, clip_id):
    with app_module.db() as conn:
        return conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()


def _stub(stages, seen=None, app_module=None, fail=None):
    """A stand-in model that walks the given (stage, progress, seconds) steps."""
    def generate(image_path, prompt, out_path, backend="local", *, on_stage=None, report=None, **_):
        for stage, progress, seconds in stages:
            on_stage(stage, progress)
            if seen is not None:
                clip_id = Path(out_path).name.split(".")[0]
                seen.append(json.loads(_row(app_module, clip_id)["timings"]))
            time.sleep(seconds)
        if fail:
            raise fail
        Path(out_path).write_bytes(b"not a real clip")
        return out_path
    return generate


def test_run_job_times_the_model_load_apart_from_the_take(app_module, client, photo, monkeypatch):
    seen = []
    monkeypatch.setattr(video, "generate", _stub(
        [("loading_model", None, 0.12), ("generating", 0.0, 0.04), ("generating", 0.5, 0.04),
         ("encoding", None, 0.02)], seen, app_module))
    clip_id = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch"}).json()["clip_id"]
    assert _row(app_module, clip_id)["timings"] is None
    app_module.run_job(clip_id)

    # while it ran: the state it was in, and when it got there
    assert [t["stage"] for t in seen] == ["loading_model", "generating", "generating", "encoding"]
    assert seen[1]["stage_at"] == seen[2]["stage_at"] > seen[0]["stage_at"]  # a progress report is not a new state
    assert seen[1]["stages"]["loading_model"] >= 0.12 and "encoding" not in seen[2]["stages"]

    row = _row(app_module, clip_id)
    final = json.loads(row["timings"])
    assert set(final) == {"stages"} and set(final["stages"]) == {"loading_model", "generating", "encoding"}
    assert 0.12 <= final["stages"]["loading_model"] < 0.3
    assert 0.08 <= final["stages"]["generating"] < 0.3
    assert sum(final["stages"].values()) == pytest.approx(row["finished_at"] - row["started_at"], abs=0.05)

    # and the estimate for the next take leaves the load out
    with app_module.db() as conn:
        secs, basis = app_module._take_estimate(conn, "local", json.loads(row["settings"]))
        load = app_module._load_estimate(conn)
    assert basis == "observed"
    assert secs == pytest.approx(row["finished_at"] - row["started_at"] - final["stages"]["loading_model"])
    assert load == (final["stages"]["loading_model"], "observed")


@pytest.mark.parametrize("ending", ["failed", "cancelled"])
def test_run_job_keeps_timings_for_takes_that_did_not_finish(app_module, client, photo, monkeypatch, ending):
    fail = video.Cancelled() if ending == "cancelled" else ValueError("shape mismatch")
    monkeypatch.setattr(video, "generate", _stub([("loading_model", None, 0.03), ("generating", 0.1, 0.03)],
                                                 fail=fail))
    clip_id = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch"}).json()["clip_id"]
    app_module.run_job(clip_id)
    row = _row(app_module, clip_id)
    assert row["status"] == ending
    stages = json.loads(row["timings"])["stages"]
    assert stages["loading_model"] >= 0.03 and stages["generating"] >= 0.03
    with app_module.db() as conn:  # recorded, but never learned from
        assert app_module._take_estimate(conn, "local", json.loads(row["settings"])) == (240.0, "guess")
        assert app_module._load_estimate(conn) == (60.0, "guess")


def test_a_take_made_lighter_after_running_out_of_memory_is_not_learned_from(app_module, client, photo,
                                                                             monkeypatch):
    calls = []

    def generate(image_path, prompt, out_path, backend="local", *, settings=None, on_stage=None, **_):
        calls.append(settings["num_frames"])
        on_stage("generating", 0.5)
        time.sleep(0.02)
        if len(calls) == 1:
            raise video.OutOfVRAM("out of memory while generating")
        Path(out_path).write_bytes(b"not a real clip")
        return out_path

    monkeypatch.setattr(video, "generate", generate)
    monkeypatch.setattr(app_module, "OOM_STEP_DOWN", True)
    clip_id = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch"}).json()["clip_id"]
    app_module.run_job(clip_id)
    row = _row(app_module, clip_id)
    settings = json.loads(row["settings"])
    assert row["status"] == "done" and calls == [121, 73] and settings["stepped_down_from"]["seconds"] == 5
    assert json.loads(row["timings"])["stages"]["generating"] >= 0.04  # both attempts are on record
    with app_module.db() as conn:
        for s in (STANDARD, STANDARD_3S, {k: v for k, v in settings.items() if k != "stepped_down_from"}):
            assert app_module._take_estimate(conn, "local", s) == (240.0, "guess")


# ----------------------------------------------------------------- through the API

@pytest.fixture()
def gpu(monkeypatch):
    monkeypatch.setattr(preflight, "gpu_memory_gb", lambda: (100.0, 100.0))


def _preflight(client, **body):
    r = client.post("/api/preflight", json={"engine": "sketch", **body})
    assert r.status_code == 200, r.text
    return r.json()


def test_preflight_says_when_the_time_is_a_guess_and_that_the_model_loads_once(app_module, client, own_db,
                                                                                gpu, cold):
    out = _preflight(client)
    assert (out["eta_seconds"], out["eta_basis"], out["eta_load_seconds"]) == (300, "guess", 60)
    assert out["message"].endswith("Expect about 5 minutes in all, including loading the model, which "
                                   "happens only once. That is a guess until the first take is done.")
    three = _preflight(client, takes=3)  # the load is paid once, not per take
    assert (three["eta_seconds"], three["eta_load_seconds"]) == (3 * 240 + 60, 60)


def test_preflight_uses_the_same_estimate_as_the_takes(app_module, client, own_db, gpu, monkeypatch, photo):
    with app_module.db() as conn:
        for secs in (200, 204, 196):
            done(conn, secs + 40, load=40, finished_at=time.time() - secs)
    monkeypatch.setattr(video, "pipeline_loaded", lambda: True)
    warm = _preflight(client, takes=2)
    assert (warm["eta_seconds"], warm["eta_basis"], warm["eta_load_seconds"]) == (400, "observed", 0)
    assert warm["message"].endswith("Expect about 7 minutes in all.")

    monkeypatch.setattr(video, "pipeline_loaded", lambda: False)
    cold = _preflight(client, takes=2)
    assert (cold["eta_seconds"], cold["eta_basis"], cold["eta_load_seconds"]) == (440, "observed", 40)
    assert cold["message"].endswith("Expect about 7 minutes in all, including loading the model, "
                                    "which happens only once.")
    small = _preflight(client, size="small", seconds=3)  # never made at this size: scaled down
    assert small["eta_basis"] == "scaled" and 0 < small["eta_seconds"] - 40 < 200
    assert small["message"].endswith("including loading the model, which happens only once. "
                                     "That is worked out from takes made at other settings.")

    # the batch, once queued, is told the same thing
    batch = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch", "takes": 2}).json()
    body = client.get(f"/api/batches/{batch['batch_id']}").json()
    assert (body["eta_seconds"], body["eta_basis"], body["eta_load_seconds"]) == (440, "observed", 40)
    # and a second batch behind it would not load the model again
    behind = _preflight(client, takes=1)
    assert (behind["eta_seconds"], behind["eta_load_seconds"]) == (200, 0)
    assert behind["message"].endswith("Expect about 3 minutes in all.")


def test_preflight_for_the_cloud_says_a_guess_is_a_guess(app_module, client, own_db, monkeypatch, cold):
    monkeypatch.setenv("FAL_KEY", "k")
    out = _preflight(client, engine="restore", takes=3)
    assert (out["eta_seconds"], out["eta_basis"], out["eta_load_seconds"]) == (180, "guess", 0)
    assert out["message"] == ("3 takes in the cloud, about 3 minutes in all (a guess until the first one "
                              "is done). No graphics memory is needed on this computer.")
    with app_module.db() as conn:
        done(conn, 50, CLOUD, backend="fal", finished_at=time.time())
    out = _preflight(client, engine="restore", takes=3)
    assert (out["eta_seconds"], out["eta_basis"]) == (150, "observed")
    assert out["message"].startswith("3 takes in the cloud, about 2 minutes in all. ")


def test_preflight_eta_is_never_zero(app_module, client, own_db, gpu, warm):
    with app_module.db() as conn:
        for _ in range(3):
            done(conn, 0.0004, finished_at=time.time())
    out = _preflight(client, takes=2)
    assert out["eta_seconds"] == 10 and out["eta_basis"] == "observed"


def test_batch_clip_and_job_carry_the_basis(app_module, client, own_db, photo, cold, monkeypatch):
    batch = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch", "takes": 2}).json()
    first, second = batch["clip_ids"]
    body = client.get(f"/api/batches/{batch['batch_id']}").json()
    assert (body["eta_seconds"], body["eta_basis"], body["eta_load_seconds"]) == (540, "guess", 60)
    assert [(t["eta_seconds"], t["eta_basis"], t["eta_load_seconds"]) for t in body["takes"]] == [
        (300, "guess", 60), (540, "guess", 60)]
    job = client.get(f"/api/jobs/{second}").json()
    assert (job["eta_seconds"], job["eta_basis"], job["eta_load_seconds"]) == (540, "guess", 60)
    clip = client.get(f"/api/clips/{first}").json()
    assert (clip["eta_seconds"], clip["eta_basis"], clip["eta_load_seconds"]) == (300, "guess", 60)

    # the first take loads the model and finishes; the second is then timed from it
    loaded = {"model": False}
    monkeypatch.setattr(video, "pipeline_loaded", lambda: loaded["model"])

    def generate(image_path, prompt, out_path, backend="local", *, on_stage=None, **_):
        on_stage("loading_model", None)
        time.sleep(0.05)
        loaded["model"] = True
        on_stage("generating", 0.5)
        time.sleep(0.02)
        Path(out_path).write_bytes(b"not a real clip")
        return out_path

    monkeypatch.setattr(video, "generate", generate)
    app_module.run_job(first)
    body = client.get(f"/api/batches/{batch['batch_id']}").json()
    done_take, waiting = body["takes"]
    assert (done_take["eta_seconds"], done_take["eta_basis"], done_take["eta_load_seconds"]) == (None, None, None)
    # observed now, the load is behind it, and a sub-second stub take still counts for 5 s
    assert (waiting["eta_seconds"], waiting["eta_basis"], waiting["eta_load_seconds"]) == (5, "observed", 0)
    assert (body["eta_seconds"], body["eta_basis"]) == (5, "observed")

    listed = next(p for p in client.get("/api/photos").json() if p["id"] == photo["id"])
    assert listed["clip"]["eta_seconds"] is None and listed["clip"]["eta_basis"] is None  # the album never computes one
