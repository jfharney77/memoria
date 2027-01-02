"""POST /api/preflight, the VRAM estimate behind it, and the ETA arithmetic.

test_failures.py covers the preflight messages with an explicit gpu= argument and one
endpoint call. Here: how the route resolves the backend and settings, the GPU probe
(monkeypatched, never a real GPU), the observed-peak lookup, _take_seconds,
_eta_seconds, and the settings/prompt helpers in video.py.

Isolation. The session shares one database, and both _take_seconds and _eta_seconds
read every clip row in it, so other tests' finished takes change the mean and their
leftover queued takes sit "ahead" of anything created later. Three techniques keep
these tests independent of that:

1. The unit tests call app._take_seconds / app._eta_seconds with a private in-memory
   SQLite connection that has the app's real schema (copied from the live database)
   and only the rows the test inserted. Both functions take the connection as an
   argument, so nothing else can be ahead.
2. The route-level ETA tests use the shared database but only ever assert on the
   *difference* between two rows the test inserted with adjacent created_at values far
   in the future (nothing else can fall between them), under a frozen clock, and they
   delete those rows afterwards.
3. The observed-peak test sets NUM_FRAMES to a frame count no other test produces, so
   no other row can match its settings.
"""
import json
import sqlite3
import sys
import time
import types
import uuid

import pytest

from backend.generation import preflight, video

NOW = 2_000_000_000.0  # the frozen clock used by the ETA tests
GPU_ROOMY = (100.0, 100.0)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ("VIDEO_BACKEND", "NUM_FRAMES", "NUM_STEPS", "LTX_MODEL", "FAL_MODEL", "FAL_KEY"):
        monkeypatch.delenv(var, raising=False)
    # The model counts as loaded here, so these tests are about takes alone. What loading
    # it adds to an estimate is covered in test_eta.py.
    monkeypatch.setattr(video, "pipeline_loaded", lambda: True)


@pytest.fixture()
def gpu(monkeypatch):
    """Pretend the machine has a GPU with this much (available, total) memory."""
    def _set(value):
        monkeypatch.setattr(preflight, "gpu_memory_gb", lambda: value)
    _set(GPU_ROOMY)
    return _set


def _post(client, **body):
    r = client.post("/api/preflight", json=body)
    assert r.status_code == 200, r.text
    return r.json()


# ------------------------------------------------------ route: backend choice

@pytest.mark.parametrize("body,env,expected", [
    ({}, None, "local"),
    ({"engine": "sketch"}, None, "local"),
    ({"engine": "restore"}, None, "fal"),
    ({"backend": "fal"}, None, "fal"),
    ({"backend": "local"}, None, "local"),
    ({"backend": "local", "engine": "restore"}, None, "local"),  # backend wins over engine
    ({"backend": "fal", "engine": "sketch"}, None, "fal"),
    ({}, "fal", "fal"),                                           # env is the last resort
    ({}, "local", "local"),
    ({"engine": "sketch"}, "fal", "local"),                       # engine wins over env
    ({"engine": "restore"}, "local", "fal"),
    ({"backend": "local"}, "fal", "local"),
    ({"engine": ""}, None, "local"),
    ({"backend": ""}, "fal", "fal"),
])
def test_backend_resolution(client, gpu, monkeypatch, body, env, expected):
    if env:
        monkeypatch.setenv("VIDEO_BACKEND", env)
    out = _post(client, **body)
    assert out["settings"]["backend"] == expected
    if expected == "fal":
        assert out["settings"] == {"backend": "fal", "model": "fal-ai/wan/v2.2-a14b/image-to-video", "seconds": 5}
        assert out["need_gb"] is None and out["have_gb"] is None
    else:
        assert out["need_gb"] is not None and out["have_gb"] == 100.0


@pytest.mark.parametrize("body,detail", [
    ({"engine": "something-else"}, "Choose Sketch or Restore to imagine this memory."),
    ({"engine": "something-else", "backend": "local"}, "Choose Sketch or Restore to imagine this memory."),
    ({"backend": "something-else"}, "Reverie can make takes with 'local' or 'fal' only."),
    ({"backend": "something-else", "engine": "sketch"}, "Reverie can make takes with 'local' or 'fal' only."),
])
@pytest.mark.parametrize("env", [None, "fal"])
def test_unknown_engine_or_backend_is_refused(client, gpu, monkeypatch, body, detail, env):
    if env:
        monkeypatch.setenv("VIDEO_BACKEND", env)
    r = client.post("/api/preflight", json=body)
    assert r.status_code == 400
    assert r.json()["detail"] == detail


def test_response_shape(client, gpu):
    out = _post(client, engine="sketch")
    assert set(out) == {"ok", "need_gb", "have_gb", "message", "takes", "settings", "eta_seconds",
                        "eta_basis", "eta_load_seconds", "era_problem"}
    assert out["ok"] is True and out["takes"] == 1 and out["era_problem"] is None
    # Never zero: other tests' fake takes finish in under a millisecond, but a take still
    # to come always counts for at least MIN_TAKE_SECONDS.
    assert isinstance(out["eta_seconds"], int) and out["eta_seconds"] >= 5
    assert out["eta_basis"] in ("observed", "scaled", "guess") and out["eta_load_seconds"] == 0
    assert set(out["settings"]) == {"backend", "model", "size", "seconds", "width", "height",
                                    "num_frames", "num_inference_steps", "fps"}


def test_fal_needs_a_key(client, gpu, monkeypatch):
    out = _post(client, engine="restore", takes=2)
    assert out["ok"] is False and "FAL_KEY" in out["message"]
    monkeypatch.setenv("FAL_KEY", "k")
    out = _post(client, engine="restore", takes=2)
    assert out["ok"] is True and out["message"].startswith("2 takes in the cloud")


def test_fal_never_probes_the_gpu(client, monkeypatch):
    def probe():
        raise AssertionError("the cloud backend must not look at the local GPU")
    monkeypatch.setattr(preflight, "gpu_memory_gb", probe)
    monkeypatch.setenv("FAL_KEY", "k")
    assert _post(client, backend="fal")["ok"] is True


def test_fal_ignores_size_and_seconds(client, gpu):
    out = _post(client, engine="restore", size="small", seconds=3)
    assert out["settings"] == {"backend": "fal", "model": "fal-ai/wan/v2.2-a14b/image-to-video", "seconds": 5}


# ------------------------------------------------------------- route: takes

@pytest.mark.parametrize("asked,used", [(-3, 1), (0, 1), (1, 1), (2, 2), (3, 3), (4, 3), (50, 3)])
def test_takes_are_clamped(app_module, client, gpu, asked, used):
    out = _post(client, engine="sketch", takes=asked)
    assert out["takes"] == used
    with app_module.db() as conn:
        per = max(app_module._take_estimate(conn, "local", out["settings"])[0], 5.0)
    assert out["eta_seconds"] == round(per * used)
    assert out["message"].startswith("1 take " if used == 1 else f"{used} takes ")


def test_more_takes_cost_time_not_memory(client, gpu):
    one, three = _post(client, engine="sketch", takes=1), _post(client, engine="sketch", takes=3)
    assert three["need_gb"] == one["need_gb"]
    assert three["eta_seconds"] == pytest.approx(3 * one["eta_seconds"], abs=2)
    assert "one at a time" in three["message"] and "one at a time" not in one["message"]


def test_fal_eta_uses_the_cloud_pace(app_module, client, gpu):
    out = _post(client, engine="restore", takes=3)
    with app_module.db() as conn:
        per = max(app_module._take_estimate(conn, "fal", out["settings"])[0], 5.0)
    assert out["eta_seconds"] == round(per * 3)


# ---------------------------------------------------------- route: settings

@pytest.mark.parametrize("size,seconds,w,h,frames", [
    ("standard", 5, 704, 480, 121),
    ("standard", 3, 704, 480, 73),
    ("small", 5, 512, 352, 121),
    ("small", 3, 512, 352, 73),
])
@pytest.mark.parametrize("portrait", [False, True])
def test_settings_for_size_seconds_and_orientation(client, upload, gpu, size, seconds, w, h, frames,
                                                   portrait):
    photo = upload(size=(48, 64) if portrait else (64, 48))
    s = _post(client, engine="sketch", size=size, seconds=seconds, photo_id=photo["id"])["settings"]
    assert (s["width"], s["height"]) == ((h, w) if portrait else (w, h))
    assert s["num_frames"] == frames and s["size"] == size and s["seconds"] == seconds
    assert s["fps"] == 24 and s["num_inference_steps"] == 30
    assert s["model"] == "Lightricks/LTX-Video"


def test_defaults_are_standard_five_seconds_landscape(client, gpu):
    s = _post(client)["settings"]
    assert (s["size"], s["seconds"], s["width"], s["height"], s["num_frames"]) == \
           ("standard", 5, 704, 480, 121)


def test_square_photo_counts_as_portrait(client, upload, gpu):
    photo = upload(size=(50, 50), color=(5, 6, 7))
    s = _post(client, photo_id=photo["id"])["settings"]
    assert (s["width"], s["height"]) == (480, 704)


@pytest.mark.parametrize("body", [{"size": "enormous"}, {"size": ""}, {"seconds": 4},
                                  {"seconds": 0}, {"seconds": 60}])
def test_unknown_size_or_length_falls_back_to_the_default(client, gpu, body):
    s = _post(client, **body)["settings"]
    assert (s["size"], s["seconds"], s["width"], s["height"], s["num_frames"]) == \
           ("standard", 5, 704, 480, 121)


def test_unknown_photo_id_falls_back_to_landscape(client, gpu):
    out = _post(client, engine="sketch", photo_id="nosuchphoto0")
    assert (out["settings"]["width"], out["settings"]["height"]) == (704, 480)
    assert out["message"]


def test_settings_match_what_animate_would_store(app_module, client, upload, gpu):
    """Preflight must describe the batch that Imagine would actually queue."""
    photo = upload(size=(48, 64), color=(40, 41, 42))
    body = {"engine": "sketch", "size": "small", "seconds": 3}
    pre = _post(client, photo_id=photo["id"], **body)["settings"]
    clip_id = client.post(f"/api/photos/{photo['id']}/animate", json=body).json()["clip_id"]
    try:
        assert client.get(f"/api/clips/{clip_id}").json()["settings"] == pre
    finally:
        with app_module.db() as conn:
            conn.execute("DELETE FROM clips WHERE id=?", (clip_id,))


def test_env_tuning_reaches_the_settings(client, gpu, monkeypatch):
    monkeypatch.setenv("NUM_FRAMES", "97")
    monkeypatch.setenv("NUM_STEPS", "8")
    monkeypatch.setenv("LTX_MODEL", "someone/distilled")
    s = _post(client, engine="sketch")["settings"]
    assert (s["num_frames"], s["num_inference_steps"], s["model"]) == (97, 8, "someone/distilled")
    # a 3-second clip is not affected by NUM_FRAMES
    assert _post(client, engine="sketch", seconds=3)["settings"]["num_frames"] == 73
    monkeypatch.setenv("FAL_MODEL", "fal-ai/other")
    assert _post(client, engine="restore")["settings"]["model"] == "fal-ai/other"


# ------------------------------------------------------- route: GPU verdicts

def test_route_verdict_fits(client, gpu):
    out = _post(client, engine="sketch")
    assert out["ok"] is True and out["have_gb"] == 100.0
    assert "you have 100.0 GB free of 100.0 GB" in out["message"] and "Expect" in out["message"]


def test_route_verdict_tight(client, gpu):
    gpu((0.1, 1000.0))
    out = _post(client, engine="sketch")
    assert out["ok"] is False and out["have_gb"] == 0.1 and "probably run out" in out["message"]


def test_route_verdict_card_too_small(client, gpu):
    gpu((0.1, 0.2))
    out = _post(client, engine="sketch")
    assert out["ok"] is False and "more than this card has" in out["message"]


def test_route_verdict_no_gpu(client, gpu):
    gpu(None)
    out = _post(client, engine="sketch")
    assert out["ok"] is False and out["have_gb"] is None and out["need_gb"] > 0
    assert "NVIDIA" in out["message"] and "Restore" in out["message"]


# --------------------------------------------------- route: observed peak VRAM

@pytest.fixture()
def peak_rows(app_module):
    """Insert finished clip rows with chosen settings and peak; removed afterwards."""
    made = []

    def _add(settings, peak, status="done"):
        cid = "pk" + uuid.uuid4().hex[:10]
        with app_module.db() as conn:
            conn.execute(
                "INSERT INTO clips (id, photo_id, backend, status, created_at, settings, peak_vram_gb)"
                " VALUES (?,?,?,?,?,?,?)",
                (cid, "nophoto", "local", status, 1.0, json.dumps(settings), peak))
        made.append(cid)
        return cid

    yield _add
    with app_module.db() as conn:
        for cid in made:
            conn.execute("DELETE FROM clips WHERE id=?", (cid,))


def test_observed_peak_replaces_the_heuristic(client, gpu, monkeypatch, peak_rows):
    # 49 frames is a count no other test produces, so only this test's rows can match.
    monkeypatch.setenv("NUM_FRAMES", "49")
    before = _post(client, engine="sketch")
    s = before["settings"]
    assert s["num_frames"] == 49
    assert before["need_gb"] == preflight.estimate_gb(s)  # nothing observed yet: heuristic

    # rows that must NOT count: other frame count, other pixel count, no peak recorded
    peak_rows({**s, "num_frames": 57}, 30.0)
    peak_rows({**s, "width": 512, "height": 352}, 31.0)
    peak_rows(s, None)
    # nor takes that did not finish: how far a failed or stopped take got says nothing
    for status in ("failed", "cancelled", "generating"):
        peak_rows(s, 40.0, status=status)
    assert _post(client, engine="sketch")["need_gb"] == before["need_gb"]

    peak_rows(s, 7.2)
    after = _post(client, engine="sketch")
    assert after["need_gb"] == 7.7 == preflight.estimate_gb(s, 7.2)  # peak + CUDA context
    assert "7.7 GB" in after["message"]

    # the highest peak seen for these settings is the one that counts
    peak_rows(s, 5.0)
    assert _post(client, engine="sketch")["need_gb"] == 7.7


def test_observed_peak_matches_on_pixel_count_so_portrait_and_landscape_share(
        client, upload, gpu, monkeypatch, peak_rows):
    monkeypatch.setenv("NUM_FRAMES", "41")
    landscape = _post(client, engine="sketch")["settings"]
    peak_rows(landscape, 6.4)
    portrait_photo = upload(size=(48, 64), color=(77, 78, 79))
    out = _post(client, engine="sketch", photo_id=portrait_photo["id"])
    assert (out["settings"]["width"], out["settings"]["height"]) == (480, 704)
    assert out["need_gb"] == 6.9
    # the small size has a different pixel count and keeps the heuristic
    small = _post(client, engine="sketch", size="small")
    assert small["need_gb"] == preflight.estimate_gb(small["settings"])


def test_observed_peak_changes_the_verdict(client, gpu, monkeypatch, peak_rows):
    monkeypatch.setenv("NUM_FRAMES", "33")
    gpu((7.0, 8.0))
    first = _post(client, engine="sketch")
    assert first["ok"] is True
    peak_rows(first["settings"], 7.4)
    second = _post(client, engine="sketch")
    assert second["ok"] is False and second["need_gb"] == 7.9 and "probably run out" in second["message"]


def test_observed_peak_is_ignored_for_the_cloud(client, gpu, monkeypatch, peak_rows):
    monkeypatch.setenv("NUM_FRAMES", "25")
    peak_rows(_post(client, engine="sketch")["settings"], 7.0)
    assert _post(client, engine="restore")["need_gb"] is None


# ------------------------------------------------------ preflight unit tests

def _local(size="standard", seconds=5, image=(640, 480)):
    return video.resolve_settings(image, "local", size=size, seconds=seconds)


@pytest.mark.parametrize("size,seconds,image,tokens", [
    ("standard", 5, (640, 480), 16 * 15 * 22),
    ("standard", 3, (640, 480), 10 * 15 * 22),
    ("small", 5, (640, 480), 16 * 11 * 16),
    ("small", 3, (640, 480), 10 * 11 * 16),
    ("standard", 5, (480, 640), 16 * 22 * 15),  # portrait: same count
])
def test_latent_tokens(size, seconds, image, tokens):
    assert preflight.latent_tokens(_local(size, seconds, image)) == tokens


def test_latent_tokens_rounds_down_partial_blocks():
    assert preflight.latent_tokens({"num_frames": 1, "width": 32, "height": 32}) == 1
    assert preflight.latent_tokens({"num_frames": 9, "width": 63, "height": 95}) == 2 * 1 * 2
    assert preflight.latent_tokens({"num_frames": 8, "width": 64, "height": 64}) == 1 * 2 * 2


def test_estimate_is_base_plus_per_token_cost():
    for s in (_local(), _local("small", 3), _local("small", 5), _local("standard", 3)):
        expected = round(preflight.BASE_GB + preflight.latent_tokens(s) * preflight.GB_PER_TOKEN, 1)
        assert preflight.estimate_gb(s) == expected
    assert preflight.estimate_gb(_local("small", 3)) < preflight.estimate_gb(_local("small", 5)) \
        < preflight.estimate_gb(_local("standard", 5))
    assert preflight.estimate_gb(_local()) == preflight.estimate_gb(_local(image=(480, 640)))


def test_estimate_prefers_an_observed_peak():
    assert preflight.estimate_gb(_local(), observed_peak_gb=3.21) == 3.7
    assert preflight.estimate_gb(_local("small", 3), observed_peak_gb=7.0) == 7.5
    # no observation (None or a meaningless 0) falls back to the heuristic
    assert preflight.estimate_gb(_local(), observed_peak_gb=None) == preflight.estimate_gb(_local())
    assert preflight.estimate_gb(_local(), observed_peak_gb=0) == preflight.estimate_gb(_local())


def test_check_probes_the_gpu_when_not_told(monkeypatch):
    need = preflight.estimate_gb(_local())
    monkeypatch.setattr(preflight, "gpu_memory_gb", lambda: (need + 1.0, need + 2.0))
    fits = preflight.check(_local(), 1, 240)
    assert fits == {"ok": True, "need_gb": need, "have_gb": need + 1.0, "message": fits["message"]}
    assert fits["message"].endswith("Expect about 4 minutes in all.")

    monkeypatch.setattr(preflight, "gpu_memory_gb", lambda: (need - 1.0, need + 2.0))
    tight = preflight.check(_local(), 1, 240)
    assert tight["ok"] is False and tight["have_gb"] == need - 1.0
    assert "probably run out" in tight["message"] and "Close other apps" in tight["message"]

    monkeypatch.setattr(preflight, "gpu_memory_gb", lambda: (need - 1.0, need - 0.5))
    small = preflight.check(_local(), 1, 240)
    assert small["ok"] is False and "more than this card has" in small["message"]
    assert "Restore" in small["message"]

    monkeypatch.setattr(preflight, "gpu_memory_gb", lambda: None)
    none = preflight.check(_local(), 1, 240)
    assert none == {"ok": False, "need_gb": need, "have_gb": None, "message": none["message"]}
    assert "none was found" in none["message"]


def test_check_with_an_explicit_gpu_does_not_probe(monkeypatch):
    def probe():
        raise AssertionError("probed")
    monkeypatch.setattr(preflight, "gpu_memory_gb", probe)
    assert preflight.check(_local(), 1, 240, gpu=(50.0, 50.0))["ok"] is True
    assert preflight.check(_local(), 1, 240, gpu=None)["ok"] is False


def test_check_boundaries():
    need = preflight.estimate_gb(_local())
    # exactly enough free memory fits
    assert preflight.check(_local(), 1, 240, gpu=(need, need))["ok"] is True
    # a card exactly as big as the need, but partly in use: tight, not "too small"
    r = preflight.check(_local(), 1, 240, gpu=(need - 0.1, need))
    assert not r["ok"] and "probably run out" in r["message"]
    # too small wins over tight when both are true
    r = preflight.check(_local(), 1, 240, gpu=(0.0, need - 0.1))
    assert not r["ok"] and "more than this card has" in r["message"] and "probably" not in r["message"]


def test_check_uses_the_observed_peak():
    # A finished take that peaked above the card's own memory worked by borrowing system
    # memory (seen on this machine: 9.7 GB on an 8 GB card), so it is not called impossible.
    r = preflight.check(_local(), 1, 240, observed_peak_gb=7.8, gpu=(8.0, 8.0))
    assert r["ok"] and r["need_gb"] == 8.3 and "about 8.3 GB" in r["message"]
    assert "worked on this computer before" in r["message"] and "Expect about 4 minutes" in r["message"]
    # Without an observation the same need is still refused.
    r = preflight.check({**_local(), "num_frames": 100001}, 1, 240, gpu=(8.0, 8.0))
    assert not r["ok"] and "more than this card has" in r["message"]
    # An observed peak that fits the card but not what's free right now still warns.
    r = preflight.check(_local(), 1, 240, observed_peak_gb=6.0, gpu=(4.0, 8.0))
    assert not r["ok"] and "probably run out" in r["message"]
    r = preflight.check(_local(), 1, 240, observed_peak_gb=2.0, gpu=(3.0, 8.0))
    assert r["ok"] and r["need_gb"] == 2.5


def test_check_message_wording_for_one_and_many_takes():
    one = preflight.check(_local(), 1, 240, gpu=(20.0, 24.0))["message"]
    many = preflight.check(_local(), 3, 240, gpu=(20.0, 24.0))["message"]
    need = preflight.estimate_gb(_local())
    assert one == (f"1 take at these settings needs about {need} GB of graphics memory; "
                   "you have 20.0 GB free of 24.0 GB. Expect about 4 minutes in all.")
    assert many == (f"3 takes at these settings need about {need} GB of graphics memory each "
                    "(they're made one at a time); you have 20.0 GB free of 24.0 GB. "
                    "Expect about 12 minutes in all.")


@pytest.mark.parametrize("seconds,text", [(0, "about a minute"), (20, "about a minute"),
                                          (89, "about a minute"), (100, "about 2 minutes"),
                                          (240, "about 4 minutes"), (3600, "about 60 minutes")])
def test_minutes_wording(seconds, text):
    assert preflight._minutes(seconds) == text
    assert text in preflight.check(_local(), 1, seconds, gpu=(50.0, 50.0))["message"]


def test_check_for_the_cloud(monkeypatch):
    fal = video.resolve_settings(None, "fal")
    r = preflight.check(fal, 1, 60, gpu=None)
    assert r == {"ok": False, "need_gb": None, "have_gb": None, "message": r["message"]}
    monkeypatch.setenv("FAL_KEY", "k")
    r = preflight.check(fal, 1, 60, gpu=None)
    assert r["ok"] and r["message"] == ("1 take in the cloud, about a minute in all. "
                                        "No graphics memory is needed on this computer.")
    assert preflight.check(fal, 3, 60, gpu=None)["message"].startswith(
        "3 takes in the cloud, about 3 minutes in all.")


def _fake_torch(available=True, free=6 * 2**30, total=8 * 2**30, reserved=2**30, broken=False):
    def mem_get_info():
        if broken:
            raise RuntimeError("driver fell over")
        return free, total
    cuda = types.SimpleNamespace(is_available=lambda: available, mem_get_info=mem_get_info,
                                 memory_reserved=lambda: reserved)
    return types.SimpleNamespace(cuda=cuda)


def test_gpu_probe_counts_memory_this_process_holds_as_available(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch())
    assert preflight.gpu_memory_gb() == (7.0, 8.0)
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(free=int(1.26 * 2**30), reserved=0))
    assert preflight.gpu_memory_gb() == (1.3, 8.0)


def test_gpu_probe_without_a_usable_gpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(available=False))
    assert preflight.gpu_memory_gb() is None
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(broken=True))
    assert preflight.gpu_memory_gb() is None
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch raises ImportError
    assert preflight.gpu_memory_gb() is None


# ------------------------------------------------- ETA helpers: private database

@pytest.fixture()
def mem(app_module):
    """An in-memory database with the app's current schema and no rows (see the
    module docstring: this is what makes the ETA unit tests independent of whatever
    other tests left in the shared database)."""
    with app_module.db() as live:
        ddl = [r[0] for r in live.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name IN ('photos','clips')")]
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    for statement in ddl:
        conn.execute(statement)
    yield conn
    conn.close()


def _add(conn, id, status, backend="local", created_at=1000.0, started_at=None, finished_at=None,
         progress=None):
    conn.execute(
        "INSERT INTO clips (id, photo_id, backend, status, created_at, started_at, finished_at, progress)"
        " VALUES (?,?,?,?,?,?,?,?)",
        (id, "p", backend, status, created_at, started_at, finished_at, progress))
    return conn.execute("SELECT * FROM clips WHERE id=?", (id,)).fetchone()


def _done(conn, id, seconds, backend="local", finished_at=500.0):
    return _add(conn, id, "done", backend, created_at=1.0,
                started_at=None if seconds is None else finished_at - seconds,
                finished_at=finished_at)


@pytest.fixture()
def frozen(app_module, monkeypatch):
    """Freeze the app's clock at NOW (only the app module's view of time)."""
    fake = types.SimpleNamespace(time=lambda: NOW, strftime=time.strftime, localtime=time.localtime)
    monkeypatch.setattr(app_module, "time", fake)


# ------------------------------------------------------------- _take_seconds

def test_take_seconds_defaults_when_nothing_has_finished(app_module, mem):
    assert app_module._take_seconds(mem, "local") == 240.0
    assert app_module._take_seconds(mem, "fal") == 60.0
    assert app_module._take_seconds(mem, "some-future-backend") == 240.0
    assert app_module.DEFAULT_TAKE_SECONDS == {"local": 240.0, "fal": 60.0}


def test_take_seconds_ignores_takes_that_did_not_finish(app_module, mem):
    _add(mem, "f", "failed", started_at=100.0, finished_at=110.0)
    _add(mem, "g", "generating", started_at=100.0)
    _add(mem, "q", "queued")
    assert app_module._take_seconds(mem, "local") == 240.0


def test_take_seconds_is_the_median_of_finished_takes(app_module, mem):
    _done(mem, "a", 100, finished_at=500.0)
    _done(mem, "b", 200, finished_at=600.0)
    _done(mem, "c", 330, finished_at=700.0)
    assert app_module._take_seconds(mem, "local") == pytest.approx(200.0)  # the mean would be 210


def test_take_seconds_is_per_backend(app_module, mem):
    _done(mem, "a", 300, backend="local")
    _done(mem, "b", 40, backend="fal")
    _done(mem, "c", 50, backend="fal")
    assert app_module._take_seconds(mem, "local") == pytest.approx(300.0)
    assert app_module._take_seconds(mem, "fal") == pytest.approx(45.0)


def test_take_seconds_uses_only_the_last_five(app_module, mem):
    # seven old slow takes, then five recent ones of 10..50 s
    for i in range(7):
        _done(mem, f"old{i}", 5000 + i, finished_at=10.0 + i)
    for i in range(5):
        _done(mem, f"new{i}", 10 * (i + 1), finished_at=10_000.0 + i)
    assert app_module._take_seconds(mem, "local") == pytest.approx(30.0)
    # one more recent take pushes the oldest of the five (the 10 s one) out of the window
    _done(mem, "newest", 120, finished_at=20_000.0)
    assert app_module._take_seconds(mem, "local") == pytest.approx(40.0)  # median of 20 30 40 50 120


def test_take_seconds_ignores_missing_and_non_positive_durations(app_module, mem):
    _done(mem, "ok1", 100, finished_at=500.0)
    _done(mem, "ok2", 140, finished_at=501.0)
    _done(mem, "zero", 0, finished_at=502.0)
    _done(mem, "negative", -30, finished_at=503.0)   # clock went backwards
    _done(mem, "nostart", None, finished_at=504.0)   # finished_at only
    _add(mem, "nofinish", "done", started_at=100.0)  # started_at only
    _add(mem, "neither", "done")                     # a legacy done row
    assert app_module._take_seconds(mem, "local") == pytest.approx(120.0)


def test_take_seconds_skips_unusable_durations_before_taking_the_last_few(app_module, mem):
    """Recent takes with no usable duration must not push the real ones out of the window."""
    _done(mem, "ok1", 100, finished_at=500.0)
    _done(mem, "ok2", 140, finished_at=501.0)
    for i in range(6):
        _done(mem, f"zero{i}", 0, finished_at=1000.0 + i)
        _done(mem, f"neg{i}", -5, finished_at=2000.0 + i)
    assert app_module._take_seconds(mem, "local") == pytest.approx(120.0)


def test_take_seconds_falls_back_when_every_duration_is_unusable(app_module, mem):
    _done(mem, "zero", 0)
    _done(mem, "negative", -1)
    _done(mem, "nostart", None)
    assert app_module._take_seconds(mem, "local") == 240.0
    assert app_module._take_seconds(mem, "fal") == 60.0


def test_take_seconds_counts_rows_without_a_backend_as_the_configured_default(
        app_module, mem, monkeypatch):
    _done(mem, "legacy", 90, backend=None)
    assert app_module._take_seconds(mem, "local") == pytest.approx(90.0)
    assert app_module._take_seconds(mem, "fal") == 60.0
    monkeypatch.setenv("VIDEO_BACKEND", "fal")
    assert app_module._take_seconds(mem, "fal") == pytest.approx(90.0)
    assert app_module._take_seconds(mem, "local") == 240.0


# -------------------------------------------------------------- _eta_seconds

@pytest.mark.parametrize("status", ["done", "failed", "error", "running"])
def test_eta_is_none_for_takes_that_are_not_pending(app_module, mem, frozen, status):
    row = _add(mem, "x", status, started_at=NOW - 10, finished_at=NOW - 1, progress=1.0)
    assert app_module._eta_seconds(mem, row) is None


def test_eta_of_a_lone_queued_take_is_one_full_take(app_module, mem, frozen):
    assert app_module._eta_seconds(mem, _add(mem, "l", "queued", "local")) == 240
    assert app_module._eta_seconds(mem, _add(mem, "f", "queued", "fal", created_at=999.0)) == 60


def test_eta_uses_the_observed_pace(app_module, mem, frozen):
    _done(mem, "d1", 100)
    _done(mem, "d2", 101, finished_at=501.0)
    row = _add(mem, "q", "queued")
    eta = app_module._eta_seconds(mem, row)
    assert eta == 100 and isinstance(eta, int)  # round(100.5) — a whole number of seconds


def test_each_queued_take_ahead_adds_a_full_take(app_module, mem, frozen):
    first = _add(mem, "a", "queued", created_at=1000.0)
    second = _add(mem, "b", "queued", created_at=1001.0)
    third = _add(mem, "c", "queued", created_at=1002.0)
    assert [app_module._eta_seconds(mem, r) for r in (first, second, third)] == [240, 480, 720]


def test_takes_created_at_the_same_instant_are_ordered_by_id(app_module, mem, frozen):
    a = _add(mem, "a", "queued", created_at=1000.0)
    b = _add(mem, "b", "queued", created_at=1000.0)
    assert app_module._eta_seconds(mem, a) == 240
    assert app_module._eta_seconds(mem, b) == 480


def test_only_pending_takes_ahead_count(app_module, mem, frozen):
    _add(mem, "d", "done", created_at=900.0, started_at=NOW - 500, finished_at=NOW - 300)
    _add(mem, "f", "failed", created_at=901.0, started_at=NOW - 50)
    _add(mem, "r", "running", created_at=902.0, started_at=NOW - 50)
    _add(mem, "later", "queued", created_at=2000.0)
    row = _add(mem, "q", "queued", created_at=1000.0)
    # the done take sets the pace (200 s); nothing else adds to the wait
    assert app_module._eta_seconds(mem, row) == 200


def test_each_take_ahead_is_timed_at_its_own_backends_pace(app_module, mem, frozen, monkeypatch):
    _add(mem, "cloud", "queued", "fal", created_at=1000.0)
    _add(mem, "legacy", "queued", None, created_at=1001.0)  # no backend: the configured default
    row = _add(mem, "mine", "queued", "local", created_at=1002.0)
    assert app_module._eta_seconds(mem, row) == 60 + 240 + 240
    monkeypatch.setenv("VIDEO_BACKEND", "fal")
    assert app_module._eta_seconds(mem, row) == 60 + 60 + 240


@pytest.mark.parametrize("status", ["generating", "encoding"])  # loading_model: see test_eta.py
def test_take_in_progress_ahead_contributes_its_remainder(app_module, mem, frozen, status):
    _add(mem, "busy", status, created_at=1000.0, started_at=NOW - 40)
    row = _add(mem, "q", "queued", created_at=1001.0)
    assert app_module._eta_seconds(mem, row) == (240 - 40) + 240


def test_take_in_progress_reports_its_own_remainder(app_module, mem, frozen):
    row = _add(mem, "busy", "encoding", started_at=NOW - 90)
    assert app_module._eta_seconds(mem, row) == 150


def test_a_take_still_loading_the_model_has_all_of_itself_to_come(app_module, mem, frozen):
    # 20 s into a load guessed at 60 s: 40 s of loading left, then the whole take
    row = _add(mem, "busy", "loading_model", started_at=NOW - 20)
    assert app_module._eta_seconds(mem, row) == 40 + 240


def test_progress_extrapolates_from_the_takes_own_pace(app_module, mem, frozen):
    # 30 s for the first quarter -> 90 s for the rest, whatever the average take costs
    row = _add(mem, "busy", "generating", created_at=1000.0, started_at=NOW - 30, progress=0.25)
    assert app_module._eta_seconds(mem, row) == 90
    behind = _add(mem, "q", "queued", created_at=1001.0)
    assert app_module._eta_seconds(mem, behind) == 90 + 240


def test_progress_extrapolation_can_exceed_the_average(app_module, mem, frozen):
    # a slow take: 400 s for half of it. The average (240) would say it's overdue.
    row = _add(mem, "busy", "generating", started_at=NOW - 400, progress=0.5)
    assert app_module._eta_seconds(mem, row) == 400


def test_no_progress_yet_falls_back_to_the_average(app_module, mem, frozen):
    for id, progress in (("none", None), ("zero", 0.0)):
        row = _add(mem, id, "generating", created_at=1000.0 if id == "none" else 5000.0,
                   started_at=NOW - 60, progress=progress)
        mem.execute("DELETE FROM clips WHERE id != ?", (id,))
        assert app_module._eta_seconds(mem, row) == 180, id


def test_progress_is_only_extrapolated_while_generating(app_module, mem, frozen):
    # encoding keeps the last progress value around; it must not be used as pace
    row = _add(mem, "busy", "encoding", started_at=NOW - 200, progress=0.5)
    assert app_module._eta_seconds(mem, row) == 40


def test_five_second_floor_for_an_overdue_take(app_module, mem, frozen):
    overdue = _add(mem, "busy", "encoding", created_at=1000.0, started_at=NOW - 1000)
    assert app_module._eta_seconds(mem, overdue) == 5
    behind = _add(mem, "q", "queued", created_at=1001.0)
    assert app_module._eta_seconds(mem, behind) == 5 + 240


def test_five_second_floor_when_generation_is_all_but_finished(app_module, mem, frozen):
    row = _add(mem, "busy", "generating", started_at=NOW - 100, progress=1.0)
    assert app_module._eta_seconds(mem, row) == 5
    mem.execute("UPDATE clips SET progress=0.99 WHERE id='busy'")
    row = mem.execute("SELECT * FROM clips WHERE id='busy'").fetchone()
    assert app_module._eta_seconds(mem, row) == 5  # ~1 s left, floored


def test_active_take_without_a_start_time_counts_as_a_full_take(app_module, mem, frozen):
    row = _add(mem, "busy", "generating", started_at=None, progress=0.5)
    assert app_module._eta_seconds(mem, row) == 240


def test_eta_never_reaches_zero_for_a_pending_take(app_module, mem, frozen):
    _done(mem, "quick", 1)
    row = _add(mem, "busy", "generating", started_at=NOW - 3600, progress=0.999)
    assert app_module._eta_seconds(mem, row) >= 5


# -------------------------------------------- ETA through the API (shared database)

@pytest.fixture()
def own_rows(app_module):
    """Rows in the shared database, created far in the future so that this test's rows
    are adjacent in queue order, and deleted afterwards so they never sit ahead of
    another test's takes."""
    made = []
    base = time.time() + 1_000_000

    def _add_row(status, offset, backend, batch_id=None, started_at=None, progress=None,
                 finished_at=None):
        cid = "eta" + uuid.uuid4().hex[:9]
        with app_module.db() as conn:
            conn.execute(
                "INSERT INTO clips (id, photo_id, backend, status, created_at, batch_id,"
                " started_at, finished_at, progress) VALUES (?,?,?,?,?,?,?,?,?)",
                (cid, "nophoto", backend, status, base + offset, batch_id, started_at,
                 finished_at, progress))
        made.append(cid)
        return cid

    yield _add_row
    with app_module.db() as conn:
        for cid in made:
            conn.execute("DELETE FROM clips WHERE id=?", (cid,))


def _job_eta(client, clip_id):
    return client.get(f"/api/jobs/{clip_id}").json()["eta_seconds"]


def test_job_eta_grows_by_one_take_per_queued_take_ahead(client, frozen, own_rows):
    # Other tests' leftover pending rows are all "ahead" of these three and add the same
    # unknown amount X to each. A backend name nobody else uses pins this test's own
    # pace at the 240 s default, so the differences are exact whatever X is.
    backend = "eta-" + uuid.uuid4().hex[:6]
    a, b, c = (own_rows("queued", i, backend) for i in range(3))
    eta_a, eta_b, eta_c = (_job_eta(client, x) for x in (a, b, c))
    assert eta_a >= 240
    assert eta_b - eta_a == 240
    assert eta_c - eta_b == 240
    assert client.get(f"/api/clips/{b}").json()["eta_seconds"] == eta_b


def test_job_eta_counts_the_remainder_of_a_take_in_progress(client, frozen, own_rows):
    backend = "eta-" + uuid.uuid4().hex[:6]
    before = own_rows("queued", 0, backend)
    busy = own_rows("generating", 1, backend, started_at=NOW - 50, progress=0.5)  # 50 s left
    after = own_rows("queued", 2, backend)
    assert _job_eta(client, busy) - _job_eta(client, before) == 50
    assert _job_eta(client, after) - _job_eta(client, busy) == 240
    job = client.get(f"/api/jobs/{busy}").json()
    assert job["status"] == "generating" and job["progress"] == 0.5


def test_batch_eta_is_its_last_pending_take(client, frozen, own_rows):
    backend = "eta-" + uuid.uuid4().hex[:6]
    batch_id = "etabatch" + uuid.uuid4().hex[:4]
    done = own_rows("done", 0, backend, batch_id, started_at=NOW - 500, finished_at=NOW - 400)
    first = own_rows("queued", 1, backend, batch_id)
    second = own_rows("queued", 2, backend, batch_id)
    body = client.get(f"/api/batches/{batch_id}").json()
    etas = {t["id"]: t["eta_seconds"] for t in body["takes"]}
    assert [t["id"] for t in body["takes"]] == [done, first, second]
    assert etas[done] is None
    # this backend now has one finished take of 100 s, which becomes its pace
    assert etas[second] - etas[first] == 100
    assert body["eta_seconds"] == etas[second]


def test_batch_with_nothing_pending_has_no_eta(client, frozen, own_rows):
    backend = "eta-" + uuid.uuid4().hex[:6]
    batch_id = "etabatch" + uuid.uuid4().hex[:4]
    own_rows("done", 0, backend, batch_id, started_at=NOW - 50, finished_at=NOW - 10)
    own_rows("failed", 1, backend, batch_id)
    body = client.get(f"/api/batches/{batch_id}").json()
    assert body["eta_seconds"] is None
    assert [t["eta_seconds"] for t in body["takes"]] == [None, None]


def test_album_listing_does_not_compute_etas(client, upload, app_module):
    """GET /api/photos embeds clips without a connection, so their eta is null."""
    photo = upload(color=(90, 91, 92))
    clip_id = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch"}).json()["clip_id"]
    try:
        listed = next(p for p in client.get("/api/photos").json() if p["id"] == photo["id"])
        assert listed["developing"] is True and listed["clip"]["eta_seconds"] is None
        assert client.get(f"/api/clips/{clip_id}").json()["eta_seconds"] is not None
    finally:
        with app_module.db() as conn:
            conn.execute("DELETE FROM clips WHERE id=?", (clip_id,))


# ------------------------------------------------ video.resolve_settings et al.

def test_resolve_settings_local_shape():
    assert video.resolve_settings((640, 480), "local") == {
        "backend": "local", "model": "Lightricks/LTX-Video", "size": "standard", "seconds": 5,
        "width": 704, "height": 480, "num_frames": 121, "num_inference_steps": 30, "fps": 24}


@pytest.mark.parametrize("image,expected", [
    ((640, 480), (704, 480)),
    ((480, 640), (480, 704)),
    ((500, 500), (480, 704)),   # square is treated as portrait
    ((1, 2), (480, 704)),
    (None, (704, 480)),         # unknown photo: landscape
])
def test_resolve_settings_orientation(image, expected):
    s = video.resolve_settings(image, "local")
    assert (s["width"], s["height"]) == expected
    small = video.resolve_settings(image, "local", size="small")
    assert sorted((small["width"], small["height"])) == [352, 512]
    assert (small["width"] > small["height"]) == (expected[0] > expected[1])


def test_resolve_settings_frames_and_env_overrides(monkeypatch):
    assert video.resolve_settings(None, "local", seconds=3)["num_frames"] == 73
    assert video.resolve_settings(None, "local", seconds=5)["num_frames"] == 121
    assert video.resolve_settings(None, "local", seconds=9)["num_frames"] == 121
    monkeypatch.setenv("NUM_FRAMES", "65")
    assert video.resolve_settings(None, "local", seconds=5)["num_frames"] == 65
    assert video.resolve_settings(None, "local", seconds=3)["num_frames"] == 73  # 3 s is fixed
    monkeypatch.setenv("NUM_STEPS", "8")
    monkeypatch.setenv("LTX_MODEL", "x/y")
    s = video.resolve_settings(None, "local")
    assert s["num_inference_steps"] == 8 and s["model"] == "x/y"


@pytest.mark.parametrize("bad", ["", "lots", "12.5", "0x10", " "])
def test_resolve_settings_ignores_unreadable_env_numbers(monkeypatch, bad):
    monkeypatch.setenv("NUM_FRAMES", bad)
    monkeypatch.setenv("NUM_STEPS", bad)
    s = video.resolve_settings(None, "local")
    assert s["num_frames"] == 121 and s["num_inference_steps"] == 30
    assert video.resolve_settings(None, "local", seconds=3)["num_frames"] == 73


def test_unreadable_env_numbers_do_not_break_the_routes(client, gpu, monkeypatch):
    monkeypatch.setenv("NUM_FRAMES", "lots")
    monkeypatch.setenv("NUM_STEPS", "")
    s = _post(client, engine="sketch")["settings"]
    assert s["num_frames"] == 121 and s["num_inference_steps"] == 30


def test_resolve_settings_unknown_size_uses_standard_dimensions():
    s = video.resolve_settings(None, "local", size="gigantic")
    assert (s["width"], s["height"]) == (704, 480)


def test_resolve_settings_dimensions_suit_the_model():
    """LTX-Video wants dimensions divisible by 32 and 8k+1 frames."""
    for size in video.SIZES:
        for seconds in video.FRAMES_FOR_SECONDS:
            for image in ((4, 3), (3, 4)):
                s = video.resolve_settings(image, "local", size=size, seconds=seconds)
                assert s["width"] % 32 == 0 and s["height"] % 32 == 0
                assert (s["num_frames"] - 1) % 8 == 0
                assert s["width"] * s["height"] <= 704 * 480  # the 8 GB budget


def test_resolve_settings_fal(monkeypatch):
    assert video.resolve_settings((480, 640), "fal", size="small", seconds=3) == \
           {"backend": "fal", "model": "fal-ai/wan/v2.2-a14b/image-to-video", "seconds": 5}
    monkeypatch.setenv("FAL_MODEL", "fal-ai/veo3/image-to-video")
    assert video.resolve_settings(None, "fal")["model"] == "fal-ai/veo3/image-to-video"


def test_resolve_settings_treats_any_other_backend_as_local():
    assert video.resolve_settings(None, "something")["backend"] == "local"


@pytest.mark.parametrize("given", ["", "   ", None, "\n"])
def test_build_prompt_with_nothing_is_the_motion_prompt(given):
    assert video.build_prompt(given) == video.BARE_MOTION_PROMPT


def test_build_prompt_appends_the_motion_prompt():
    assert video.build_prompt("she waves") == f"She waves. {video.DEFAULT_MOTION_PROMPT}"
    assert video.build_prompt("  she waves \n") == f"She waves. {video.DEFAULT_MOTION_PROMPT}"


@pytest.mark.parametrize("given", ["She waves.", "She waves. ", "Is it snowing?", "Look!", "And then…"])
def test_build_prompt_does_not_double_up_sentence_punctuation(given):
    out = video.build_prompt(given)
    assert ".." not in out and "?." not in out and "!." not in out and "…." not in out
    assert out == f"{given.strip()} {video.DEFAULT_MOTION_PROMPT}"


def test_new_seed_fits_a_signed_32_bit_integer():
    seeds = {video.new_seed() for _ in range(200)}
    assert all(isinstance(s, int) and 0 <= s < 2**31 for s in seeds)
    assert len(seeds) > 190  # random, not constant


# ------------------------------------------------------ video.generate dispatch

@pytest.fixture()
def backends(monkeypatch):
    seen = {}

    def local(image_path, prompt, out_path, settings, on_stage, report, negative_prompt, seed):
        seen.update(backend="local", prompt=prompt, settings=settings, negative_prompt=negative_prompt,
                    seed=seed, on_stage=on_stage)
        return out_path

    def fal(image_path, prompt, out_path, settings, on_stage, negative_prompt, seed, report):
        seen.update(backend="fal", prompt=prompt, settings=settings, negative_prompt=negative_prompt,
                    seed=seed, on_stage=on_stage)
        return out_path

    monkeypatch.setattr(video, "_generate_local", local)
    monkeypatch.setattr(video, "_generate_fal", fal)
    return seen


def test_generate_adds_the_motion_suffix_unless_exact(backends):
    video.generate("i.jpg", "she waves", "o.mp4")
    assert backends["backend"] == "local"
    assert backends["prompt"] == f"She waves. {video.DEFAULT_MOTION_PROMPT}"
    video.generate("i.jpg", "she waves", "o.mp4", exact=True)
    assert backends["prompt"] == "she waves"


def test_generate_defaults_negative_prompt_and_seed(backends):
    report = {}
    assert video.generate("i.jpg", "x", "o.mp4", report=report) == "o.mp4"
    assert backends["negative_prompt"] == video.DEFAULT_NEGATIVE_PROMPT
    assert isinstance(backends["seed"], int) and report["seed"] == backends["seed"]
    backends["on_stage"]("generating", 0.5)  # the default callback accepts stage reports

    video.generate("i.jpg", "x", "o.mp4", negative_prompt="grainy", seed="12", report=report)
    assert backends["negative_prompt"] == "grainy"
    assert backends["seed"] == 12 and report["seed"] == 12
    video.generate("i.jpg", "x", "o.mp4", seed=0, report=report)
    assert backends["seed"] == 0 and report["seed"] == 0


def test_generate_dispatches_on_backend(backends):
    video.generate("i.jpg", "x", "o.mp4", "fal", settings=None)
    assert backends["backend"] == "fal" and backends["settings"] == {}
    video.generate("i.jpg", "x", "o.mp4", "fal", settings={"model": "m"})
    assert backends["settings"] == {"model": "m"}
    video.generate("i.jpg", "x", "o.mp4", "local", settings={"width": 1})
    assert backends["backend"] == "local" and backends["settings"] == {"width": 1}
