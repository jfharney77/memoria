"""A cloud take that gets stuck must not hold the queue (spec 2027-01-01_2118): whichever call
to fal.ai never returns, the limit and a stop request both end the take, and the next is made."""
import threading
import time
from pathlib import Path

import pytest

from backend.generation import video
from tests.test_security import clip_row, fal, phone_photo, restore_take, run_fal  # noqa: F401

CALLS = ["upload_file", "submit", "status", "get", "download"]


@pytest.fixture()
def hang(fal, monkeypatch):  # noqa: F811
    """hang(name) makes one call to fal.ai block until hang.release is set."""
    import sys
    release = threading.Event()
    monkeypatch.setattr(video, "CLOUD_CHECK_SECONDS", 0.02)
    mod = sys.modules["fal_client"]
    finished = threading.Event()

    def blocking(real):
        def call(*a, **kw):
            assert release.wait(20), "never released"
            try:
                return real(*a, **kw)
            finally:
                finished.set()
        return call

    def _hang(name):
        if name in ("upload_file", "submit"):
            monkeypatch.setattr(mod, name, blocking(getattr(mod, name)))
        elif name == "download":
            monkeypatch.setattr(video, "_download", blocking(video._download))
        else:
            real_submit = mod.submit

            def submit(model, arguments=None):
                handle = real_submit(model, arguments=arguments)
                setattr(handle, name, blocking(getattr(handle, name)))
                return handle
            monkeypatch.setattr(mod, "submit", submit)
    _hang.release, _hang.finished = release, finished
    yield _hang
    release.set()


def wait_for(what, seconds=5):
    end = time.time() + seconds
    while not what():
        assert time.time() < end, "timed out"
        time.sleep(0.01)


@pytest.mark.parametrize("name", CALLS)
def test_a_call_that_never_returns_ends_at_the_limit(fal, hang, phone_photo, tmp_path, name):  # noqa: F811
    hang(name)
    out = tmp_path / "take.part.mp4"
    looks = []

    def on_stage(stage, progress):
        looks.append(stage)
        fal.now += 300  # the clock moves on while the call hangs; the limit is 900 s
    started = time.time()
    with pytest.raises(video.CloudTooSlow):
        run_fal(phone_photo, out, on_stage=on_stage)
    assert time.time() - started < 5 and len(looks) <= 6
    assert not out.exists()
    hang.release.set()
    assert hang.finished.wait(5)
    if name == "submit":  # it answered after all: that request is called off at fal.ai
        wait_for(lambda: fal.cancels == 1)
    elif name in ("status", "get"):
        assert fal.cancels == 1
    elif name == "download":
        wait_for(lambda: not out.exists())  # the late file doesn't stay
        assert fal.cancels == 0


@pytest.mark.parametrize("name", CALLS)
def test_a_stop_request_is_noticed_inside_a_hung_call(app_module, client, fal, hang, restore_take,  # noqa: F811
                                                      tmp_path, name):
    take = restore_take(tmp_path)
    hang(name)
    worker = threading.Thread(target=app_module.run_job, args=(take["clip_id"],), daemon=True)
    worker.start()
    wait_for(lambda: clip_row(app_module, take["clip_id"])["status"] in app_module.ACTIVE)
    time.sleep(0.1)
    assert client.post(f"/api/clips/{take['clip_id']}/cancel").json()["stopping"] == [take["clip_id"]]
    worker.join(5)
    assert not worker.is_alive()
    assert clip_row(app_module, take["clip_id"])["status"] == "cancelled"
    hang.release.set()
    assert hang.finished.wait(5)
    wait_for(lambda: not list(app_module.CLIPS_DIR.glob(f"{take['clip_id']}*")))


def test_the_next_take_in_line_is_made_after_a_stuck_one(app_module, client, fal, hang, restore_take,  # noqa: F811
                                                         tmp_path, monkeypatch):
    stuck = dict(restore_take(tmp_path))
    hang("status")
    ticking = threading.Event()

    def tick():
        while not ticking.wait(0.01):
            fal.now += 100
    threading.Thread(target=tick, daemon=True).start()
    try:
        app_module.run_job(stuck["clip_id"])
    finally:
        ticking.set()
    row = clip_row(app_module, stuck["clip_id"])
    assert row["status"] == "failed" and row["error"].startswith("fal.ai took too long")
    hang.release.set()

    def local(image_path, prompt, out_path, backend="local", **_):
        Path(out_path).write_bytes(b"made here")
    monkeypatch.setattr(video, "generate", local)
    nxt = client.post(f"/api/photos/{stuck['photo_id']}/animate", json={"engine": "sketch"}).json()["clip_id"]
    app_module.run_job(nxt)
    assert clip_row(app_module, nxt)["status"] == "done"
    for f in app_module.CLIPS_DIR.glob(f"{nxt}*"):
        f.unlink()
    with app_module.db() as conn:
        conn.execute("DELETE FROM clips WHERE id=?", (nxt,))


def test_an_error_from_a_call_is_raised_as_it_was(fal, phone_photo, tmp_path, monkeypatch):  # noqa: F811
    import sys

    def broken(path):
        raise ConnectionError("no route to host")
    monkeypatch.setattr(sys.modules["fal_client"], "upload_file", broken)
    with pytest.raises(ConnectionError, match="no route"):
        run_fal(phone_photo, tmp_path / "take.mp4")
    assert fal.submitted == []
