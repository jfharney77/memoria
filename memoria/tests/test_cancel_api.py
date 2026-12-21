"""Stopping a take through the API and the worker (spec 2026-12-21_0010_cancel-a-take)."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


def _fake(app_module, photo, steps, on_step=None):
    """A generator that reports `steps` progress points, calling on_step(i) after each."""
    calls = []

    def fake_generate(image_path, prompt, out_path, backend="local", *, settings=None,
                      on_stage=None, report=None, **_):
        calls.append(out_path)
        open(out_path, "wb").write(b"partial mp4")
        on_stage("loading_model", None)
        for i in range(steps):
            on_stage("generating", (i + 1) / steps)
            if on_step:
                on_step(i)
        on_stage("encoding", None)
        return out_path

    return fake_generate, calls


def _status(client, cid):
    return client.get(f"/api/jobs/{cid}").json()


def test_queued_take_is_cancelled_and_never_generated(app_module, client, upload, monkeypatch):
    from backend.generation import video

    photo = upload()
    gen, calls = _fake(app_module, photo, 3)
    monkeypatch.setattr(video, "generate", gen)
    batch = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch"}).json()
    r = client.post(f"/api/clips/{batch['clip_id']}/cancel")
    assert r.status_code == 200 and r.json()["status"] == "cancelled"
    assert r.json()["stopping"] is False and r.json()["error"] is None
    app_module.run_job(batch["clip_id"])  # the worker takes it off the queue: skipped
    assert calls == []
    assert _status(client, batch["clip_id"])["status"] == "cancelled"
    listed = next(p for p in client.get("/api/photos").json() if p["id"] == photo["id"])
    assert listed["developing"] is False


def test_running_take_stops_at_next_step_and_leaves_no_file(app_module, client, upload,
                                                            monkeypatch):
    from backend.generation import video

    photo = upload()
    holder = {}

    def stop_after_first(i):
        if i == 0:
            r = client.post(f"/api/clips/{holder['cid']}/cancel")
            assert r.status_code == 200
            assert r.json()["status"] == "generating" and r.json()["stopping"] is True

    gen, calls = _fake(app_module, photo, 5, stop_after_first)
    monkeypatch.setattr(video, "generate", gen)
    batch = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch"}).json()
    holder["cid"] = batch["clip_id"]
    app_module.run_job(batch["clip_id"])
    job = _status(client, batch["clip_id"])
    assert job["status"] == "cancelled" and job["error"] is None and job["url"] is None
    assert job["stopping"] is False
    assert not (app_module.CLIPS_DIR / f"{batch['clip_id']}.mp4").exists()
    with app_module.db() as conn:
        row = conn.execute("SELECT progress, finished_at FROM clips WHERE id=?",
                           (batch["clip_id"],)).fetchone()
    assert row["finished_at"] is not None
    # a stopped take can be discarded like any other
    assert client.delete(f"/api/clips/{batch['clip_id']}").status_code == 200


def test_stop_requested_during_last_stage_never_ends_as_done(app_module, client, upload,
                                                             monkeypatch):
    from backend.generation import video

    photo = upload()
    holder = {}

    def fake_generate(image_path, prompt, out_path, backend="local", *, on_stage=None, **_):
        on_stage("generating", 1.0)
        open(out_path, "wb").write(b"whole mp4")
        client.post(f"/api/clips/{holder['cid']}/cancel")  # after the last report
        return out_path

    monkeypatch.setattr(video, "generate", fake_generate)
    batch = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch"}).json()
    holder["cid"] = batch["clip_id"]
    app_module.run_job(batch["clip_id"])
    assert _status(client, batch["clip_id"])["status"] == "cancelled"
    assert not (app_module.CLIPS_DIR / f"{batch['clip_id']}.mp4").exists()


def test_batch_cancel_stops_the_running_take_and_its_queued_siblings(app_module, client,
                                                                    upload, monkeypatch):
    from backend.generation import video

    photo = upload()
    holder = {}

    def stop_batch(i):
        if i == 0:
            r = client.post(f"/api/batches/{holder['bid']}/cancel")
            assert r.status_code == 200 and r.json() == {"cancelled": 2, "stopping": 1}

    gen, calls = _fake(app_module, photo, 3, stop_batch)
    monkeypatch.setattr(video, "generate", gen)
    batch = client.post(f"/api/photos/{photo['id']}/animate",
                        json={"engine": "sketch", "takes": 3}).json()
    holder["bid"] = batch["batch_id"]
    for cid in batch["clip_ids"]:
        app_module.run_job(cid)
    assert len(calls) == 1  # only the first take ever started
    b = client.get(f"/api/batches/{batch['batch_id']}").json()
    assert [t["status"] for t in b["takes"]] == ["cancelled"] * 3
    assert b["eta_seconds"] is None
    assert client.post(f"/api/batches/{batch['batch_id']}/cancel").status_code == 409


def test_done_take_cannot_be_stopped(app_module, client, upload, monkeypatch):
    from backend.generation import video

    photo = upload()
    gen, _ = _fake(app_module, photo, 2)
    monkeypatch.setattr(video, "generate", gen)
    batch = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch"}).json()
    app_module.run_job(batch["clip_id"])
    assert _status(client, batch["clip_id"])["status"] == "done"
    r = client.post(f"/api/clips/{batch['clip_id']}/cancel")
    assert r.status_code == 409 and "already developed" in r.json()["detail"]
    assert client.post("/api/clips/nope/cancel").status_code == 404
    assert client.post("/api/batches/nope/cancel").status_code == 404


def test_a_wrapped_stop_still_ends_as_cancelled(app_module, client, upload, monkeypatch):
    """A backend that catches our stop and raises its own error still ends as cancelled."""
    from backend.generation import video

    photo = upload()
    holder = {}

    def wrapping_generate(image_path, prompt, out_path, backend="local", *, on_stage=None, **_):
        client.post(f"/api/clips/{holder['cid']}/cancel")
        try:
            on_stage("generating", 0.1)
        except Exception as exc:
            raise RuntimeError("pipeline aborted") from exc

    monkeypatch.setattr(video, "generate", wrapping_generate)
    batch = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch"}).json()
    holder["cid"] = batch["clip_id"]
    app_module.run_job(batch["clip_id"])
    job = _status(client, batch["clip_id"])
    assert job["status"] == "cancelled" and job["error"] is None
