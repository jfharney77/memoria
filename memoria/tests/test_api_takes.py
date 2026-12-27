"""API tests for takes: queueing a batch, polling it, the job runner, keeping and
discarding takes.

Generation is faked: tests replace backend.generation.video.generate and call
app.run_job() themselves (there is no worker thread under MEMORIA_NO_WORKER=1).
The app and database are shared by the whole session, so assertions are scoped
to the photos and clips each test creates.
"""
import io
import json
import os
import time
import uuid
from pathlib import Path

import pytest


# ----------------------------------------------------------------- helpers

def unique_jpeg(size=(64, 48)) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3)).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _finished_takes_look_like_real_ones(app_module):
    """Faked takes finish in milliseconds, and the app's ETAs are the mean of recent
    take times. Give the takes made here a real-looking duration afterwards so tests
    that run later still see ETAs in whole seconds."""
    start = time.time()
    yield
    with app_module.db() as conn:
        conn.execute("UPDATE clips SET started_at = finished_at - 240 WHERE status='done'"
                     " AND created_at >= ? AND finished_at - started_at < 1", (start,))


@pytest.fixture()
def photo(client) -> dict:
    r = client.post("/api/photos", files={"file": ("p.jpg", unique_jpeg(), "image/jpeg")})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture()
def new_photo(client):
    def _new(size=(64, 48)):
        r = client.post("/api/photos", files={"file": ("p.jpg", unique_jpeg(size), "image/jpeg")})
        assert r.status_code == 200, r.text
        return r.json()
    return _new


def animate(client, photo_id, **body) -> dict:
    body.setdefault("engine", "sketch")
    r = client.post(f"/api/photos/{photo_id}/animate", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def clip_row(app_module, clip_id):
    with app_module.db() as conn:
        return conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()


def batch_rows(app_module, batch_id):
    with app_module.db() as conn:
        return conn.execute("SELECT * FROM clips WHERE batch_id=? ORDER BY created_at",
                            (batch_id,)).fetchall()


def set_status(app_module, clip_id, status):
    with app_module.db() as conn:
        conn.execute("UPDATE clips SET status=? WHERE id=?", (status, clip_id))


def listed(client, photo_id):
    return next((p for p in client.get("/api/photos").json() if p["id"] == photo_id), None)


def clip_file(app_module, clip_id) -> Path:
    return app_module.CLIPS_DIR / f"{clip_id}.mp4"


class Generator:
    """Stands in for video.generate: records each call and writes a small file."""

    def __init__(self):
        self.calls = []
        self.fail_with = None   # raise this instead of writing a file
        self.report = {}        # merged into the job's report
        self.during = None      # called mid-generation with the call's kwargs

    def __call__(self, image_path, prompt, out_path, backend="local", *, on_stage=None,
                 report=None, **kwargs):
        call = dict(image_path=image_path, prompt=prompt, out_path=out_path, backend=backend, **kwargs)
        self.calls.append(call)
        if report is not None:
            report.update(self.report)
        if self.during:
            self.during(dict(call, on_stage=on_stage))
        if self.fail_with is not None:
            raise self.fail_with
        # out_path is <clip id>.part.mp4; the bytes name the take so tests can tell clips apart
        Path(out_path).write_bytes(b"fake mp4 " + Path(out_path).name.split(".")[0].encode())
        return out_path


@pytest.fixture()
def generator(monkeypatch):
    from backend.generation import video
    gen = Generator()
    monkeypatch.setattr(video, "generate", gen)
    return gen


@pytest.fixture()
def legacy_photo(app_module):
    """A photo row from before content addressing whose file is not on disk."""
    pid = "lg" + uuid.uuid4().hex[:10]
    with app_module.db() as conn:
        conn.execute("INSERT INTO photos (id, filename, caption, created_at) VALUES (?,?,?,?)",
                     (pid, f"{pid}.jpg", "lost file", time.time()))
    yield pid
    with app_module.db() as conn:
        conn.execute("DELETE FROM clips WHERE photo_id=?", (pid,))
        conn.execute("DELETE FROM photos WHERE id=?", (pid,))


# --------------------------------------- POST /api/photos/{id}/animate

def test_animate_unknown_photo_is_404(app_module, client):
    queued = list(app_module.job_queue.queue)
    r = client.post("/api/photos/nosuchphoto/animate", json={"engine": "sketch"})
    assert r.status_code == 404 and r.json()["detail"] == "photo not found"
    assert list(app_module.job_queue.queue) == queued


def test_animate_set_aside_photo_is_404_until_restored(app_module, client, photo):
    client.delete(f"/api/photos/{photo['id']}")
    r = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch"})
    assert r.status_code == 404 and r.json()["detail"] == "photo not found"
    with app_module.db() as conn:
        assert not conn.execute("SELECT 1 FROM clips WHERE photo_id=?", (photo["id"],)).fetchone()
    client.post(f"/api/photos/{photo['id']}/restore")
    assert client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch"}).status_code == 200


def test_animate_needs_a_json_body(client, photo):
    assert client.post(f"/api/photos/{photo['id']}/animate").status_code == 422
    assert client.post(f"/api/photos/{photo['id']}/animate", json={}).status_code == 200


@pytest.mark.parametrize("body", [
    {"takes": "lots"}, {"seconds": "five"}, {"directions": "wave"}, {"directions": [{"name": 3}]},
])
def test_animate_wrongly_typed_fields_are_422(app_module, client, photo, body):
    assert client.post(f"/api/photos/{photo['id']}/animate", json=body).status_code == 422
    with app_module.db() as conn:
        assert not conn.execute("SELECT 1 FROM clips WHERE photo_id=?", (photo["id"],)).fetchone()


def test_animate_response_shape(client, photo):
    body = animate(client, photo["id"], takes=2)
    assert set(body) == {"batch_id", "clip_ids", "clip_id", "status"}
    assert body["status"] == "queued"
    assert len(body["clip_ids"]) == 2 and body["clip_id"] == body["clip_ids"][0]
    assert len(set(body["clip_ids"])) == 2 and body["batch_id"] not in body["clip_ids"]


@pytest.mark.parametrize("asked,made", [(-5, 1), (0, 1), (1, 1), (2, 2), (3, 3), (4, 3), (99, 3)])
def test_takes_are_clamped_to_one_through_three(app_module, client, photo, asked, made):
    body = animate(client, photo["id"], takes=asked)
    assert len(body["clip_ids"]) == made
    assert len(batch_rows(app_module, body["batch_id"])) == made


def test_takes_default_to_one(app_module, client, photo):
    body = animate(client, photo["id"])
    assert len(body["clip_ids"]) == 1


@pytest.mark.parametrize("body,backend", [
    ({"engine": "sketch"}, "local"),
    ({"engine": "restore"}, "fal"),
    ({"backend": "local"}, "local"),
    ({"backend": "fal"}, "fal"),
    ({"engine": "sketch", "backend": "fal"}, "fal"),   # an explicit backend wins
    ({"engine": "restore", "backend": "local"}, "local"),
])
def test_engine_maps_to_backend(app_module, client, photo, body, backend):
    from backend.generation import video
    batch = client.post(f"/api/photos/{photo['id']}/animate", json=body).json()
    row = clip_row(app_module, batch["clip_id"])
    assert row["backend"] == backend
    settings = json.loads(row["settings"])
    assert settings["backend"] == backend
    assert settings == video.resolve_settings((64, 48), backend)


@pytest.mark.parametrize("body", [{}, {"engine": ""}, {"engine": None}, {"backend": ""},
                                  {"backend": None}])
def test_without_an_engine_the_configured_default_is_used(app_module, client, photo,
                                                          generator, monkeypatch, body):
    monkeypatch.setenv("VIDEO_BACKEND", "fal")
    batch = client.post(f"/api/photos/{photo['id']}/animate", json=body).json()
    row = clip_row(app_module, batch["clip_id"])
    assert row["backend"] == "fal"  # resolved when queued and stored, never NULL
    assert json.loads(row["settings"])["backend"] == "fal"
    # a later change of the default does not move a take that is already queued
    monkeypatch.setenv("VIDEO_BACKEND", "local")
    app_module.run_job(batch["clip_id"])
    assert generator.calls[0]["backend"] == "fal"


@pytest.mark.parametrize("body,detail", [
    ({"engine": "bogus"}, "Choose Sketch or Restore to imagine this memory."),
    ({"engine": "bogus", "backend": "local"}, "Choose Sketch or Restore to imagine this memory."),
    ({"backend": "bogus"}, "Reverie can make takes with 'local' or 'fal' only."),
    ({"backend": "bogus", "engine": "sketch"}, "Reverie can make takes with 'local' or 'fal' only."),
])
def test_unknown_engine_or_backend_is_refused_and_queues_nothing(app_module, client, photo, body, detail):
    r = client.post(f"/api/photos/{photo['id']}/animate", json=body)
    assert r.status_code == 400 and r.json()["detail"] == detail
    with app_module.db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM clips WHERE photo_id=?",
                            (photo["id"],)).fetchone()[0] == 0


def test_unknown_default_backend_in_the_environment_is_refused(client, photo, monkeypatch):
    monkeypatch.setenv("VIDEO_BACKEND", "bogus")
    r = client.post(f"/api/photos/{photo['id']}/animate", json={})
    assert r.status_code == 400
    assert r.json()["detail"] == "Reverie can make takes with 'local' or 'fal' only."


def test_run_job_trusts_the_settings_backend_over_the_row(app_module, client, photo, generator):
    batch = animate(client, photo["id"], engine="restore")
    with app_module.db() as conn:
        conn.execute("UPDATE clips SET backend='local' WHERE id=?", (batch["clip_id"],))
    app_module.run_job(batch["clip_id"])
    assert generator.calls[0]["backend"] == "fal"  # the settings were made for fal


def test_restore_settings_are_cloud_settings(app_module, client, photo):
    batch = animate(client, photo["id"], engine="restore", size="small", seconds=3)
    settings = json.loads(clip_row(app_module, batch["clip_id"])["settings"])
    # cloud clips are always 5 s at the model's own size
    assert set(settings) == {"backend", "model", "seconds"}
    assert settings["seconds"] == 5
    assert settings["model"] == os.getenv("FAL_MODEL", "fal-ai/wan/v2.2-a14b/image-to-video")


def test_each_take_is_a_row_with_the_shared_recipe_and_its_own_seed(app_module, client, photo):
    from backend.generation import prompts, video
    directions = [{"name": "Gran", "action": "waves", "line": "hello"},
                  {"name": "", "action": "", "line": ""}]
    queue_before = list(app_module.job_queue.queue)
    before = time.time()
    batch = animate(client, photo["id"], takes=3, scene="the cake arrives", directions=directions,
                    occasion="Birthday", era="90s camcorder")
    rows = batch_rows(app_module, batch["batch_id"])
    assert [r["id"] for r in rows] == batch["clip_ids"]
    expected = prompts.recipe("the cake arrives", directions, "Birthday", "90s camcorder")
    assert expected["compiled_prompt"]  # the compiler produced something to compare against

    for r in rows:
        assert r["photo_id"] == photo["id"] and r["batch_id"] == batch["batch_id"]
        assert r["status"] == "queued" and r["backend"] == "local"
        assert r["prompt"] == expected["compiled_prompt"]
        # the model gets the direction as sentences, what stays put, then the era's look
        assert r["final_prompt"] == expected["prompt"] == (
            'Gran waves. Gran says "hello". The cake arrives. Candles flicker and are blown out. '
            f"{video.STAY_PUT} 1990s camcorder footage, tape softness. {video.CLOSING}")
        assert r["final_prompt"] == video.build_prompt(
            prompts.compile("the cake arrives", directions, "Birthday"), prompts.ERAS["90s camcorder"])
        assert r["negative_prompt"] == video.DEFAULT_NEGATIVE_PROMPT
        assert (r["era"], r["occasion"], r["scene"]) == ("90s camcorder", "Birthday", "the cake arrives")
        assert json.loads(r["directions"]) == directions
        assert json.loads(r["settings"]) == video.resolve_settings((64, 48), "local")
        assert before <= r["created_at"] <= time.time()
        assert not r["kept"] and r["filename"] is None and r["error"] is None
        assert r["progress"] is None and r["started_at"] is None and r["finished_at"] is None
        assert r["source_clip_id"] is None
        assert isinstance(r["seed"], int) and 0 <= r["seed"] <= 0x7FFFFFFF
    assert len({r["seed"] for r in rows}) == 3
    assert len({r["settings"] for r in rows}) == 1
    # each take was handed to the worker, in order
    assert list(app_module.job_queue.queue)[len(queue_before):] == batch["clip_ids"]


def test_two_batches_for_one_photo_are_separate(app_module, client, photo):
    a = animate(client, photo["id"], takes=2)
    b = animate(client, photo["id"], takes=2)
    assert a["batch_id"] != b["batch_id"]
    assert not set(a["clip_ids"]) & set(b["clip_ids"])
    assert [r["id"] for r in batch_rows(app_module, a["batch_id"])] == a["clip_ids"]
    assert [r["id"] for r in batch_rows(app_module, b["batch_id"])] == b["clip_ids"]


def test_default_local_settings(app_module, client, photo):
    batch = animate(client, photo["id"])
    s = json.loads(clip_row(app_module, batch["clip_id"])["settings"])
    assert set(s) == {"backend", "model", "size", "seconds", "width", "height", "num_frames",
                      "num_inference_steps", "fps"}
    assert (s["size"], s["seconds"], s["width"], s["height"], s["fps"]) == ("standard", 5, 704, 480, 24)


def test_small_three_second_settings(app_module, client, photo):
    batch = animate(client, photo["id"], size="small", seconds=3)
    s = json.loads(clip_row(app_module, batch["clip_id"])["settings"])
    assert (s["size"], s["seconds"], s["width"], s["height"], s["num_frames"]) == ("small", 3, 512, 352, 73)


@pytest.mark.parametrize("size", [(48, 64), (64, 64)])
def test_portrait_and_square_photos_get_portrait_settings(app_module, client, new_photo, size):
    p = new_photo(size=size)
    batch = animate(client, p["id"])
    s = json.loads(clip_row(app_module, batch["clip_id"])["settings"])
    assert (s["width"], s["height"]) == (480, 704)


@pytest.mark.parametrize("body", [
    {"size": "huge"}, {"size": ""}, {"size": "STANDARD"},
    {"seconds": 4}, {"seconds": 0}, {"seconds": 10}, {"seconds": -3},
    {"size": "enormous", "seconds": 60},
])
def test_invalid_size_or_seconds_fall_back_to_defaults(app_module, client, photo, body):
    from backend.generation import video
    r = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch", **body})
    assert r.status_code == 200, r.text
    s = json.loads(clip_row(app_module, r.json()["clip_id"])["settings"])
    assert s == video.resolve_settings((64, 48), "local", size="standard", seconds=5)
    assert (s["size"], s["seconds"], s["width"], s["height"]) == ("standard", 5, 704, 480)


def test_one_invalid_setting_does_not_reset_the_other(app_module, client, photo):
    a = animate(client, photo["id"], size="huge", seconds=3)
    s = json.loads(clip_row(app_module, a["clip_id"])["settings"])
    assert (s["size"], s["seconds"], s["num_frames"]) == ("standard", 3, 73)
    b = animate(client, photo["id"], size="small", seconds=9)
    s = json.loads(clip_row(app_module, b["clip_id"])["settings"])
    assert (s["size"], s["seconds"], s["width"]) == ("small", 5, 512)


def test_legacy_free_form_prompt(app_module, client, photo, generator):
    from backend.generation import video
    batch = animate(client, photo["id"], prompt="the dog runs to the door")
    r = clip_row(app_module, batch["clip_id"])
    assert r["prompt"] == "the dog runs to the door"
    assert r["final_prompt"] == f"The dog runs to the door. {video.DEFAULT_MOTION_PROMPT}"
    assert r["negative_prompt"] == video.DEFAULT_NEGATIVE_PROMPT
    assert r["scene"] == "" and json.loads(r["directions"]) == []
    assert r["era"] is None and r["occasion"] is None
    app_module.run_job(batch["clip_id"])
    assert generator.calls[0]["prompt"] == r["final_prompt"] and generator.calls[0]["exact"] is True


def test_legacy_prompt_is_only_a_fallback(app_module, client, photo):
    from backend.generation import prompts
    by_scene = animate(client, photo["id"], prompt="ignored", scene="snow starts to fall")
    assert clip_row(app_module, by_scene["clip_id"])["prompt"] == "snow starts to fall"
    by_occasion = animate(client, photo["id"], prompt="ignored", occasion="Ballgame")
    assert clip_row(app_module, by_occasion["clip_id"])["prompt"] == prompts.OCCASIONS["Ballgame"]["motion"]
    by_direction = animate(client, photo["id"], prompt="ignored",
                           directions=[{"name": "Dad", "action": "laughs"}])
    assert clip_row(app_module, by_direction["clip_id"])["prompt"] == "Dad laughs"
    # an occasion or era the compiler doesn't know adds nothing, so the fallback is used
    unknown = animate(client, photo["id"], prompt="used after all", occasion="Tuesday", era="Tintype")
    r = clip_row(app_module, unknown["clip_id"])
    assert r["prompt"] == "used after all" and (r["occasion"], r["era"]) == ("Tuesday", "Tintype")


def test_animate_with_nothing_to_say_uses_the_default_motion(app_module, client, photo):
    from backend.generation import video
    batch = animate(client, photo["id"])
    r = clip_row(app_module, batch["clip_id"])
    assert r["prompt"] == "" and r["final_prompt"] == video.BARE_MOTION_PROMPT


def test_animate_does_not_touch_the_original(app_module, client, photo, generator):
    from backend.originals import sha256_file
    with app_module.db() as conn:
        rel = conn.execute("SELECT original FROM photos WHERE id=?", (photo["id"],)).fetchone()[0]
    path = app_module.originals.path(rel)
    before = (sha256_file(path), path.stat().st_mtime_ns, path.stat().st_mode)
    batch = animate(client, photo["id"], takes=2)
    for cid in batch["clip_ids"]:
        app_module.run_job(cid)
    assert (sha256_file(path), path.stat().st_mtime_ns, path.stat().st_mode) == before


# ------------------------------------------------ GET /api/batches/{id}

def test_unknown_batch_is_404(client):
    r = client.get("/api/batches/nosuchbatch")
    assert r.status_code == 404 and r.json()["detail"] == "batch not found"


def test_batch_lists_takes_in_creation_order(client, photo):
    batch = animate(client, photo["id"], takes=3)
    other = animate(client, photo["id"], takes=2)
    body = client.get(f"/api/batches/{batch['batch_id']}").json()
    assert set(body) == {"batch_id", "takes", "eta_seconds", "eta_basis", "eta_load_seconds"}
    assert body["batch_id"] == batch["batch_id"]
    assert [t["id"] for t in body["takes"]] == batch["clip_ids"]
    assert all(t["batch_id"] == batch["batch_id"] for t in body["takes"])
    assert not {t["id"] for t in body["takes"]} & set(other["clip_ids"])
    for t in body["takes"]:
        assert set(t) == {"id", "status", "progress", "eta_seconds", "eta_basis", "eta_load_seconds",
                         "stalled", "error", "settings",
                          "url", "prompt", "era", "occasion", "batch_id", "kept", "subtitles", "recipe"}
        assert t["status"] == "queued" and t["url"] is None and t["kept"] is False
        assert t["stalled"] is False


def test_takes_queued_at_the_same_instant_keep_their_queue_order(app_module, client, photo):
    batch = animate(client, photo["id"], takes=3)
    with app_module.db() as conn:  # a coarse clock: all three rows carry one timestamp
        conn.execute("UPDATE clips SET created_at=? WHERE batch_id=?", (time.time(), batch["batch_id"]))
    body = client.get(f"/api/batches/{batch['batch_id']}").json()
    assert [t["id"] for t in body["takes"]] == batch["clip_ids"]


def test_batch_eta_counts_one_take_time_per_queued_take(app_module, client, photo, generator, monkeypatch):
    monkeypatch.setattr(app_module, "_take_estimate", lambda conn, backend, settings=None: (100.0, "observed"))
    batch = animate(client, photo["id"], takes=3)
    body = client.get(f"/api/batches/{batch['batch_id']}").json()
    etas = [t["eta_seconds"] for t in body["takes"]]
    assert all(e is not None for e in etas)
    # takes run one at a time: each waits one take longer than the one before it
    assert etas[0] >= 100 and etas[1] - etas[0] == 100 and etas[2] - etas[1] == 100
    assert body["eta_seconds"] == etas[2]

    app_module.run_job(batch["clip_ids"][0])
    body = client.get(f"/api/batches/{batch['batch_id']}").json()
    assert [t["status"] for t in body["takes"]] == ["done", "queued", "queued"]
    assert [t["eta_seconds"] for t in body["takes"]] == [None, etas[0], etas[1]]
    assert body["eta_seconds"] == etas[1]


def test_batch_eta_is_none_once_every_take_has_ended(app_module, client, photo, generator):
    batch = animate(client, photo["id"], takes=3)
    url = f"/api/batches/{batch['batch_id']}"
    assert client.get(url).json()["eta_seconds"] is not None

    app_module.run_job(batch["clip_ids"][0])
    generator.fail_with = ValueError("shape mismatch in attention")
    app_module.run_job(batch["clip_ids"][1])
    body = client.get(url).json()
    assert [t["status"] for t in body["takes"]] == ["done", "failed", "queued"]
    assert [t["eta_seconds"] is None for t in body["takes"]] == [True, True, False]
    assert body["eta_seconds"] == body["takes"][2]["eta_seconds"]

    generator.fail_with = None
    app_module.run_job(batch["clip_ids"][2])
    body = client.get(url).json()
    assert [t["status"] for t in body["takes"]] == ["done", "failed", "done"]
    assert body["eta_seconds"] is None
    assert all(t["eta_seconds"] is None for t in body["takes"])


def test_batch_shows_a_done_and_failed_mix(app_module, client, photo, generator):
    from backend.generation import errors
    batch = animate(client, photo["id"], takes=3)
    ids = batch["clip_ids"]
    app_module.run_job(ids[0])
    generator.fail_with = ValueError("shape mismatch in attention")
    app_module.run_job(ids[1])
    done, failed, queued = client.get(f"/api/batches/{batch['batch_id']}").json()["takes"]

    assert done["status"] == "done" and done["progress"] == 1 and done["error"] is None
    assert done["url"] == f"/media/clips/{ids[0]}.mp4"
    assert client.get(done["url"]).content == b"fake mp4 " + ids[0].encode()

    assert failed["status"] == "failed" and failed["url"] is None
    assert failed["error"] == errors.GENERIC
    assert "ValueError" not in failed["error"] and "shape mismatch" not in failed["error"]

    assert queued["status"] == "queued" and queued["url"] is None and queued["error"] is None
    assert queued["progress"] is None


def test_batch_while_a_take_is_being_made(app_module, client, photo, generator, monkeypatch):
    monkeypatch.setattr(app_module, "_take_estimate", lambda conn, backend, settings=None: (100.0, "observed"))
    batch = animate(client, photo["id"], takes=2)
    seen = []

    def during(call):
        call["on_stage"]("generating", 0.5)
        seen.append(client.get(f"/api/batches/{batch['batch_id']}").json())

    generator.during = during
    app_module.run_job(batch["clip_ids"][0])
    active, waiting = seen[0]["takes"]
    assert active["status"] == "generating" and active["progress"] == 0.5 and active["url"] is None
    assert waiting["status"] == "queued"
    assert active["eta_seconds"] >= 5  # never promises less than a few seconds
    assert waiting["eta_seconds"] == active["eta_seconds"] + 100
    assert seen[0]["eta_seconds"] == waiting["eta_seconds"]


def test_batch_disappears_when_its_last_take_is_discarded(client, photo):
    batch = animate(client, photo["id"], takes=2)
    client.delete(f"/api/clips/{batch['clip_ids'][0]}")
    body = client.get(f"/api/batches/{batch['batch_id']}").json()
    assert [t["id"] for t in body["takes"]] == [batch["clip_ids"][1]]
    client.delete(f"/api/clips/{batch['clip_ids'][1]}")
    assert client.get(f"/api/batches/{batch['batch_id']}").status_code == 404


# -------------------------------- GET /api/jobs/{id}, GET /api/clips/{id}

def test_unknown_job_is_404(client):
    r = client.get("/api/jobs/nosuchclip")
    assert r.status_code == 404 and r.json()["detail"] == "job not found"


def test_unknown_clip_is_404(client):
    r = client.get("/api/clips/nosuchclip")
    assert r.status_code == 404 and r.json()["detail"] == "clip not found"


def test_job_shape_and_url_only_once_done(app_module, client, photo, generator):
    batch = animate(client, photo["id"])
    cid = batch["clip_id"]
    job = client.get(f"/api/jobs/{cid}").json()
    assert set(job) == {"id", "status", "progress", "eta_seconds", "eta_basis", "eta_load_seconds",
                        "stalled", "error", "url"}
    assert job["stalled"] is False
    assert job["id"] == cid and job["status"] == "queued"
    assert job["progress"] is None and job["error"] is None and job["url"] is None
    assert job["eta_seconds"] is not None

    during = []
    generator.during = lambda call: during.append(client.get(f"/api/jobs/{cid}").json())
    app_module.run_job(cid)
    assert during[0]["status"] == "generating" and during[0]["url"] is None
    assert during[0]["eta_seconds"] is not None

    job = client.get(f"/api/jobs/{cid}").json()
    assert job == {"id": cid, "status": "done", "progress": 1, "eta_seconds": None, "eta_basis": None,
                   "eta_load_seconds": None, "stalled": False,
                   "error": None, "url": f"/media/clips/{cid}.mp4"}
    assert client.get(job["url"]).status_code == 200


def test_failed_job_has_a_plain_error_and_no_url(app_module, client, photo, generator):
    from backend.generation import errors
    generator.fail_with = OSError(28, "No space left on device")
    batch = animate(client, photo["id"])
    app_module.run_job(batch["clip_id"])
    job = client.get(f"/api/jobs/{batch['clip_id']}").json()
    assert job["status"] == "failed" and job["url"] is None and job["eta_seconds"] is None
    assert job["error"] == errors.friendly(OSError(28, "No space left on device"))
    assert "disk is full" in job["error"]


def test_clip_detail_shape_and_url_only_once_done(app_module, client, photo, generator):
    batch = animate(client, photo["id"], scene="a slow wave", occasion="Birthday",
                    era="Faded 80s print", size="small", seconds=3)
    cid = batch["clip_id"]
    row = clip_row(app_module, cid)
    clip = client.get(f"/api/clips/{cid}").json()
    assert set(clip) == {"id", "status", "progress", "eta_seconds", "eta_basis", "eta_load_seconds",
                         "stalled", "error", "settings",
                         "url", "prompt", "era", "occasion", "batch_id", "kept", "subtitles", "recipe"}
    assert clip["id"] == cid and clip["status"] == "queued" and clip["url"] is None
    assert clip["eta_seconds"] is not None and clip["kept"] is False
    assert clip["prompt"] == row["prompt"]
    assert (clip["era"], clip["occasion"], clip["batch_id"]) == ("Faded 80s print", "Birthday",
                                                                 batch["batch_id"])
    assert clip["settings"] == json.loads(row["settings"])
    assert clip["recipe"]["seed"] == row["seed"] and clip["recipe"]["prompt"] == row["final_prompt"]

    app_module.run_job(cid)
    clip = client.get(f"/api/clips/{cid}").json()
    assert clip["status"] == "done" and clip["progress"] == 1 and clip["eta_seconds"] is None
    assert clip["url"] == f"/media/clips/{cid}.mp4"
    # the job view and the clip view agree
    job = client.get(f"/api/jobs/{cid}").json()
    assert {k: clip[k] for k in job} == job


# ----------------------------------------------------------------- run_job

def test_run_job_walks_to_done(app_module, client, photo, generator):
    batch = animate(client, photo["id"], scene="a slow wave")
    cid = batch["clip_id"]
    queued = clip_row(app_module, cid)
    mid, final_name_taken = [], []
    generator.during = lambda call: (mid.append(clip_row(app_module, cid)),
                                     final_name_taken.append(clip_file(app_module, cid).exists()))
    before = time.time()
    app_module.run_job(cid)
    after = time.time()

    # while the generator ran, the take was already marked as being made
    assert mid[0]["status"] == "generating" and before <= mid[0]["started_at"] <= after
    assert mid[0]["finished_at"] is None and mid[0]["filename"] is None
    assert before <= mid[0]["last_progress_at"] <= after
    assert final_name_taken == [False]  # nothing under the final name until it is finished

    row = clip_row(app_module, cid)
    assert row["status"] == "done" and row["progress"] == 1
    assert row["filename"] == f"{cid}.mp4"
    assert row["error"] is None and row["error_detail"] is None
    assert before <= row["started_at"] <= row["finished_at"] <= after
    assert clip_file(app_module, cid).read_bytes() == b"fake mp4 " + cid.encode()
    assert client.get(f"/media/clips/{cid}.mp4").content == b"fake mp4 " + cid.encode()

    # the generator got exactly the stored recipe
    with app_module.db() as conn:
        rel = conn.execute("SELECT original FROM photos WHERE id=?", (photo["id"],)).fetchone()[0]
    assert len(generator.calls) == 1
    call = generator.calls[0]
    assert call["image_path"] == str(app_module.originals.path(rel))
    # written as a part file, which became <id>.mp4 only once the take was finished
    assert call["out_path"] == str(app_module.CLIPS_DIR / f"{cid}.part.mp4")
    assert not (app_module.CLIPS_DIR / f"{cid}.part.mp4").exists()
    assert call["prompt"] == queued["final_prompt"] and call["exact"] is True
    assert call["negative_prompt"] == queued["negative_prompt"]
    assert call["seed"] == queued["seed"] == row["seed"]
    assert call["settings"] == json.loads(queued["settings"])
    assert call["backend"] == "local"


def test_run_job_reports_stages_as_they_happen(app_module, client, photo, generator):
    batch = animate(client, photo["id"])
    cid = batch["clip_id"]
    seen = []

    def during(call):
        for stage, progress in [("loading_model", None), ("generating", 0.25), ("generating", 0.75),
                                ("encoding", None)]:
            call["on_stage"](stage, progress)
            job = client.get(f"/api/jobs/{cid}").json()
            seen.append((job["status"], job["progress"]))

    generator.during = during
    app_module.run_job(cid)
    assert seen == [("loading_model", None), ("generating", 0.25), ("generating", 0.75),
                    ("encoding", None)]


@pytest.mark.parametrize("status", ["loading_model", "generating", "encoding", "done", "failed"])
def test_run_job_skips_a_take_that_is_not_queued(app_module, client, photo, generator, status):
    batch = animate(client, photo["id"])
    set_status(app_module, batch["clip_id"], status)
    try:
        before = dict(clip_row(app_module, batch["clip_id"]))
        app_module.run_job(batch["clip_id"])
        assert generator.calls == []
        assert dict(clip_row(app_module, batch["clip_id"])) == before
        assert not clip_file(app_module, batch["clip_id"]).exists()
    finally:
        set_status(app_module, batch["clip_id"], "failed")


def test_run_job_twice_generates_once(app_module, client, photo, generator):
    batch = animate(client, photo["id"])
    app_module.run_job(batch["clip_id"])
    finished = dict(clip_row(app_module, batch["clip_id"]))
    app_module.run_job(batch["clip_id"])
    assert len(generator.calls) == 1
    assert dict(clip_row(app_module, batch["clip_id"])) == finished


def test_run_job_does_not_retry_a_failed_take(app_module, client, photo, generator):
    generator.fail_with = RuntimeError("boom")
    batch = animate(client, photo["id"])
    app_module.run_job(batch["clip_id"])
    generator.fail_with = None
    app_module.run_job(batch["clip_id"])
    assert len(generator.calls) == 1
    assert clip_row(app_module, batch["clip_id"])["status"] == "failed"


def test_run_job_for_a_take_discarded_while_queued_is_a_no_op(app_module, client, photo, generator):
    batch = animate(client, photo["id"], takes=2)
    gone, stays = batch["clip_ids"]
    assert client.delete(f"/api/clips/{gone}").status_code == 200
    app_module.run_job(gone)
    assert generator.calls == []
    assert clip_row(app_module, gone) is None
    assert not clip_file(app_module, gone).exists()
    # the rest of the batch is unaffected
    app_module.run_job(stays)
    assert clip_row(app_module, stays)["status"] == "done"


def test_run_job_for_an_id_that_never_existed_is_a_no_op(app_module, generator):
    app_module.run_job("nosuchclip")
    assert generator.calls == []
    assert clip_row(app_module, "nosuchclip") is None


def test_run_job_with_the_photo_file_missing_fails_plainly(app_module, client, legacy_photo, generator):
    r = client.post(f"/api/photos/{legacy_photo}/animate", json={"engine": "sketch"})
    assert r.status_code == 200, r.text
    cid = r.json()["clip_id"]
    app_module.run_job(cid)

    assert generator.calls == []  # nothing was sent to the model
    row = clip_row(app_module, cid)
    assert row["status"] == "failed" and row["filename"] is None and row["finished_at"]
    assert row["error"] == ("The photo file for this print is missing, so there's nothing to animate. "
                            "Add the photo to the shoebox again.")
    assert row["error_detail"] == f"FileNotFoundError: photo file missing: {legacy_photo}.jpg"
    job = client.get(f"/api/jobs/{cid}").json()
    assert job["error"] == row["error"] and job["url"] is None
    assert not clip_file(app_module, cid).exists()
    assert listed(client, legacy_photo)["developing"] is False


def test_run_job_failure_keeps_the_raw_error_as_detail_only(app_module, client, photo, generator):
    from backend.generation import errors
    generator.fail_with = ValueError("x" * 5000)
    generator.report = {"peak_vram_gb": 7.25}
    batch = animate(client, photo["id"])
    app_module.run_job(batch["clip_id"])
    row = clip_row(app_module, batch["clip_id"])
    assert row["status"] == "failed" and row["error"] == errors.GENERIC
    assert row["error_detail"].startswith("ValueError: xxx") and len(row["error_detail"]) == 2000
    assert row["started_at"] <= row["finished_at"]
    assert row["peak_vram_gb"] == 7.25  # how far it got before failing is still recorded
    assert row["filename"] is None


def test_run_job_one_failure_does_not_stop_the_next_take(app_module, client, photo, generator):
    batch = animate(client, photo["id"], takes=2)
    generator.fail_with = RuntimeError("CUDA out of memory")
    app_module.run_job(batch["clip_ids"][0])
    generator.fail_with = None
    app_module.run_job(batch["clip_ids"][1])
    assert [clip_row(app_module, c)["status"] for c in batch["clip_ids"]] == ["failed", "done"]


def test_run_job_applies_the_era_after_generating(app_module, client, photo, generator, monkeypatch):
    from backend.generation import style
    batch = animate(client, photo["id"], era="Kodachrome 60s–70s")
    cid = batch["clip_id"]
    styled = []

    def fake_apply(path, era):
        row = clip_row(app_module, cid)
        styled.append((path, era, row["status"], Path(path).exists(), len(generator.calls)))
        return True

    monkeypatch.setattr(style, "apply_era", fake_apply)
    app_module.run_job(cid)
    # called once, on the take's part file in the outputs tree, while the job says "encoding"
    part = app_module.CLIPS_DIR / f"{cid}.part.mp4"
    assert styled == [(str(part), "Kodachrome 60s–70s", "encoding", True, 1)]
    assert not app_module.originals.contains(styled[0][0])
    row = clip_row(app_module, cid)
    assert row["status"] == "done" and row["filename"] == f"{cid}.mp4"
    assert clip_file(app_module, cid).exists() and not part.exists()
    assert "era_applied" not in json.loads(row["settings"])  # only recorded when it did not take
    assert client.get(f"/api/clips/{cid}").json()["recipe"]["era_applied"] is True


@pytest.mark.parametrize("body", [{}, {"era": None}, {"era": ""}])
def test_run_job_without_an_era_skips_styling(app_module, client, photo, generator, monkeypatch, body):
    from backend.generation import style
    styled = []
    monkeypatch.setattr(style, "apply_era", lambda path, era: styled.append(era))
    batch = animate(client, photo["id"], **body)
    app_module.run_job(batch["clip_id"])
    assert styled == []
    assert clip_row(app_module, batch["clip_id"])["status"] == "done"


def test_run_job_keeps_the_take_when_styling_does_not_take(app_module, client, photo, generator,
                                                           monkeypatch):
    from backend.generation import style
    monkeypatch.setattr(style, "apply_era", lambda path, era: False)  # best effort: ffmpeg failed
    batch = animate(client, photo["id"], era="90s camcorder")
    app_module.run_job(batch["clip_id"])
    row = clip_row(app_module, batch["clip_id"])
    assert row["status"] == "done" and clip_file(app_module, batch["clip_id"]).exists()
    # the take's settings say so, so the recipe does not claim a look the clip lacks
    assert json.loads(row["settings"]) == {**generator.calls[0]["settings"], "era_applied": False,
                                           "era_problem": style.era_problem("90s camcorder") or style.ENCODE_FAILED}


def test_run_job_does_not_style_a_failed_take(app_module, client, photo, generator, monkeypatch):
    from backend.generation import style
    styled = []
    monkeypatch.setattr(style, "apply_era", lambda path, era: styled.append(era))
    generator.fail_with = RuntimeError("boom")
    batch = animate(client, photo["id"], era="90s camcorder")
    app_module.run_job(batch["clip_id"])
    assert styled == []


def test_run_job_records_peak_vram_and_keeps_the_queued_seed(app_module, client, photo, generator):
    batch = animate(client, photo["id"])
    cid = batch["clip_id"]
    seed = clip_row(app_module, cid)["seed"]
    generator.report = {"peak_vram_gb": 6.4, "seed": seed + 1}
    app_module.run_job(cid)
    row = clip_row(app_module, cid)
    assert row["peak_vram_gb"] == 6.4
    assert row["seed"] == seed  # the seed chosen when queued is the one of record


def test_run_job_without_a_vram_reading_records_none(app_module, client, photo, generator):
    batch = animate(client, photo["id"], engine="restore")
    app_module.run_job(batch["clip_id"])
    row = clip_row(app_module, batch["clip_id"])
    assert row["status"] == "done" and row["peak_vram_gb"] is None
    assert generator.calls[0]["backend"] == "fal"


def test_run_job_records_the_reported_seed_for_a_take_queued_without_one(app_module, client, photo,
                                                                         generator):
    cid = "lg" + uuid.uuid4().hex[:10]
    with app_module.db() as conn:  # a row from before recipes were stored
        conn.execute("INSERT INTO clips (id, photo_id, prompt, backend, status, created_at)"
                     " VALUES (?,?,?,?, 'queued', ?)", (cid, photo["id"], "a wave", "local", time.time()))
    generator.report = {"seed": 424242, "peak_vram_gb": 5.5}
    app_module.run_job(cid)
    row = clip_row(app_module, cid)
    assert row["status"] == "done" and row["seed"] == 424242 and row["peak_vram_gb"] == 5.5
    call = generator.calls[0]
    # no stored recipe: the generator is asked to build the prompt and pick the seed
    assert call["prompt"] == "a wave" and call["exact"] is False
    assert call["seed"] is None and call["negative_prompt"] is None and call["settings"] is None


def test_discarding_a_failed_take_leaves_no_file_behind(app_module, client, photo, monkeypatch):
    from backend.generation import video

    def write_then_fail(image_path, prompt, out_path, backend="local", **_):
        Path(out_path).write_bytes(b"half an mp4")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(video, "generate", write_then_fail)
    batch = animate(client, photo["id"])
    app_module.run_job(batch["clip_id"])
    row = clip_row(app_module, batch["clip_id"])
    assert row["status"] == "failed" and row["filename"] is None
    assert client.delete(f"/api/clips/{batch['clip_id']}").status_code == 200
    part = app_module.CLIPS_DIR / f"{batch['clip_id']}.part.mp4"
    try:
        assert not clip_file(app_module, batch["clip_id"]).exists() and not part.exists()
    finally:
        clip_file(app_module, batch["clip_id"]).unlink(missing_ok=True)
        part.unlink(missing_ok=True)


@pytest.mark.parametrize("status", ["queued", "failed", "cancelled"])
def test_discarding_a_take_removes_stray_files_even_without_a_filename(app_module, client, photo, status):
    """Files a take left under its id go with it, although the row never named them."""
    batch = animate(client, photo["id"])
    cid = batch["clip_id"]
    set_status(app_module, cid, status)
    part = app_module.CLIPS_DIR / f"{cid}.part.mp4"
    clip_file(app_module, cid).write_bytes(b"left over")
    part.write_bytes(b"left over")
    try:
        assert clip_row(app_module, cid)["filename"] is None
        assert client.delete(f"/api/clips/{cid}").status_code == 200
        assert clip_row(app_module, cid) is None
        assert not clip_file(app_module, cid).exists() and not part.exists()
    finally:
        clip_file(app_module, cid).unlink(missing_ok=True)
        part.unlink(missing_ok=True)


# ------------------------------------------- POST /api/clips/{id}/keep

def test_keep_unknown_clip_is_404(client):
    r = client.post("/api/clips/nosuchclip/keep")
    assert r.status_code == 404 and r.json()["detail"] == "clip not found"


def test_keep_is_refused_for_a_queued_take(app_module, client, photo):
    batch = animate(client, photo["id"])
    r = client.post(f"/api/clips/{batch['clip_id']}/keep")
    assert r.status_code == 400
    assert r.json()["detail"] == "This take isn't finished yet, so it can't be kept."
    assert not clip_row(app_module, batch["clip_id"])["kept"]


@pytest.mark.parametrize("status", ["loading_model", "generating", "encoding"])
def test_keep_is_refused_while_a_take_is_being_made(app_module, client, photo, status):
    batch = animate(client, photo["id"])
    set_status(app_module, batch["clip_id"], status)
    try:
        assert client.post(f"/api/clips/{batch['clip_id']}/keep").status_code == 400
        assert not clip_row(app_module, batch["clip_id"])["kept"]
    finally:
        set_status(app_module, batch["clip_id"], "failed")


def test_keep_is_refused_for_a_failed_take_and_leaves_the_kept_one(app_module, client, photo, generator):
    good = animate(client, photo["id"])
    app_module.run_job(good["clip_id"])
    client.post(f"/api/clips/{good['clip_id']}/keep")
    generator.fail_with = RuntimeError("boom")
    bad = animate(client, photo["id"])
    app_module.run_job(bad["clip_id"])

    assert client.post(f"/api/clips/{bad['clip_id']}/keep").status_code == 400
    assert clip_row(app_module, good["clip_id"])["kept"] == 1
    assert not clip_row(app_module, bad["clip_id"])["kept"]
    assert listed(client, photo["id"])["kept_clip"]["id"] == good["clip_id"]


def test_keep_a_done_take_shows_in_the_album(app_module, client, photo, generator):
    batch = animate(client, photo["id"], takes=2)
    for cid in batch["clip_ids"]:
        app_module.run_job(cid)
    assert listed(client, photo["id"])["kept_clip"] is None

    r = client.post(f"/api/clips/{batch['clip_ids'][1]}/keep")
    assert r.status_code == 200 and r.json() == {"ok": True}
    entry = listed(client, photo["id"])
    assert entry["kept_clip"]["id"] == batch["clip_ids"][1]
    assert entry["kept_clip"]["kept"] is True
    assert entry["kept_clip"]["url"] == f"/media/clips/{batch['clip_ids'][1]}.mp4"
    assert entry["developing"] is False
    takes = client.get(f"/api/batches/{batch['batch_id']}").json()["takes"]
    assert [t["kept"] for t in takes] == [False, True]
    assert client.get(f"/api/clips/{batch['clip_ids'][1]}").json()["kept"] is True


def test_keeping_another_take_unkeeps_the_first(app_module, client, photo, generator):
    first = animate(client, photo["id"], takes=2)
    second = animate(client, photo["id"])
    ids = first["clip_ids"] + second["clip_ids"]
    for cid in ids:
        app_module.run_job(cid)

    for chosen in (ids[0], ids[2], ids[1]):  # across batches, and back again
        assert client.post(f"/api/clips/{chosen}/keep").status_code == 200
        assert [cid for cid in ids if clip_row(app_module, cid)["kept"]] == [chosen]
        assert listed(client, photo["id"])["kept_clip"]["id"] == chosen


def test_keeping_the_kept_take_again_changes_nothing(app_module, client, photo, generator):
    batch = animate(client, photo["id"])
    app_module.run_job(batch["clip_id"])
    for _ in range(2):
        assert client.post(f"/api/clips/{batch['clip_id']}/keep").status_code == 200
    assert clip_row(app_module, batch["clip_id"])["kept"] == 1
    assert listed(client, photo["id"])["kept_clip"]["id"] == batch["clip_id"]


def test_keep_does_not_touch_other_photos(app_module, client, new_photo, generator):
    mine, theirs = new_photo(), new_photo()
    their_batch = animate(client, theirs["id"])
    app_module.run_job(their_batch["clip_id"])
    client.post(f"/api/clips/{their_batch['clip_id']}/keep")

    my_batch = animate(client, mine["id"], takes=2)
    for cid in my_batch["clip_ids"]:
        app_module.run_job(cid)
    client.post(f"/api/clips/{my_batch['clip_ids'][0]}/keep")
    client.post(f"/api/clips/{my_batch['clip_ids'][1]}/keep")

    assert clip_row(app_module, their_batch["clip_id"])["kept"] == 1
    assert listed(client, theirs["id"])["kept_clip"]["id"] == their_batch["clip_id"]
    assert listed(client, mine["id"])["kept_clip"]["id"] == my_batch["clip_ids"][1]


def test_keep_leaves_a_take_still_developing_alone(app_module, client, photo, generator):
    batch = animate(client, photo["id"], takes=2)
    app_module.run_job(batch["clip_ids"][0])
    client.post(f"/api/clips/{batch['clip_ids'][0]}/keep")
    entry = listed(client, photo["id"])
    assert entry["kept_clip"]["id"] == batch["clip_ids"][0]
    assert entry["developing"] is True  # the second take is still queued
    assert clip_row(app_module, batch["clip_ids"][1])["status"] == "queued"


# ----------------------------------------------- DELETE /api/clips/{id}

def test_delete_unknown_clip_is_404(client):
    r = client.delete("/api/clips/nosuchclip")
    assert r.status_code == 404 and r.json()["detail"] == "clip not found"


def test_delete_a_done_take_removes_row_and_file(app_module, client, photo, generator):
    batch = animate(client, photo["id"], takes=2)
    for cid in batch["clip_ids"]:
        app_module.run_job(cid)
    gone, stays = batch["clip_ids"]
    assert clip_file(app_module, gone).exists()

    r = client.delete(f"/api/clips/{gone}")
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert clip_row(app_module, gone) is None
    assert not clip_file(app_module, gone).exists()
    assert client.get(f"/api/clips/{gone}").status_code == 404
    assert client.get(f"/api/jobs/{gone}").status_code == 404
    assert client.get(f"/media/clips/{gone}.mp4").status_code == 404
    # its sibling is untouched
    assert clip_row(app_module, stays)["status"] == "done" and clip_file(app_module, stays).exists()
    assert client.delete(f"/api/clips/{gone}").status_code == 404  # already gone


def test_delete_a_take_never_touches_the_photo(app_module, client, photo, generator):
    batch = animate(client, photo["id"])
    app_module.run_job(batch["clip_id"])
    client.delete(f"/api/clips/{batch['clip_id']}")
    entry = listed(client, photo["id"])
    assert entry is not None and entry["clip"] is None
    r = client.get(entry["url"])
    assert r.status_code == 200 and len(r.content) > 0


@pytest.mark.parametrize("status", ["loading_model", "generating", "encoding"])
def test_delete_is_refused_while_the_take_is_being_made(app_module, client, photo, status):
    batch = animate(client, photo["id"])
    set_status(app_module, batch["clip_id"], status)
    try:
        r = client.delete(f"/api/clips/{batch['clip_id']}")
        assert r.status_code == 400
        assert r.json()["detail"] == ("This take is still being made. "
                                      "Wait for it to finish, then discard it.")
        assert clip_row(app_module, batch["clip_id"])["status"] == status
    finally:
        set_status(app_module, batch["clip_id"], "failed")
    assert client.delete(f"/api/clips/{batch['clip_id']}").status_code == 200


def test_delete_from_inside_the_running_job_is_refused(app_module, client, photo, generator):
    batch = animate(client, photo["id"])
    cid = batch["clip_id"]
    responses = []

    def during(call):
        for stage in ("loading_model", "generating", "encoding"):
            call["on_stage"](stage, None)
            responses.append(client.delete(f"/api/clips/{cid}").status_code)

    generator.during = during
    app_module.run_job(cid)
    assert responses == [400, 400, 400]
    row = clip_row(app_module, cid)
    assert row["status"] == "done" and clip_file(app_module, cid).exists()


def test_delete_a_queued_take_is_allowed(app_module, client, photo, generator):
    batch = animate(client, photo["id"], takes=2)
    gone, stays = batch["clip_ids"]
    assert client.delete(f"/api/clips/{gone}").status_code == 200
    assert clip_row(app_module, gone) is None
    assert [t["id"] for t in client.get(f"/api/batches/{batch['batch_id']}").json()["takes"]] == [stays]
    assert listed(client, photo["id"])["developing"] is True
    assert client.delete(f"/api/clips/{stays}").status_code == 200
    assert listed(client, photo["id"])["developing"] is False


def test_delete_a_failed_take(app_module, client, photo, generator):
    generator.fail_with = RuntimeError("boom")
    batch = animate(client, photo["id"])
    app_module.run_job(batch["clip_id"])
    assert client.delete(f"/api/clips/{batch['clip_id']}").status_code == 200
    assert clip_row(app_module, batch["clip_id"]) is None
    assert listed(client, photo["id"])["clip"] is None


def test_delete_a_done_take_whose_file_is_already_gone(app_module, client, photo, generator):
    batch = animate(client, photo["id"])
    app_module.run_job(batch["clip_id"])
    clip_file(app_module, batch["clip_id"]).unlink()
    assert client.delete(f"/api/clips/{batch['clip_id']}").status_code == 200
    assert clip_row(app_module, batch["clip_id"]) is None


def test_deleting_the_kept_take_leaves_no_kept_clip(app_module, client, photo, generator):
    batch = animate(client, photo["id"], takes=2)
    for cid in batch["clip_ids"]:
        app_module.run_job(cid)
    kept, other = batch["clip_ids"]
    client.post(f"/api/clips/{kept}/keep")
    assert listed(client, photo["id"])["kept_clip"]["id"] == kept

    assert client.delete(f"/api/clips/{kept}").status_code == 200
    entry = listed(client, photo["id"])
    assert entry["kept_clip"] is None       # no other take is promoted in its place
    assert entry["clip"]["id"] == other     # the remaining take is still there to choose
    assert not clip_row(app_module, other)["kept"]
    assert clip_file(app_module, other).exists() and not clip_file(app_module, kept).exists()
    # and the remaining take can be kept afterwards
    assert client.post(f"/api/clips/{other}/keep").status_code == 200
    assert listed(client, photo["id"])["kept_clip"]["id"] == other


def test_deleting_an_unkept_take_leaves_the_kept_one(app_module, client, photo, generator):
    batch = animate(client, photo["id"], takes=2)
    for cid in batch["clip_ids"]:
        app_module.run_job(cid)
    kept, other = batch["clip_ids"]
    client.post(f"/api/clips/{kept}/keep")
    client.delete(f"/api/clips/{other}")
    entry = listed(client, photo["id"])
    assert entry["kept_clip"]["id"] == kept and entry["clip"]["id"] == kept
    assert clip_file(app_module, kept).exists()
