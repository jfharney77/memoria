"""Improvement 2: every failure mode ends in a sentence a non-technical user can act on."""
import re
import socket
import urllib.error

import pytest

from backend.generation import errors, preflight
from backend.generation.video import OutOfVRAM

LOCAL = {"backend": "local", "size": "standard", "seconds": 5}

TECHNICAL = re.compile(r"Traceback|Error:|Exception|CUDA|cuda|torch|0x[0-9a-f]+|\.py\b")


def _oom():
    try:
        try:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        except RuntimeError as inner:
            raise OutOfVRAM("out of memory while generating") from inner
    except OutOfVRAM as exc:
        return exc


class FakeHTTP(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP status code {code}")
        self.code = code


# Stand-ins for httpx / fal-client / Pillow exceptions: errors.friendly matches these by
# class name (anywhere in the MRO), so none of those packages has to be imported.
class TransportError(Exception):
    pass


class ConnectError(TransportError):
    pass


class TimeoutException(Exception):
    pass


class ReadTimeout(TimeoutException):
    pass


class FalClientTimeoutError(Exception):
    pass


class UnidentifiedImageError(OSError):
    pass


class DecompressionBombError(Exception):
    pass


def _wrapped(inner):
    try:
        try:
            raise inner
        except Exception as cause:
            raise RuntimeError("the take could not be made") from cause
    except RuntimeError as exc:
        return exc


CASES = [
    (socket.gaierror(-2, "Name or service not known"), {"backend": "fal"}, "couldn't reach fal.ai"),
    (socket.gaierror(-3, "Temporary failure in name resolution"), LOCAL,
     "couldn't reach the model download server"),
    (ConnectError("All connection attempts failed"), {"backend": "fal"}, "couldn't reach fal.ai"),
    (ReadTimeout("The read operation timed out"), {"backend": "fal"}, "couldn't reach fal.ai"),
    (TransportError("boom"), LOCAL, "couldn't reach the model download server"),
    (FalClientTimeoutError("Request timed out"), {"backend": "fal"}, "couldn't reach fal.ai"),
    (TimeoutError("fal.ai did not finish the take in time"), {"backend": "fal"}, "couldn't reach fal.ai"),
    (_wrapped(ConnectError("refused")), {"backend": "fal"}, "couldn't reach fal.ai"),
    (UnidentifiedImageError("cannot identify image file '/x/y.jpg'"), LOCAL, "couldn't read this photo file"),
    (UnidentifiedImageError("bad header"), {"backend": "fal"}, "couldn't read this photo file"),
    (OSError("cannot identify image file <_io.BytesIO object>"), LOCAL, "couldn't read this photo file"),
    (DecompressionBombError("Image size (200000000 pixels) exceeds limit"), LOCAL,
     "couldn't read this photo file"),
    (_oom(), LOCAL, "ran out of memory"),
    (RuntimeError("CUDA out of memory"), {"backend": "local", "size": "small", "seconds": 3}, "ran out of memory"),
    (OSError(28, "No space left on device"), LOCAL, "disk is full"),
    (RuntimeError("Set FAL_KEY to use the cloud backend."), {"backend": "fal"}, "FAL_KEY"),
    (FakeHTTP(401), {"backend": "fal"}, "turned down"),
    (FakeHTTP(402), {"backend": "fal"}, "out of credit"),
    (urllib.error.URLError("Name or service not known"), {"backend": "fal"}, "couldn't reach fal.ai"),
    (ConnectionError("reset"), LOCAL, "couldn't reach"),
    (RuntimeError("no CUDA device available"), LOCAL, "NVIDIA"),
    (ModuleNotFoundError("No module named 'diffusers'"), LOCAL, "isn't installed"),
    (ModuleNotFoundError("No module named 'fal_client'"), {"backend": "fal"}, "Restore isn't installed"),
    (FileNotFoundError("photo file missing: abc.jpg"), LOCAL, "photo file"),
    (OSError("huggingface hub: Repository Not Found"), LOCAL, "couldn't be downloaded"),
    (ValueError("shape mismatch in attention"), LOCAL, "Something went wrong"),
    # real failures from this machine's database
    (RuntimeError("`tiktoken` is required to read a `tiktoken` file. Install it with `pip install tiktoken`."), LOCAL, "isn't installed"),
    (RuntimeError("Error parsing line b'\\x0e' in /home/john/.cache/huggingface/hub/models--Lightricks--LTX-Video/tokenizer"), LOCAL, "look damaged"),
]


@pytest.mark.parametrize("exc,settings,expect", CASES)
def test_friendly_message(exc, settings, expect):
    msg = errors.friendly(exc, settings)
    assert expect in msg
    # a sentence with a remedy, not a stack trace
    assert msg.endswith("."), msg
    assert not TECHNICAL.search(msg.replace("FAL_KEY", "").replace("backend/.env", "")), msg


def test_real_pillow_and_httpx_errors_are_recognised():
    """The same, with the real classes where the packages are installed."""
    import io
    from PIL import Image, UnidentifiedImageError as RealUnidentified
    with pytest.raises(RealUnidentified) as caught:
        Image.open(io.BytesIO(b"this is not an image"))
    assert "couldn't read this photo file" in errors.friendly(caught.value, LOCAL)
    httpx = pytest.importorskip("httpx")
    for exc in (httpx.ConnectError("refused"), httpx.ReadTimeout("slow"), httpx.ConnectTimeout("slow")):
        assert errors.friendly(exc, {"backend": "fal"}).startswith("Reverie couldn't reach fal.ai.")


def test_oom_remedy_names_fewer_heavier_settings():
    msg = errors.friendly(_oom(), LOCAL)
    assert "3-second" in msg and "small size" in msg
    small = errors.friendly(_oom(), {"backend": "local", "size": "small", "seconds": 3})
    assert "3-second" not in small and "small size" not in small
    assert "Restore" in small


def test_interrupted_message_is_actionable():
    assert "Imagine again" in errors.INTERRUPTED


# ------------------------------------------------------------- job states

def test_job_walks_explicit_states(app_module, client, upload, monkeypatch):
    from backend.generation import video

    photo = upload()
    seen = []

    def fake_generate(image_path, prompt, out_path, backend="local", *, settings=None,
                      on_stage=None, report=None, **_):
        for stage, prog in [("loading_model", None), ("generating", 0.5), ("generating", 1.0),
                            ("encoding", None)]:
            on_stage(stage, prog)
            with app_module.db() as conn:
                row = conn.execute("SELECT status, progress FROM clips WHERE photo_id=?",
                                   (photo["id"],)).fetchone()
            seen.append((row["status"], row["progress"]))
        open(out_path, "wb").write(b"fake mp4")
        report["peak_vram_gb"] = 6.1
        return out_path

    monkeypatch.setattr(video, "generate", fake_generate)
    r = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch", "takes": 2})
    batch = r.json()
    b = client.get(f"/api/batches/{batch['batch_id']}").json()
    assert [t["status"] for t in b["takes"]] == ["queued", "queued"]
    # second take waits for the first: its ETA is longer
    assert b["takes"][1]["eta_seconds"] > b["takes"][0]["eta_seconds"] > 0
    assert b["eta_seconds"] == b["takes"][1]["eta_seconds"]

    app_module.run_job(batch["clip_ids"][0])
    assert seen == [("loading_model", None), ("generating", 0.5), ("generating", 1.0),
                    ("encoding", None)]
    job = client.get(f"/api/jobs/{batch['clip_ids'][0]}").json()
    assert job["status"] == "done" and job["eta_seconds"] is None
    with app_module.db() as conn:
        row = conn.execute("SELECT * FROM clips WHERE id=?", (batch["clip_ids"][0],)).fetchone()
    assert row["started_at"] and row["finished_at"] and row["peak_vram_gb"] == 6.1


def test_oom_becomes_failed_with_plain_message(app_module, client, upload, monkeypatch):
    from backend.generation import video

    photo = upload()

    def boom(*a, **k):
        raise _oom()

    monkeypatch.setattr(video, "generate", boom)
    batch = client.post(f"/api/photos/{photo['id']}/animate", json={"engine": "sketch"}).json()
    app_module.run_job(batch["clip_id"])
    take = client.get(f"/api/batches/{batch['batch_id']}").json()["takes"][0]
    assert take["status"] == "failed"
    assert take["error"].startswith("Your graphics card ran out of memory")
    with app_module.db() as conn:
        detail = conn.execute("SELECT error_detail FROM clips WHERE id=?", (batch["clip_id"],)).fetchone()[0]
    assert "OutOfVRAM" in detail  # the raw error is kept for debugging, off the main message
    # the photo no longer shows as developing
    listed = next(p for p in client.get("/api/photos").json() if p["id"] == photo["id"])
    assert listed["developing"] is False


def test_unsupported_upload_is_plain(client):
    r = client.post("/api/photos", files={"file": ("x.gif", b"GIF89a", "image/gif")})
    assert r.status_code == 400 and "JPG, PNG or WebP" in r.json()["detail"]


# -------------------------------------------------------------- preflight

def _local(size="standard", seconds=5):
    from backend.generation import video
    return video.resolve_settings((640, 480), "local", size=size, seconds=seconds)


def test_estimate_scales_with_settings():
    assert preflight.estimate_gb(_local("small", 3)) < preflight.estimate_gb(_local())
    assert preflight.estimate_gb(_local(), observed_peak_gb=6.0) == 6.5
    r = preflight.check(_local(), takes=1, per_take_seconds=240, gpu=(7.6, 8.0))
    assert r["message"].startswith("1 take at these settings needs about")


def test_preflight_ok_when_it_fits():
    r = preflight.check(_local("small", 3), takes=3, per_take_seconds=200, gpu=(7.6, 8.0))
    assert r["ok"] and "3 takes" in r["message"] and "7.6 GB free" in r["message"]
    assert "one at a time" in r["message"] and "minutes" in r["message"]


def test_preflight_warns_when_tight():
    r = preflight.check(_local(), takes=1, per_take_seconds=240, gpu=(3.0, 8.0))
    assert not r["ok"] and "probably run out" in r["message"] and "3-second" in r["message"]


def test_preflight_warns_when_card_too_small():
    r = preflight.check(_local(), takes=1, per_take_seconds=240, gpu=(3.5, 4.0))
    assert not r["ok"] and "more than this card has" in r["message"]


def test_preflight_without_gpu_and_without_key():
    assert "NVIDIA" in preflight.check(_local(), 1, 240, gpu=None)["message"]
    fal = {"backend": "fal", "model": "x", "seconds": 5}
    assert "FAL_KEY" in preflight.check(fal, 3, 60)["message"]


def test_preflight_endpoint(client, upload):
    photo = upload(size=(48, 64))
    r = client.post("/api/preflight", json={"engine": "sketch", "takes": 2, "size": "small",
                                            "seconds": 3, "photo_id": photo["id"]})
    body = r.json()
    assert r.status_code == 200 and body["message"]
    assert body["settings"]["width"] == 352 and body["settings"]["height"] == 512  # portrait
    assert body["settings"]["num_frames"] == 73


def test_legacy_error_rows_are_migrated_to_plain_messages(app_module):
    with app_module.db() as conn:
        pid = conn.execute("SELECT id FROM photos LIMIT 1").fetchone()
        pid = pid[0] if pid else "nophoto"
        conn.execute("INSERT INTO clips (id, photo_id, status, error, created_at) VALUES (?,?,?,?,?)",
                     ("legacyerr1", pid, "error", "`tiktoken` is required to read a `tiktoken` file. Install it", 1.0))
        conn.execute("INSERT INTO clips (id, photo_id, status, error, created_at) VALUES (?,?,?,?,?)",
                     ("legacyerr2", pid, "error", "interrupted — the server stopped mid-develop", 1.0))
    app_module.init_db()
    with app_module.db() as conn:
        rows = {r["id"]: r for r in conn.execute(
            "SELECT * FROM clips WHERE id IN ('legacyerr1','legacyerr2')")}
    assert rows["legacyerr1"]["status"] == "failed" and "isn't installed" in rows["legacyerr1"]["error"]
    assert rows["legacyerr1"]["error_detail"].startswith("`tiktoken`")
    assert rows["legacyerr2"]["error"] == errors.INTERRUPTED
