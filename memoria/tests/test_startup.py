"""What backend/app.py does at import time: schema migration, legacy error rows,
interrupted jobs, and adopting pre-content-addressing uploads.

All of that runs once, when the module is first imported, against whatever database
is already on disk. So each scenario prepares a data directory under tmp_path, then
starts the app in a fresh interpreter (MEMORIA_DATA pointing at it, MEMORIA_NO_WORKER=1)
and inspects the database and files afterwards. Nothing here touches the session's
shared database or the real data/ directory.

Each scenario is started twice; the second start must change nothing.
"""
import hashlib
import json
import os
import sqlite3
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from backend.generation import errors
from tests.conftest import make_jpeg

ROOT = Path(__file__).resolve().parent.parent
STARTED = time.time()  # every start_app() in this file happens after this

# The schema as first shipped: before eras, takes, job tracking, recipes and
# protected originals. No faces table either.
FIRST_SCHEMA = """
CREATE TABLE photos (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    caption TEXT DEFAULT '',
    created_at REAL NOT NULL
);
CREATE TABLE clips (
    id TEXT PRIMARY KEY,
    photo_id TEXT NOT NULL REFERENCES photos(id),
    filename TEXT,
    prompt TEXT,
    backend TEXT,
    status TEXT NOT NULL DEFAULT 'queued',
    error TEXT,
    created_at REAL NOT NULL
);
"""
LATER_PHOTO_COLUMNS = {"tender", "sha256", "original", "removed_at",
                       "taken_at", "width", "height", "meta_checked", "album_id"}
LATER_CLIP_COLUMNS = {"era", "occasion", "scene", "directions", "batch_id", "kept", "progress",
                      "started_at", "finished_at", "error_detail", "peak_vram_gb", "settings",
                      "last_progress_at", "final_prompt", "negative_prompt", "seed", "source_clip_id",
                      "timings"}

# Run after the import: report what the freshly started app sees.
PROBE = """
import json
from fastapi.testclient import TestClient
import backend.app as a
c = TestClient(a.app)
print(json.dumps({
    "data": str(a.DATA),
    "orphaned": a._orphaned,
    "photos": c.get("/api/photos").json(),
    "clips": {cid: c.get(f"/api/clips/{cid}").json() for cid in CLIP_IDS},
    "media": {url: c.get(url).status_code for url in MEDIA},
}))
"""


def start_app(data: Path, clip_ids=(), media=()) -> dict:
    """Import backend.app in a fresh interpreter against `data` and return the probe."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("VIDEO_BACKEND", "FAL_KEY", "NUM_FRAMES", "NUM_STEPS")}
    env.update(MEMORIA_DATA=str(data), MEMORIA_NO_WORKER="1", PYTHONPATH=str(ROOT))
    script = f"CLIP_IDS = {list(clip_ids)!r}\nMEDIA = {list(media)!r}\n{PROBE}"
    proc = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, f"the app failed to start:\n{proc.stderr}"
    probe = json.loads(proc.stdout.strip().splitlines()[-1])
    assert Path(probe["data"]) == data  # it really used the throwaway directory
    return probe


def connect(data: Path):
    conn = sqlite3.connect(data / "memoria.db")
    conn.row_factory = sqlite3.Row
    return conn


def columns(data: Path, table: str) -> set:
    with connect(data) as conn:
        return {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}


def dump(data: Path) -> dict:
    """Every row of every table, for before/after comparisons."""
    with connect(data) as conn:
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        return {t: [dict(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY 1, 2")] for t in tables}


def rows(data: Path, table: str) -> dict:
    with connect(data) as conn:
        return {r["id"]: dict(r) for r in conn.execute(f"SELECT * FROM {table}")}


def file_state(root: Path) -> dict:
    """path -> (bytes hash, inode, mtime, mode) for every file under root."""
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and not p.name.startswith("memoria.db"):
            st = p.stat()
            out[str(p.relative_to(root))] = (hashlib.sha256(p.read_bytes()).hexdigest(),
                                             st.st_ino, st.st_mtime_ns, stat.S_IMODE(st.st_mode))
    return out


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------- scenario 1: a first-generation install

JPEG_A = make_jpeg((200, 10, 10))
JPEG_B = make_jpeg((10, 200, 10), size=(48, 64))
RAW_OOM = "CUDA out of memory. Tried to allocate 2.00 GiB (GPU 0; 8.00 GiB total capacity)"
RAW_KEY = "Set FAL_KEY to use the cloud backend."
RAW_INTERRUPTED = "interrupted — the server stopped mid-develop"
RAW_UNKNOWN = "shape mismatch in attention"


@pytest.fixture(scope="module")
def old_install(tmp_path_factory):
    data = tmp_path_factory.mktemp("first-generation")
    (data / "photos").mkdir()
    (data / "clips").mkdir()
    (data / "photos" / "beach.jpg").write_bytes(JPEG_A)
    (data / "photos" / "PORCH.JPG").write_bytes(JPEG_B)
    (data / "photos" / "beach-copy.jpeg").write_bytes(JPEG_A)  # same picture uploaded twice
    (data / "clips" / "c_done.mp4").write_bytes(b"an old clip")
    conn = sqlite3.connect(data / "memoria.db")
    conn.executescript(FIRST_SCHEMA)
    conn.executemany("INSERT INTO photos (id, filename, caption, created_at) VALUES (?,?,?,?)", [
        ("p_beach", "beach.jpg", "Beach '94", 100.0),
        ("p_porch", "PORCH.JPG", "On the porch", 200.0),
        ("p_copy", "beach-copy.jpeg", "", 300.0),
        ("p_lost", "lost.jpg", "File went missing", 400.0),
    ])
    conn.executemany(
        "INSERT INTO clips (id, photo_id, filename, prompt, backend, status, error, created_at)"
        " VALUES (?,?,?,?,?,?,?,?)", [
            ("c_done", "p_beach", "c_done.mp4", "waves roll in", "local", "done", None, 110.0),
            ("c_oom", "p_beach", None, "a", "local", "error", RAW_OOM, 120.0),
            ("c_key", "p_porch", None, "b", "fal", "error", RAW_KEY, 130.0),
            ("c_int", "p_porch", None, "c", None, "error", RAW_INTERRUPTED, 140.0),
            ("c_unknown", "p_porch", None, "d", None, "error", RAW_UNKNOWN, 150.0),
            ("c_blank", "p_porch", None, "e", "local", "error", None, 160.0),
            ("c_running", "p_beach", None, "f", "local", "running", None, 170.0),
            # inserted newest-first to check the requeue order follows created_at
            ("c_queued_2", "p_porch", None, "h", "local", "queued", None, 190.0),
            ("c_queued_1", "p_beach", None, "g", None, "queued", None, 180.0),
        ])
    conn.commit()
    conn.close()

    before = {"db": dump(data), "files": file_state(data)}
    probe_ids = ["c_done", "c_oom", "c_queued_1"]
    first_probe = start_app(data, probe_ids, ["/media/photos/beach.jpg", "/media/clips/c_done.mp4"])
    first = {"db": dump(data), "files": file_state(data), "probe": first_probe}
    second_probe = start_app(data, probe_ids)
    second = {"db": dump(data), "files": file_state(data), "probe": second_probe}
    return {"data": data, "before": before, "first": first, "second": second}


def test_migration_adds_every_later_column(old_install, tmp_path):
    data = old_install["data"]
    assert LATER_PHOTO_COLUMNS <= columns(data, "photos")
    assert LATER_CLIP_COLUMNS <= columns(data, "clips")
    assert columns(data, "faces") == {"photo_id", "idx", "name", "l", "t", "w", "h"}
    assert columns(data, "albums") == {"id", "name", "created_at"}
    # and the result has the same columns as a brand-new install
    fresh = tmp_path / "fresh"
    start_app(fresh)
    for table in ("photos", "clips", "faces", "albums"):
        assert columns(data, table) == columns(fresh, table), table


def test_later_columns_listed_here_are_all_of_them(old_install):
    """Guards this file: if app.py grows a column, the list above must grow too."""
    first_photo = {"id", "filename", "caption", "created_at"}
    first_clip = {"id", "photo_id", "filename", "prompt", "backend", "status", "error", "created_at"}
    assert columns(old_install["data"], "photos") == first_photo | LATER_PHOTO_COLUMNS
    assert columns(old_install["data"], "clips") == first_clip | LATER_CLIP_COLUMNS


def test_migration_keeps_the_existing_data(old_install):
    before, after = old_install["before"]["db"], old_install["first"]["db"]
    assert [p["id"] for p in after["photos"]] == [p["id"] for p in before["photos"]]
    assert [c["id"] for c in after["clips"]] == [c["id"] for c in before["clips"]]
    for old, new in zip(before["photos"], after["photos"]):
        assert {k: new[k] for k in old} == old  # original columns untouched
    untouched = ("id", "photo_id", "filename", "prompt", "backend", "created_at")
    for old, new in zip(before["clips"], after["clips"]):
        assert {k: new[k] for k in untouched} == {k: old[k] for k in untouched}
    done = next(c for c in after["clips"] if c["id"] == "c_done")
    assert done["status"] == "done" and done["error"] is None and done["filename"] == "c_done.mp4"


def test_migrated_rows_get_sensible_defaults(old_install):
    for p in old_install["first"]["db"]["photos"]:
        assert p["tender"] == 0 and p["removed_at"] is None and p["album_id"] is None
    for c in old_install["first"]["db"]["clips"]:
        assert c["kept"] == 0
        for col in ("era", "occasion", "scene", "directions", "batch_id", "progress", "started_at",
                    "finished_at", "peak_vram_gb", "settings", "last_progress_at", "final_prompt",
                    "negative_prompt", "seed", "source_clip_id"):
            if (c["id"], col) == ("c_running", "finished_at"):
                continue  # the interrupted take is stamped as finished at startup (see below)
            assert c[col] is None, (c["id"], col)


def test_migrated_album_is_served(old_install):
    probe = old_install["first"]["probe"]
    listed = {p["id"]: p for p in probe["photos"]}
    assert set(listed) == {"p_beach", "p_porch", "p_copy", "p_lost"}
    assert [p["id"] for p in probe["photos"]] == ["p_lost", "p_copy", "p_porch", "p_beach"]  # newest first
    assert listed["p_beach"]["caption"] == "Beach '94" and listed["p_beach"]["tender"] is False
    assert listed["p_beach"]["kept_clip"] is None  # nothing was ever "kept" in the old schema
    assert listed["p_beach"]["developing"] is True  # c_queued_1 is still waiting
    assert probe["media"] == {"/media/photos/beach.jpg": 200, "/media/clips/c_done.mp4": 200}
    # an old take shows a reconstructed, not-reproducible recipe
    done = probe["clips"]["c_done"]
    assert done["status"] == "done" and done["url"] == "/media/clips/c_done.mp4"
    assert done["recipe"]["compiled_prompt"] == "waves roll in"
    from backend.generation import video
    assert done["recipe"]["prompt"] == f"Waves roll in. {video.DEFAULT_MOTION_PROMPT}"
    assert done["recipe"]["reproducible"] is False and done["recipe"]["settings"] is None


# --------------------------------------------------------- legacy error rows

def test_legacy_error_rows_become_failed_with_a_plain_sentence(old_install):
    clips = rows(old_install["data"], "clips")
    assert not [c for c in clips.values() if c["status"] == "error"]

    oom = clips["c_oom"]
    assert oom["status"] == "failed"
    assert oom["error"] == errors.friendly(RuntimeError(RAW_OOM), {"backend": "local"})
    assert oom["error"].startswith("Your graphics card ran out of memory")
    assert oom["error_detail"] == RAW_OOM

    key = clips["c_key"]  # the row's own backend picks the wording
    assert key["status"] == "failed" and key["error_detail"] == RAW_KEY
    assert key["error"] == errors.friendly(RuntimeError(RAW_KEY), {"backend": "fal"})
    assert "FAL_KEY" in key["error"]

    unknown = clips["c_unknown"]  # no backend recorded: treated as local
    assert unknown["status"] == "failed" and unknown["error"] == errors.GENERIC
    assert unknown["error_detail"] == RAW_UNKNOWN


def test_legacy_interrupted_error_gets_the_interrupted_message(old_install):
    row = rows(old_install["data"], "clips")["c_int"]
    assert row["status"] == "failed"
    assert row["error"] == errors.INTERRUPTED
    assert row["error_detail"] == RAW_INTERRUPTED


def test_legacy_error_row_without_text_still_gets_a_sentence(old_install):
    row = rows(old_install["data"], "clips")["c_blank"]
    assert row["status"] == "failed" and row["error"] == errors.GENERIC
    assert not row["error_detail"]


def test_migrated_error_is_what_the_api_shows(old_install):
    shown = old_install["first"]["probe"]["clips"]["c_oom"]
    assert shown["status"] == "failed"
    assert shown["error"].startswith("Your graphics card ran out of memory")
    assert "CUDA" not in shown["error"]
    assert shown["eta_seconds"] is None


def test_legacy_running_row_is_marked_interrupted(old_install):
    row = rows(old_install["data"], "clips")["c_running"]
    assert row["status"] == "failed" and row["error"] == errors.INTERRUPTED
    assert row["error_detail"] == "server stopped mid-job"
    assert STARTED <= row["finished_at"] <= time.time() and row["progress"] is None


def test_queued_rows_stay_queued_and_are_lined_up_oldest_first(old_install):
    clips = rows(old_install["data"], "clips")
    for cid in ("c_queued_1", "c_queued_2"):
        assert clips[cid]["status"] == "queued" and clips[cid]["error"] is None
    # what the worker would be handed after a restart
    assert old_install["first"]["probe"]["orphaned"] == ["c_queued_1", "c_queued_2"]
    assert old_install["first"]["probe"]["clips"]["c_queued_1"]["eta_seconds"] > 0


# ------------------------------------------------------- adopt_legacy_photos

def test_legacy_photo_is_copied_into_the_originals_store(old_install):
    data = old_install["data"]
    photo = rows(data, "photos")["p_beach"]
    assert photo["sha256"] == sha(JPEG_A)
    assert photo["original"] == f"{sha(JPEG_A)[:2]}/{sha(JPEG_A)}.jpg"
    stored = data / "originals" / photo["original"]
    assert stored.read_bytes() == JPEG_A
    assert not stored.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)  # read-only
    assert photo["filename"] == "beach.jpg"  # the legacy name is kept on the row


def test_legacy_file_is_left_in_place(old_install):
    data = old_install["data"]
    before, after = old_install["before"]["files"], old_install["first"]["files"]
    for name in ("photos/beach.jpg", "photos/PORCH.JPG", "photos/beach-copy.jpeg", "clips/c_done.mp4"):
        assert after[name] == before[name], name  # same bytes, same inode, same mtime, same mode
    assert (data / "photos" / "beach.jpg").read_bytes() == JPEG_A


def test_adopted_extension_is_lower_cased(old_install):
    photo = rows(old_install["data"], "photos")["p_porch"]
    assert photo["sha256"] == sha(JPEG_B)
    assert photo["original"] == f"{sha(JPEG_B)[:2]}/{sha(JPEG_B)}.jpg"
    assert (old_install["data"] / "originals" / photo["original"]).read_bytes() == JPEG_B


def test_identical_legacy_photos_share_a_hash(old_install):
    data = old_install["data"]
    photos = rows(data, "photos")
    assert photos["p_copy"]["sha256"] == photos["p_beach"]["sha256"] == sha(JPEG_A)
    assert photos["p_copy"]["original"] == f"{sha(JPEG_A)[:2]}/{sha(JPEG_A)}.jpeg"
    stored = [p for p in (data / "originals").rglob("*") if p.is_file()]
    assert sorted(p.name for p in stored) == sorted(
        [f"{sha(JPEG_A)}.jpg", f"{sha(JPEG_A)}.jpeg", f"{sha(JPEG_B)}.jpg"])
    assert not [p for p in stored if p.suffix == ".part"]  # no temp files left behind


def test_photo_whose_legacy_file_is_missing_is_skipped(old_install):
    photo = rows(old_install["data"], "photos")["p_lost"]
    assert photo["sha256"] is None and photo["original"] is None
    assert photo["caption"] == "File went missing"
    listed = {p["id"]: p for p in old_install["first"]["probe"]["photos"]}
    assert listed["p_lost"]["url"] == "/media/photos/lost.jpg"  # still listed, legacy location


def test_adopted_photos_are_served_from_the_originals_store(old_install):
    listed = {p["id"]: p for p in old_install["first"]["probe"]["photos"]}
    assert listed["p_beach"]["url"] == f"/media/originals/{sha(JPEG_A)[:2]}/{sha(JPEG_A)}.jpg"
    assert listed["p_porch"]["url"] == f"/media/originals/{sha(JPEG_B)[:2]}/{sha(JPEG_B)}.jpg"


# --------------------------------------------------------------- idempotence

def test_second_start_changes_nothing_in_the_database(old_install):
    assert old_install["second"]["db"] == old_install["first"]["db"]


def test_second_start_changes_no_file(old_install):
    # same set of files, and each has the same bytes, inode, mtime and mode
    assert old_install["second"]["files"] == old_install["first"]["files"]


def test_second_start_serves_the_same_album(old_install):
    first, second = old_install["first"]["probe"], old_install["second"]["probe"]
    assert second["photos"] == first["photos"]
    assert second["orphaned"] == first["orphaned"] == ["c_queued_1", "c_queued_2"]
    assert second["clips"]["c_oom"]["error"] == first["clips"]["c_oom"]["error"]


# --------------------------------- scenario 2: a current install that was killed mid-job

@pytest.fixture(scope="module")
def killed_install(tmp_path_factory):
    data = tmp_path_factory.mktemp("killed")
    start_app(data)  # a clean first start creates the current schema
    conn = sqlite3.connect(data / "memoria.db")
    conn.execute("INSERT INTO photos (id, filename, caption, created_at) VALUES ('p1','x.jpg','',1.0)")
    settings = json.dumps({"backend": "local", "size": "standard", "seconds": 5})

    def clip(cid, status, created_at, **extra):
        cols = {"id": cid, "photo_id": "p1", "prompt": "p", "backend": "local", "status": status,
                "created_at": created_at, "settings": settings, "final_prompt": "p. more",
                "negative_prompt": "n", "seed": 7, "batch_id": "b1", **extra}
        conn.execute(f"INSERT INTO clips ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                     list(cols.values()))

    clip("k_loading", "loading_model", 10.0, started_at=1000.0)
    clip("k_generating", "generating", 11.0, started_at=1001.0, progress=0.4, peak_vram_gb=5.5)
    clip("k_encoding", "encoding", 12.0, started_at=1002.0)
    clip("k_running", "running", 13.0)
    clip("k_queued_b", "queued", 21.0)
    clip("k_queued_a", "queued", 20.0)
    clip("k_done", "done", 30.0, filename="k_done.mp4", started_at=900.0, finished_at=950.0,
         progress=1.0, kept=1)
    clip("k_failed", "failed", 31.0, error="An earlier plain sentence.", error_detail="ValueError: x",
         started_at=960.0, finished_at=961.0)
    conn.commit()
    conn.close()
    for name in KILLED_LEFTOVERS + KILLED_KEPT:
        (data / "clips" / name).write_bytes(b"bytes of " + name.encode())

    before = rows(data, "clips")
    probe = start_app(data, ["k_generating", "k_queued_a"])
    first = {"clips": rows(data, "clips"), "db": dump(data), "probe": probe,
             "files": sorted(p.name for p in (data / "clips").iterdir())}
    probe2 = start_app(data, ["k_generating", "k_queued_a"])
    second = {"db": dump(data), "probe": probe2,
              "files": sorted(p.name for p in (data / "clips").iterdir())}
    return {"data": data, "before": before, "first": first, "second": second}


# What a killed process can leave in the outputs tree: an interrupted take's part file,
# a finished-looking file whose row never reached 'done', part files nobody owns, and
# the era re-encode's temp file.
KILLED_LEFTOVERS = ["k_generating.part.mp4", "k_encoding.mp4", "k_encoding.part.mp4",
                    "k_running.mp4", "nobody.part.mp4", "tmpab12cd.mp4"]
# What must survive: finished clips (also one whose row is gone) and files that are not clips.
KILLED_KEPT = ["k_done.mp4", "unlisted.mp4", "template.mp4.txt"]


def test_startup_clears_unfinished_output_files(killed_install):
    assert killed_install["first"]["files"] == sorted(KILLED_KEPT)
    for name in KILLED_KEPT:
        assert (killed_install["data"] / "clips" / name).read_bytes() == b"bytes of " + name.encode()
    assert killed_install["second"]["files"] == killed_install["first"]["files"]


@pytest.mark.parametrize("clip_id", ["k_loading", "k_generating", "k_encoding", "k_running"])
def test_interrupted_jobs_are_stamped_finished_with_no_progress(killed_install, clip_id):
    row = killed_install["first"]["clips"][clip_id]
    assert STARTED <= row["finished_at"] <= time.time()
    assert row["progress"] is None and row["filename"] is None
    assert row["started_at"] == killed_install["before"][clip_id]["started_at"]
    assert row["peak_vram_gb"] == killed_install["before"][clip_id]["peak_vram_gb"]


@pytest.mark.parametrize("clip_id", ["k_loading", "k_generating", "k_encoding", "k_running"])
def test_jobs_in_progress_at_shutdown_are_marked_failed(killed_install, clip_id):
    row = killed_install["first"]["clips"][clip_id]
    assert row["status"] == "failed"
    assert row["error"] == errors.INTERRUPTED
    assert row["error_detail"] == "server stopped mid-job"


def test_interrupted_jobs_keep_their_recipe(killed_install):
    """The remedy is 'Imagine again', which regenerates from the stored recipe."""
    before, after = killed_install["before"], killed_install["first"]["clips"]
    for cid in ("k_loading", "k_generating", "k_encoding", "k_running"):
        for col in ("prompt", "final_prompt", "negative_prompt", "seed", "settings", "batch_id",
                    "photo_id", "backend", "created_at"):
            assert after[cid][col] == before[cid][col], (cid, col)


def test_queued_jobs_survive_a_restart(killed_install):
    before, after = killed_install["before"], killed_install["first"]["clips"]
    assert after["k_queued_a"] == before["k_queued_a"]
    assert after["k_queued_b"] == before["k_queued_b"]
    assert after["k_queued_a"]["status"] == "queued"
    assert killed_install["first"]["probe"]["orphaned"] == ["k_queued_a", "k_queued_b"]


def test_finished_jobs_are_untouched_by_a_restart(killed_install):
    before, after = killed_install["before"], killed_install["first"]["clips"]
    assert after["k_done"] == before["k_done"]
    assert after["k_failed"] == before["k_failed"]
    assert after["k_failed"]["error"] == "An earlier plain sentence."


def test_interrupted_job_as_the_api_reports_it(killed_install):
    shown = killed_install["first"]["probe"]["clips"]["k_generating"]
    assert shown["status"] == "failed" and shown["error"] == errors.INTERRUPTED
    assert shown["eta_seconds"] is None
    assert shown["recipe"]["reproducible"] is True and shown["recipe"]["seed"] == 7


def test_nothing_ahead_of_a_requeued_job_after_a_restart(killed_install):
    """The interrupted jobs no longer count as work ahead of the queued ones."""
    shown = killed_install["first"]["probe"]["clips"]["k_queued_a"]
    assert shown["status"] == "queued"
    # one take at the observed pace (k_done took 50 s), plus loading the model, which a
    # freshly started app has yet to do
    assert shown["eta_seconds"] - shown["eta_load_seconds"] == 50
    assert shown["eta_load_seconds"] == 60 and shown["eta_basis"] == "observed"


def test_restarting_a_killed_install_twice_is_idempotent(killed_install):
    assert killed_install["second"]["db"] == killed_install["first"]["db"]
    assert killed_install["second"]["probe"] == killed_install["first"]["probe"]


# ---------------------------------------------------------- scenario 3: brand new

def test_first_start_on_an_empty_directory(tmp_path):
    data = tmp_path / "nested" / "data"  # does not exist yet
    probe = start_app(data)
    assert probe["photos"] == [] and probe["orphaned"] == []
    for sub in ("photos", "originals", "clips", "thumbs", "voices"):
        assert (data / sub).is_dir()
    assert dump(data) == {"albums": [], "clips": [], "cloud_takes": [], "faces": [], "photos": [], "voices": []}
    assert start_app(data)["photos"] == []
    assert dump(data) == {"albums": [], "clips": [], "cloud_takes": [], "faces": [], "photos": [], "voices": []}
