"""Improvement 4: the prompt compiler is inspectable, snapshot-tested, and takes are reproducible.

Golden snapshots: every era x occasion pack (plus "none" for each) compiled from the
same fixed direction. If you change wording in prompts.py or video.py on purpose,
regenerate with:

    UPDATE_SNAPSHOTS=1 python -m pytest tests/test_prompts.py

and review the diff of tests/snapshots/prompts.json like any other change.
"""
import json
import os
from pathlib import Path

import pytest

from backend.generation import prompts


@pytest.fixture(autouse=True)
def _finished_takes_look_like_real_ones(request):
    """Faked takes finish in milliseconds, and the app's ETAs are the mean of recent
    take times. Give the takes made here a real-looking duration afterwards so tests
    that run later (in any file order) still see ETAs in whole seconds."""
    import time
    start = time.time()
    yield
    if "app_module" not in request.fixturenames:
        return
    with request.getfixturevalue("app_module").db() as conn:
        conn.execute("UPDATE clips SET started_at = finished_at - 240 WHERE status='done'"
                     " AND created_at >= ? AND finished_at - started_at < 1", (start,))

SNAPSHOT = Path(__file__).parent / "snapshots" / "prompts.json"
SCENE = "snow starts falling outside the window"
DIRECTIONS = [
    {"name": "Mom", "action": "looks up from the presents and smiles", "line": "Merry Christmas"},
    {"name": "Danny, 7", "action": "tears the paper off a box", "line": ""},
]
ERAS = [None, *prompts.ERAS]
OCCASIONS = [None, *prompts.OCCASIONS]


def _key(era, occasion):
    return f"{era or '(no era)'} | {occasion or '(no occasion)'}"


def _current():
    out = {"(nothing directed)": prompts.recipe()}
    for era in ERAS:
        for occ in OCCASIONS:
            out[_key(era, occ)] = prompts.recipe(SCENE, DIRECTIONS, occ, era)
    return out


def test_snapshot_covers_every_combination():
    assert len(_current()) == len(ERAS) * len(OCCASIONS) + 1 == 36


def test_compiled_prompts_match_golden_snapshot():
    current = _current()
    if os.getenv("UPDATE_SNAPSHOTS"):
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n")
    assert SNAPSHOT.exists(), "run with UPDATE_SNAPSHOTS=1 once to create the snapshot"
    golden = json.loads(SNAPSHOT.read_text())
    assert sorted(golden) == sorted(current), "combinations changed: regenerate the snapshot"
    for key in current:
        assert current[key] == golden[key], f"compiled prompt changed for {key!r}"


@pytest.mark.parametrize("era", prompts.ERAS)
@pytest.mark.parametrize("occasion", prompts.OCCASIONS)
def test_every_pack_and_era_reaches_the_prompt(era, occasion):
    r = prompts.recipe(SCENE, DIRECTIONS, occasion, era)
    assert prompts.OCCASIONS[occasion]["motion"] in r["prompt"]
    assert prompts.ERAS[era] in r["prompt"]
    assert r["prompt"].startswith(r["compiled_prompt"])


# ---------------------------------------------------------- reproducibility

def _fake_capture(calls):
    def fake(image_path, prompt, out_path, backend="local", *, negative_prompt=None, seed=None,
             exact=False, settings=None, on_stage=None, report=None):
        calls.append({"prompt": prompt, "negative_prompt": negative_prompt, "seed": seed,
                      "exact": exact, "settings": settings})
        Path(out_path).write_bytes(b"clip")
        return out_path
    return fake


def test_take_stores_and_shows_its_full_recipe(app_module, client, upload, monkeypatch):
    from backend.generation import video

    from backend.generation import style

    calls = []
    monkeypatch.setattr(video, "generate", _fake_capture(calls))
    # the fake clip is not a video: stand in for ffmpeg, so the era counts as applied
    monkeypatch.setattr(style, "apply_era", lambda path, era: True)
    photo = upload()
    batch = client.post(f"/api/photos/{photo['id']}/animate", json={
        "scene": SCENE, "directions": DIRECTIONS, "occasion": "Christmas morning",
        "era": "90s camcorder", "engine": "sketch", "takes": 2, "size": "small", "seconds": 3,
    }).json()
    for cid in batch["clip_ids"]:
        app_module.run_job(cid)
    takes = client.get(f"/api/batches/{batch['batch_id']}").json()["takes"]
    expected = prompts.recipe(SCENE, DIRECTIONS, "Christmas morning", "90s camcorder")
    for take, call in zip(takes, calls):
        r = take["recipe"]
        assert r["prompt"] == expected["prompt"] == call["prompt"] and call["exact"] is True
        assert r["negative_prompt"] == video.DEFAULT_NEGATIVE_PROMPT == call["negative_prompt"]
        assert isinstance(r["seed"], int) and r["seed"] == call["seed"]
        assert r["settings"] == call["settings"]
        assert r["settings"]["width"] == 512 and r["settings"]["num_frames"] == 73
        assert r["era_filter"] and r["reproducible"] is True
        assert r["era_applied"] is True and r["stepped_down_from"] is None
    assert takes[0]["recipe"]["seed"] != takes[1]["recipe"]["seed"]  # takes differ by seed
    # the kept take carries its recipe into the album
    client.post(f"/api/clips/{takes[0]['id']}/keep")
    listed = next(p for p in client.get("/api/photos").json() if p["id"] == photo["id"])
    assert listed["kept_clip"]["recipe"] == takes[0]["recipe"]


def test_regenerate_with_exact_prompt_reproduces_the_call(app_module, client, upload, monkeypatch):
    from backend.generation import video

    calls = []
    monkeypatch.setattr(video, "generate", _fake_capture(calls))
    photo = upload()
    first = client.post(f"/api/photos/{photo['id']}/animate", json={
        "scene": SCENE, "occasion": "Birthday", "era": "Faded 80s print", "engine": "sketch"}).json()
    app_module.run_job(first["clip_id"])
    again = client.post(f"/api/clips/{first['clip_id']}/regenerate", json={}).json()
    app_module.run_job(again["clip_id"])
    assert calls[0] == calls[1]
    a = client.get(f"/api/clips/{first['clip_id']}").json()["recipe"]
    b = client.get(f"/api/clips/{again['clip_id']}").json()["recipe"]
    assert b["source_clip_id"] == first["clip_id"]
    assert {k: v for k, v in a.items() if k != "source_clip_id"} == \
           {k: v for k, v in b.items() if k != "source_clip_id"}


def test_tweak_prompt_changes_only_the_prompt(app_module, client, upload, monkeypatch):
    from backend.generation import video

    calls = []
    monkeypatch.setattr(video, "generate", _fake_capture(calls))
    photo = upload()
    first = client.post(f"/api/photos/{photo['id']}/animate", json={
        "scene": SCENE, "era": "Disposable 2000s", "engine": "sketch"}).json()
    app_module.run_job(first["clip_id"])
    tweaked = client.post(f"/api/clips/{first['clip_id']}/regenerate",
                          json={"prompt": "  she laughs and turns to the window  "}).json()
    app_module.run_job(tweaked["clip_id"])
    assert calls[1]["prompt"] == "she laughs and turns to the window"
    assert calls[1]["exact"] is True
    assert {k: calls[1][k] for k in ("negative_prompt", "seed", "settings")} == \
           {k: calls[0][k] for k in ("negative_prompt", "seed", "settings")}
    new_seed = client.post(f"/api/clips/{first['clip_id']}/regenerate", json={"same_seed": False}).json()
    assert client.get(f"/api/clips/{new_seed['clip_id']}").json()["recipe"]["seed"] != calls[0]["seed"]
    assert client.post(f"/api/clips/{first['clip_id']}/regenerate", json={"prompt": "  "}).status_code == 400


def test_legacy_take_without_recipe_is_marked_not_reproducible(app_module, client, upload):
    photo = upload()
    with app_module.db() as conn:
        conn.execute("INSERT INTO clips (id, photo_id, prompt, status, created_at) VALUES (?,?,?,?,?)",
                     ("legacyclip1", photo["id"], "a wave", "done", 1.0))
    r = client.get("/api/clips/legacyclip1").json()["recipe"]
    assert r["prompt"].startswith("a wave. ") and r["reproducible"] is False
