"""POST /api/clips/{id}/regenerate and the recipe shown by GET /api/clips/{id}.

test_prompts.py already checks the happy path end to end (an exact regenerate makes
the same generator call; a tweak changes only the prompt). These tests pin the rest of
the contract: which columns are copied, seed and take rules, prompt/negative-prompt
edge cases, error responses, and rows written before recipes existed.

The database is shared by the whole session, so every assertion is scoped to ids the
test created. Every take of a photo uploaded here is deleted at teardown: queued ones
would sit "ahead" of other tests' takes in ETA calculations, and the finished ones
were made by a fake generator in well under a millisecond, which would drag the
observed seconds-per-take (and so every later ETA in the session) down to zero.
"""
import json
import uuid
from pathlib import Path

import pytest

from backend.generation import prompts, style, video

SCENE = "the kite lifts off the sand"
DIRECTIONS = [
    {"name": "Nana", "action": "claps her hands", "line": "There it goes"},
    {"name": "", "action": "the dog runs past", "line": ""},
]
OCCASION = "Beach vacation"
ERA = "90s camcorder"
RECIPE_COLUMNS = ("prompt", "final_prompt", "negative_prompt", "seed", "settings", "era",
                  "occasion", "scene", "directions", "backend", "photo_id")
REMOVED_MESSAGE = "The photo for this take has been removed from the shoebox."


def _row(app_module, clip_id):
    with app_module.db() as conn:
        return conn.execute("SELECT * FROM clips WHERE id=?", (clip_id,)).fetchone()


def _clip_count(app_module, photo_id):
    with app_module.db() as conn:
        return conn.execute("SELECT COUNT(*) FROM clips WHERE photo_id=?", (photo_id,)).fetchone()[0]


@pytest.fixture()
def photos(app_module, upload):
    """Upload photos for this test; afterwards drop every take of them (see above)."""
    made = []

    def _make(**kw):
        p = upload(**kw)
        made.append(p["id"])
        return p

    yield _make
    with app_module.db() as conn:
        for pid in made:
            conn.execute("DELETE FROM clips WHERE photo_id=?", (pid,))


@pytest.fixture()
def take(client, photos):
    """A queued take with every recipe field populated."""
    photo = photos()
    r = client.post(f"/api/photos/{photo['id']}/animate", json={
        "scene": SCENE, "directions": DIRECTIONS, "occasion": OCCASION, "era": ERA,
        "engine": "sketch", "size": "small", "seconds": 3})
    assert r.status_code == 200, r.text
    return {"photo_id": photo["id"], "clip_id": r.json()["clip_id"], "batch_id": r.json()["batch_id"]}


@pytest.fixture()
def legacy_clip(app_module, photos):
    """Insert a clip row the way the app wrote them before recipes existed: no
    final_prompt, negative_prompt, seed, settings, era, directions or batch."""
    def _make(prompt="a wave", status="done", backend=None, seed=None, photo_kw=None):
        photo = photos(**(photo_kw or {}))
        cid = "lg" + uuid.uuid4().hex[:10]
        with app_module.db() as conn:
            conn.execute(
                "INSERT INTO clips (id, photo_id, filename, prompt, backend, status, created_at, seed)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (cid, photo["id"], f"{cid}.mp4" if status == "done" else None, prompt, backend,
                 status, 1.0, seed))
        return {"photo_id": photo["id"], "clip_id": cid}

    made = []

    def _tracked(**kw):
        out = _make(**kw)
        made.append(out["clip_id"])
        return out

    yield _tracked
    with app_module.db() as conn:
        for cid in made:
            conn.execute("DELETE FROM clips WHERE id=? OR source_clip_id=?", (cid, cid))


@pytest.fixture()
def generator(monkeypatch):
    """Replace the model with a recorder. The era re-encode is recorded too, so the
    fake clip bytes never reach ffmpeg."""
    calls, eras = [], []

    def fake(image_path, prompt, out_path, backend="local", **kw):
        calls.append({"image_path": image_path, "prompt": prompt, "out_path": out_path,
                      "backend": backend, **{k: kw.get(k) for k in
                                             ("negative_prompt", "seed", "exact", "settings")}})
        Path(out_path).write_bytes(b"clip")
        return out_path

    monkeypatch.setattr(video, "generate", fake)
    monkeypatch.setattr(style, "apply_era", lambda path, era: eras.append((path, era)) or True)
    calls_and_eras = type("Recorder", (), {})()
    calls_and_eras.calls, calls_and_eras.eras = calls, eras
    return calls_and_eras


def _regen(client, clip_id, **body):
    return client.post(f"/api/clips/{clip_id}/regenerate", json=body)


# ------------------------------------------------------------ exact regenerate

def test_exact_regenerate_copies_the_whole_recipe(app_module, client, take):
    r = _regen(client, take["clip_id"])
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {"batch_id", "clip_ids", "clip_id", "status"}
    assert body["status"] == "queued" and body["clip_ids"] == [body["clip_id"]]
    assert body["clip_id"] != take["clip_id"]

    old, new = _row(app_module, take["clip_id"]), _row(app_module, body["clip_id"])
    for col in RECIPE_COLUMNS:
        assert new[col] == old[col], col
    # and the copied values are the ones the original was directed with
    expected = prompts.recipe(SCENE, DIRECTIONS, OCCASION, ERA)
    assert new["final_prompt"] == expected["prompt"]
    assert new["prompt"] == expected["compiled_prompt"]
    assert new["negative_prompt"] == video.DEFAULT_NEGATIVE_PROMPT
    assert isinstance(new["seed"], int)
    assert json.loads(new["settings"])["size"] == "small"
    assert json.loads(new["settings"])["num_frames"] == 73
    assert (new["era"], new["occasion"], new["scene"]) == (ERA, OCCASION, SCENE)
    assert json.loads(new["directions"]) == DIRECTIONS
    assert new["source_clip_id"] == take["clip_id"]


def test_regenerate_makes_a_new_queued_take_in_a_new_batch(app_module, client, take):
    before = dict(_row(app_module, take["clip_id"]))
    body = _regen(client, take["clip_id"]).json()
    new = _row(app_module, body["clip_id"])
    assert new["status"] == "queued" and new["batch_id"] == body["batch_id"]
    assert body["batch_id"] != take["batch_id"]
    assert not new["kept"] and new["filename"] is None and new["error"] is None
    assert new["progress"] is None and new["started_at"] is None and new["finished_at"] is None
    assert new["created_at"] > before["created_at"]
    # the take it came from is untouched
    assert dict(_row(app_module, take["clip_id"])) == before
    assert before["source_clip_id"] is None
    # and it is reachable through the batch endpoint the UI polls
    batch = client.get(f"/api/batches/{body['batch_id']}").json()
    assert [t["id"] for t in batch["takes"]] == [body["clip_id"]]
    assert batch["takes"][0]["recipe"]["source_clip_id"] == take["clip_id"]


def test_regenerating_a_regenerated_take_points_at_its_direct_parent(app_module, client, take):
    second = _regen(client, take["clip_id"]).json()["clip_id"]
    third = _regen(client, second).json()["clip_id"]
    assert _row(app_module, third)["source_clip_id"] == second
    for col in RECIPE_COLUMNS:
        assert _row(app_module, third)[col] == _row(app_module, take["clip_id"])[col], col


@pytest.mark.parametrize("status", ["done", "failed"])
def test_finished_takes_can_be_regenerated(app_module, client, take, generator, monkeypatch, status):
    if status == "failed":
        def boom(*a, **k):
            raise ValueError("shape mismatch")
        monkeypatch.setattr(video, "generate", boom)
    app_module.run_job(take["clip_id"])
    assert _row(app_module, take["clip_id"])["status"] == status
    r = _regen(client, take["clip_id"])
    assert r.status_code == 200
    new = _row(app_module, r.json()["clip_id"])
    assert new["status"] == "queued" and new["error"] is None and new["error_detail"] is None
    assert new["seed"] == _row(app_module, take["clip_id"])["seed"]


def test_exact_regenerate_runs_with_the_same_generator_arguments(app_module, client, take, generator):
    app_module.run_job(take["clip_id"])
    again = _regen(client, take["clip_id"]).json()["clip_id"]
    app_module.run_job(again)
    first, second = generator.calls
    for key in ("image_path", "prompt", "backend", "negative_prompt", "seed", "exact", "settings"):
        assert second[key] == first[key], key
    assert second["exact"] is True
    # each take is written to its own part file, renamed to <id>.mp4 once it is finished
    assert first["out_path"] == str(app_module.CLIPS_DIR / f"{take['clip_id']}.part.mp4")
    assert second["out_path"] == str(app_module.CLIPS_DIR / f"{again}.part.mp4")
    assert (app_module.CLIPS_DIR / f"{again}.mp4").exists()
    assert not (app_module.CLIPS_DIR / f"{again}.part.mp4").exists()
    # the era is applied to the new clip as well
    assert [e for _, e in generator.eras] == [ERA, ERA]
    assert _row(app_module, again)["status"] == "done"


# ------------------------------------------------------------------- seeds

def test_same_seed_false_gives_a_new_seed_and_keeps_the_rest(app_module, client, take):
    old = _row(app_module, take["clip_id"])
    new = _row(app_module, _regen(client, take["clip_id"], same_seed=False).json()["clip_id"])
    assert isinstance(new["seed"], int) and new["seed"] != old["seed"]
    for col in RECIPE_COLUMNS:
        if col != "seed":
            assert new[col] == old[col], col


def test_only_the_first_of_several_takes_reuses_the_seed(app_module, client, take):
    old = _row(app_module, take["clip_id"])
    body = _regen(client, take["clip_id"], takes=3).json()
    assert len(body["clip_ids"]) == 3 and body["clip_id"] == body["clip_ids"][0]
    rows = [_row(app_module, cid) for cid in body["clip_ids"]]
    seeds = [r["seed"] for r in rows]
    assert seeds[0] == old["seed"]
    assert old["seed"] not in seeds[1:] and len(set(seeds)) == 3
    assert {r["batch_id"] for r in rows} == {body["batch_id"]}
    assert {r["source_clip_id"] for r in rows} == {take["clip_id"]}
    for r in rows:
        assert r["final_prompt"] == old["final_prompt"] and r["settings"] == old["settings"]


def test_several_takes_with_a_new_seed_all_differ_from_the_original(app_module, client, take):
    old = _row(app_module, take["clip_id"])
    body = _regen(client, take["clip_id"], takes=2, same_seed=False).json()
    seeds = [_row(app_module, cid)["seed"] for cid in body["clip_ids"]]
    assert old["seed"] not in seeds and len(set(seeds)) == 2


@pytest.mark.parametrize("asked,made", [(-5, 1), (0, 1), (1, 1), (2, 2), (3, 3), (4, 3), (99, 3)])
def test_takes_are_clamped_to_one_through_three(app_module, client, take, asked, made):
    before = _clip_count(app_module, take["photo_id"])
    body = _regen(client, take["clip_id"], takes=asked).json()
    assert len(body["clip_ids"]) == made == len(set(body["clip_ids"]))
    assert _clip_count(app_module, take["photo_id"]) == before + made


def test_a_stored_seed_of_zero_is_reused(app_module, client, take, generator):
    """0 is a valid seed; it must not be mistaken for 'no seed'."""
    with app_module.db() as conn:
        conn.execute("UPDATE clips SET seed=0 WHERE id=?", (take["clip_id"],))
    assert client.get(f"/api/clips/{take['clip_id']}").json()["recipe"]["reproducible"] is True
    new_id = _regen(client, take["clip_id"]).json()["clip_id"]
    assert _row(app_module, new_id)["seed"] == 0
    app_module.run_job(new_id)
    assert generator.calls[-1]["seed"] == 0
    assert _row(app_module, new_id)["seed"] == 0


# ------------------------------------------------------------ tweaked prompt

def test_tweaked_prompt_is_stored_as_compiled_and_final(app_module, client, take):
    old = _row(app_module, take["clip_id"])
    tweak = "Nana laughs and points at the sky"
    new = _row(app_module, _regen(client, take["clip_id"], prompt=f"  {tweak}\n").json()["clip_id"])
    assert new["prompt"] == tweak and new["final_prompt"] == tweak
    # everything that isn't the prompt is carried over
    for col in RECIPE_COLUMNS:
        if col not in ("prompt", "final_prompt"):
            assert new[col] == old[col], col
    recipe = client.get(f"/api/clips/{new['id']}").json()["recipe"]
    assert recipe["prompt"] == recipe["compiled_prompt"] == tweak
    assert recipe["reproducible"] is True


def test_tweaked_prompt_reaches_the_generator_verbatim(app_module, client, take, generator):
    old = _row(app_module, take["clip_id"])
    tweak = "Nana laughs. The kite dips, then climbs"
    new_id = _regen(client, take["clip_id"], prompt=tweak).json()["clip_id"]
    app_module.run_job(new_id)
    (call,) = generator.calls
    assert call["prompt"] == tweak  # no motion suffix, no era phrase, nothing appended
    assert video.DEFAULT_MOTION_PROMPT not in call["prompt"]
    assert call["exact"] is True
    assert call["seed"] == old["seed"]
    assert call["negative_prompt"] == old["negative_prompt"]
    assert call["settings"] == json.loads(old["settings"])
    assert call["backend"] == "local"
    assert generator.eras and generator.eras[0][1] == ERA  # the era look still applies


def test_tweaked_take_regenerates_exactly_with_its_tweak(app_module, client, take):
    tweak = "only the kite moves"
    tweaked = _regen(client, take["clip_id"], prompt=tweak).json()["clip_id"]
    again = _row(app_module, _regen(client, tweaked).json()["clip_id"])
    assert again["prompt"] == tweak and again["final_prompt"] == tweak
    assert again["source_clip_id"] == tweaked


@pytest.mark.parametrize("wrap", ["{}", "  {}", "{}\n", "\t {} \n"])
def test_prompt_equal_to_the_original_after_stripping_is_not_a_tweak(app_module, client, take, wrap):
    old = _row(app_module, take["clip_id"])
    assert old["prompt"] != old["final_prompt"]  # otherwise this test would prove nothing
    new = _row(app_module, _regen(client, take["clip_id"],
                                  prompt=wrap.format(old["final_prompt"])).json()["clip_id"])
    # a tweak would have overwritten the compiled prompt with the final prompt
    assert new["prompt"] == old["prompt"]
    assert new["final_prompt"] == old["final_prompt"]


def test_tweak_can_be_combined_with_a_new_seed_and_more_takes(app_module, client, take):
    old = _row(app_module, take["clip_id"])
    body = _regen(client, take["clip_id"], prompt="waves roll in", same_seed=False, takes=2).json()
    rows = [_row(app_module, cid) for cid in body["clip_ids"]]
    assert all(r["final_prompt"] == "waves roll in" == r["prompt"] for r in rows)
    assert old["seed"] not in [r["seed"] for r in rows]


@pytest.mark.parametrize("blank", ["", "   ", "\n\t "])
def test_empty_prompt_is_refused(app_module, client, take, blank):
    before = _clip_count(app_module, take["photo_id"])
    r = _regen(client, take["clip_id"], prompt=blank)
    assert r.status_code == 400
    assert r.json()["detail"] == "The prompt is empty. Write what should happen, then try again."
    assert _clip_count(app_module, take["photo_id"]) == before  # nothing was queued


def test_null_prompt_means_exact(app_module, client, take):
    old = _row(app_module, take["clip_id"])
    new = _row(app_module, _regen(client, take["clip_id"], prompt=None).json()["clip_id"])
    assert (new["prompt"], new["final_prompt"]) == (old["prompt"], old["final_prompt"])


# ----------------------------------------------------------- negative prompt

def test_negative_prompt_override_is_stored_and_used(app_module, client, take, generator):
    old = _row(app_module, take["clip_id"])
    new_id = _regen(client, take["clip_id"], negative_prompt="  blurry, cartoon \n").json()["clip_id"]
    new = _row(app_module, new_id)
    assert new["negative_prompt"] == "blurry, cartoon"
    assert (new["final_prompt"], new["seed"], new["settings"]) == \
           (old["final_prompt"], old["seed"], old["settings"])
    assert client.get(f"/api/clips/{new_id}").json()["recipe"]["negative_prompt"] == "blurry, cartoon"
    app_module.run_job(new_id)
    assert generator.calls[-1]["negative_prompt"] == "blurry, cartoon"


def test_empty_negative_prompt_means_none_at_all(app_module, client, take, generator):
    """An empty string is a deliberate choice (no negative prompt), not 'use the default'."""
    new_id = _regen(client, take["clip_id"], negative_prompt="").json()["clip_id"]
    assert _row(app_module, new_id)["negative_prompt"] == ""
    assert client.get(f"/api/clips/{new_id}").json()["recipe"]["negative_prompt"] == ""
    app_module.run_job(new_id)
    assert generator.calls[-1]["negative_prompt"] == ""


def test_whitespace_negative_prompt_is_stored_empty(app_module, client, take):
    new_id = _regen(client, take["clip_id"], negative_prompt="   ").json()["clip_id"]
    assert _row(app_module, new_id)["negative_prompt"] == ""


def test_null_negative_prompt_keeps_the_takes_own(app_module, client, take):
    custom = _regen(client, take["clip_id"], negative_prompt="grainy").json()["clip_id"]
    again = _regen(client, custom, negative_prompt=None).json()["clip_id"]
    assert _row(app_module, again)["negative_prompt"] == "grainy"
    emptied = _regen(client, take["clip_id"], negative_prompt="").json()["clip_id"]
    assert _row(app_module, _regen(client, emptied).json()["clip_id"])["negative_prompt"] == ""


def test_real_generate_keeps_an_empty_negative_prompt(monkeypatch):
    """The entry point must not turn '' back into the default before the backend sees it."""
    seen = {}

    def fake_local(image_path, prompt, out_path, settings, on_stage, report, negative_prompt, seed):
        seen.update(negative_prompt=negative_prompt, prompt=prompt, seed=seed)
        return out_path

    monkeypatch.setattr(video, "_generate_local", fake_local)
    video.generate("in.jpg", "as written", "out.mp4", "local", negative_prompt="", seed=7, exact=True)
    assert seen == {"negative_prompt": "", "prompt": "as written", "seed": 7}


# ------------------------------------------------------------------- errors

def test_unknown_clip_is_404(client):
    r = _regen(client, "nosuchclip00")
    assert r.status_code == 404 and r.json()["detail"] == "clip not found"
    assert client.get("/api/clips/nosuchclip00").status_code == 404


def test_takes_of_a_set_aside_photo_are_gone_with_it(app_module, client, take):
    """Setting a photo aside removes its derivatives, so its takes can't be regenerated."""
    assert client.delete(f"/api/photos/{take['photo_id']}").status_code == 200
    r = _regen(client, take["clip_id"])
    assert r.status_code == 404
    assert _clip_count(app_module, take["photo_id"]) == 0


def test_clip_whose_photo_was_set_aside_is_404_until_restored(app_module, client, take):
    # Set the photo aside without going through DELETE, which would remove the clip row
    # too: this is the state the guard in regenerate exists for.
    with app_module.db() as conn:
        conn.execute("UPDATE photos SET removed_at=? WHERE id=?", (123.0, take["photo_id"]))
    try:
        before = _clip_count(app_module, take["photo_id"])
        for body in ({}, {"prompt": "something new"}, {"same_seed": False, "takes": 3}):
            r = _regen(client, take["clip_id"], **body)
            assert r.status_code == 404 and r.json()["detail"] == REMOVED_MESSAGE
        assert _clip_count(app_module, take["photo_id"]) == before  # nothing queued
    finally:
        assert client.post(f"/api/photos/{take['photo_id']}/restore").status_code == 200
    assert _regen(client, take["clip_id"]).status_code == 200


def test_clip_whose_photo_row_is_gone_is_404(app_module, client):
    cid = "or" + uuid.uuid4().hex[:10]
    with app_module.db() as conn:
        conn.execute("INSERT INTO clips (id, photo_id, prompt, status, created_at) VALUES (?,?,?,?,?)",
                     (cid, "nophoto" + uuid.uuid4().hex[:5], "x", "done", 1.0))
    try:
        r = _regen(client, cid)
        assert r.status_code == 404 and r.json()["detail"] == REMOVED_MESSAGE
    finally:
        with app_module.db() as conn:
            conn.execute("DELETE FROM clips WHERE id=?", (cid,))


def test_wrongly_typed_body_is_422(client, take):
    assert _regen(client, take["clip_id"], takes="many").status_code == 422
    assert _regen(client, take["clip_id"], prompt=["a", "list"]).status_code == 422


# ------------------------------------------------------------- legacy rows

def test_legacy_recipe_is_reconstructed_and_not_reproducible(client, legacy_clip):
    lg = legacy_clip(prompt="a wave")
    recipe = client.get(f"/api/clips/{lg['clip_id']}").json()["recipe"]
    assert recipe == {
        "compiled_prompt": "a wave",
        "prompt": video.build_prompt("a wave"),
        "negative_prompt": video.DEFAULT_NEGATIVE_PROMPT,
        "seed": None,
        "settings": None,
        "era": None,
        "era_filter": None,
        "era_applied": None,
        "era_problem": None,
        "stepped_down_from": None,
        "sound": None,
        "made_with_era": None,
        "look_changeable": True,
        "occasion": None,
        "scene": None,
        "directions": [],
        "source_clip_id": None,
        "reproducible": False,
    }


def test_legacy_take_regenerates_and_gets_a_full_recipe(app_module, client, legacy_clip, generator,
                                                        monkeypatch):
    monkeypatch.delenv("VIDEO_BACKEND", raising=False)
    lg = legacy_clip(prompt="a wave", photo_kw={"size": (48, 64), "color": (9, 8, 7)})
    r = _regen(client, lg["clip_id"])
    assert r.status_code == 200, r.text
    new = _row(app_module, r.json()["clip_id"])
    assert new["prompt"] == "a wave"
    assert new["final_prompt"] == video.build_prompt("a wave")
    assert new["negative_prompt"] == video.DEFAULT_NEGATIVE_PROMPT
    assert isinstance(new["seed"], int)  # there was none to reuse
    assert new["source_clip_id"] == lg["clip_id"]
    # settings are filled in: the defaults, oriented like the photo (portrait here)
    settings = json.loads(new["settings"])
    assert settings == video.resolve_settings((48, 64), "local", size="standard", seconds=5)
    assert (settings["width"], settings["height"]) == (480, 704)

    recipe = client.get(f"/api/clips/{new['id']}").json()["recipe"]
    assert recipe["reproducible"] is True and recipe["settings"] == settings

    app_module.run_job(new["id"])
    (call,) = generator.calls
    assert call["exact"] is True and call["prompt"] == video.build_prompt("a wave")
    assert call["seed"] == new["seed"] and call["settings"] == settings
    assert _row(app_module, new["id"])["status"] == "done"
    # the legacy row itself is left as it was
    old = _row(app_module, lg["clip_id"])
    assert old["final_prompt"] is None and old["seed"] is None and old["settings"] is None


def test_legacy_take_run_directly_gets_the_motion_suffix_added_by_the_generator(
        app_module, legacy_clip, generator):
    """A queued row from before recipes: run_job passes the bare prompt with exact=False."""
    lg = legacy_clip(prompt="a wave", status="queued")
    app_module.run_job(lg["clip_id"])
    (call,) = generator.calls
    assert call["prompt"] == "a wave" and call["exact"] is False
    assert call["seed"] is None and call["settings"] is None and call["negative_prompt"] is None


@pytest.mark.parametrize("prompt", [None, ""])
def test_legacy_take_without_any_prompt_regenerates_with_the_default_motion(
        app_module, client, legacy_clip, prompt):
    lg = legacy_clip(prompt=prompt)
    recipe = client.get(f"/api/clips/{lg['clip_id']}").json()["recipe"]
    assert recipe["compiled_prompt"] == "" and recipe["prompt"] == video.BARE_MOTION_PROMPT
    r = _regen(client, lg["clip_id"])
    assert r.status_code == 200
    assert _row(app_module, r.json()["clip_id"])["final_prompt"] == video.BARE_MOTION_PROMPT


def test_legacy_take_can_be_tweaked(app_module, client, legacy_clip):
    lg = legacy_clip(prompt="a wave")
    new = _row(app_module, _regen(client, lg["clip_id"], prompt="a slow wave").json()["clip_id"])
    assert new["prompt"] == new["final_prompt"] == "a slow wave"
    assert json.loads(new["settings"])["backend"] == "local"


def test_legacy_take_with_a_seed_but_no_final_prompt(app_module, client, legacy_clip):
    lg = legacy_clip(prompt="a wave", seed=4242)
    assert client.get(f"/api/clips/{lg['clip_id']}").json()["recipe"]["reproducible"] is False
    new = _row(app_module, _regen(client, lg["clip_id"]).json()["clip_id"])
    assert new["seed"] == 4242


def test_legacy_fal_take_gets_cloud_settings(app_module, client, legacy_clip, monkeypatch):
    monkeypatch.delenv("FAL_MODEL", raising=False)
    lg = legacy_clip(prompt="a wave", backend="fal")
    new = _row(app_module, _regen(client, lg["clip_id"]).json()["clip_id"])
    assert new["backend"] == "fal"
    assert json.loads(new["settings"]) == {"backend": "fal", "model": "fal-ai/wan/v2.2-a14b/image-to-video", "seconds": 5}


def test_legacy_take_without_backend_follows_the_configured_default(app_module, client, legacy_clip,
                                                                   monkeypatch):
    monkeypatch.setenv("VIDEO_BACKEND", "fal")
    lg = legacy_clip(prompt="a wave")
    new = _row(app_module, _regen(client, lg["clip_id"]).json()["clip_id"])
    assert new["backend"] == "fal"  # resolved once, when the new take is queued
    assert json.loads(new["settings"])["backend"] == "fal"


# ------------------------------------------------------------- recipe object

RECIPE_KEYS = {"made_with_era", "look_changeable", "compiled_prompt", "prompt", "negative_prompt", "seed", "settings", "era",
               "era_filter", "era_applied", "era_problem", "stepped_down_from", "sound", "occasion", "scene", "directions",
               "source_clip_id", "reproducible"}


def test_clip_detail_recipe_has_every_field(app_module, client, take):
    body = client.get(f"/api/clips/{take['clip_id']}").json()
    assert body["id"] == take["clip_id"] and body["status"] == "queued"
    recipe = body["recipe"]
    assert set(recipe) == RECIPE_KEYS
    expected = prompts.recipe(SCENE, DIRECTIONS, OCCASION, ERA)
    row = _row(app_module, take["clip_id"])
    assert recipe["compiled_prompt"] == expected["compiled_prompt"] == body["prompt"]
    assert recipe["prompt"] == expected["prompt"]
    assert recipe["prompt"] == (
        'Nana claps her hands. Nana says "There it goes". The dog runs past. '
        "The kite lifts off the sand. Waves lap the shore, umbrellas flutter. "
        f"{video.STAY_PUT} 1990s camcorder footage, tape softness. {video.CLOSING}")
    assert recipe["negative_prompt"] == video.DEFAULT_NEGATIVE_PROMPT
    assert recipe["seed"] == row["seed"] and 0 <= recipe["seed"] < 2**31
    assert recipe["settings"] == body["settings"] == json.loads(row["settings"])
    assert recipe["settings"] == {
        "backend": "local", "model": recipe["settings"]["model"], "size": "small", "seconds": 3,
        "width": 512, "height": 352, "num_frames": 73,
        "num_inference_steps": recipe["settings"]["num_inference_steps"], "fps": 24}
    assert recipe["era"] == ERA == body["era"]
    assert recipe["era_filter"] == style.ERA_FILTERS[ERA]
    assert recipe["occasion"] == OCCASION == body["occasion"]
    assert recipe["scene"] == SCENE
    assert recipe["directions"] == DIRECTIONS
    assert recipe["source_clip_id"] is None
    assert recipe["reproducible"] is True


def test_recipe_without_an_era_has_no_filter(client, photos):
    photo = photos()
    cid = client.post(f"/api/photos/{photo['id']}/animate",
                      json={"prompt": "she waves", "engine": "sketch"}).json()["clip_id"]
    recipe = client.get(f"/api/clips/{cid}").json()["recipe"]
    assert recipe["era"] is None and recipe["era_filter"] is None
    assert recipe["occasion"] is None and recipe["scene"] == "" and recipe["directions"] == []
    assert recipe["compiled_prompt"] == "she waves"
    assert recipe["prompt"] == f"She waves. {video.DEFAULT_MOTION_PROMPT}"


@pytest.mark.parametrize("era", list(style.ERA_FILTERS))
def test_recipe_era_filter_is_the_ffmpeg_chain_for_that_era(client, photos, era):
    photo = photos()
    cid = client.post(f"/api/photos/{photo['id']}/animate",
                      json={"scene": "x", "era": era, "engine": "sketch"}).json()["clip_id"]
    assert client.get(f"/api/clips/{cid}").json()["recipe"]["era_filter"] == style.ERA_FILTERS[era]


def test_recipe_with_an_era_the_app_no_longer_knows(client, photos):
    photo = photos()
    cid = client.post(f"/api/photos/{photo['id']}/animate",
                      json={"scene": "x", "era": "Daguerreotype", "engine": "sketch"}).json()["clip_id"]
    recipe = client.get(f"/api/clips/{cid}").json()["recipe"]
    assert recipe["era"] == "Daguerreotype" and recipe["era_filter"] is None


def test_recipe_is_the_same_wherever_the_clip_is_shown(app_module, client, take, generator):
    app_module.run_job(take["clip_id"])
    detail = client.get(f"/api/clips/{take['clip_id']}").json()
    in_batch = client.get(f"/api/batches/{take['batch_id']}").json()["takes"][0]
    assert detail["recipe"] == in_batch["recipe"]
    assert detail["status"] == "done" and detail["url"] == f"/media/clips/{take['clip_id']}.mp4"
    assert detail["eta_seconds"] is None and detail["progress"] == 1


def test_recipe_becomes_not_reproducible_only_when_prompt_or_seed_is_missing(app_module, client, take):
    get = lambda: client.get(f"/api/clips/{take['clip_id']}").json()["recipe"]["reproducible"]
    assert get() is True
    with app_module.db() as conn:
        conn.execute("UPDATE clips SET settings=NULL, negative_prompt=NULL WHERE id=?", (take["clip_id"],))
    assert get() is True
    with app_module.db() as conn:
        conn.execute("UPDATE clips SET seed=NULL WHERE id=?", (take["clip_id"],))
    assert get() is False
