"""Takes after a choice is made (specs 2027-01-01_2115 and _2116): the space unkept ones use,
clearing them without ever touching a kept clip, and getting back to them from the print."""
import pytest

from tests.test_api_photos import animate, clip_rows, fake_video, listed, new_photo, original_path  # noqa: F401


@pytest.fixture()
def takes(app_module, client, fake_video):  # noqa: F811
    """takes(n, keep=index or None) -> (photo id, clip ids), each file 1000 bytes."""
    def _make(n=3, keep=None, photo=None):
        pid = photo or new_photo(client)["id"]
        ids = animate(client, pid, takes=n)["clip_ids"]
        for cid in ids:
            app_module.run_job(cid)
            (app_module.CLIPS_DIR / f"{cid}.mp4").write_bytes(b"x" * 1000)
            (app_module.CLIPS_DIR / f"{cid}.plain.mp4").unlink(missing_ok=True)
        if keep is not None:
            assert client.post(f"/api/clips/{ids[keep]}/keep").status_code == 200
        return pid, ids
    return _make


def unkept(client):
    return client.get("/api/takes/unkept").json()


def clear(client, ids, count=None):
    return client.post("/api/takes/clear", json={"clip_ids": ids, "confirm_count": len(ids) if count is None else count})


def files(app_module, ids):
    return [(app_module.CLIPS_DIR / f"{c}.mp4").exists() for c in ids]


def test_unkept_takes_are_listed_in_two_groups_with_their_size(app_module, client, takes):
    before = unkept(client)
    _, a = takes(3, keep=1)
    _, b = takes(2)
    now = unkept(client)
    assert set(now["left_over"]["clip_ids"]) - set(before["left_over"]["clip_ids"]) == {a[0], a[2]}
    assert set(now["undecided"]["clip_ids"]) - set(before["undecided"]["clip_ids"]) == set(b)
    assert now["count"] - before["count"] == 4 and now["bytes"] - before["bytes"] == 4000
    assert now["left_over"]["bytes"] - before["left_over"]["bytes"] == 2000
    # saved copies made from a take count as its space
    app_module.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (app_module.EXPORTS_DIR / f"{a[0]}-abc.mp4").write_bytes(b"y" * 50)
    assert unkept(client)["bytes"] - now["bytes"] == 50


def test_a_batch_still_being_made_and_a_removed_photo_are_not_listed(app_module, client, takes):
    pid, ids = takes(2)
    with app_module.db() as conn:
        conn.execute("UPDATE clips SET status='generating' WHERE id=?", (ids[1],))
    assert ids[0] not in unkept(client)["undecided"]["clip_ids"]
    with app_module.db() as conn:
        conn.execute("UPDATE clips SET status='done' WHERE id=?", (ids[1],))
    assert ids[0] in unkept(client)["undecided"]["clip_ids"]
    with app_module.db() as conn:
        conn.execute("UPDATE photos SET removed_at=1 WHERE id=?", (pid,))
    assert ids[0] not in unkept(client)["undecided"]["clip_ids"]


def test_clearing_removes_those_takes_and_nothing_else(app_module, client, takes):
    pid, ids = takes(3, keep=1)
    _, other = takes(2)
    r = clear(client, [ids[0], ids[2]])
    assert r.status_code == 200
    assert r.json() == {"ok": True, "cleared": 2, "bytes_freed": 2000, "files_left_behind": 0}
    assert files(app_module, ids) == [False, True, False] and files(app_module, other) == [True, True]
    assert [c["id"] for c in clip_rows(app_module, pid)] == [ids[1]]
    assert listed(client, pid)["kept_clip"]["id"] == ids[1] and original_path(app_module, pid).exists()


@pytest.mark.parametrize("spoil", ["kept", "unknown", "busy", "pending", "count", "nothing"])
def test_clearing_is_all_or_nothing(app_module, client, takes, spoil):
    _, ids = takes(3)
    ask, count = list(ids), None
    if spoil == "kept":
        client.post(f"/api/clips/{ids[2]}/keep")
    elif spoil == "unknown":
        ask.append("nosuchtake")
    elif spoil == "busy":
        app_module._sound_jobs.add(ids[1])
    elif spoil == "pending":
        with app_module.db() as conn:
            conn.execute("UPDATE clips SET status='queued' WHERE id=?", (ids[1],))
    elif spoil == "count":
        count = 2
    else:
        ask = []
    try:
        r = clear(client, ask, count)
    finally:
        app_module._sound_jobs.discard(ids[1])
    assert r.status_code == (400 if spoil == "nothing" else 409)
    assert files(app_module, ids) == [True] * 3
    with app_module.db() as conn:
        assert conn.execute(f"SELECT COUNT(*) FROM clips WHERE id IN ('{ids[0]}','{ids[1]}','{ids[2]}')").fetchone()[0] == 3
        conn.execute("UPDATE clips SET status='done' WHERE id=?", (ids[1],))


def test_ids_listed_twice_count_once(app_module, client, takes):
    _, ids = takes(2)
    assert clear(client, [ids[0], ids[0]], 2).status_code == 409
    assert clear(client, [ids[0], ids[0]], 1).json()["cleared"] == 1
    assert files(app_module, ids) == [False, True]
