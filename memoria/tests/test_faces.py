"""The people in a photo (specs 2027-01-01_2200 to _2202): renaming one, numbering them from
left to right, and reading the picture the way the rest of the app does, HEIC included."""
import pytest

from tests.test_api_photos import animate, clip_rows, new_photo


@pytest.fixture()
def people(app_module, client):
    """people([(name, left), ...]) -> a photo with those faces already found."""
    def _make(*faces):
        pid = new_photo(client)["id"]
        with app_module.db() as conn:
            for i, (name, left) in enumerate(faces):
                conn.execute("INSERT INTO faces (photo_id, idx, name, l, t, w, h) VALUES (?,?,?,?,?,?,?)",
                             (pid, i, name, left, 10, 10, 20))
        return pid
    return _make


def rename(client, pid, idx, name):
    return client.patch(f"/api/photos/{pid}/faces/{idx}", json={"name": name})


def names(client, pid):
    return [f["name"] for f in client.get(f"/api/photos/{pid}/faces").json()]


def test_rename_one_face_and_no_other(app_module, client, people):
    pid, other = people(("Person 1", 10), ("Person 2", 50)), people(("Person 1", 10))
    r = rename(client, pid, 1, "  Grandma   Rose ")
    assert r.status_code == 200 and r.json() == {"idx": 1, "name": "Grandma Rose"}
    assert names(client, pid) == ["Person 1", "Grandma Rose"] and names(client, other) == ["Person 1"]


def test_the_new_name_is_what_the_next_take_is_told(app_module, client, people):
    pid = people(("Person 1", 10))
    old = animate(client, pid, directions=[{"name": "Person 1", "action": "waves"}])["clip_id"]
    rename(client, pid, 0, "Danny")
    who = names(client, pid)[0]
    new = animate(client, pid, directions=[{"name": who, "action": "waves"}])["clip_id"]
    prompts = {c["id"]: c["prompt"] for c in clip_rows(app_module, pid)}
    assert "Danny" in prompts[new] and "Person 1" in prompts[old] and "Danny" not in prompts[old]


@pytest.mark.parametrize("name, status", [("", 400), ("   ", 400), ("x" * 61, 400), ("gran", 409), ("Gran ", 409)])
def test_names_that_are_refused(client, people, name, status):
    pid = people(("Person 1", 10), ("Gran", 50))
    assert rename(client, pid, 0, name).status_code == status
    assert names(client, pid) == ["Person 1", "Gran"]


def test_a_face_keeps_its_own_name_in_another_case(client, people):
    pid = people(("gran", 10))
    assert rename(client, pid, 0, "Gran").json()["name"] == "Gran"


def test_no_such_face_or_photo_is_404(app_module, client, people):
    pid = people(("Person 1", 10))
    nobody = new_photo(client)["id"]
    with app_module.db() as conn:
        conn.execute("INSERT INTO faces (photo_id, idx) VALUES (?, -1)", (nobody,))
    for p, i in ((pid, 1), (pid, -1), (nobody, -1), (nobody, 0), ("nosuchphoto", 0)):
        assert rename(client, p, i, "Gran").status_code == 404
    client.delete(f"/api/photos/{pid}")
    assert rename(client, pid, 0, "Gran").status_code == 404
