"""The people in a photo (specs 2027-01-01_2200 to _2202): renaming one, numbering them from
left to right, and reading the picture the way the rest of the app does, HEIC included."""
import io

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


# ------------------------------------------------------------- left to right

@pytest.fixture()
def detector(app_module, monkeypatch):
    """A stand-in face detector: `found` holds the boxes it reports, `seen` the pictures it got."""
    import sys
    import types
    state = types.SimpleNamespace(found=[], seen=[])

    class FaceAnalysis:
        def __init__(self, **kw):
            pass

        def prepare(self, **kw):
            pass

        def get(self, img):
            state.seen.append(img)
            return [types.SimpleNamespace(bbox=b) for b in state.found]
    monkeypatch.setitem(sys.modules, "insightface", types.ModuleType("insightface"))
    monkeypatch.setitem(sys.modules, "insightface.app", types.SimpleNamespace(FaceAnalysis=FaceAnalysis))
    monkeypatch.setattr(app_module, "_fa_cache", {})
    return state


def boxes(client, pid):
    return [(f["idx"], f["name"], round(f["l"])) for f in client.get(f"/api/photos/{pid}/faces").json()]


def test_new_faces_are_numbered_from_left_to_right(client, detector):
    pid = new_photo(client)["id"]  # 64 x 48
    detector.found = [(48, 10, 60, 30), (2, 10, 12, 30), (20, 30, 40, 46), (20, 2, 40, 18)]
    want = [(0, "Person 1", 3), (1, "Person 2", 31), (2, "Person 3", 31), (3, "Person 4", 75)]
    assert boxes(client, pid) == want == boxes(client, pid)
    assert client.get(f"/api/photos/{pid}/faces").json()[1]["t"] < 10  # above comes first


def test_a_photo_looked_at_before_is_renumbered_once(client, people):
    pid = people(("Person 1", 70), ("Person 2", 5), ("Person 3", 40))
    want = [(0, "Person 1", 5), (1, "Person 2", 40), (2, "Person 3", 70)]
    assert boxes(client, pid) == want == boxes(client, pid)


def test_a_photo_with_a_renamed_face_is_left_alone(client, people):
    pid = people(("Person 1", 70), ("Gran", 5))
    assert boxes(client, pid) == [(0, "Person 1", 70), (1, "Gran", 5)]


def test_a_photo_with_nobody_in_it_stays_remembered(app_module, client, detector):
    pid = new_photo(client)["id"]
    assert boxes(client, pid) == [] == boxes(client, pid)
    assert len(detector.seen) == 1


# --------------------------------------------- the pixels the detector is given

def painted(app_module, tmp_path, name="a.png", fmt="PNG", exif=None, head=b""):
    """A 4 x 2 photo: pure red at the left half, pure blue at the right."""
    from PIL import Image
    im = Image.new("RGB", (4, 2), (255, 0, 0))
    im.paste((0, 0, 255), (2, 0, 4, 2))
    buf = io.BytesIO()
    im.save(buf, fmt, **({"exif": exif} if exif else {}))
    path = tmp_path / name
    path.write_bytes(head + buf.getvalue())
    return path


def test_the_detector_gets_blue_green_red(app_module, tmp_path):
    px = app_module._face_pixels(painted(app_module, tmp_path))
    assert px.shape == (2, 4, 3) and px.flags["C_CONTIGUOUS"] and px.dtype.name == "uint8"
    assert px[0, 0].tolist() == [0, 0, 255] and px[0, 3].tolist() == [255, 0, 0]


def test_a_photo_stored_sideways_is_looked_at_upright(app_module, tmp_path):
    from PIL import Image
    exif = Image.Exif()
    exif[0x0112] = 6  # turn a quarter clockwise to show
    px = app_module._face_pixels(painted(app_module, tmp_path, exif=exif.tobytes()))
    assert px.shape == (4, 2, 3)
    assert px[0, 0].tolist() == [0, 0, 255] and px[3, 0].tolist() == [255, 0, 0]


def test_a_photo_that_cannot_be_read_is_not_remembered_as_empty(app_module, client, detector, monkeypatch):
    pid = new_photo(client)["id"]
    real = app_module._face_pixels
    monkeypatch.setattr(app_module, "_face_pixels", lambda path: None)
    assert boxes(client, pid) == [] and detector.seen == []
    monkeypatch.setattr(app_module, "_face_pixels", real)
    detector.found = [(0, 0, 32, 24)]
    assert boxes(client, pid) == [(0, "Person 1", 0)]


def test_a_broken_file_gives_no_pixels(app_module, tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not a picture")
    assert app_module._face_pixels(bad) is None
