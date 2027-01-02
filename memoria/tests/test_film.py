"""One film of an album's kept clips (spec 2027-01-01_2212). The clips are made here with
ffmpeg: flat colours, so where each one sits in the film can be read off its frames."""
import re
import subprocess

import pytest

from backend.generation import export, film
from tests.test_export import describe, frame, kept, sources, tag  # noqa: F401


@pytest.fixture(scope="module")
def more(sources, tmp_path_factory):  # noqa: F811
    """Coloured two-second clips of the usual size: one with sound, two without, one upright."""
    root = tmp_path_factory.mktemp("film-sources")
    for name, colour, size, sound in (("red", "red", "704x480", True), ("green", "green", "704x480", False),
                                      ("blue", "blue", "704x480", False), ("tall", "yellow", "480x704", False)):
        path = root / f"{name}.mp4"
        cmd = ["-y", "-f", "lavfi", "-i", f"color=c={colour}:size={size}:rate=24:duration=2"]
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-c:a", "aac", "-shortest"] if sound else ["-an"]
        subprocess.run([film._ffmpeg_exe(), *cmd, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
                       check=True, capture_output=True, timeout=60)
        sources[name] = path
    return sources


@pytest.fixture()
def album(app_module, client, kept, more):  # noqa: F811
    """album(("red", 1990), ("green", None, True), ...) -> (album id, [photo and clip ids])."""
    ids = []

    def _make(*prints, name="Christmas 1990"):
        album_id = client.post("/api/albums", json={"name": name}).json()["id"]
        ids.append(album_id)
        made = []
        for source, year, *tender in prints:
            k = kept(source, tender=bool(tender and tender[0]))
            with app_module.db() as conn:
                conn.execute("UPDATE photos SET album_id=?, taken_at=? WHERE id=?",
                             (album_id, (year - 1970) * 31_557_600 if year else None, k["photo_id"]))
            made.append(k)
        return album_id, made
    yield _make
    for album_id in ids:
        client.delete(f"/api/albums/{album_id}")
    for f in film_files(app_module):
        f.unlink()


def colour(data, tmp_path, second):
    r, g, b = frame(data, tmp_path, index=int(second * 24)).convert("RGB").getpixel((352, 240))
    return {(1, 0, 0): "red", (0, 1, 0): "green", (0, 0, 1): "blue", (1, 1, 0): "yellow", (0, 0, 0): "black"}[
        (int(r > 90), int(g > 90), int(b > 90))]


def volume(data, tmp_path, start):
    """Mean loudness, in dB, of half a second from `start`."""
    path = tmp_path / "heard.mp4"
    path.write_bytes(data)
    said = subprocess.run([film._ffmpeg_exe(), "-ss", str(start), "-t", "0.5", "-i", str(path), "-af", "volumedetect",
                           "-f", "null", "-"], capture_output=True, text=True, timeout=60).stderr
    return float(re.search(r"mean_volume: (-?[\d.]+) dB", said).group(1))


def film_files(app_module):
    return list(app_module.EXPORTS_DIR.glob("film-*"))


def test_a_film_in_date_order_with_sound_where_there_was_some(app_module, client, album, tmp_path):
    album_id, made = album(("green", None), ("red", 1990), ("blue", 1985))
    stored = [m["path"].read_bytes() for m in made]
    assert client.get(f"/api/albums/{album_id}/film/plan").json() == {"clips": 3, "tender": 0, "missing": 0}
    r = client.get(f"/api/albums/{album_id}/film")
    assert r.status_code == 200 and r.headers["content-type"] == "video/mp4"
    assert 'filename="Christmas 1990.mp4"' in r.headers["content-disposition"]
    said = describe(r.content, tmp_path)
    assert "704x480" in said and "Audio: aac" in said
    path = tmp_path / "film.mp4"
    path.write_bytes(r.content)
    assert film.look(str(path))["seconds"] == pytest.approx(6, abs=0.15)
    # 1985, 1990, then the one with no date
    assert [colour(r.content, tmp_path, s) for s in (0.5, 1.8, 2.3, 3.5, 4.3, 5.7)] == ["blue"] * 2 + ["red"] * 2 + ["green"] * 2
    assert volume(r.content, tmp_path, 3) > -40 and volume(r.content, tmp_path, 1) < -80 and volume(r.content, tmp_path, 5) < -80
    assert tag(said, "title") == "Christmas 1990" and "AI-generated" in tag(said, "comment")
    assert [m["path"].read_bytes() for m in made] == stored


def test_a_film_of_silent_clips_has_no_sound_track(client, album, tmp_path):
    album_id, _ = album(("green", 1990), ("blue", 1991))
    assert "Audio:" not in describe(client.get(f"/api/albums/{album_id}/film").content, tmp_path)


def test_another_shape_is_shown_whole_on_black(client, album, tmp_path):
    album_id, _ = album(("blue", 1980), ("tall", 1981), ("green", 1982))
    data = client.get(f"/api/albums/{album_id}/film").content
    img = frame(data, tmp_path, index=int(3 * 24)).convert("RGB")
    assert img.size == (704, 480)
    yellow = lambda px: px[0] > 150 and px[1] > 150 and px[2] < 90
    black = lambda px: max(px) < 40
    assert yellow(img.getpixel((352, 5))) and yellow(img.getpixel((352, 474)))   # top to bottom
    assert black(img.getpixel((60, 100))) and black(img.getpixel((640, 100)))    # and bars beside it
    wide = [x for x in range(704) if yellow(img.getpixel((x, 100)))]
    assert len(wide) / 480 == pytest.approx(480 / 704, abs=0.03)                 # not stretched


def test_every_part_carries_the_visible_line(client, album, tmp_path):
    album_id, _ = album(("blue", 1980), ("green", 1981))
    data = client.get(f"/api/albums/{album_id}/film").content
    for second in (1, 3):
        img = frame(data, tmp_path, index=second * 24).convert("L")
        low, high = img.crop((450, 440, 704, 480)).getextrema()
        assert high - low > 100
        low, high = img.crop((0, 0, 250, 40)).getextrema()
        assert high - low < 20


def test_the_lines_people_say_are_drawn_in(app_module, client, album, monkeypatch):
    album_id, made = album(("blue", 1980), ("green", 1981))
    with app_module.db() as conn:
        conn.execute("UPDATE clips SET directions=?, prompt=? WHERE id=?",
                     ('[{"name": "Gran", "action": "", "line": "Mind the step"}]', 'Gran says "Mind the step"', made[0]["clip_id"]))
    drawn = []
    real = export._overlays
    monkeypatch.setattr(export, "_overlays", lambda src, w, h, mark, cues, tmp: (
        drawn.append([c["text"] for c in cues]), real(src, w, h, mark, cues, tmp))[1])
    assert client.get(f"/api/albums/{album_id}/film").status_code == 200
    assert drawn == [["Mind the step"], []]


def test_tender_prints_are_in_it_only_when_asked_for(client, album, tmp_path):
    album_id, _ = album(("blue", 1980), ("red", 1981, True), ("green", 1982))
    assert client.get(f"/api/albums/{album_id}/film/plan").json() == {"clips": 2, "tender": 1, "missing": 0}
    without, with_it = (client.get(f"/api/albums/{album_id}/film", params={"tender": t}).content for t in (0, 1))
    assert colour(without, tmp_path, 3) == "green" and colour(with_it, tmp_path, 3) == "red"


def test_too_few_clips_is_a_plain_409(client, album):
    album_id, _ = album(("blue", 1980), ("red", 1981, True))
    r = client.get(f"/api/albums/{album_id}/film")
    assert r.status_code == 409
    assert r.json()["detail"] == "A film needs at least two live prints in the album. The ones marked tender were left out."
    assert client.get("/api/albums/nope/film").status_code == 404
    assert client.get("/api/albums/nope/film/plan").status_code == 404


def test_a_clip_whose_file_is_gone_is_counted_and_left_out(client, album):
    album_id, made = album(("blue", 1980), ("green", 1981), ("red", 1982))
    made[0]["path"].unlink()
    assert client.get(f"/api/albums/{album_id}/film/plan").json() == {"clips": 2, "tender": 0, "missing": 1}
    assert client.get(f"/api/albums/{album_id}/film").status_code == 200


def test_the_second_time_it_is_already_there(app_module, client, album, monkeypatch):
    album_id, _ = album(("blue", 1980), ("green", 1981))
    first = client.get(f"/api/albums/{album_id}/film").content
    monkeypatch.setattr(film, "make_film", lambda *a, **k: pytest.fail("made again"))
    assert client.get(f"/api/albums/{album_id}/film").content == first
    assert len(film_files(app_module)) == 1


@pytest.mark.parametrize("how", ["remove the photo", "discard the clip", "change its look"])
def test_a_film_goes_with_any_of_its_clips(app_module, client, album, how):
    album_id, made = album(("blue", 1980), ("green", 1981), ("red", 1982))
    client.get(f"/api/albums/{album_id}/film")
    assert film_files(app_module)
    if how == "remove the photo":
        r = client.delete(f"/api/photos/{made[0]['photo_id']}")
    elif how == "discard the clip":
        r = client.delete(f"/api/clips/{made[0]['clip_id']}")
    else:
        r = client.post(f"/api/clips/{made[0]['clip_id']}/era", json={"era": "Faded 80s print"})
    assert r.status_code == 200, r.text
    assert film_files(app_module) == []


def test_a_photo_removed_while_the_film_is_made_is_not_in_any_film(app_module, client, album, monkeypatch):
    album_id, made = album(("blue", 1980), ("green", 1981), ("red", 1982))
    real = film.make_film

    def slow(*a, **k):
        out = real(*a, **k)
        assert client.delete(f"/api/photos/{made[0]['photo_id']}").status_code == 200
        return out
    monkeypatch.setattr(film, "make_film", slow)
    r = client.get(f"/api/albums/{album_id}/film")
    assert r.status_code == 409 and "changed while" in r.json()["detail"]
    assert film_files(app_module) == [] and not list(app_module.EXPORTS_DIR.glob("*.part"))


def test_without_ffmpeg_it_is_a_plain_503(client, album, monkeypatch):
    album_id, _ = album(("blue", 1980), ("green", 1981))
    monkeypatch.setattr(film, "_ffmpeg_exe", lambda: None)
    r = client.get(f"/api/albums/{album_id}/film")
    assert r.status_code == 503 and "ffmpeg is missing" in r.json()["detail"]


@pytest.mark.parametrize("sizes,want", [
    ([(704, 480)] * 2 + [(480, 704)], (704, 480)),
    ([(704, 480)] + [(480, 704)] * 2, (480, 704)),
    ([(704, 480), (480, 704)], (704, 480)),
    ([(704, 480), (1280, 720), (704, 480)], (704, 480)),
    ([(704, 480), (1280, 720)], (1280, 720)),
    ([(321, 241)], (322, 242)),
])
def test_one_size_for_the_film(sizes, want):
    assert film.canvas(sizes) == want
