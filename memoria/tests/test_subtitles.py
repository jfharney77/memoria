"""The line a person says, shown as a subtitle (spec 2026-12-22_0815_subtitled-lines)."""
import json
import subprocess
from pathlib import Path

import pytest

from backend import labeling, subtitles
from backend.generation import prompts
from backend.generation.style import _ffmpeg_exe

FFMPEG = _ffmpeg_exe()
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not available")
MOM = {"name": "Mom", "action": "smiles", "line": "Merry Christmas"}
DANNY = {"name": "Danny, 7", "action": "", "line": "Is it for me?"}


def _cues(*directions):
    return subtitles.cues(list(directions), prompts.recipe("snow", list(directions))["prompt"])


# --------------------------------------------------------------- what and when

def test_one_line_stays_up_for_the_whole_clip():
    assert _cues(MOM) == [{"text": "Merry Christmas", "start": 0, "end": 1}]


def test_lines_take_turns_in_order_and_cover_the_clip():
    third = {"name": "Dad", "line": "Open it."}
    cues = _cues(MOM, DANNY, third)
    assert [c["text"] for c in cues] == ["Merry Christmas", "Is it for me?", "Open it."]
    assert cues[0]["start"] == 0 and cues[-1]["end"] == 1
    assert all(a["end"] == b["start"] for a, b in zip(cues, cues[1:]))


def test_people_with_nothing_to_say_have_no_subtitle():
    assert _cues({"name": "Dad", "action": "waves", "line": ""}, {**MOM, "line": "   "}) == []
    assert _cues({"name": "Dad", "action": "waves"}, MOM)[0] == {
        "text": "Merry Christmas", "start": 0, "end": 1}
    assert _cues({**MOM, "line": " Merry   Christmas "})[0]["text"] == "Merry Christmas"


def test_a_line_tweaked_out_of_the_prompt_is_not_shown():
    assert subtitles.cues([MOM, DANNY], 'Danny, 7 says "Is it for me?". Snow falls') == [
        {"text": "Is it for me?", "start": 0, "end": 1}]
    assert subtitles.cues([MOM], "she laughs and turns to the window") == []


@pytest.mark.parametrize("directions", [None, [], {}, "x", [None], ["x"], [{"line": 3}]])
def test_old_or_odd_directions_are_harmless(directions):
    assert subtitles.cues(directions, "x") == []
    assert subtitles.cues(directions, None) == []


# --------------------------------------------------------------------- drawing

def _size(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size


@pytest.mark.parametrize("frame", [(704, 480), (480, 704), (512, 352), (1280, 720)])
@pytest.mark.parametrize("text", ["Hi", "Merry Christmas, everyone, come and look at this " * 2,
                                  "word " * 80, "x" * 200])
def test_drawing_stays_inside_the_frame(tmp_path, frame, text):
    assert subtitles.draw(text, *frame, tmp_path / "s.png")
    w, h = _size(tmp_path / "s.png")
    assert w <= frame[0] * 0.87 and h <= frame[1] * 0.6


def test_wrapping_loses_no_words():
    from PIL import ImageFont
    font = ImageFont.load_default(size=20)
    text = "a longer line that has to be wrapped over several rows " + "y" * 60 + " and on"
    rows = subtitles._wrap(text, font, 150)
    assert all(font.getlength(r) <= 150 for r in rows)
    assert "".join(rows).replace(" ", "") == text.replace(" ", "")


def test_accents_use_a_font_that_has_them_or_say_so(monkeypatch):
    text = "¡Feliz Navidad, José!"
    try:
        load, kept = subtitles._font_for(text)
    except subtitles.SubtitleError:
        pytest.skip("no font with accented letters on this computer")
    assert kept == text and all(subtitles._draws(load(20), c) for c in text)
    monkeypatch.setattr(subtitles, "FONT_NAMES", ())
    monkeypatch.setattr(subtitles, "_fontconfig_file", lambda chars: None)
    with pytest.raises(subtitles.SubtitleError, match="no font"):
        subtitles._font_for(text)


def test_emoji_without_a_font_are_left_out(tmp_path, monkeypatch):
    monkeypatch.setattr(subtitles, "FONT_NAMES", ())
    monkeypatch.setattr(subtitles, "_fontconfig_file", lambda chars: None)
    assert subtitles._font_for("Love you \U0001F600 Mom")[1] == "Love you Mom"
    assert subtitles.draw("\U0001F600", 704, 480, tmp_path / "s.png") is False


# -------------------------------------------------------------------- download

def _clip(path: Path, size="704x480", secs=2) -> Path:
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"color=c=0x3060a0:size={size}:rate=24", "-t", str(secs),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def _frame(path: Path, at: float):
    from PIL import Image
    out = path.with_suffix(f".{at}.png")
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-ss", str(at), "-i", str(path),
                    "-frames:v", "1", str(out)], check=True)
    return Image.open(out).convert("RGB")


def _drawn(img):
    """The box holding everything that isn't the plain background."""
    from PIL import Image, ImageChops
    bg = Image.new("RGB", img.size, img.getpixel((img.width // 2, 5)))
    return ImageChops.difference(img, bg).convert("L").point(lambda v: 255 if v > 40 else 0).getbbox()


INFO = {"caption": "Tree", "model": "m", "made_at": 1_700_000_000}


@needs_ffmpeg
@pytest.mark.parametrize("size", ["704x480", "480x704"])
def test_download_has_the_line_bottom_centre_throughout(tmp_path, size):
    src = _clip(tmp_path / "src.mp4", size)
    before = src.read_bytes()
    out = labeling.label_clip(src, tmp_path / "out.mp4", INFO, visible=False, cues=_cues(MOM))
    for at in (0, 1, 1.9):
        img = _frame(out, at)
        l, t, r, b = _drawn(img)
        assert abs((l + r) / 2 - img.width / 2) < 4
        assert t > img.height * 0.8 and b < img.height
    assert src.read_bytes() == before
    assert labeling.read_metadata(out)["comment"].startswith(labeling.AI_SENTENCE)


@needs_ffmpeg
def test_two_lines_swap_halfway(tmp_path):
    from PIL import ImageChops
    out = labeling.label_clip(_clip(tmp_path / "src.mp4"), tmp_path / "out.mp4", INFO,
                              visible=False, cues=_cues(MOM, DANNY))
    first, still, second, last = (_frame(out, at) for at in (0, 0.9, 1.1, 1.9))

    def differs(a, b):
        return max(hi for _, hi in ImageChops.difference(a, b).getextrema()) > 100

    assert not differs(first, still) and not differs(second, last)
    assert differs(still, second)
    assert all(_drawn(f) for f in (first, still, second, last))


@needs_ffmpeg
@pytest.mark.parametrize("size", ["704x480", "480x704"])
def test_mark_and_subtitle_do_not_overlap(tmp_path, size):
    src = _clip(tmp_path / "src.mp4", size)
    marked = _frame(labeling.label_clip(src, tmp_path / "m.mp4", INFO), 1)
    both = _frame(labeling.label_clip(src, tmp_path / "b.mp4", INFO,
                                      cues=_cues({**MOM, "line": "word " * 24})), 1)
    top = _drawn(marked)[1]
    strip = (0, top, both.width, both.height)
    assert _drawn(both)[1] < top - 10                  # the subtitle sits above the mark
    a, b = marked.crop(strip), both.crop(strip)        # and the mark's strip looks the same
    from PIL import ImageChops, ImageStat
    assert max(ImageStat.Stat(ImageChops.difference(a, b)).mean) < 3


@needs_ffmpeg
def test_clip_without_a_line_is_still_copied_untouched(tmp_path):
    src = _clip(tmp_path / "src.mp4")

    def packets(p):
        r = subprocess.run([FFMPEG, "-loglevel", "error", "-i", str(p), "-c", "copy", "-f",
                            "framemd5", "-"], capture_output=True, text=True, check=True)
        return [x.split(",")[-1] for x in r.stdout.splitlines() if not x.startswith("#")]

    out = labeling.label_clip(src, tmp_path / "out.mp4", INFO, visible=False, cues=[])
    assert packets(out) == packets(src)


# ------------------------------------------------------------------- endpoints

def _take(app_module, client, photo, monkeypatch, directions):
    from backend.generation import video

    def fake(image_path, prompt, out_path, backend="local", **_):
        _clip(Path(out_path), secs=1)
        return out_path

    monkeypatch.setattr(video, "generate", fake)
    b = client.post(f"/api/photos/{photo['id']}/animate",
                    json={"engine": "sketch", "directions": directions}).json()
    app_module.run_job(b["clip_id"])
    return b


@needs_ffmpeg
def test_takes_and_the_kept_clip_carry_their_subtitles(app_module, client, upload, monkeypatch):
    photo = upload(color=(12, 140, 90), caption="tree")
    b = _take(app_module, client, photo, monkeypatch, [MOM, DANNY])
    want = _cues(MOM, DANNY)
    assert client.get(f"/api/batches/{b['batch_id']}").json()["takes"][0]["subtitles"] == want
    client.post(f"/api/clips/{b['clip_id']}/keep")
    listed = next(p for p in client.get("/api/photos").json() if p["id"] == photo["id"])
    assert listed["kept_clip"]["subtitles"] == want
    again = client.post(f"/api/clips/{b['clip_id']}/regenerate", json={}).json()
    assert client.get(f"/api/clips/{again['clip_id']}").json()["subtitles"] == want
    tweaked = client.post(f"/api/clips/{b['clip_id']}/regenerate",
                          json={"prompt": "she looks out of the window"}).json()
    assert client.get(f"/api/clips/{tweaked['clip_id']}").json()["subtitles"] == []


@needs_ffmpeg
def test_download_draws_the_line_and_leaves_the_kept_clip_alone(app_module, client, upload,
                                                                monkeypatch, tmp_path):
    photo = upload(color=(12, 141, 91))
    b = _take(app_module, client, photo, monkeypatch, [MOM])
    kept = app_module.CLIPS_DIR / f"{b['clip_id']}.mp4"
    before = kept.read_bytes()
    r = client.get(f"/api/clips/{b['clip_id']}/download?mark=file")
    assert r.status_code == 200, r.text
    (tmp_path / "got.mp4").write_bytes(r.content)
    assert _drawn(_frame(tmp_path / "got.mp4", 0.5))
    assert kept.read_bytes() == before and _drawn(_frame(kept, 0.5)) is None

    def no_font(*a):
        raise subtitles.SubtitleError("no font has it")

    monkeypatch.setattr(subtitles, "draw", no_font)
    r = client.get(f"/api/clips/{b['clip_id']}/download")
    assert r.status_code == 500 and json.loads(r.content)["detail"] == "no font has it"
    assert list(app_module.EXPORTS_DIR.iterdir()) == []
