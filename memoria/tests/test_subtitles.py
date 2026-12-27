"""The line a person says, shown as a subtitle (generation/subtitles.py): what is shown and
when, how it is drawn, and how it lands in a copy (generation/export.py).

Real ffmpeg on tiny clips; the copy tests skip when there is none. The page's side is in
tests/test_browser.py.
"""
import io
import json
import subprocess
import uuid
from pathlib import Path

import pytest
from PIL import Image, ImageChops

from backend.generation import export, prompts, style, subtitles

FFMPEG = style._ffmpeg_exe()
needs_ffmpeg = pytest.mark.skipif(not FFMPEG, reason="no ffmpeg binary (PATH or imageio-ffmpeg)")
RUN_TIMEOUT = 60
MOM = {"name": "Mom", "action": "smiles", "line": "Merry Christmas"}
DANNY = {"name": "Danny, 7", "action": "", "line": "Is it for me?"}


@pytest.fixture(autouse=True)
def short_timeouts(monkeypatch):
    monkeypatch.setattr(export, "EXPORT_TIMEOUT", RUN_TIMEOUT)


@pytest.fixture()
def only_the_page_font(monkeypatch):
    monkeypatch.setattr(subtitles, "OTHER_FONTS", ())
    monkeypatch.setattr(subtitles, "_fontconfig_file", lambda letters: None)


def cues(*directions, sound=None):
    compiled = prompts.recipe("snow falls", list(directions))["compiled_prompt"]
    return subtitles.cues(list(directions), compiled, sound)


# --------------------------------------------------------------- what and when

def test_one_line_stays_up_for_the_whole_clip():
    assert cues(MOM) == [{"text": "Merry Christmas", "start": 0, "end": 1}]


def test_lines_take_turns_in_order_and_cover_the_clip():
    got = cues(MOM, DANNY, {"name": "Dad", "line": "Open it."})
    assert [c["text"] for c in got] == ["Merry Christmas", "Is it for me?", "Open it."]
    assert [c["start"] for c in got] == pytest.approx([0, 1 / 3, 2 / 3])
    assert [c["end"] for c in got] == [got[1]["start"], got[2]["start"], 1]


def test_people_with_nothing_to_say_have_no_subtitle():
    assert cues({"name": "Dad", "action": "waves", "line": ""}, {**MOM, "line": "   "}) == []
    assert cues({"name": "Dad", "action": "waves"}, MOM) == cues(MOM)
    assert cues({**MOM, "line": " Merry   Christmas "}) == cues(MOM)


def test_a_line_tweaked_out_of_the_prompt_is_not_shown():
    assert subtitles.cues([MOM, DANNY], 'Danny, 7 says "Is it for me?". Snow falls') == cues(DANNY)
    assert subtitles.cues([MOM], "She laughs and turns to the window") == []


def spoken(*pairs):
    return {"voices": ["x"], "spoken": [{"line": line, "start": start} for line, start in pairs]}


def test_spoken_lines_change_when_the_next_voice_starts():
    got = cues(MOM, DANNY, sound=spoken(("Merry Christmas", 0.12), ("Is it for me?", 0.38)))
    # the first is up before its voice begins, so the clip never sits bare
    assert [(c["start"], c["end"]) for c in got] == [(0, 0.38), (0.38, 1)]


@pytest.mark.parametrize("sound", [
    None, {}, {"voices": ["Mom"]},                                          # before times were kept
    spoken(("Merry Christmas", 0.12)),                                      # only one was spoken
    spoken(("Merry Christmas", 0.12), ("something else", 0.4)),
    spoken(("Merry Christmas", 0.12), ("Is it for me?", 1.3)),              # past the end: never heard
    {"spoken": "x"}, {"spoken": [None, None]}, {"spoken": [{"line": 3}, {}]},
])
def test_otherwise_the_lines_share_the_clip(sound):
    assert [c["start"] for c in cues(MOM, DANNY, sound=sound)] == [0, 0.5]


@pytest.mark.parametrize("directions", [None, [], {}, "x", [None], ["x"], [{"line": 3}]])
def test_old_or_odd_directions_are_harmless(directions):
    assert subtitles.cues(directions, "x") == []
    assert subtitles.cues(directions, None) == []


# --------------------------------------------------------------------- drawing

@pytest.mark.parametrize("frame", [(704, 480), (480, 704), (512, 352), (1280, 720), (480, 327), (64, 48)])
@pytest.mark.parametrize("text", ["Hi", "Merry Christmas, everyone, come and look at this " * 2,
                                  "word " * 40, "x" * 200])
def test_a_line_stays_inside_the_picture(tmp_path, frame, text):
    w, h = subtitles.draw(text, *frame, str(tmp_path / "s.png"))
    with Image.open(tmp_path / "s.png") as img:
        assert img.mode == "RGBA" and img.size == (w, h)
        assert img.convert("L").getextrema()[1] > 150  # light letters on it
    assert w <= frame[0]
    if min(frame) >= 300:
        assert w <= frame[0] * 0.87 and h <= frame[1] * 0.6


def test_wrapping_loses_no_words():
    from PIL import ImageFont
    font = ImageFont.truetype(str(subtitles.PAGE_FONT), 20)
    text = "a longer line that has to be wrapped over several rows " + "y" * 60 + " and on"
    rows = subtitles._wrap(text, font, 150)
    assert all(font.getlength(r) <= 150 for r in rows)
    assert "".join(rows).replace(" ", "") == text.replace(" ", "")


def test_the_page_font_draws_western_european_lines(only_the_page_font):
    for text in ("Merry Christmas!", "¡Feliz Navidad, José!", "Großmutter — „schön“, ça va…"):
        assert subtitles._font_for(text)[1] == text


def test_letters_no_font_has_stop_with_a_sentence(only_the_page_font, tmp_path):
    with pytest.raises(subtitles.CannotDraw) as exc:
        subtitles.draw("メリークリスマス", 704, 480, str(tmp_path / "s.png"))
    assert str(exc.value) == subtitles.NO_FONT


def test_emoji_no_font_has_are_left_out(only_the_page_font, tmp_path):
    assert subtitles._font_for("Love you \U0001F600 Mom")[1] == "Love you Mom"
    assert subtitles.draw("\U0001F600", 704, 480, str(tmp_path / "s.png")) is None


# ---------------------------------------------------------------------- copies

def run(*args) -> bytes:
    return subprocess.run([FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", *args], check=True,
                          capture_output=True, stdin=subprocess.DEVNULL, timeout=RUN_TIMEOUT).stdout


def make_clip(path, size="352x240", seconds=2) -> str:
    run("-y", "-f", "lavfi", "-i", f"color=c=0x3060a0:size={size}:rate=12:duration={seconds}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path))
    return str(path)


def frame(path, at: float) -> Image.Image:
    png = run("-ss", str(at), "-i", str(path), "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-")
    return Image.open(io.BytesIO(png)).convert("RGB")


def drawn(img: Image.Image):
    """The box round everything that isn't the plain background, or None."""
    plain = Image.new("RGB", img.size, img.getpixel((img.width // 2, 3)))
    return ImageChops.difference(img, plain).convert("L").point(lambda v: 255 if v > 40 else 0).getbbox()


def differs(a: Image.Image, b: Image.Image) -> bool:
    return max(high for _, high in ImageChops.difference(a, b).getextrema()) > 100


@needs_ffmpeg
@pytest.mark.parametrize("size", ["704x480", "480x704", "352x240", "64x48"])
def test_a_copy_has_the_line_at_the_bottom_throughout(tmp_path, size):
    src = make_clip(tmp_path / "src.mp4", size)
    before = Path(src).read_bytes()
    out = export.export_mp4(src, str(tmp_path / "out.mp4"), mark=False, cues=cues(MOM))
    for at in (0, 1, 1.9):
        img = frame(out, at)
        left, top, right, bottom = drawn(img)
        assert abs((left + right) / 2 - img.width / 2) <= 4
        assert top > img.height * (0.6 if img.height > 100 else 0.4) and bottom <= img.height
    assert Path(src).read_bytes() == before


@needs_ffmpeg
@pytest.mark.parametrize("kind", ["mp4", "gif"])
def test_two_lines_swap_when_the_next_one_starts(tmp_path, kind):
    timed = cues(MOM, DANNY, sound=spoken(("Merry Christmas", 0.1), ("Is it for me?", 0.25)))
    make = export.export_gif if kind == "gif" else export.export_mp4
    out = make(make_clip(tmp_path / "src.mp4"), str(tmp_path / f"out.{kind}"), cues=timed)
    early, before, after, late = (frame(out, at) for at in (0, 0.33, 0.67, 1.83))
    assert not differs(early, before) and not differs(after, late)
    assert differs(before, after)


@needs_ffmpeg
@pytest.mark.parametrize("size", ["704x480", "480x704"])
def test_the_line_sits_above_the_label(tmp_path, size):
    src = make_clip(tmp_path / "src.mp4", size)
    label = frame(export.export_mp4(src, str(tmp_path / "a.mp4")), 1)
    long = cues({**MOM, "line": "word " * 24})
    both = frame(export.export_mp4(src, str(tmp_path / "b.mp4"), cues=long), 1)
    top = drawn(label)[1]
    assert drawn(both)[1] < top - 10
    below = (0, top, both.width, both.height)
    assert not differs(label.crop(below), both.crop(below))


@needs_ffmpeg
def test_nothing_to_draw_is_still_an_exact_stream_copy(tmp_path, only_the_page_font):
    src = make_clip(tmp_path / "src.mp4")

    def packets(path):
        out = run("-i", path, "-map", "0:v", "-c", "copy", "-f", "framemd5", "-").decode()
        return [x.split(",")[-1] for x in out.splitlines() if not x.startswith("#")]

    for i, lines in enumerate(([], cues({**MOM, "line": "\U0001F600"}))):
        assert packets(export.export_mp4(src, str(tmp_path / f"{i}.mp4"), mark=False, cues=lines)) == packets(src)


# ------------------------------------------------------------------- endpoints

@pytest.fixture()
def take(app_module, client, upload, tmp_path):
    """take(directions) -> the id of a finished take that was directed that way."""
    def _take(directions, colour):
        photo = upload(color=colour)
        clip_id = "st" + uuid.uuid4().hex[:10]
        make_clip(app_module.CLIPS_DIR / f"{clip_id}.mp4", seconds=1)
        r = prompts.recipe("snow falls", directions)
        with app_module.db() as conn:
            conn.execute(
                "INSERT INTO clips (id, photo_id, filename, backend, status, created_at, finished_at, kept,"
                " prompt, final_prompt, directions, settings, seed) VALUES (?,?,?,'local','done',1,1,1,?,?,?,?,7)",
                (clip_id, photo["id"], f"{clip_id}.mp4", r["compiled_prompt"], r["prompt"],
                 json.dumps(directions), json.dumps({"backend": "local", "seconds": 5})))
        return photo["id"], clip_id
    return _take


@needs_ffmpeg
def test_takes_and_the_kept_clip_carry_their_subtitles(client, take):
    photo_id, clip_id = take([MOM, DANNY], (12, 140, 90))
    want = cues(MOM, DANNY)
    assert client.get(f"/api/clips/{clip_id}").json()["subtitles"] == want
    listed = next(p for p in client.get("/api/photos").json() if p["id"] == photo_id)
    assert listed["kept_clip"]["subtitles"] == want
    # made again as it was, the take keeps its lines; a prompt without them drops them
    again = client.post(f"/api/clips/{clip_id}/regenerate", json={}).json()["clip_id"]
    assert client.get(f"/api/clips/{again}").json()["subtitles"] == want
    other = client.post(f"/api/clips/{clip_id}/regenerate", json={"prompt": "She looks out"}).json()["clip_id"]
    assert client.get(f"/api/clips/{other}").json()["subtitles"] == []


@needs_ffmpeg
def test_a_saved_copy_has_the_line_and_follows_a_change_to_it(app_module, client, take, tmp_path, monkeypatch):
    _, clip_id = take([MOM], (12, 141, 91))
    stored = app_module.CLIPS_DIR / f"{clip_id}.mp4"
    before = stored.read_bytes()

    def copy(**params):
        r = client.get(f"/api/clips/{clip_id}/export", params=params)
        assert r.status_code == 200, r.text
        path = tmp_path / f"{uuid.uuid4().hex}.{params.get('format', 'mp4')}"
        path.write_bytes(r.content)
        return path

    assert drawn(frame(copy(mark=0), 0.5))
    assert drawn(frame(copy(format="gif"), 0.5))
    assert stored.read_bytes() == before and drawn(frame(stored, 0.5)) is None
    # the copy is cached; it must not outlive the line it shows
    with app_module.db() as conn:
        conn.execute("UPDATE clips SET directions='[]' WHERE id=?", (clip_id,))
    assert drawn(frame(copy(mark=0), 0.5)) is None


@needs_ffmpeg
def test_a_line_that_cannot_be_drawn_is_a_plain_sentence(client, take, only_the_page_font):
    _, clip_id = take([{**MOM, "line": "メリークリスマス"}], (12, 142, 92))
    r = client.get(f"/api/clips/{clip_id}/export")
    assert r.status_code == 500 and r.json()["detail"] == subtitles.NO_FONT
