"""GET /api/clips/{id}/export: a labelled copy of a finished clip (generation/export.py).

Real ffmpeg (the one the app itself finds, style._ffmpeg_exe) on tiny clips made with its
lavfi sources; the whole module is skipped when there is no ffmpeg. Every subprocess has a
timeout. Nothing touches a GPU, the network or the real data folder: the clips live in the
session's throwaway MEMORIA_DATA, and each test only looks at the photos and clips it made.
"""
import hashlib
import io
import os
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import unquote

import pytest
from PIL import Image

from backend.generation import audio, export, style

FFMPEG = style._ffmpeg_exe()
pytestmark = pytest.mark.skipif(not FFMPEG, reason="no ffmpeg binary (PATH or imageio-ffmpeg)")
RUN_TIMEOUT = 60


@pytest.fixture(autouse=True)
def short_timeouts(monkeypatch):
    monkeypatch.setattr(export, "EXPORT_TIMEOUT", RUN_TIMEOUT)


def run(*args) -> subprocess.CompletedProcess:
    return subprocess.run([FFMPEG, "-nostdin", "-hide_banner", *args], capture_output=True,
                          stdin=subprocess.DEVNULL, timeout=RUN_TIMEOUT)


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    """Small real clips: name -> path. Two seconds each, made once for the module."""
    root = tmp_path_factory.mktemp("export-sources")
    made = {}

    def make(name, picture, sound=True):
        path = root / f"{name}.mp4"
        cmd = ["-y", "-f", "lavfi", "-i", picture]
        if sound:
            cmd += ["-f", "lavfi", "-i", "sine=frequency=440:duration=2"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        cmd += ["-c:a", "aac", "-shortest"] if sound else ["-an"]
        done = run(*cmd, str(path))
        assert done.returncode == 0, done.stderr.decode(errors="replace")[-800:]
        made[name] = path

    make("grey", "color=c=0x777777:size=320x240:rate=12:duration=2")
    make("white", "color=c=white:size=320x240:rate=12:duration=2")
    make("black", "color=c=black:size=320x240:rate=12:duration=2")
    make("wide", "testsrc2=size=704x480:rate=24:duration=2")
    make("portrait", "color=c=0x445566:size=240x352:rate=12:duration=2", sound=False)
    make("tiny", "color=c=0x777777:size=64x48:rate=12:duration=1", sound=False)
    return made


@pytest.fixture()
def kept(app_module, client, sources):
    """Make a photo with a finished, kept clip whose file is one of the sources."""
    made = []

    def _make(source="grey", caption="the year of the train set", status="done", tender=False,
              finished_at=1_796_000_000.0):
        from tests.conftest import make_jpeg
        colour = tuple(os.urandom(3))
        r = client.post("/api/photos", files={"file": ("p.jpg", make_jpeg(colour), "image/jpeg")})
        assert r.status_code == 200, r.text
        photo_id, clip_id = r.json()["id"], "ex" + uuid.uuid4().hex[:10]
        filename = f"{clip_id}.mp4" if status == "done" else None
        if filename and source:
            data = sources[source].read_bytes() if source in sources else source
            (app_module.CLIPS_DIR / filename).write_bytes(data)
        with app_module.db() as conn:
            conn.execute("UPDATE photos SET caption=?, tender=? WHERE id=?", (caption, int(tender), photo_id))
            conn.execute(
                "INSERT INTO clips (id, photo_id, filename, backend, status, created_at, finished_at, kept)"
                " VALUES (?,?,?,?,?,?,?,1)",
                (clip_id, photo_id, filename, "local", status, finished_at - 100, finished_at))
        made.append(clip_id)
        return {"photo_id": photo_id, "clip_id": clip_id,
                "path": app_module.CLIPS_DIR / filename if filename else None}

    yield _make
    with app_module.db() as conn:
        for clip_id in made:
            conn.execute("DELETE FROM clips WHERE id=?", (clip_id,))
    for clip_id in made:
        for f in [app_module.CLIPS_DIR / f"{clip_id}.mp4", *app_module.EXPORTS_DIR.glob(f"{clip_id}-*")]:
            f.unlink(missing_ok=True)


def get(client, clip, **params):
    return client.get(f"/api/clips/{clip['clip_id']}/export", params=params)


def sha(path_or_bytes) -> str:
    data = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    return hashlib.sha256(data).hexdigest()


def describe(data: bytes, tmp_path, suffix=".mp4") -> str:
    """What ffmpeg itself says about a file: its metadata and streams."""
    path = tmp_path / f"probe-{uuid.uuid4().hex[:8]}{suffix}"
    path.write_bytes(data)
    return run("-i", str(path)).stderr.decode("utf-8", errors="replace")


def tag(report: str, key: str) -> str | None:
    m = re.search(rf"^\s+{key}\s*:\s*(.*)$", report, re.M)
    return m.group(1).strip() if m else None


def frame(data: bytes, tmp_path, index=0, suffix=".mp4") -> Image.Image:
    """One decoded frame of a clip, as ffmpeg decodes it."""
    path = tmp_path / f"frame-{uuid.uuid4().hex[:8]}{suffix}"
    path.write_bytes(data)
    done = run("-i", str(path), "-vf", f"select=eq(n\\,{index})", "-frames:v", "1", "-f", "image2pipe",
               "-c:v", "png", "-")
    assert done.returncode == 0 and done.stdout, done.stderr.decode(errors="replace")[-800:]
    return Image.open(io.BytesIO(done.stdout)).convert("RGB")


def corner(img: Image.Image, where="lower-right") -> Image.Image:
    """The part of the picture the visible line sits in, or the opposite corner."""
    w, h = img.size
    box = (w // 4, h - h // 5, w, h) if where == "lower-right" else (0, 0, w * 3 // 4, h // 5)
    return img.crop(box)


def difference(a: Image.Image, b: Image.Image) -> tuple[float, int]:
    """(mean, largest) absolute difference between two pictures of the same size."""
    from PIL import ImageChops, ImageStat
    d = ImageChops.difference(a, b).convert("L")
    return ImageStat.Stat(d).mean[0], d.getextrema()[1]


# ------------------------------------------------------------------------ MP4

def test_mp4_copy_is_a_labelled_download_and_the_stored_clip_is_untouched(client, kept, sources, tmp_path):
    clip = kept("grey")
    before, stat_before = sha(clip["path"]), clip["path"].stat()
    r = get(client, clip)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "video/mp4"
    assert r.headers["content-disposition"] == 'attachment; filename="the year of the train set.mp4"'
    assert r.headers["cache-control"] == "no-store"
    assert r.headers["x-content-type-options"] == "nosniff"
    assert int(r.headers["content-length"]) == len(r.content) > 1000

    report = describe(r.content, tmp_path)
    made_on = time.strftime("%Y-%m-%d", time.localtime(1_796_000_000.0))
    said = (f"{audio.AI_LABEL}; made with Reverie from a still photograph on {made_on}.")
    assert tag(report, "title") == "the year of the train set"
    assert tag(report, "comment") == said and tag(report, "description") == said
    assert tag(report, "date") == made_on
    assert audio.AI_LABEL in said  # the same words the sound mux writes
    # sane, playable everywhere: H.264, yuv420p, same size and length, sound kept, moov first
    assert re.search(r"Video: h264 .*yuv420p.*, 320x240", report)
    assert re.search(r"Audio: aac", report)
    assert "Duration: 00:00:02.0" in report
    assert 0 < r.content.find(b"moov") < r.content.find(b"mdat")

    # the stored clip: the same bytes, not even touched
    after = clip["path"].stat()
    assert sha(clip["path"]) == before == sha(sources["grey"])
    assert (after.st_mtime_ns, after.st_size, after.st_ino) == (stat_before.st_mtime_ns, stat_before.st_size,
                                                                stat_before.st_ino)


def test_the_visible_line_is_burned_into_the_lower_corner_for_the_whole_clip(client, kept, tmp_path):
    clip = kept("grey")
    marked, plain = get(client, clip).content, get(client, clip, mark=0).content
    source = clip["path"].read_bytes()
    for index in (0, 12, 23):  # first, middle and last frame of 24
        original = frame(source, tmp_path, index)
        with_line, without = frame(marked, tmp_path, index), frame(plain, tmp_path, index)
        assert with_line.size == without.size == original.size == (320, 240)
        # mark=0: nothing is drawn, the picture is the stored one
        assert difference(without, original) == (0.0, 0)
        # mark=1: letters in the lower-right corner, the rest left as it was
        mean, largest = difference(corner(with_line), corner(original))
        assert largest > 80 and mean > 2, (index, mean, largest)
        mean_elsewhere, largest_elsewhere = difference(corner(with_line, "upper-left"),
                                                       corner(original, "upper-left"))
        assert largest_elsewhere < 12 and mean_elsewhere < 3, (index, mean_elsewhere, largest_elsewhere)
    # small: the line stays within a corner of the frame
    full = frame(marked, tmp_path), frame(source, tmp_path)
    from PIL import ImageChops
    touched = ImageChops.difference(*full).convert("L").point(lambda v: 255 if v > 40 else 0).getbbox()
    assert touched and touched[0] > 320 * 0.25 and touched[1] > 240 * 0.8


@pytest.mark.parametrize("source", ["white", "black"])
def test_the_line_reads_on_light_and_on_dark_footage(client, kept, tmp_path, source):
    clip = kept(source)
    img = corner(frame(get(client, clip).content, tmp_path)).convert("L")
    low, high = img.getextrema()
    if source == "white":   # light letters need their dark halo to show on white
        assert low < 110 and high > 235
        assert sum(img.histogram()[:128]) > 150  # a real halo around the letters, not a stray pixel
    else:                   # on black the letters themselves carry it
        assert high > 200 and low < 30
        assert sum(img.histogram()[128:]) > 100


def test_mark_0_is_a_stream_copy_that_still_says_what_it_is(client, kept, tmp_path):
    clip = kept("wide")
    r = get(client, clip, mark="0")
    assert r.status_code == 200 and r.headers["content-type"] == "video/mp4"
    report, original = describe(r.content, tmp_path), describe(clip["path"].read_bytes(), tmp_path)
    assert audio.AI_LABEL in tag(report, "comment")
    assert "made with Reverie from a still photograph" in tag(report, "description")
    assert tag(report, "title") == "the year of the train set"
    # copied, not re-encoded: the same video and audio streams, bit for bit
    video_line = lambda text: re.search(r"Video: .*", text).group(0).split(" (default)")[0]
    assert video_line(report) == video_line(original)
    for index in (0, 47):
        assert difference(frame(r.content, tmp_path, index), frame(clip["path"].read_bytes(), tmp_path, index)) == (0.0, 0)
    assert 0 < r.content.find(b"moov") < r.content.find(b"mdat")
    # and it is a different file from the marked one
    assert sha(r.content) != sha(get(client, clip, mark="1").content)


@pytest.mark.parametrize("source,size", [("portrait", (240, 352)), ("tiny", (64, 48)), ("wide", (704, 480))])
def test_any_shape_of_clip_can_be_marked(client, kept, tmp_path, source, size):
    clip = kept(source)
    r = get(client, clip)
    assert r.status_code == 200, r.text
    report = describe(r.content, tmp_path)
    assert f"{size[0]}x{size[1]}" in report and "yuv420p" in report
    with_line, original = frame(r.content, tmp_path), frame(clip["path"].read_bytes(), tmp_path)
    assert with_line.size == size
    assert difference(corner(with_line), corner(original))[1] > 60


def test_mark_image_fits_its_picture(tmp_path):
    for width, height in ((704, 480), (480, 704), (320, 240), (64, 48), (17, 300)):
        w, h, margin = export.mark_image(width, height, str(tmp_path / "m.png"))
        with Image.open(tmp_path / "m.png") as img:
            assert img.mode == "RGBA" and img.size == (w, h)
            alpha = img.getchannel("A")
            if min(width, height) >= 240:  # transparent, with solid letters
                assert alpha.getextrema()[0] == 0 and alpha.getextrema()[1] > 200
            assert alpha.getextrema()[1] > 60
        assert w <= width and w + margin <= width and h < height / 2
    # quiet: on a standard take the line is well under half the width and a tenth of the height
    w, h, _ = export.mark_image(704, 480, str(tmp_path / "m.png"))
    assert w < 704 * 0.5 and h < 480 * 0.1


def test_the_mark_falls_back_to_pillows_own_font(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "MARK_FONT", tmp_path / "no-such-font.woff2")
    w, h, _ = export.mark_image(704, 480, str(tmp_path / "m.png"))
    with Image.open(tmp_path / "m.png") as img:
        assert img.getchannel("A").getextrema()[1] > 200 and w > 100


def test_the_mark_font_ships_with_its_licence():
    assert export.MARK_FONT.is_file()
    assert (export.MARK_FONT.parent / "OFL-SpaceMono.txt").is_file()


# ------------------------------------------------------------------------ GIF

def test_gif_is_small_looping_and_always_marked(client, kept, tmp_path):
    clip = kept("wide")  # 704x480, 24 fps, 2 s
    before = sha(clip["path"])
    r = get(client, clip, format="gif")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/gif"
    assert r.headers["content-disposition"] == 'attachment; filename="the year of the train set.gif"'
    assert r.content[:6] == b"GIF89a"
    with Image.open(io.BytesIO(r.content)) as gif:
        assert gif.size == (480, 327)                 # at most 480 wide, same shape
        assert gif.n_frames == 24                     # 12 a second for 2 seconds
        assert gif.info["loop"] == 0                  # loops for ever
        assert 70 <= gif.info["duration"] <= 90       # about 12 fps, in GIF's hundredths
        gif.seek(gif.n_frames - 1)
        last = gif.convert("RGB")
    assert len(r.content) < 2_000_000
    # the line is there: compare with the same frame of the source, scaled the same way
    original = frame(clip["path"].read_bytes(), tmp_path, 46).resize((480, 327), Image.LANCZOS)
    mean, largest = difference(corner(last), corner(original))
    mean_elsewhere, _ = difference(corner(last, "upper-left"), corner(original, "upper-left"))
    assert largest > 80 and mean > mean_elsewhere
    # mark=0 changes nothing for a GIF: it has nowhere else to say what it is
    assert get(client, clip, format="gif", mark=0).content == r.content
    assert get(client, clip, format="GIF").content == r.content
    assert sha(clip["path"]) == before


def test_gif_of_a_small_clip_is_not_blown_up(client, kept):
    clip = kept("grey")  # 320x240, 12 fps
    with Image.open(io.BytesIO(get(client, clip, format="gif").content)) as gif:
        assert gif.size == (320, 240) and gif.n_frames == 24
        gif.seek(3)
        low, high = corner(gif.convert("RGB")).convert("L").getextrema()
    assert high - low > 80  # light letters and their dark halo on mid grey


def test_gif_sizes():
    assert export.gif_size(704, 480) == (480, 327)
    assert export.gif_size(480, 704) == (480, 704)
    assert export.gif_size(512, 352) == (480, 330)
    assert export.gif_size(64, 48) == (64, 48)


# ------------------------------------------------------------------ file names

def _parse(header: str) -> tuple[str, str | None]:
    m = re.fullmatch(r"attachment; filename=\"([^\"\\]*)\"(?:; filename\*=UTF-8''([A-Za-z0-9%._~-]+))?", header)
    assert m, header
    return m.group(1), unquote(m.group(2)) if m.group(2) else None


@pytest.mark.parametrize("caption,plain,full", [
    ("the year of the train set", "the year of the train set.mp4", None),
    ("", "reverie-imagining.mp4", None),
    ("   ", "reverie-imagining.mp4", None),
    ('mom said "cheese"', "mom said cheese.mp4", None),
    ("wrigley with dad, '74", "wrigley with dad, '74.mp4", None),
    ("a/b\\c: d*e?f<g>h|i", "a b c d e f g h i.mp4", None),
    ("../../etc/passwd", "etc passwd.mp4", None),
    ("..", "reverie-imagining.mp4", None),
    (".hidden", "hidden.mp4", None),
    ("line one\nline two\ttabbed\x00\x07", "line one line two tabbed.mp4", None),
    ('x"; filename="evil.exe', "x filename= evil.exe.mp4", "x ; filename= evil.exe.mp4"),
    ("lake week — all seven of us", "lake week all seven of us.mp4", "lake week — all seven of us.mp4"),
    ("Großmutter, été 1967", "Gromutter, ete 1967.mp4", "Großmutter, été 1967.mp4"),
    ("おばあちゃん", "reverie-imagining.mp4", "おばあちゃん.mp4"),
    ("五岁生日 🎂", "reverie-imagining.mp4", "五岁生日 🎂.mp4"),
    ("CON", "reverie-imagining CON.mp4", None),
    ("nul.txt", "reverie-imagining nul.txt.mp4", None),
    ("100% ours", "100 ours.mp4", "100% ours.mp4"),
    ("trailing dots...", "trailing dots.mp4", None),
])
def test_download_names(caption, plain, full):
    header = export.content_disposition(caption, ".mp4")
    header.encode("latin-1")  # a header must be sendable as it is
    assert _parse(header) == (plain, full)
    assert all(32 <= ord(c) < 127 for c in header)


def test_a_long_caption_makes_a_bounded_name():
    plain, full = _parse(export.content_disposition("é" * 300, ".gif"))
    assert plain == "e" * 80 + ".gif" and full == "é" * 80 + ".gif"
    assert len(export.content_disposition("é" * 300, ".gif")) < 700


@pytest.mark.parametrize("caption,plain,full,title", [
    ('mom said "cheese" / été 1967', "mom said cheese ete 1967", "mom said cheese été 1967",
     'mom said "cheese" / été 1967'),
    ("", "reverie-imagining", None, "An imagining made with Reverie"),
])
def test_the_download_is_named_after_the_caption(client, kept, tmp_path, caption, plain, full, title):
    clip = kept("grey", caption=caption)
    for fmt in ("mp4", "gif"):
        r = get(client, clip, format=fmt, mark=0)
        assert r.status_code == 200, r.text
        assert _parse(r.headers["content-disposition"]) == (f"{plain}.{fmt}", f"{full}.{fmt}" if full else None)
    # the title inside the file is the caption as written
    assert tag(describe(get(client, clip, mark=0).content, tmp_path), "title") == title


# ------------------------------------------------------------- when it can't be

def test_unknown_clip_is_a_plain_404(client):
    r = client.get("/api/clips/nosuchclip00/export")
    assert r.status_code == 404
    assert r.json()["detail"] == "That clip isn't in the shoebox any more, so there is nothing to copy."


@pytest.mark.parametrize("status", ["queued", "loading_model", "generating", "encoding", "adding_sound",
                                    "failed", "cancelled"])
def test_only_finished_clips_can_be_copied(client, kept, status):
    clip = kept("grey", status=status)
    for fmt in ("mp4", "gif"):
        r = get(client, clip, format=fmt)
        assert r.status_code == 409
        assert r.json()["detail"] == "This take isn't finished, so there is nothing to save a copy of yet."


def test_a_clip_whose_file_is_gone_is_a_plain_404(client, kept):
    clip = kept("grey")
    clip["path"].unlink()
    r = get(client, clip)
    assert r.status_code == 404
    assert r.json()["detail"] == "This clip's file is missing from this computer, so a copy can't be made."


def test_a_clip_of_a_removed_photo_cannot_be_copied(app_module, client, kept):
    clip = kept("grey")
    with app_module.db() as conn:
        conn.execute("UPDATE photos SET removed_at=? WHERE id=?", (time.time(), clip["photo_id"]))
    try:
        assert get(client, clip).status_code == 404
    finally:
        with app_module.db() as conn:
            conn.execute("UPDATE photos SET removed_at=NULL WHERE id=?", (clip["photo_id"],))


@pytest.mark.parametrize("params,sentence", [
    ({"format": "webm"}, "A copy can be an MP4 video or a GIF. Choose one of those."),
    ({"format": ""}, "A copy can be an MP4 video or a GIF. Choose one of those."),
    ({"format": "../mp4"}, "A copy can be an MP4 video or a GIF. Choose one of those."),
    ({"mark": "maybe"}, "Say mark=1 to show the line “imagined from a photograph” on the copy, "
                        "or mark=0 to leave it off."),
])
def test_bad_choices_are_refused_in_plain_words(client, kept, params, sentence):
    r = get(client, kept("grey"), **params)
    assert r.status_code == 400 and r.json()["detail"] == sentence


@pytest.mark.parametrize("params", [{}, {"mark": 0}, {"format": "gif"}])
def test_without_ffmpeg_it_is_a_plain_503(app_module, client, kept, monkeypatch, params):
    clip = kept("grey")
    monkeypatch.setattr(export, "_ffmpeg_exe", lambda: None)
    r = get(client, clip, **params)
    assert r.status_code == 503
    assert r.json()["detail"] == "Reverie can't make copies on this computer yet (ffmpeg is missing)."
    assert not list(app_module.EXPORTS_DIR.glob("*.part"))


@pytest.mark.parametrize("params", [{}, {"mark": 0}, {"format": "gif"}])
def test_a_clip_ffmpeg_cannot_read_is_a_plain_500_and_leaves_nothing_behind(app_module, client, kept, params):
    clip = kept(b"not a real clip at all")
    r = get(client, clip, **params)
    assert r.status_code == 500
    assert r.json()["detail"] == "Reverie couldn't make that copy just now. Try again in a moment."
    assert not list(app_module.EXPORTS_DIR.glob(f"{clip['clip_id']}-*"))
    assert not list(app_module.EXPORTS_DIR.glob("*.part"))
    assert clip["path"].read_bytes() == b"not a real clip at all"


def test_a_hung_ffmpeg_is_given_up_on(app_module, client, kept, monkeypatch):
    clip = kept("grey")

    def hang(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))

    monkeypatch.setattr(export.subprocess, "run", hang)
    r = get(client, clip, mark=0)
    assert r.status_code == 500 and "couldn't make that copy" in r.json()["detail"]
    assert not list(app_module.EXPORTS_DIR.glob("*.part"))


def test_every_ffmpeg_call_has_a_timeout(client, kept, monkeypatch):
    clip = kept("grey")
    real, seen = subprocess.run, []

    def spy(cmd, **kw):
        seen.append(kw.get("timeout"))
        assert kw.get("stdin") is subprocess.DEVNULL and "-nostdin" in cmd
        return real(cmd, **kw)

    monkeypatch.setattr(export.subprocess, "run", spy)
    assert get(client, clip).status_code == 200
    assert get(client, clip, format="gif").status_code == 200
    assert len(seen) == 4 and all(t and t <= RUN_TIMEOUT for t in seen)  # size + encode, twice


def test_the_host_allow_list_applies_but_the_write_check_does_not(client, kept):
    clip = kept("grey")
    url = f"/api/clips/{clip['clip_id']}/export?mark=0"
    assert client.get(url, headers={"host": "evil.example"}).status_code == 400
    # a GET changes nothing that matters, so a foreign Origin is not refused
    r = client.get(url, headers={"origin": "http://elsewhere.example"})
    assert r.status_code == 200 and "default-src 'none'" in r.headers["content-security-policy"]
    assert client.post(url).status_code == 405


def test_a_tender_photo_can_be_copied(client, kept):
    """The server allows it; asking first is the page's job (see the browser tests)."""
    assert get(client, kept("grey", tender=True), mark=0).status_code == 200


# ----------------------------------------------- where copies live, and for how long

def _copies(app_module, clip) -> list[Path]:
    return sorted(app_module.EXPORTS_DIR.glob(f"{clip['clip_id']}-*"))


def test_copies_are_written_under_the_outputs_tree_never_among_the_originals(app_module, client, kept):
    clip = kept("grey")
    assert get(client, clip).status_code == 200
    (copy,) = _copies(app_module, clip)
    assert copy.parent == app_module.CLIPS_DIR / "exports" and copy.suffix == ".mp4"
    assert not app_module.originals.contains(copy)
    assert app_module.originals.guard_derivative(copy) == copy
    assert not list(app_module.EXPORTS_DIR.glob("*.part"))


def test_a_copy_is_made_once_and_then_reused(app_module, client, kept, monkeypatch):
    clip = kept("grey")
    calls, real = [], export.export_mp4
    monkeypatch.setattr(export, "export_mp4", lambda *a, **k: calls.append(k) or real(*a, **k))
    first = get(client, clip)
    again = get(client, clip)
    assert first.status_code == again.status_code == 200 and first.content == again.content
    assert len(calls) == 1 and len(_copies(app_module, clip)) == 1
    # another choice is another file
    assert get(client, clip, mark=0).status_code == 200
    assert len(calls) == 2 and len(_copies(app_module, clip)) == 2
    assert get(client, clip, format="gif").status_code == 200
    assert {f.suffix for f in _copies(app_module, clip)} == {".mp4", ".gif"} and len(_copies(app_module, clip)) == 3


def test_a_changed_clip_or_caption_is_never_served_a_stale_copy(app_module, client, kept, sources, tmp_path):
    clip = kept("grey")
    first = get(client, clip, mark=0).content
    with app_module.db() as conn:
        conn.execute("UPDATE photos SET caption='renamed' WHERE id=?", (clip["photo_id"],))
    renamed = get(client, clip, mark=0)
    assert renamed.headers["content-disposition"] == 'attachment; filename="renamed.mp4"'
    assert tag(describe(renamed.content, tmp_path), "title") == "renamed" and renamed.content != first
    clip["path"].write_bytes(sources["white"].read_bytes())  # the take was made again under the same name
    assert difference(frame(get(client, clip, mark=0).content, tmp_path), frame(sources["white"].read_bytes(), tmp_path)) == (0.0, 0)


def test_old_copies_are_swept_and_made_again_on_demand(app_module, client, kept):
    clip, other = kept("grey"), kept("black")
    first = get(client, clip).content
    (copy,) = _copies(app_module, clip)
    stale = time.time() - app_module.EXPORT_KEEP_SECONDS - 60
    os.utime(copy, (stale, stale))
    assert get(client, other, mark=0).status_code == 200   # any export sweeps
    assert not copy.exists() and len(_copies(app_module, other)) == 1
    again = get(client, clip)
    assert again.status_code == 200 and copy.exists()
    assert len(again.content) == len(first)
    # a copy that is asked for again is kept another day
    almost = time.time() - app_module.EXPORT_KEEP_SECONDS + 120
    os.utime(copy, (almost, almost))
    assert get(client, clip).status_code == 200
    assert time.time() - copy.stat().st_mtime < 60


def test_discarding_a_clip_removes_its_copies(app_module, client, kept):
    clip, other = kept("grey"), kept("grey")
    for c in (clip, other):
        assert get(client, c, mark=0).status_code == 200 and get(client, c, format="gif").status_code == 200
    assert len(_copies(app_module, clip)) == 2
    assert client.delete(f"/api/clips/{clip['clip_id']}").status_code == 200
    assert _copies(app_module, clip) == [] and not clip["path"].exists()
    assert len(_copies(app_module, other)) == 2
    # removing the photo takes its clips' copies too
    assert client.delete(f"/api/photos/{other['photo_id']}").status_code == 200
    assert _copies(app_module, other) == []


def test_two_exports_of_the_same_clip_at_once(app_module, kept, monkeypatch):
    """Both get the whole file, it is made once, and nothing half-written is left."""
    from fastapi.testclient import TestClient
    clip = kept("wide")
    calls, real = [], export.export_mp4
    gate = threading.Barrier(2, timeout=RUN_TIMEOUT)

    def slow(*a, **k):
        calls.append(k)
        time.sleep(0.3)  # long enough for the other request to arrive and wait
        return real(*a, **k)

    monkeypatch.setattr(export, "export_mp4", slow)
    results, errors = [None, None], []

    def ask(i):
        try:
            with TestClient(app_module.app) as c:
                gate.wait()
                results[i] = c.get(f"/api/clips/{clip['clip_id']}/export")
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(RUN_TIMEOUT)
    assert not errors and all(not t.is_alive() for t in threads)
    a, b = results
    assert a.status_code == b.status_code == 200
    assert a.content == b.content and len(a.content) == int(a.headers["content-length"])
    assert len(calls) == 1
    assert len(_copies(app_module, clip)) == 1 and not list(app_module.EXPORTS_DIR.glob("*.part"))
    assert app_module._export_locks == {}


def test_two_different_exports_at_once(app_module, kept):
    from fastapi.testclient import TestClient
    clip = kept("grey")
    results = {}

    def ask(name, params):
        with TestClient(app_module.app) as c:
            results[name] = c.get(f"/api/clips/{clip['clip_id']}/export", params=params)

    threads = [threading.Thread(target=ask, args=(n, p)) for n, p in
               (("mp4", {}), ("plain", {"mark": 0}), ("gif", {"format": "gif"}))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(RUN_TIMEOUT)
    assert {n: r.status_code for n, r in results.items()} == {"mp4": 200, "plain": 200, "gif": 200}
    assert results["gif"].content[:6] == b"GIF89a" and results["mp4"].content != results["plain"].content
    assert len(_copies(app_module, clip)) == 3


def test_leftover_part_files_are_cleared_at_startup(tmp_path):
    """A copy that was being made when the server stopped is unfinished: gone on the next start."""
    import sys
    data = tmp_path / "data"
    exports = data / "clips" / "exports"
    exports.mkdir(parents=True)
    (exports / "tmpabc.part").write_bytes(b"half a copy")
    (exports / "keep-0123.mp4").write_bytes(b"a finished copy")
    env = {**os.environ, "MEMORIA_DATA": str(data), "MEMORIA_NO_WORKER": "1"}
    done = subprocess.run([sys.executable, "-c", "import backend.app"], env=env, capture_output=True,
                          cwd=Path(__file__).resolve().parent.parent, timeout=RUN_TIMEOUT)
    assert done.returncode == 0, done.stderr.decode(errors="replace")[-800:]
    assert not (exports / "tmpabc.part").exists() and (exports / "keep-0123.mp4").exists()
