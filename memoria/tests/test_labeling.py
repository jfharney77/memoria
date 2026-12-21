"""Download a kept clip labeled as AI-made: metadata always, a visible mark by default."""
import hashlib
import subprocess
from pathlib import Path

import pytest

from backend import labeling
from backend.generation.style import _ffmpeg_exe

FFMPEG = _ffmpeg_exe()
pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not available")


def _clip(path: Path, size="160x112") -> Path:
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc=size={size}:rate=24", "-t", "0.5",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def _frame(path: Path, out: Path):
    from PIL import Image
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", str(path), "-frames:v", "1", str(out)],
                   check=True)
    return Image.open(out).convert("RGB")


def _packets(path: Path) -> list[str]:
    r = subprocess.run([FFMPEG, "-loglevel", "error", "-i", str(path), "-map", "0:v",
                        "-c", "copy", "-f", "framemd5", "-"], capture_output=True, text=True, check=True)
    return [line.split(",")[-1].strip() for line in r.stdout.splitlines() if not line.startswith("#")]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


INFO = {"caption": "Grandma's porch", "model": "Lightricks/LTX-Video", "made_at": 1_700_000_000}


def test_metadata_says_ai_made(tmp_path):
    src = _clip(tmp_path / "src.mp4")
    for visible in (True, False):
        out = labeling.label_clip(src, tmp_path / f"out-{visible}.mp4", INFO, visible=visible)
        tags = labeling.read_metadata(out)
        assert tags["title"] == "Grandma's porch (AI-imagined)"
        for key in ("comment", "description"):
            assert tags[key].startswith(labeling.AI_SENTENCE)
            assert "Model: Lightricks/LTX-Video." in tags[key]
            assert "Made 2023-11-1" in tags[key]


def test_file_only_copies_the_stream_and_leaves_the_source_alone(tmp_path):
    src = _clip(tmp_path / "src.mp4")
    before = _sha(src)
    out = labeling.label_clip(src, tmp_path / "out.mp4", INFO, visible=False)
    assert _packets(out) == _packets(src)
    assert _sha(src) == before


def test_visible_mark_sits_in_the_bottom_left_corner(tmp_path):
    from PIL import ImageChops, ImageStat
    src = _clip(tmp_path / "src.mp4", size="320x224")
    before = _sha(src)
    out = labeling.label_clip(src, tmp_path / "out.mp4", INFO, visible=True)
    a, b = _frame(src, tmp_path / "a.png"), _frame(out, tmp_path / "b.png")
    w, h = a.size
    diff = ImageChops.difference(a, b)

    def changed(box):  # mean channel difference in a region; re-encoding alone stays small
        return sum(ImageStat.Stat(diff.crop(box)).mean) / 3

    assert changed((10, h - 24, 60, h - 12)) > 20
    assert changed((w - 60, 4, w - 4, 30)) < 6
    assert _sha(src) == before


def test_failure_raises_and_writes_nothing(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(labeling.LabelError):
        labeling.label_clip(bad, tmp_path / "out.mp4", INFO, visible=False)
    assert not (tmp_path / "out.mp4").exists()
    with pytest.raises(labeling.LabelError):
        labeling.label_clip(tmp_path / "missing.mp4", tmp_path / "out.mp4", INFO)


def test_download_name_is_filename_safe():
    assert labeling.download_name("Grandma's porch, 1994!") == "grandma-s-porch-1994-ai-imagined.mp4"
    assert labeling.download_name("") == "memory-ai-imagined.mp4"
    assert labeling.download_name("../../etc") == "etc-ai-imagined.mp4"


def _done_clip(app_module, photo_id, tmp_name="dl1"):
    _clip(app_module.CLIPS_DIR / f"{tmp_name}.mp4")
    with app_module.db() as conn:
        conn.execute("INSERT INTO clips (id, photo_id, filename, status, created_at, kept, settings)"
                     " VALUES (?, ?, ?, 'done', 1700000000, 1, ?)",
                     (tmp_name, photo_id, f"{tmp_name}.mp4", '{"model": "test-model"}'))
    return tmp_name


def test_endpoint_returns_labeled_copy(app_module, client, upload):
    photo = upload(color=(90, 120, 150), caption="porch")
    cid = _done_clip(app_module, photo["id"])
    kept = app_module.CLIPS_DIR / f"{cid}.mp4"
    before = _sha(kept)
    for mark in ("visible", "file"):
        r = client.get(f"/api/clips/{cid}/download?mark={mark}")
        assert r.status_code == 200, r.text
        assert r.headers["content-type"] == "video/mp4"
        assert 'porch-ai-imagined.mp4' in r.headers["content-disposition"]
        got = app_module.DATA / f"got-{mark}.mp4"
        got.write_bytes(r.content)
        assert labeling.read_metadata(got)["comment"].startswith(labeling.AI_SENTENCE)
        got.unlink()
    assert _sha(kept) == before
    assert list(app_module.EXPORTS_DIR.iterdir()) == []


def test_endpoint_refuses_unknown_unfinished_and_bad_mark(app_module, client, upload):
    photo = upload(color=(150, 120, 90))
    assert client.get("/api/clips/nope/download").status_code == 404
    with app_module.db() as conn:
        conn.execute("INSERT INTO clips (id, photo_id, status, created_at) VALUES ('q1', ?, 'queued', 0)",
                     (photo["id"],))
    assert client.get("/api/clips/q1/download").status_code == 400
    cid = _done_clip(app_module, photo["id"], "dl2")
    assert client.get(f"/api/clips/{cid}/download?mark=none").status_code == 400
