"""Label a clip as AI-made before it leaves the shoebox (SPEC.md, ethics note).

The label always goes into the file's metadata. Sharing sites often strip metadata, so by
default a small visible mark is also burned into the frame. Any line the person was
directed to say is drawn in as a subtitle (subtitles.py). The kept clip itself is only
read; the labeled copy is a new file.
"""
import re
import subprocess
import tempfile
import time
from pathlib import Path

from backend import subtitles
from backend.generation.style import _ffmpeg_exe

AI_SENTENCE = ("AI-generated video, imagined by Memoria from a still photo. "
               "The motion did not happen as shown.")
MARK_TEXT = "AI-IMAGINED"


class LabelError(RuntimeError):
    pass


def label_text(info: dict) -> str:
    parts = [AI_SENTENCE]
    if info.get("model"):
        parts.append(f"Model: {info['model']}.")
    if info.get("made_at"):
        parts.append("Made " + time.strftime("%Y-%m-%d", time.localtime(info["made_at"])) + ".")
    return " ".join(parts)


def download_name(caption: str | None) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (caption or "").lower()).strip("-")[:60].strip("-")
    return f"{slug or 'memory'}-ai-imagined.mp4"


def _probe(exe: str, src: Path) -> tuple[int, int, float | None]:
    """The clip's width, height and length in seconds (None if the file doesn't say)."""
    probe = subprocess.run([exe, "-hide_banner", "-i", str(src)], capture_output=True, text=True)
    m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", probe.stderr)
    if not m:
        raise LabelError("couldn't read the clip's size")
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", probe.stderr)
    secs = int(d.group(1)) * 3600 + int(d.group(2)) * 60 + float(d.group(3)) if d else None
    return int(m.group(1)), int(m.group(2)), secs


def _mark_png(width: int, height: int, out: Path) -> None:
    """The visible mark: small caps on a dark tab, sized to the frame."""
    from PIL import Image, ImageDraw, ImageFont

    size = max(10, round(min(width, height) * 0.045))
    font = ImageFont.load_default(size=size)
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    l, t, r, b = probe.textbbox((0, 0), MARK_TEXT, font=font)
    pad = max(4, size // 2)
    img = Image.new("RGBA", (r - l + 2 * pad, b - t + 2 * pad), (18, 16, 14, 190))
    ImageDraw.Draw(img).text((pad - l, pad - t), MARK_TEXT, font=font, fill=(240, 234, 221, 255))
    img.save(out)


def _overlays(src_size, secs, cues, visible: bool, tmp: Path) -> tuple[list[Path], str]:
    """The pictures laid over the clip and the ffmpeg filter that places them: the mark in
    the bottom-left corner, each subtitle centred just above it for its share of the clip."""
    w, h = src_size
    margin = max(6, round(min(w, h) * 0.03))
    pictures, places = [], []
    lift = margin
    if visible:
        mark = tmp / "mark.png"
        _mark_png(w, h, mark)
        pictures.append(mark)
        places.append(f"{margin}:H-h-{margin}")
        lift += margin + _png_height(mark)
    for i, cue in enumerate(cues):
        png = tmp / f"line{i}.png"
        if not subtitles.draw(cue["text"], w, h, png):
            continue
        when = []
        if cue["start"] > 0 or cue["end"] < 1:
            if secs is None:
                raise LabelError("couldn't read the clip's length")
            when = [f"gte(t,{cue['start'] * secs:.3f})"] if cue["start"] > 0 else []
            when += [f"lt(t,{cue['end'] * secs:.3f})"] if cue["end"] < 1 else []
        pictures.append(png)
        places.append(f"(W-w)/2:H-h-{lift}" + (f":enable='{'*'.join(when)}'" if when else ""))
    steps, last = [], "0:v"
    for i, place in enumerate(places, start=1):
        steps.append(f"[{last}][{i}:v]overlay={place}[v{i}]")
        last = f"v{i}"
    return pictures, ";".join(steps)


def _png_height(path: Path) -> int:
    from PIL import Image
    with Image.open(path) as im:
        return im.height


def label_clip(src, dest, info: dict, visible: bool = True, cues=()) -> Path:
    """Write a copy of `src` to `dest` labeled as AI-made. `info` holds the caption,
    model and made_at (epoch seconds) for the label; `cues` (subtitles.cues) are drawn in.
    With no cues and visible=False the video stream is copied untouched. Raises LabelError
    on any failure, or subtitles.SubtitleError when a line can't be drawn."""
    src, dest = Path(src), Path(dest)
    exe = _ffmpeg_exe()
    if not exe:
        raise LabelError("ffmpeg isn't installed")
    if not src.is_file():
        raise LabelError("the clip file is missing")
    text = label_text(info)
    title = f"{(info.get('caption') or 'A memory').strip()} (AI-imagined)"
    meta = ["-metadata", f"title={title}", "-metadata", f"comment={text}",
            "-metadata", f"description={text}"]
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        pictures, graph = [], ""
        if visible or cues:
            w, h, secs = _probe(exe, src)
            pictures, graph = _overlays((w, h), secs, cues, visible, Path(tmp))
        if pictures:
            cmd = [exe, "-y", "-i", str(src)]
            for p in pictures:
                cmd += ["-i", str(p)]
            cmd += ["-filter_complex", graph, "-map", f"[v{len(pictures)}]", "-map", "0:a?",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-c:a", "copy"]
        else:
            cmd = [exe, "-y", "-i", str(src), "-map", "0", "-c", "copy"]
        out = Path(tmp) / "labeled.mp4"
        r = subprocess.run(cmd + meta + ["-map_metadata", "-1", str(out)],
                           capture_output=True, text=True)
        if r.returncode != 0 or not out.exists():
            raise LabelError("ffmpeg couldn't write the labeled copy: "
                             + (r.stderr.strip().splitlines() or ["no output"])[-1])
        out.replace(dest)
    return dest


def read_metadata(path) -> dict:
    """The container's metadata tags, read with ffmpeg (used by tests and for checking)."""
    exe = _ffmpeg_exe()
    r = subprocess.run([exe, "-hide_banner", "-i", str(path), "-f", "ffmetadata", "-"],
                       capture_output=True, text=True)
    tags = {}
    for line in r.stdout.splitlines():
        if "=" in line and not line.startswith(";"):
            k, v = line.split("=", 1)
            tags[k.strip().lower()] = v.strip()
    return tags
