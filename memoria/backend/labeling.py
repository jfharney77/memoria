"""Label a clip as AI-made before it leaves the shoebox (SPEC.md, ethics note).

The label always goes into the file's metadata. Sharing sites often strip metadata, so by
default a small visible mark is also burned into the frame. The kept clip itself is only
read; the labeled copy is a new file.
"""
import re
import subprocess
import tempfile
import time
from pathlib import Path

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


def _video_size(exe: str, src: Path) -> tuple[int, int]:
    probe = subprocess.run([exe, "-hide_banner", "-i", str(src)], capture_output=True, text=True)
    m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", probe.stderr)
    if not m:
        raise LabelError("couldn't read the clip's size")
    return int(m.group(1)), int(m.group(2))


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


def label_clip(src, dest, info: dict, visible: bool = True) -> Path:
    """Write a copy of `src` to `dest` labeled as AI-made. `info` holds the caption,
    model and made_at (epoch seconds) for the label. Raises LabelError on any failure."""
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
        if visible:
            w, h = _video_size(exe, src)
            mark = Path(tmp) / "mark.png"
            _mark_png(w, h, mark)
            margin = max(6, round(min(w, h) * 0.03))
            cmd = [exe, "-y", "-i", str(src), "-i", str(mark),
                   "-filter_complex", f"[0:v][1:v]overlay={margin}:H-h-{margin}[v]",
                   "-map", "[v]", "-map", "0:a?",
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
