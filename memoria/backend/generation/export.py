"""A labelled copy of a finished clip, for when an imagining leaves the album.

An imagining is not footage, and the copy says so in two places:

- inside the file: title (the photo's caption) and comment/description carrying the same
  AI_LABEL the sound mux writes, the day it was made, and "made with Reverie from a still
  photograph". Always written.
- on the picture: a small line, "imagined from a photograph", in the lower corner for the
  whole clip. On by default for MP4 and always on for GIF, which has no metadata anyone reads.

Any line a person was directed to say is drawn in too (subtitles.py), above the small line,
because a copy has no page to show it.

The stored clip is only ever read. With nothing to draw the MP4 is a stream copy; otherwise
the picture is re-encoded (H.264, yuv420p, faststart) and the sound is copied.

The line is drawn with Pillow into a transparent PNG and laid on with ffmpeg's overlay
filter, because the ffmpeg build this app can count on (imageio-ffmpeg's static one) has no
drawtext filter. The font is Space Mono from frontend/fonts (SIL OFL, licence alongside it),
which Pillow's FreeType reads as shipped; if it can't, Pillow's built-in font is used.
"""
import os
import re
import subprocess
import tempfile
import unicodedata
from pathlib import Path
from urllib.parse import quote

from backend.generation import audio, subtitles
from backend.generation.audio import AI_LABEL
from backend.generation.style import _ffmpeg_exe

EXPORT_TIMEOUT = 300  # seconds; a hung ffmpeg must not hold a request forever
MARK_TEXT = "imagined from a photograph"
FORMATS = {"mp4": ("video/mp4", ".mp4"), "gif": ("image/gif", ".gif")}
GIF_MAX_WIDTH = 480
GIF_FPS = 12
FALLBACK_NAME = "reverie-imagining"
MARK_FONT = Path(__file__).resolve().parent.parent.parent / "frontend" / "fonts" / "spacemono-v17-latin-400.woff2"
_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                     *(f"LPT{i}" for i in range(1, 10))}


class Unavailable(RuntimeError):
    """ffmpeg is not on this computer, so no copy can be made."""


def label(made_on: str = "") -> str:
    """What the copy says about itself, wherever its metadata is read."""
    return f"{AI_LABEL}; made with Reverie from a still photograph{' on ' + made_on if made_on else ''}."


# ----------------------------------------------------------------- the file's name

def _clean(text: str) -> str:
    """A caption as a file name: nothing a file system or a header could trip on."""
    text = unicodedata.normalize("NFC", text or "")
    text = "".join(" " if unicodedata.category(c)[0] in "CZ" else c for c in text)  # controls, odd spaces
    text = re.sub(r'[\\/:*?"<>|]+', " ", text)
    text = re.sub(r"\s+", " ", text).strip(" .")
    return text[:80].rstrip(" .")


def download_names(caption: str, ext: str) -> tuple[str, str]:
    """(plain ASCII name, full Unicode name) for a copy of the photo with this caption."""
    full = _clean(caption)
    plain = unicodedata.normalize("NFKD", full).encode("ascii", "ignore").decode()
    plain = re.sub(r"[^A-Za-z0-9 ._'()+,=@&-]+", " ", plain)
    plain = re.sub(r"\s+", " ", plain).strip(" .")
    names = []
    for name in (plain, full):
        if not name or name.split(".")[0].upper() in _WINDOWS_RESERVED:
            name = f"{FALLBACK_NAME} {name}".strip() if name else FALLBACK_NAME
        names.append(name + ext)
    return names[0], names[1]


def content_disposition(caption: str, ext: str) -> str:
    """Served as a download: an ASCII filename every browser understands, and the real
    name (RFC 5987 filename*) for the ones that read it, when the two differ."""
    plain, full = download_names(caption, ext)
    header = f'attachment; filename="{plain}"'
    if full != plain:
        header += f"; filename*=UTF-8''{quote(full, safe='')}"
    return header


# ------------------------------------------------------------------- the picture

def video_size(path: str) -> tuple[int, int]:
    """(width, height) of a clip, read from ffmpeg's own report (no ffprobe needed)."""
    exe = _ffmpeg_exe()
    if not exe:
        raise Unavailable("ffmpeg is not available")
    err = subprocess.run([exe, "-nostdin", "-hide_banner", "-i", path], capture_output=True,
                         text=True, errors="replace", stdin=subprocess.DEVNULL, timeout=60).stderr
    for line in err.splitlines():
        if "Video:" in line:
            m = re.search(r"[ ,](\d{2,5})x(\d{2,5})(?=[ ,\[]|$)", line)
            if m:
                return int(m.group(1)), int(m.group(2))
    raise RuntimeError(f"couldn't read the size of {os.path.basename(path)}")


def _mark_font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.truetype(str(MARK_FONT), size)
    except Exception:
        try:
            return ImageFont.load_default(size)
        except Exception:
            return ImageFont.load_default()


def mark_image(width: int, height: int, out_png: str, text: str = MARK_TEXT) -> tuple[int, int, int]:
    """Draw the visible line for a picture of this size. Returns (w, h, margin) of the PNG.

    Small and quiet, but readable on anything: warm paper-white letters over a soft dark
    halo, so they hold on snow and on a night sky alike."""
    from PIL import Image, ImageDraw, ImageFilter

    size = max(9, round(min(width, height) * 0.034))
    margin = max(4, round(size * 0.9))
    room = max(width - 2 * margin, 8)
    while True:
        font = _mark_font(size)
        left, top, right, bottom = font.getbbox(text)
        if right - left <= room or size <= 6:
            break
        size -= 1
    pad = max(3, round(size * 0.6))
    w, h = right - left + 2 * pad, bottom - top + 2 * pad
    at = (pad - left, pad - top)
    halo = Image.new("L", (w, h), 0)
    ImageDraw.Draw(halo).text(at, text, font=font, fill=255, stroke_width=max(1, size // 7), stroke_fill=255)
    halo = halo.filter(ImageFilter.GaussianBlur(max(1.0, size / 7))).point(lambda v: min(255, int(v * 1.5)))
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    img.putalpha(halo.point(lambda v: int(v * 0.72)))          # the halo: dark, never solid
    letters = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(letters).text(at, text, font=font, fill=(244, 236, 220, 235))
    img = Image.alpha_composite(img, letters)
    if w > width:  # a picture too narrow even for the smallest letters
        scale = width / w
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
        margin = 0
    img.save(out_png, format="PNG")
    # the halo's padding is empty, so the letters sit `margin` from the edges, not margin + pad
    return img.size[0], img.size[1], max(margin - pad, 0)


def _run(cmd: list[str]):
    subprocess.run(cmd, check=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=EXPORT_TIMEOUT)


def _metadata(title: str, comment: str, made_on: str) -> list[str]:
    args = []
    for key, value in (("title", title), ("comment", comment), ("description", comment), ("date", made_on)):
        value = "".join(c for c in (value or "") if c == " " or unicodedata.category(c)[0] != "C").strip()
        if value:
            args += ["-metadata", f"{key}={value}"]
    return args


def _overlays(src: str, width: int, height: int, mark: bool, cues, tmp: str) -> list[tuple[str, str]]:
    """What is laid over a picture of this size: [(png, overlay options)]. The visible line
    sits in the lower-right corner and each subtitle, centred, just above where that goes."""
    laid = []
    lift = max(4, round(min(width, height) * 0.034))
    if mark:
        png = os.path.join(tmp, "mark.png")
        mw, mh, margin = mark_image(width, height, png)
        laid.append((png, f"x={max(width - mw - margin, 0)}:y={max(height - mh - margin, 0)}"))
        lift = margin + mh
    # A line on its own is up throughout; only lines that take turns need the clip's length.
    length = audio.media_seconds(src) if len(cues) > 1 else None
    for i, cue in enumerate(cues):
        png = os.path.join(tmp, f"line{i}.png")
        size = subtitles.draw(cue["text"], width, height, png)
        if not size:
            continue
        when = [f"gte(t,{cue['start'] * length:.3f})"] if cue["start"] > 0 else []
        when += [f"lt(t,{cue['end'] * length:.3f})"] if cue["end"] < 1 else []
        place = f"x={(width - size[0]) // 2}:y={max(height - size[1] - lift, 0)}"
        laid.append((png, place + (f":enable='{'*'.join(when)}'" if when else "")))
    return laid


def _lay(laid: list[tuple[str, str]], first: str) -> tuple[list[str], str, str]:
    """(ffmpeg inputs, filter steps, last label) that lay each picture over [first] in turn."""
    inputs, steps, last = [], "", first
    for i, (png, place) in enumerate(laid, start=1):
        inputs += ["-i", png]
        steps += f"[{last}][{i}:v:0]overlay={place}:format=auto[o{i}];"
        last = f"o{i}"
    return inputs, steps, last


def export_mp4(src: str, out_path: str, *, title: str = "", made_on: str = "", mark: bool = True,
               cues=()) -> str:
    """Write a labelled MP4 copy of src to out_path, with its subtitles (subtitles.cues)
    drawn in. src is only read."""
    exe = _ffmpeg_exe()
    if not exe:
        raise Unavailable("ffmpeg is not available, so a copy can't be made")
    meta = _metadata(title, label(made_on), made_on)
    with tempfile.TemporaryDirectory(prefix="reverie-mark-") as tmp:
        laid = _overlays(src, *video_size(src), mark, cues, tmp) if mark or cues else []
        if not laid:  # nothing drawn on it: the picture and sound are copied as they are
            _run([exe, "-nostdin", "-y", "-i", src, "-map", "0:v:0", "-map", "0:a?", "-c", "copy",
                  *meta, "-movflags", "+faststart", "-f", "mp4", out_path])
            return out_path
        inputs, steps, last = _lay(laid, "0:v:0")
        chain = f"{steps}[{last}]pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p[v]"
        _run([exe, "-nostdin", "-y", "-i", src, *inputs, "-filter_complex", chain,
              "-map", "[v]", "-map", "0:a?", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
              "-pix_fmt", "yuv420p", "-c:a", "copy", *meta, "-movflags", "+faststart",
              "-f", "mp4", out_path])
    return out_path


def gif_size(width: int, height: int) -> tuple[int, int]:
    w = min(GIF_MAX_WIDTH, width)
    return w, max(1, round(height * w / width))


def export_gif(src: str, out_path: str, *, made_on: str = "", cues=()) -> str:
    """Write a looping GIF of src to out_path: at most 480 px wide, 12 frames a second, its
    own palette, its subtitles, and always the visible line. src is only read."""
    exe = _ffmpeg_exe()
    if not exe:
        raise Unavailable("ffmpeg is not available, so a copy can't be made")
    w, h = gif_size(*video_size(src))
    with tempfile.TemporaryDirectory(prefix="reverie-mark-") as tmp:
        inputs, steps, last = _lay(_overlays(src, w, h, True, cues, tmp), "s")
        chain = (f"[0:v:0]fps={GIF_FPS},scale={w}:{h}:flags=lanczos[s];{steps}"
                 f"[{last}]split[a][b];[a]palettegen=stats_mode=diff[p];"
                 "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle")
        _run([exe, "-nostdin", "-y", "-i", src, *inputs, "-filter_complex", chain,
              "-metadata", f"comment={label(made_on)}", "-loop", "0", "-f", "gif", out_path])
    return out_path
