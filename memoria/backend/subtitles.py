"""The line a person was directed to say, shown as a subtitle.

cues() decides what is shown and when. The page draws it over the video and labeling.py
draws it into a downloaded copy; the stored clip itself never changes. Times are fractions
of the clip, so they hold whatever its length.
"""
import shutil
import subprocess
import unicodedata
from functools import lru_cache
from pathlib import Path

INK = (240, 234, 221, 255)
TAB = (18, 16, 14, 190)
# Tried in order when Pillow's own font can't draw a line (it has no accented letters).
FONT_NAMES = ("DejaVuSans.ttf", "NotoSans-Regular.ttf", "LiberationSans-Regular.ttf",
              "Arial.ttf", "arial.ttf", "Arial Unicode.ttf")


class SubtitleError(RuntimeError):
    """The line can't be drawn. The message is a sentence for the person."""


def cues(directions, prompt: str | None) -> list[dict]:
    """[{text, start, end}] for a take. Lines share the clip equally, in the order the
    people were directed. A line the prompt no longer holds (tweaked out) isn't shown."""
    lines = []
    for d in directions if isinstance(directions, list) else []:
        line = d.get("line") if isinstance(d, dict) else None
        if isinstance(line, str) and line.strip() and line.strip() in (prompt or ""):
            lines.append(unicodedata.normalize("NFC", " ".join(line.split())))
    n = len(lines)
    return [{"text": t, "start": i / n, "end": (i + 1) / n} for i, t in enumerate(lines)]


# ------------------------------------------------------------------- drawing

def _draws(font, ch: str) -> bool:
    """Whether the font has a glyph for ch, rather than its missing-glyph box."""
    if ch.isspace():
        return True
    return bytes(font.getmask(ch)) != bytes(font.getmask("\uffff"))


def _decorative(ch: str) -> bool:
    """Emoji, symbols and invisible joiners: leaving one out loses no words."""
    return (unicodedata.category(ch) in ("So", "Sk", "Cf", "Cn", "Co")
            or "\ufe00" <= ch <= "\ufe0f")


@lru_cache(maxsize=32)
def _fontconfig_file(chars: str) -> str | None:
    """A font file on this computer that covers chars, asked of fontconfig if it's there."""
    exe = shutil.which("fc-match")
    if not exe:
        return None
    charset = " ".join(f"{ord(c):x}" for c in chars)
    try:
        r = subprocess.run([exe, "-f", "%{file}", f"sans:charset={charset}"],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _font_for(text: str):
    """(load(size), text) for a font that draws every word of text, leaving out only
    decorative characters it lacks. Raises SubtitleError when no font can."""
    from PIL import ImageFont

    def candidates():
        yield lambda size: ImageFont.load_default(size=size)
        for name in FONT_NAMES:
            yield lambda size, name=name: ImageFont.truetype(name, size)
        letters = "".join(sorted({c for c in text if not c.isspace() and not _decorative(c)}))
        found = _fontconfig_file(letters) if letters else None
        if found:
            yield lambda size: ImageFont.truetype(found, size)

    for load in candidates():
        try:
            font = load(24)
        except OSError:
            continue  # not on this computer
        missing = {c for c in text if not _draws(font, c)}
        if all(_decorative(c) for c in missing):
            return load, " ".join("".join(c for c in text if c not in missing).split())
    raise SubtitleError("The subtitle couldn't be drawn, so nothing was downloaded. This "
                        "computer has no font with the letters in that line.")


def _wrap(text: str, font, width: float) -> list[str]:
    out, line = [], ""
    for word in text.split():
        while font.getlength(word) > width:  # a word (or unspaced script) wider than the frame
            cut = len(word)
            while cut > 1 and font.getlength(word[:cut]) > width:
                cut -= 1
            if line:
                out.append(line)
                line = ""
            out.append(word[:cut])
            word = word[cut:]
        trial = f"{line} {word}".strip()
        if line and font.getlength(trial) > width:
            out.append(line)
            line = word
        else:
            line = trial
    return out + [line] if line else out


def draw(text: str, width: int, height: int, out: Path) -> bool:
    """Draw one subtitle as a transparent PNG sized for a width x height frame. False if
    nothing in the line can be drawn as text (it was only an emoji)."""
    from PIL import Image, ImageDraw

    load, text = _font_for(text)
    if not text:
        return False
    size = max(12, round(min(width, height) * 0.055))
    while True:
        font = load(size)
        pad = max(3, size // 3)
        lines = _wrap(text, font, width * 0.86 - 2 * pad)
        step = round(size * 1.3)
        tall = step * len(lines) + 2 * pad
        # a short line fits in three rows; a long one gets smaller rather than taller
        if size <= 9 or (len(lines) <= 3 and tall <= height * 0.5):
            break
        size -= 1
    wide = round(max(font.getlength(line) for line in lines)) + 2 * pad
    img = Image.new("RGBA", (wide, tall), TAB)
    pen = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        pen.text((wide / 2, pad + step * (i + 0.5)), line, font=font, fill=INK, anchor="mm")
    img.save(out)
    return True
