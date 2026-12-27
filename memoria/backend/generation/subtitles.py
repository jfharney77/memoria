"""The line a person was directed to say, shown as a subtitle.

cues() decides what is shown and when. The page lays it over the playing clip and export.py
draws it into a copy; the stored clip itself never changes, because the album crops it and
would cut the words off. Times are fractions of the clip, so they hold whatever its length.
"""
import shutil
import subprocess
import unicodedata
from functools import lru_cache
from pathlib import Path

INK = (244, 236, 220, 255)
TAB = (18, 16, 14, 190)
# The page's own font first. It covers western European letters; the others are tried in
# order, if this computer has them, for a line that needs more.
PAGE_FONT = Path(__file__).resolve().parent.parent.parent / "frontend" / "fonts" / "instrumentsans-v4-latin.woff2"
OTHER_FONTS = ("DejaVuSans.ttf", "NotoSans-Regular.ttf", "LiberationSans-Regular.ttf",
               "Arial.ttf", "arial.ttf", "Arial Unicode.ttf")
NO_FONT = ("The words in this clip couldn't be drawn, so no copy was made. This computer has "
           "no font with the letters in that line.")


class CannotDraw(RuntimeError):
    """No font here has the line's letters. The message is a sentence for the person."""


def cues(directions, prompt: str | None, sound: dict | None = None) -> list[dict]:
    """[{text, start, end}] for a take, together covering the whole clip.

    prompt is the compiled one, which holds each line as it was typed: a line that is no
    longer in it (tweaked out) isn't shown. sound is the take's stored sound note."""
    lines = []
    for d in directions if isinstance(directions, list) else []:
        line = d.get("line") if isinstance(d, dict) else None
        if isinstance(line, str) and line.strip() and line.strip() in (prompt or ""):
            lines.append(unicodedata.normalize("NFC", " ".join(line.split())))
    if not lines:
        return []
    starts = _spoken_starts(lines, sound) or [i / len(lines) for i in range(len(lines))]
    return [{"text": text, "start": start, "end": end}
            for text, start, end in zip(lines, starts, starts[1:] + [1])]


def _spoken_starts(lines: list[str], sound: dict | None) -> list[float] | None:
    """When each line begins, if every one was spoken and begins before the clip ends.
    The first is up from the start: words a moment before the voice are easier to follow."""
    spoken = (sound or {}).get("spoken")
    try:
        if [" ".join(s["line"].split()) for s in spoken] != lines:
            return None
        starts = [0] + [float(s["start"]) for s in spoken[1:]]
    except (TypeError, KeyError, ValueError, AttributeError):
        return None
    return starts if all(a < b for a, b in zip(starts, starts[1:] + [1])) else None


# ------------------------------------------------------------------- drawing

def _draws(font, ch: str) -> bool:
    """Whether the font has a glyph for ch, rather than its missing-glyph box."""
    return ch.isspace() or bytes(font.getmask(ch)) != bytes(font.getmask("\uffff"))


def _decorative(ch: str) -> bool:
    """Emoji, symbols and invisible joiners: leaving one out loses no words."""
    return (unicodedata.category(ch) in ("So", "Sk", "Cf", "Cn", "Co")
            or "\ufe00" <= ch <= "\ufe0f")


@lru_cache(maxsize=32)
def _fontconfig_file(letters: str) -> str | None:
    """A font on this computer that covers these letters, asked of fontconfig if it's there."""
    exe = shutil.which("fc-match")
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "-f", "%{file}", "sans:charset=" + " ".join(f"{ord(c):x}" for c in letters)],
                           capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=10)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _font_for(text: str):
    """(load(size), text) with a font that draws every word of text, less any decorative
    characters it lacks. Raises CannotDraw when no font here can."""
    from PIL import ImageFont

    def files():
        yield str(PAGE_FONT)
        yield from OTHER_FONTS
        letters = "".join(sorted({c for c in text if not c.isspace() and not _decorative(c)}))
        found = _fontconfig_file(letters) if letters else None
        if found:
            yield found

    for file in files():
        try:
            font = ImageFont.truetype(file, 24)
        except OSError:
            continue  # not on this computer
        missing = {c for c in text if not _draws(font, c)}
        if all(_decorative(c) for c in missing):
            kept = " ".join("".join(c for c in text if c not in missing).split())
            return (lambda size: ImageFont.truetype(file, size)), kept
    raise CannotDraw(NO_FONT)


def _wrap(text: str, font, width: float) -> list[str]:
    rows, row = [], ""
    for word in text.split():
        while len(word) > 1 and font.getlength(word) > width:  # wider than the frame: cut it
            cut = len(word) - 1
            while cut > 1 and font.getlength(word[:cut]) > width:
                cut -= 1
            if row:
                rows.append(row)
                row = ""
            rows.append(word[:cut])
            word = word[cut:]
        trial = f"{row} {word}".strip()
        if row and font.getlength(trial) > width:
            rows.append(row)
            row = word
        else:
            row = trial
    return rows + [row] if row else rows


def draw(text: str, width: int, height: int, out_png: str) -> tuple[int, int] | None:
    """Draw one subtitle as a transparent PNG for a picture of this size. Returns its
    (w, h), or None when the line is only emoji the font lacks."""
    from PIL import Image, ImageDraw

    load, text = _font_for(text)
    if not text:
        return None
    size = max(9, round(min(width, height) * 0.055))
    while True:
        font = load(size)
        pad = max(2, size // 3)
        rows = _wrap(text, font, max(width * 0.86 - 2 * pad, 8))
        step = round(size * 1.3)
        tall = step * len(rows) + 2 * pad
        # a short line fits in three rows; a long one gets smaller rather than taller
        if size <= 6 or (len(rows) <= 3 and tall <= height * 0.5):
            break
        size -= 1
    wide = min(round(max(font.getlength(row) for row in rows)) + 2 * pad, width)
    img = Image.new("RGBA", (wide, tall), TAB)
    pen = ImageDraw.Draw(img)
    for i, row in enumerate(rows):
        pen.text((wide / 2, pad + step * (i + 0.5)), row, font=font, fill=INK, anchor="mm")
    img.save(out_png, format="PNG")
    return img.size
