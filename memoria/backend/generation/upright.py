"""Which way up a photo is.

A phone held upright usually stores the picture lying on its side, plus an EXIF
orientation note saying how to turn it. Browsers, OpenCV and diffusers follow the note;
a plain Image.open() does not. Anything here that looks at a photo's shape, or hands its
pixels to something that may ignore the note, goes through this module.

Originals are only ever read.
"""
from pathlib import Path

ORIENTATION = 0x0112          # the EXIF tag; 1 = already upright, 2-4 = flip or half turn
SIDEWAYS = (5, 6, 7, 8)       # quarter turns: the stored width and height are swapped


def _orientation(im) -> int:
    try:
        value = im.getexif().get(ORIENTATION, 1)
    except Exception:  # damaged EXIF: take the pixels as they are
        return 1
    return value if value in range(1, 9) else 1


def size(path) -> tuple[int, int]:
    """The photo's (width, height) as a person sees it."""
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
        return (h, w) if _orientation(im) in SIDEWAYS else (w, h)


def needs_turning(path) -> bool:
    """Whether the photo carries a note asking for a turn or a flip. An unreadable file
    doesn't: whoever opens it next reports what's wrong with it."""
    from PIL import Image
    try:
        with Image.open(path) as im:
            return _orientation(im) != 1
    except OSError:
        return False


def load(path):
    """The photo as an RGB Pillow image, the right way up."""
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        if _orientation(im) != 1:
            return ImageOps.exif_transpose(im).convert("RGB")
        return im.convert("RGB")


def turned_copy(path, dest) -> Path:
    """Write an upright JPEG of the photo to dest. Its EXIF (the note, but also where and
    when it was taken) is left behind; its colour profile is kept."""
    im = load(path)
    im.save(dest, format="JPEG", quality=95, icc_profile=im.info.get("icc_profile"))
    return Path(dest)
