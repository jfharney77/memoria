"""Era styling — ffmpeg filter chains applied to a finished clip.

The frontend previews eras with CSS filters; these chains are the production
equivalent, approximating the same look on the rendered video. Styling is
best-effort: if ffmpeg or the chain fails, the unstyled clip is kept.
"""
import logging
import os
import shutil
import subprocess
import tempfile

# Approximations of the design's CSS preview filters (see design_handoff_reverie).
ERA_FILTERS = {
    "Kodachrome 60s–70s":
        "eq=saturation=1.3:contrast=1.05,"
        "colorbalance=rs=.10:gs=.02:bs=-.10,noise=alls=12:allf=t",
    "Faded 80s print":
        "eq=saturation=.75:brightness=.06,gblur=sigma=0.4,noise=alls=7:allf=t",
    "90s camcorder":
        "eq=saturation=1.1:contrast=1.12,hue=h=-6,noise=alls=10:allf=t",
    "Disposable 2000s":
        "eq=saturation=1.2:brightness=.08:contrast=1.15,noise=alls=6:allf=t",
}


log = logging.getLogger("memoria.style")

# Why a take came (or will come) without its era's look, in words for the person making it:
# (before the takes are made, after a take was made).
UNKNOWN_ERA = ("Reverie has no look by that name, so the takes will come without one.",
               "Reverie has no look by that name, so the take was kept as it came.")
NO_FFMPEG = ("The era's look is added by ffmpeg, which isn't on this computer, so the takes "
             "will come without it. Install ffmpeg to have the look.",
             "The era's look is added by ffmpeg, which isn't on this computer, so the take was "
             "kept as it came. Install ffmpeg, then make the take again.")
ENCODE_FAILED = ("ffmpeg couldn't add the era's look to this take, so it was kept as it came. "
                 "Make the take again; if it keeps happening, the server's log says why.")

ENCODE_TIMEOUT = 300  # seconds; a hung ffmpeg must not hold the only worker


def _ffmpeg_exe() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def era_problem(era: str | None, ahead: bool = False) -> str | None:
    """Why an era's look can't be added on this computer, known without trying; None when
    nothing stands in its way (it can still fail while encoding). ahead: worded for takes
    not made yet."""
    if not era:
        return None
    if era not in ERA_FILTERS:
        return UNKNOWN_ERA[not ahead]
    if not _ffmpeg_exe():
        return NO_FFMPEG[not ahead]
    return None


def restyle(plain_path: str, current_path: str, out_path: str, era: str | None) -> str:
    """Write out_path: the plain picture with an era's look laid over it (none for None), with
    the sound and the labels of the clip as it is now. Both inputs are only read. Raises when
    it can't be done; the caller keeps the clip it had."""
    exe = _ffmpeg_exe()
    if not exe:
        raise RuntimeError("ffmpeg is not available")
    picture = (["-vf", ERA_FILTERS[era], "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18"]
               if era else ["-c:v", "copy"])
    subprocess.run(
        [exe, "-nostdin", "-y", "-i", plain_path, "-i", current_path, "-map", "0:v:0", "-map", "1:a?",
         "-map_metadata", "1", *picture, "-c:a", "copy", "-movflags", "+faststart", "-f", "mp4", out_path],
        check=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=ENCODE_TIMEOUT)
    return out_path


def apply_era(clip_path: str, era: str) -> bool:
    """Re-encode clip_path in place with the era's filter chain. Returns True on success."""
    vf = ERA_FILTERS.get(era)
    exe = _ffmpeg_exe()
    if not vf or not exe:
        log.warning("era %r not added to %s: %s", era, clip_path,
                    "unknown era" if not vf else "ffmpeg not found")
        return False
    # Only ever re-encode derivatives. Uploaded originals are stored read-only, so a
    # read-only input means someone passed an original: refuse rather than replace it.
    if not os.access(clip_path, os.W_OK):
        log.warning("era %r not added: %s is read-only", era, clip_path)
        return False
    fd, tmp = tempfile.mkstemp(suffix=".mp4", dir=os.path.dirname(clip_path))
    os.close(fd)
    try:
        subprocess.run(
            [exe, "-nostdin", "-y", "-i", clip_path, "-vf", vf,
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-c:a", "copy", tmp],
            check=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=ENCODE_TIMEOUT,
        )
        os.replace(tmp, clip_path)
        return True
    except Exception as exc:
        stderr = getattr(exc, "stderr", b"") or b""
        log.warning("era %r not added to %s: %s %s", era, clip_path, exc,
                    stderr[-800:].decode("utf-8", "replace"))
        if os.path.exists(tmp):
            os.unlink(tmp)
        return False
