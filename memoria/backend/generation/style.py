"""Era styling — ffmpeg filter chains applied to a finished clip.

The frontend previews eras with CSS filters; these chains are the production
equivalent, approximating the same look on the rendered video. Styling is
best-effort: if ffmpeg or the chain fails, the unstyled clip is kept.
"""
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


def apply_era(clip_path: str, era: str) -> bool:
    """Re-encode clip_path in place with the era's filter chain. Returns True on success."""
    vf = ERA_FILTERS.get(era)
    exe = _ffmpeg_exe()
    if not vf or not exe:
        return False
    # Only ever re-encode derivatives. Uploaded originals are stored read-only, so a
    # read-only input means someone passed an original: refuse rather than replace it.
    if not os.access(clip_path, os.W_OK):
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
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        return False
