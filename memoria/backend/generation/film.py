"""One film from several finished clips, one after the other: an album to keep or send.

Every clip is first brought to one size, one frame rate and one kind of sound in a temporary
file, with what export.py draws on a copy (the visible line, the subtitles), then the pieces
are joined. A clip of another shape is shown whole on black: nothing is cropped or stretched.
A silent clip stays silent between clips with sound, and a film of silent clips has no sound
track. No titles, music or transitions. The stored clips are only ever read.
"""
import os
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from backend.generation import export
from backend.generation.style import _ffmpeg_exe

AUDIO = "aresample=48000,aformat=sample_fmts=s16:channel_layouts=stereo"


def look(path: str) -> dict:
    """{size, fps, seconds, sound} of a clip, from ffmpeg's own report."""
    exe = _ffmpeg_exe()
    if not exe:
        raise export.Unavailable("ffmpeg is not available, so a film can't be made")
    said = subprocess.run([exe, "-nostdin", "-hide_banner", "-i", path], capture_output=True, text=True,
                          errors="replace", stdin=subprocess.DEVNULL, timeout=60).stderr
    video = next((line for line in said.splitlines() if "Video:" in line), "")
    size = re.search(r"[ ,](\d{2,5})x(\d{2,5})(?=[ ,\[]|$)", video)
    fps = re.search(r"([\d.]+) fps", video)
    length = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", said)
    if not size or not length:
        raise RuntimeError(f"couldn't read {os.path.basename(path)}")
    return {"size": (int(size.group(1)), int(size.group(2))),
            "fps": min(max(round(float(fps.group(1))) if fps else 24, 1), 60),
            "seconds": int(length.group(1)) * 3600 + int(length.group(2)) * 60 + float(length.group(3)),
            "sound": "Audio:" in said}


def canvas(sizes: list[tuple[int, int]]) -> tuple[int, int]:
    """The film's size: the commonest one among the larger of the two groups, wide and tall.
    Wide wins a draw between groups, and the larger picture a draw between sizes."""
    wide = [s for s in sizes if s[0] >= s[1]]
    tall = [s for s in sizes if s[0] < s[1]]
    counted = Counter(wide if len(wide) >= len(tall) else tall)
    w, h = max(counted, key=lambda s: (counted[s], s[0] * s[1]))
    return w + w % 2, h + h % 2


def make_film(parts: list[dict], out_path: str, *, title: str = "", made_on: str = "") -> str:
    """parts: [{"path": clip file, "cues": its subtitles}], in order. Writes an MP4."""
    exe = _ffmpeg_exe()
    if not exe:
        raise export.Unavailable("ffmpeg is not available, so a film can't be made")
    seen = [look(p["path"]) for p in parts]
    w, h = canvas([s["size"] for s in seen])
    rates = Counter(s["fps"] for s in seen)
    fps = max(rates, key=lambda f: (rates[f], f))
    sound = any(s["sound"] for s in seen)
    with tempfile.TemporaryDirectory(prefix="reverie-film-") as tmp:
        pieces = []
        for n, (part, s) in enumerate(zip(parts, seen)):
            piece, marks = Path(tmp) / f"{n:04d}.mov", Path(tmp) / f"marks{n:04d}"
            marks.mkdir()
            laid = export._overlays(part["path"], w, h, True, part.get("cues") or (), str(marks))
            inputs, steps, last = export._lay(laid, "fitted")
            chain = (f"[0:v:0]fps={fps},tpad=stop_mode=clone:stop_duration=2,scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos,"
                     f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,setsar=1[fitted];{steps}[{last}]format=yuv420p[v]")
            args = [exe, "-nostdin", "-y", "-i", part["path"], *inputs]
            if sound and not s["sound"]:
                args += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
                chain += f";[{len(laid) + 1}:a]{AUDIO}[a]"
            elif sound:
                chain += f";[0:a:0]{AUDIO},apad[a]"
            export._run([*args, "-filter_complex", chain, "-map", "[v]",
                         *(["-map", "[a]", "-c:a", "pcm_s16le"] if sound else []),
                         "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-t", f"{s['seconds']:.3f}",
                         "-video_track_timescale", "90000", "-f", "mov", str(piece)])
            pieces.append(piece)
        listing = Path(tmp) / "pieces.txt"
        listing.write_text("".join(f"file '{p.name}'\n" for p in pieces), encoding="utf-8")
        export._run([exe, "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-map", "0:v:0",
                     *(["-map", "0:a:0", "-c:a", "aac", "-b:a", "192k"] if sound else []), "-c:v", "copy",
                     *export._metadata(title, export.label(made_on), made_on), "-movflags", "+faststart",
                     "-f", "mp4", out_path])
    return out_path
