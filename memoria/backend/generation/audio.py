"""Phase 3 — scene ambience.

Preferred: MMAudio (video-to-audio, official <8 GB VRAM mode) — it watches the
generated clip and produces synchronized sound, optionally steered by a text
prompt built from the place label ("beach at sunset, gentle waves, gulls").
MMAudio ships as a repo rather than a pip package; clone it and call its
inference script, or use its ComfyUI node. This module wraps whichever you set
up, and provides the ffmpeg mux used by all phases.
"""
import subprocess


def mux(video_path: str, audio_paths: list[str], out_path: str) -> str:
    """Overlay one or more audio tracks (ambience, voice lines) onto a clip."""
    cmd = ["ffmpeg", "-y", "-i", video_path]
    for a in audio_paths:
        cmd += ["-i", a]
    if len(audio_paths) == 1:
        cmd += ["-map", "0:v", "-map", "1:a", "-c:v", "copy", "-shortest", out_path]
    else:
        n = len(audio_paths)
        inputs = "".join(f"[{i+1}:a]" for i in range(n))
        cmd += [
            "-filter_complex", f"{inputs}amix=inputs={n}:duration=shortest[a]",
            "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-shortest", out_path,
        ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out_path


def ambience_prompt(place_label: str, time_of_day: str = "") -> str:
    base = f"ambient sound of {place_label}"
    return f"{base}, {time_of_day}" if time_of_day else base
