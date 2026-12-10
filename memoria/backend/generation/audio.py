"""Phase 3 — the sounds of the day: scene ambience for a finished take, and the mux.

generate_ambience(video_path, prompt, out_dir, backend) is the entry point, in the same
shape as video.generate(): one private function per backend, chosen by the
AMBIENCE_BACKEND env var. The default is "none", so nothing changes until a model is set up.

Backends:
  none          — no sound (default).
  stable-audio  — Stable Audio Open 1.0 through diffusers, on this computer. Text-to-audio
                  from the occasion pack's ambience notes. Needs `pip install torchsde`, and
                  the model is gated on Hugging Face: accept its licence there and log in
                  (`hf auth login`) once. About 5 GB to download.
  mmaudio       — MMAudio (video-to-audio: it watches the clip), run from its own checkout
                  and virtualenv so its pinned packages stay out of this one. Set MMAUDIO_DIR
                  to the clone and MMAUDIO_PYTHON to that environment's python. Weights are
                  CC-BY-NC: personal use only.
  fal           — MMAudio hosted on fal.ai (needs FAL_KEY). The generated clip is uploaded;
                  the original photo is not.

Sound is best-effort by design: run_job() keeps a silent take if any of this fails, and
records what happened in the take's settings. Each local backend is loaded for one job and
released, because it shares 8 GB of VRAM (and the system's RAM) with the video model.
"""
import re
import gc
import os
import subprocess
import tempfile
import wave
from pathlib import Path

AMBIENCE_BACKENDS = ("none", "stable-audio", "mmaudio", "fal")
DEFAULT_AMBIENCE = "quiet room tone, soft everyday household ambience"
NEGATIVE = "music, singing, speech, voices talking, low quality, distortion"
# Written into every muxed file, so an imagining is labelled wherever it travels.
AI_LABEL = "AI-generated imagining made with Reverie — not recovered footage"
MUX_TIMEOUT = 300
MMAUDIO_TIMEOUT = 900


def ambience_backend() -> str:
    b = (os.getenv("AMBIENCE_BACKEND") or "none").strip().lower()
    return b if b in AMBIENCE_BACKENDS else "none"


MAX_SCENE_IN_SOUND = 200


def ambience_prompt(occasion: str | None = None, scene: str = "") -> str:
    """What the moment sounded like: the scene direction first ("the dog barks"), then the
    occasion pack's ambience notes. Per-person directions and spoken lines never come here:
    a line is somebody's voice, which belongs to voice.py and needs their consent."""
    from backend.generation.prompts import OCCASIONS
    notes = OCCASIONS.get(occasion or "", {}).get("ambience") or DEFAULT_AMBIENCE
    scene = re.sub(r'"[^"]*"|\u201c[^\u201d]*\u201d', "", scene or "")   # quoted words are speech
    scene = " ".join(scene.split())[:MAX_SCENE_IN_SOUND].rstrip(" .!?\u2026,;:")
    lead = f"{scene[0].upper()}{scene[1:]}. " if scene else ""
    return f"{lead}Ambient sound, home-video recording: {notes}. Natural, unobtrusive, no music."


def generate_ambience(video_path: str, prompt: str, out_dir: str, backend: str | None = None, *,
                      seconds: float = 5.0, seed: int | None = None) -> str | None:
    """Make an ambience track for the clip. Returns the path of an audio (or audio-bearing)
    file inside out_dir, or None when the backend is "none"."""
    backend = backend or ambience_backend()
    if backend == "none":
        return None
    if backend == "stable-audio":
        return _ambience_stable_audio(prompt, out_dir, seconds, seed)
    if backend == "mmaudio":
        return _ambience_mmaudio(video_path, prompt, out_dir, seconds, seed)
    if backend == "fal":
        return _ambience_fal(video_path, prompt, out_dir, seconds, seed)
    raise ValueError(f"unknown ambience backend: {backend}")


def write_wav(path: str, samples, sample_rate: int) -> str:
    """Save float audio shaped (channels, n) in [-1, 1] as 16-bit PCM, standard library only."""
    import numpy as np
    a = np.asarray(samples, dtype="float32")
    if a.ndim == 1:
        a = a[None, :]
    pcm = (np.clip(a, -1.0, 1.0).T * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(a.shape[0])
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())
    return path


def _ambience_stable_audio(prompt: str, out_dir: str, seconds: float, seed: int | None) -> str:
    import torch
    from diffusers import StableAudioPipeline

    model = os.getenv("STABLE_AUDIO_MODEL", "stabilityai/stable-audio-open-1.0")
    pipe = StableAudioPipeline.from_pretrained(model, torch_dtype=torch.float16)
    try:
        pipe.enable_model_cpu_offload()
        audio = pipe(
            prompt,
            negative_prompt=NEGATIVE,
            audio_end_in_s=float(seconds),
            num_inference_steps=int(os.getenv("STABLE_AUDIO_STEPS", "60")),
            generator=torch.Generator().manual_seed(int(seed or 0)),
        ).audios
        out = os.path.join(out_dir, "ambience.wav")
        write_wav(out, audio[0].float().cpu().numpy(), pipe.vae.sampling_rate)
        return out
    finally:  # one job, then give the memory back to the video model
        try:
            pipe.maybe_free_model_hooks()
        except Exception:
            pass
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _ambience_mmaudio(video_path: str, prompt: str, out_dir: str, seconds: float,
                      seed: int | None) -> str:
    clone = os.getenv("MMAUDIO_DIR")
    if not clone or not (Path(clone) / "demo.py").is_file():
        raise RuntimeError("Set MMAUDIO_DIR to an MMAudio checkout to use the mmaudio backend.")
    python = os.getenv("MMAUDIO_PYTHON") or "python"
    cmd = [python, "demo.py", "--video", os.path.abspath(video_path), "--prompt", prompt,
           "--negative_prompt", NEGATIVE, "--duration", str(int(round(seconds))),
           "--output", os.path.abspath(out_dir), "--skip_video_composite"]
    if seed is not None:
        cmd += ["--seed", str(int(seed))]
    if os.getenv("MMAUDIO_VARIANT"):
        cmd += ["--variant", os.environ["MMAUDIO_VARIANT"]]
    subprocess.run(cmd, cwd=clone, check=True, capture_output=True, stdin=subprocess.DEVNULL,
                   timeout=MMAUDIO_TIMEOUT)
    made = sorted(Path(out_dir).glob("*.flac")) + sorted(Path(out_dir).glob("*.wav"))
    if not made:
        raise RuntimeError("MMAudio finished without writing a sound file")
    return str(made[0])


def _ambience_fal(video_path: str, prompt: str, out_dir: str, seconds: float,
                  seed: int | None) -> str:
    import fal_client
    from backend.generation.video import _download

    if not os.getenv("FAL_KEY"):
        raise RuntimeError("Set FAL_KEY to use the cloud backend.")
    arguments = {"video_url": fal_client.upload_file(video_path), "prompt": prompt,
                 "negative_prompt": NEGATIVE, "duration": int(round(seconds))}
    if seed is not None:
        arguments["seed"] = int(seed)
    result = fal_client.subscribe(os.getenv("FAL_AMBIENCE_MODEL", "fal-ai/mmaudio-v2"),
                                  arguments=arguments)
    video = result.get("video") if isinstance(result, dict) else None
    url = video.get("url") if isinstance(video, dict) else None
    if not isinstance(url, str) or not url.startswith("https://"):
        raise RuntimeError("fal.ai returned no sound for this clip")
    out = os.path.join(out_dir, "ambience.mp4")  # the clip again, now with a sound track
    _download(url, out)
    return out


def mux(video_path: str, tracks: list, out_path: str, label: str = AI_LABEL) -> str:
    """Lay audio tracks under a clip without re-encoding the picture.

    tracks: (path, volume, delay_seconds) tuples, or bare paths. Ambience sits low and
    starts at zero; spoken lines are louder and can start later. The picture's length
    wins: sound is padded or cut to it. The file is tagged as AI-generated."""
    from backend.generation.style import _ffmpeg_exe

    exe = _ffmpeg_exe()
    if not exe:
        raise RuntimeError("ffmpeg is not available, so sound can't be added")
    norm = [(t, 1.0, 0.0) if isinstance(t, (str, os.PathLike)) else
            (t[0], float(t[1]) if len(t) > 1 else 1.0, float(t[2]) if len(t) > 2 else 0.0)
            for t in tracks]
    if not norm:
        raise ValueError("no audio tracks to mux")
    cmd = [exe, "-nostdin", "-y", "-i", video_path]
    for path, _, _ in norm:
        cmd += ["-i", str(path)]
    chains = []
    for i, (_, volume, delay) in enumerate(norm):
        ms = max(0, int(delay * 1000))
        chains.append(f"[{i + 1}:a]aresample=44100,volume={volume:.3f},adelay={ms}:all=1[a{i}]")
    mix = "".join(f"[a{i}]" for i in range(len(norm)))
    # Pad or cut the mix to the picture's exact length (an open-ended pad never finishes).
    length = media_seconds(video_path)
    chains.append(f"{mix}amix=inputs={len(norm)}:duration=longest:normalize=0,"
                  f"apad=whole_dur={length:.3f},atrim=0:{length:.3f}[a]")
    cmd += ["-filter_complex", ";".join(chains), "-map", "0:v:0", "-map", "[a]",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-t", f"{length:.3f}",
            "-metadata", f"comment={label}", "-movflags", "+faststart", out_path]
    subprocess.run(cmd, check=True, capture_output=True, stdin=subprocess.DEVNULL,
                   timeout=MUX_TIMEOUT)
    return out_path


def media_seconds(path: str) -> float:
    """Length of a media file, read from ffmpeg's own report (no ffprobe needed)."""
    import re
    from backend.generation.style import _ffmpeg_exe

    exe = _ffmpeg_exe()
    if not exe:
        raise RuntimeError("ffmpeg is not available")
    err = subprocess.run([exe, "-nostdin", "-i", path], capture_output=True, text=True,
                         stdin=subprocess.DEVNULL, timeout=60).stderr
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", err)
    if not m:
        raise RuntimeError(f"couldn't read the length of {os.path.basename(path)}")
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def to_wav(src: str, out_wav: str, sample_rate: int = 24000) -> str:
    """Decode any audio ffmpeg understands to mono 16-bit WAV. Raises if it isn't audio."""
    from backend.generation.style import _ffmpeg_exe

    exe = _ffmpeg_exe()
    if not exe:
        raise RuntimeError("ffmpeg is not available, so the recording can't be read")
    subprocess.run([exe, "-nostdin", "-y", "-i", src, "-vn", "-ac", "1", "-ar", str(sample_rate),
                    "-c:a", "pcm_s16le", out_wav],
                   check=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=120)
    return out_wav


def wav_seconds(path: str) -> float:
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate() or 1)
