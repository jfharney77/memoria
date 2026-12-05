"""Phase 2 — a spoken line in a family member's voice.

speak(text, voice_sample_path, out_wav, backend) is the entry point, pluggable like
video.generate(). VOICE_BACKEND picks the backend; the default is "none".

Backends:
  none     — no speech (default).
  f5       — F5-TTS in this environment (`pip install f5-tts`). Zero-shot from the stored
             sample. Its weights are CC-BY-NC: personal use only.
  command  — any other engine, run as a separate program so its pinned packages stay out of
             this environment (Chatterbox, for instance, pins older torch and transformers
             and must live in its own virtualenv). VOICE_COMMAND is the command line, with
             {text_file}, {sample} and {out} filled in, e.g.
             VOICE_COMMAND="/opt/chatterbox/bin/python /opt/chatterbox/say.py {text_file} {sample} {out}"

Consent comes first (SPEC ethics note): the app only ever passes samples from its voices
table, and a voice can only be added there with a recorded statement that the person agreed
(or, for someone who has died, that their family did). Don't add a path around that.
"""
import gc
import os
import shlex
import subprocess
import tempfile

VOICE_BACKENDS = ("none", "f5", "command")
MAX_LINE_CHARS = 200   # a short line, subtitled — not a speech
COMMAND_TIMEOUT = 600


def voice_backend() -> str:
    b = (os.getenv("VOICE_BACKEND") or "none").strip().lower()
    return b if b in VOICE_BACKENDS else "none"


def speak(text: str, voice_sample_path: str, out_wav: str, backend: str | None = None) -> str | None:
    """Render text in the sampled voice. Returns out_wav, or None when the backend is "none"."""
    backend = backend or voice_backend()
    text = " ".join((text or "").split())[:MAX_LINE_CHARS]
    if backend == "none" or not text:
        return None
    if not os.path.isfile(voice_sample_path):
        raise FileNotFoundError(f"voice sample missing: {os.path.basename(voice_sample_path)}")
    if backend == "f5":
        return _speak_f5(text, voice_sample_path, out_wav)
    if backend == "command":
        return _speak_command(text, voice_sample_path, out_wav)
    raise ValueError(f"unknown voice backend: {backend}")


def _speak_f5(text: str, sample: str, out_wav: str) -> str:
    import torch
    from f5_tts.api import F5TTS

    tts = F5TTS(model=os.getenv("F5_MODEL", "F5TTS_v1_Base"),
                device="cuda" if torch.cuda.is_available() else "cpu")
    try:
        # ref_text="" lets F5-TTS transcribe the sample itself
        tts.infer(ref_file=sample, ref_text=os.getenv("F5_REF_TEXT", ""), gen_text=text,
                  file_wave=out_wav)
        return out_wav
    finally:  # one line, then give the memory back to the video model
        del tts
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _speak_command(text: str, sample: str, out_wav: str) -> str:
    template = os.getenv("VOICE_COMMAND")
    if not template:
        raise RuntimeError("Set VOICE_COMMAND to use the command voice backend.")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(text)
        text_file = f.name
    try:
        # The line goes in a file and every value is one argument: nothing typed into the
        # page is ever parsed by a shell.
        cmd = [part.format(text_file=text_file, sample=sample, out=out_wav)
               for part in shlex.split(template)]
        subprocess.run(cmd, check=True, capture_output=True, stdin=subprocess.DEVNULL,
                       timeout=COMMAND_TIMEOUT)
    finally:
        os.unlink(text_file)
    if not os.path.isfile(out_wav) or os.path.getsize(out_wav) == 0:
        raise RuntimeError("the voice command finished without writing a sound file")
    return out_wav
