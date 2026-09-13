"""Phase 2 — voice cloning with Chatterbox (MIT, ~4 GB VRAM).

pip install chatterbox-tts

Planned flow:
  1. User labels a person in a photo and uploads a 5-20 s voice sample
     (stored at data/voices/{person_id}.wav).
  2. speak() renders a line in that voice.
  3. ffmpeg muxes the line under the generated clip (see audio.mux).
"""
from functools import lru_cache


@lru_cache(maxsize=1)
def _load():
    from chatterbox.tts import ChatterboxTTS
    return ChatterboxTTS.from_pretrained(device="cuda")


def speak(text: str, voice_sample_path: str, out_wav: str) -> str:
    import torchaudio
    model = _load()
    wav = model.generate(text, audio_prompt_path=voice_sample_path)
    torchaudio.save(out_wav, wav, model.sr)
    return out_wav
