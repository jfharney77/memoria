"""Add the sounds of the day to a finished take: ambience (audio.py) and any spoken
lines (voice.py), laid under the clip in place.

add_sound() never raises for a sound problem. Sound is an extra: if a model is missing or
fails, the take stays silent and the returned note says which part was left out, so the
recipe can tell the truth about what the take contains.
"""
import os
import tempfile

from backend.generation import audio, voice

LINE_START = 0.6   # seconds before the first spoken line
LINE_GAP = 0.3     # pause between lines
AMBIENCE_ALONE = 0.8
AMBIENCE_UNDER_SPEECH = 0.45


def voice_key(name: str) -> str:
    """How a direction's name is matched to a stored voice: "Danny, 7" -> "danny"."""
    return (name or "").split(",")[0].strip().lower()


def planned(directions: list | None, voices: dict, video_backend: str) -> dict:
    """What add_sound() would do, without doing it. voices maps voice_key -> sample path."""
    ambience = audio.ambience_backend()
    skipped = []
    if ambience == "fal" and video_backend != "fal":
        # A Sketch take is promised to stay on this computer; cloud sound would upload it.
        ambience, skipped = "none", ["ambience"]
    lines = []
    if voice.voice_backend() != "none":
        for d in directions or []:
            line, key = (d.get("line") or "").strip(), voice_key(d.get("name", ""))
            if line and key in voices:
                lines.append({"name": d.get("name", ""), "line": line, "sample": voices[key]})
    return {"ambience": ambience, "lines": lines, "skipped": skipped}


def add_sound(clip_path: str, *, occasion: str | None, scene: str = "", directions: list | None = None,
              voices: dict | None = None, video_backend: str = "local", seconds: float = 5.0,
              seed: int | None = None, on_stage=None) -> dict | None:
    """Mux ambience and spoken lines into clip_path. Returns a note for the take's settings
    ({"ambience", "ambience_prompt", "voices", "failed", "skipped"}, and "spoken" when a line
    was: when each began, as a fraction of the clip, for the subtitles), or None when there was
    nothing to add. on_stage may raise (a stop request); that is the only thing let through."""
    plan = planned(directions, voices or {}, video_backend)
    if plan["ambience"] == "none" and not plan["lines"]:
        return {"ambience": None, "voices": [], "failed": [], "skipped": plan["skipped"]} \
            if plan["skipped"] else None
    if on_stage:
        on_stage("adding_sound", None)
    note = {"ambience": None, "ambience_prompt": None, "voices": [], "failed": [],
            "skipped": plan["skipped"]}
    with tempfile.TemporaryDirectory(prefix="reverie-sound-") as tmp:
        tracks = []
        if plan["ambience"] != "none":
            prompt = audio.ambience_prompt(occasion, scene)
            try:
                made = audio.generate_ambience(clip_path, prompt, tmp, plan["ambience"],
                                               seconds=seconds, seed=seed)
                if made:
                    tracks.append([made, AMBIENCE_ALONE, 0.0])
                    note["ambience"], note["ambience_prompt"] = plan["ambience"], prompt
            except Exception as exc:
                note["failed"].append({"part": "ambience", "detail": f"{type(exc).__name__}: {exc}"[:300]})
        at = LINE_START
        for i, item in enumerate(plan["lines"]):
            if on_stage:
                on_stage("adding_sound", None)
            try:
                raw = voice.speak(item["line"], item["sample"], os.path.join(tmp, f"line{i}.raw.wav"))
                if not raw:
                    continue
                wav = audio.to_wav(raw, os.path.join(tmp, f"line{i}.wav"), 44100)
                tracks.append([wav, 1.0, at])
                began = at
                at += audio.wav_seconds(wav) + LINE_GAP
                note["voices"].append(item["name"])
                note.setdefault("spoken", []).append(
                    {"line": item["line"], "start": round(began / (seconds or 5.0), 4)})
            except Exception as exc:
                note["failed"].append({"part": f"voice:{item['name']}",
                                       "detail": f"{type(exc).__name__}: {exc}"[:300]})
        if note["voices"] and tracks and note["ambience"]:
            tracks[0][1] = AMBIENCE_UNDER_SPEECH  # duck the room under the people
        if tracks:
            mixed = clip_path + ".sound.mp4"
            try:
                audio.mux(clip_path, [tuple(t) for t in tracks], mixed)
                os.replace(mixed, clip_path)
            except Exception as exc:
                if os.path.exists(mixed):
                    os.unlink(mixed)
                note.update(ambience=None, ambience_prompt=None, voices=[])
                note.pop("spoken", None)
                note["failed"].append({"part": "mix", "detail": f"{type(exc).__name__}: {exc}"[:300]})
    return note
