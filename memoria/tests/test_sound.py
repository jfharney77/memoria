"""Tests for the sounds of the day: ambience and the mux (generation/audio.py), spoken
lines (generation/voice.py) and the orchestration that lays them under a take
(generation/sound.py).

No model is loaded and nothing touches the network: diffusers, torch, fal_client and
f5_tts are replaced in sys.modules, and the external-program backends run small scripts
written into tmp_path. The ffmpeg tests use the real binary the app would use and are
skipped when there is none. Every subprocess started here has a timeout.
"""
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from backend.generation import audio, prompts, sound, style, video, voice

RUN_TIMEOUT = 60  # seconds, for every subprocess a test starts itself


@pytest.fixture(autouse=True)
def _quiet_environment(monkeypatch):
    """Start every test with no sound backend configured, and short subprocess timeouts."""
    for var in ("AMBIENCE_BACKEND", "VOICE_BACKEND", "VOICE_COMMAND", "MMAUDIO_DIR", "MMAUDIO_PYTHON",
                "MMAUDIO_VARIANT", "STABLE_AUDIO_MODEL", "STABLE_AUDIO_STEPS", "FAL_KEY",
                "FAL_AMBIENCE_MODEL", "F5_MODEL", "F5_REF_TEXT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(audio, "MUX_TIMEOUT", RUN_TIMEOUT)
    monkeypatch.setattr(audio, "MMAUDIO_TIMEOUT", RUN_TIMEOUT)
    monkeypatch.setattr(voice, "COMMAND_TIMEOUT", RUN_TIMEOUT)


# ----------------------------------------------------------------- helpers

def tone(seconds=1.0, rate=8000, freq=440.0, amp=0.5):
    t = np.arange(int(seconds * rate)) / rate
    return amp * np.sin(2 * np.pi * freq * t)


def read_wav(path):
    """(channels, sample rate, samples as floats in [-1, 1] shaped (frames, channels))."""
    with wave.open(str(path), "rb") as w:
        assert w.getsampwidth() == 2
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        return w.getnchannels(), w.getframerate(), data.reshape(-1, w.getnchannels()) / 32767.0


def rms(samples) -> float:
    a = np.asarray(samples, dtype="float64")
    return float(np.sqrt(np.mean(a * a))) if a.size else 0.0


@pytest.fixture(scope="module")
def ffmpeg():
    exe = style._ffmpeg_exe()
    if not exe:
        pytest.skip("ffmpeg is not available")
    return exe


def run_ffmpeg(exe, *args, check=True):
    return subprocess.run([exe, "-nostdin", "-y", *args], check=check, capture_output=True,
                          stdin=subprocess.DEVNULL, timeout=RUN_TIMEOUT)


@pytest.fixture(scope="module")
def tiny_video(ffmpeg, tmp_path_factory) -> Path:
    """Two silent seconds of test pattern, 64x48 at 24 fps."""
    out = tmp_path_factory.mktemp("sound-video") / "picture.mp4"
    run_ffmpeg(ffmpeg, "-f", "lavfi", "-i", "testsrc=size=64x48:rate=24:duration=2",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out))
    return out


def streams(exe, path) -> list:
    """Kinds of the streams in a file, in order, from ffmpeg's own report."""
    err = subprocess.run([exe, "-nostdin", "-i", str(path)], capture_output=True, text=True,
                         stdin=subprocess.DEVNULL, timeout=RUN_TIMEOUT).stderr
    return re.findall(r"Stream #\d+:\d+.*?: (Video|Audio)", err)


def video_packets(exe, path, tmp_path, name) -> bytes:
    """The video stream's packet data, copied out without decoding."""
    out = tmp_path / f"{name}.h264"
    run_ffmpeg(exe, "-i", str(path), "-map", "0:v:0", "-c", "copy", "-an", "-f", "h264", str(out))
    return out.read_bytes()


def comment_of(exe, path) -> str | None:
    out = subprocess.run([exe, "-nostdin", "-i", str(path), "-f", "ffmetadata", "-"],
                         capture_output=True, stdin=subprocess.DEVNULL, timeout=RUN_TIMEOUT).stdout
    m = re.search(r"^comment=(.*)$", out.decode("utf-8"), re.M)
    return m.group(1) if m else None


def decoded(path, tmp_path, name="decoded", rate=8000):
    """A file's sound as mono floats at `rate`."""
    wav = audio.to_wav(str(path), str(tmp_path / f"{name}.wav"), rate)
    return read_wav(wav)[2][:, 0]


# ------------------------------------------------------- backend selection

@pytest.mark.parametrize("value,expected", [
    (None, "none"), ("", "none"), ("none", "none"), ("stable-audio", "stable-audio"),
    ("mmaudio", "mmaudio"), ("fal", "fal"), ("  FAL \n", "fal"), ("Stable-Audio", "stable-audio"),
    ("bogus", "none"), ("stable_audio", "none"), ("local", "none"), ("f5", "none"),
])
def test_ambience_backend_env(monkeypatch, value, expected):
    if value is not None:
        monkeypatch.setenv("AMBIENCE_BACKEND", value)
    assert audio.ambience_backend() == expected


@pytest.mark.parametrize("value,expected", [
    (None, "none"), ("", "none"), ("none", "none"), ("f5", "f5"), ("command", "command"),
    (" Command ", "command"), ("F5", "f5"), ("bogus", "none"), ("chatterbox", "none"),
    ("fal", "none"), ("f5-tts", "none"),
])
def test_voice_backend_env(monkeypatch, value, expected):
    if value is not None:
        monkeypatch.setenv("VOICE_BACKEND", value)
    assert voice.voice_backend() == expected


def test_backend_lists():
    assert audio.AMBIENCE_BACKENDS == ("none", "stable-audio", "mmaudio", "fal")
    assert voice.VOICE_BACKENDS == ("none", "f5", "command")


# ----------------------------------------------------------- ambience_prompt

@pytest.mark.parametrize("occasion", sorted(prompts.OCCASIONS))
def test_ambience_prompt_uses_the_occasion_pack(occasion):
    notes = prompts.OCCASIONS[occasion]["ambience"]
    text = audio.ambience_prompt(occasion)
    assert text == f"Ambient sound, home-video recording: {notes}. Natural, unobtrusive, no music."
    # sound notes, not the motion template that goes to the video model
    assert prompts.OCCASIONS[occasion]["motion"] not in text


def test_every_occasion_has_ambience_notes_and_its_own_prompt():
    made = {audio.ambience_prompt(o) for o in prompts.OCCASIONS}
    assert len(made) == len(prompts.OCCASIONS)
    assert all(prompts.OCCASIONS[o]["ambience"].strip() for o in prompts.OCCASIONS)


@pytest.mark.parametrize("occasion", [None, "", "Tuesday", "birthday", "Birthday "])
def test_ambience_prompt_for_an_unknown_occasion_is_room_tone(occasion):
    text = audio.ambience_prompt(occasion)
    assert audio.DEFAULT_AMBIENCE in text
    assert text == audio.ambience_prompt() == audio.ambience_prompt(None, "")
    for pack in prompts.OCCASIONS.values():
        assert pack["ambience"] not in text


@pytest.mark.parametrize("occasion", [None, "Birthday", "Tuesday"])
def test_the_scene_direction_leads_the_ambience_prompt_but_quoted_speech_does_not(occasion):
    """'The dog barks' has to reach the sound model; somebody's words must not (2026-12-05)."""
    text = audio.ambience_prompt(occasion, '  the dog barks twice.  ')
    assert text == "The dog barks twice. " + audio.ambience_prompt(occasion)
    spoken = audio.ambience_prompt(occasion, 'Danny says "zxqv hello there" and the dog barks')
    assert spoken.startswith("Danny says and the dog barks. Ambient sound")
    assert "zxqv" not in spoken and "hello there" not in spoken
    assert audio.ambience_prompt(occasion, '"only words"') == audio.ambience_prompt(occasion)
    assert audio.ambience_prompt(occasion, "   ") == audio.ambience_prompt(occasion)
    long = audio.ambience_prompt(occasion, "bark " * 200)
    assert len(long) < len(audio.ambience_prompt(occasion)) + audio.MAX_SCENE_IN_SOUND + 3


def test_per_person_directions_and_lines_never_reach_the_ambience_prompt(studio, clip, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    note = sound.add_sound(str(clip), occasion="Birthday", scene="",
                           directions=[{"name": "Gran", "action": "claps qwzx", "line": "happy vbnm day"}],
                           voices={}, video_backend="local", seconds=3, seed=1, on_stage=lambda *a: None)
    assert note["ambience_prompt"] == audio.ambience_prompt("Birthday")
    assert "qwzx" not in note["ambience_prompt"] and "vbnm" not in note["ambience_prompt"]


def test_ambience_prompt_asks_for_no_music_and_the_negative_rules_out_speech():
    assert "no music" in audio.ambience_prompt("Birthday")
    assert "speech" in audio.NEGATIVE and "music" in audio.NEGATIVE


# ------------------------------------------------------ write_wav, wav_seconds

def test_write_wav_mono_from_a_flat_array(tmp_path):
    samples = np.array([0.0, 0.5, -0.5, 1.0, -1.0, 0.25])
    out = audio.write_wav(str(tmp_path / "m.wav"), samples, 8000)
    assert out == str(tmp_path / "m.wav")
    channels, rate, data = read_wav(out)
    assert (channels, rate) == (1, 8000) and data.shape == (6, 1)
    assert np.allclose(data[:, 0], samples, atol=1 / 32767)
    with wave.open(out, "rb") as w:
        assert w.getsampwidth() == 2 and w.getnframes() == 6 and w.getcomptype() == "NONE"


def test_write_wav_mono_from_one_row(tmp_path):
    out = audio.write_wav(str(tmp_path / "m.wav"), np.array([[0.1, 0.2, 0.3]]), 16000)
    channels, rate, data = read_wav(out)
    assert (channels, rate) == (1, 16000)
    assert np.allclose(data[:, 0], [0.1, 0.2, 0.3], atol=1 / 32767)


def test_write_wav_stereo_keeps_the_channels_apart(tmp_path):
    left, right = np.array([0.5, 0.5, 0.5, 0.5]), np.array([-0.25, 0.0, 0.25, 0.75])
    out = audio.write_wav(str(tmp_path / "s.wav"), np.stack([left, right]), 44100)
    channels, rate, data = read_wav(out)
    assert (channels, rate) == (2, 44100) and data.shape == (4, 2)
    assert np.allclose(data[:, 0], left, atol=1 / 32767)
    assert np.allclose(data[:, 1], right, atol=1 / 32767)


def test_write_wav_clips_out_of_range_samples(tmp_path):
    out = audio.write_wav(str(tmp_path / "c.wav"), [2.0, -3.5, 1.0001, 0.0, -1.0], 8000)
    with wave.open(out, "rb") as w:
        pcm = np.frombuffer(w.readframes(5), dtype="<i2")
    assert pcm.tolist() == [32767, -32767, 32767, 0, -32767]  # clipped, never wrapped round


def test_write_wav_takes_plain_lists_and_float_sample_rates(tmp_path):
    out = audio.write_wav(str(tmp_path / "l.wav"), [[0.0, 0.5], [0.5, 0.0]], 22050.0)
    channels, rate, data = read_wav(out)
    assert (channels, rate) == (2, 22050)
    assert np.allclose(data, [[0.0, 0.5], [0.5, 0.0]], atol=1 / 32767)


@pytest.mark.parametrize("rate,frames", [(8000, 8000), (8000, 12000), (44100, 22050), (24000, 1)])
def test_wav_seconds(tmp_path, rate, frames):
    out = audio.write_wav(str(tmp_path / "w.wav"), np.zeros(frames), rate)
    assert audio.wav_seconds(out) == pytest.approx(frames / rate)


def test_wav_seconds_counts_frames_not_samples_for_stereo(tmp_path):
    out = audio.write_wav(str(tmp_path / "w.wav"), np.zeros((2, 16000)), 8000)
    assert audio.wav_seconds(out) == pytest.approx(2.0)


def test_wav_seconds_of_an_empty_wav_is_zero(tmp_path):
    out = audio.write_wav(str(tmp_path / "w.wav"), np.zeros(0), 8000)
    assert audio.wav_seconds(out) == 0.0


def test_wav_seconds_refuses_something_that_is_not_a_wav(tmp_path):
    p = tmp_path / "not.wav"
    p.write_text("hello")
    with pytest.raises(Exception):
        audio.wav_seconds(str(p))


# ------------------------------------------------- media_seconds, to_wav (ffmpeg)

def test_media_seconds_of_a_video_and_a_wav(tiny_video, tmp_path):
    assert audio.media_seconds(str(tiny_video)) == pytest.approx(2.0, abs=0.05)
    wav = audio.write_wav(str(tmp_path / "t.wav"), tone(1.5), 8000)
    assert audio.media_seconds(wav) == pytest.approx(1.5, abs=0.02)


def test_media_seconds_refuses_a_text_file_and_a_missing_file(ffmpeg, tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("not a recording")
    with pytest.raises(RuntimeError, match="notes.txt"):
        audio.media_seconds(str(p))
    with pytest.raises(RuntimeError, match="gone.mp4"):
        audio.media_seconds(str(tmp_path / "gone.mp4"))


def test_media_seconds_without_ffmpeg(monkeypatch, tmp_path):
    monkeypatch.setattr(style, "_ffmpeg_exe", lambda: None)
    with pytest.raises(RuntimeError, match="ffmpeg is not available"):
        audio.media_seconds(str(tmp_path / "x.mp4"))


def test_to_wav_makes_mono_16_bit_at_the_default_rate(ffmpeg, tmp_path):
    src = audio.write_wav(str(tmp_path / "stereo.wav"), np.stack([tone(1.0, 44100), tone(1.0, 44100)]),
                          44100)
    out = audio.to_wav(src, str(tmp_path / "out.wav"))
    assert out == str(tmp_path / "out.wav")
    channels, rate, data = read_wav(out)
    assert (channels, rate) == (1, 24000)
    assert audio.wav_seconds(out) == pytest.approx(1.0, abs=0.01)
    assert rms(data) == pytest.approx(0.5 / np.sqrt(2), rel=0.1)  # still the same tone


def test_to_wav_at_a_chosen_rate(ffmpeg, tmp_path):
    src = audio.write_wav(str(tmp_path / "t.wav"), tone(0.5), 8000)
    out = audio.to_wav(src, str(tmp_path / "out.wav"), 44100)
    channels, rate, _ = read_wav(out)
    assert (channels, rate) == (1, 44100)
    assert audio.wav_seconds(out) == pytest.approx(0.5, abs=0.01)


def test_to_wav_reads_a_compressed_recording(ffmpeg, tmp_path):
    src = audio.write_wav(str(tmp_path / "t.wav"), tone(1.0, 44100), 44100)
    flac = tmp_path / "t.flac"
    run_ffmpeg(ffmpeg, "-i", src, str(flac))
    out = audio.to_wav(str(flac), str(tmp_path / "out.wav"))
    assert audio.wav_seconds(out) == pytest.approx(1.0, abs=0.01)
    assert rms(read_wav(out)[2]) > 0.2


def test_to_wav_takes_the_sound_of_an_mp4(ffmpeg, tiny_video, tmp_path):
    track = audio.write_wav(str(tmp_path / "t.wav"), tone(2.0), 8000)
    with_sound = audio.mux(str(tiny_video), [track], str(tmp_path / "with.mp4"))
    out = audio.to_wav(with_sound, str(tmp_path / "out.wav"))
    channels, rate, data = read_wav(out)
    assert (channels, rate) == (1, 24000)
    assert audio.wav_seconds(out) == pytest.approx(2.0, abs=0.1)
    assert rms(data) > 0.2


def test_to_wav_refuses_a_text_file(ffmpeg, tmp_path):
    p = tmp_path / "voice.wav"
    p.write_text("this is not a recording, whatever its name says")
    with pytest.raises(subprocess.CalledProcessError):
        audio.to_wav(str(p), str(tmp_path / "out.wav"))


def test_to_wav_refuses_a_silent_video(ffmpeg, tiny_video, tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        audio.to_wav(str(tiny_video), str(tmp_path / "out.wav"))


def test_to_wav_without_ffmpeg(monkeypatch, tmp_path):
    monkeypatch.setattr(style, "_ffmpeg_exe", lambda: None)
    src = audio.write_wav(str(tmp_path / "t.wav"), tone(0.2), 8000)
    with pytest.raises(RuntimeError, match="ffmpeg is not available"):
        audio.to_wav(src, str(tmp_path / "out.wav"))
    assert not (tmp_path / "out.wav").exists()


# ---------------------------------------------------------------- mux (ffmpeg)

@pytest.mark.parametrize("track_seconds", [0.5, 2.0, 5.0])
def test_mux_is_one_video_and_one_audio_stream_as_long_as_the_picture(ffmpeg, tiny_video, tmp_path,
                                                                    track_seconds):
    track = audio.write_wav(str(tmp_path / "t.wav"), tone(track_seconds), 8000)
    out = audio.mux(str(tiny_video), [(track, 1.0, 0.0)], str(tmp_path / "out.mp4"))
    assert out == str(tmp_path / "out.mp4")
    assert sorted(streams(ffmpeg, out)) == ["Audio", "Video"]
    picture = audio.media_seconds(str(tiny_video))
    assert audio.media_seconds(out) == pytest.approx(picture, abs=0.05)
    # the sound itself is padded or cut to the picture, not just the container's report
    sound_len = len(decoded(out, tmp_path)) / 8000
    assert sound_len == pytest.approx(picture, abs=0.1)


def test_mux_pads_a_short_track_with_silence_and_cuts_a_long_one(ffmpeg, tiny_video, tmp_path):
    short = audio.write_wav(str(tmp_path / "short.wav"), tone(0.5), 8000)
    out = audio.mux(str(tiny_video), [short], str(tmp_path / "short.mp4"))
    samples = decoded(out, tmp_path, "short")
    assert rms(samples[800:3200]) > 0.2          # the tone, 0.1 s to 0.4 s
    assert rms(samples[8000:15000]) < 0.01       # then nothing until the picture ends

    long = audio.write_wav(str(tmp_path / "long.wav"), tone(5.0), 8000)
    out = audio.mux(str(tiny_video), [long], str(tmp_path / "long.mp4"))
    samples = decoded(out, tmp_path, "long")
    assert rms(samples[8000:15000]) > 0.2        # sound right up to the end
    assert len(samples) / 8000 == pytest.approx(2.0, abs=0.1)


def test_mux_labels_the_file_as_ai_generated(ffmpeg, tiny_video, tmp_path):
    track = audio.write_wav(str(tmp_path / "t.wav"), tone(1.0), 8000)
    assert comment_of(ffmpeg, tiny_video) is None
    out = audio.mux(str(tiny_video), [track], str(tmp_path / "out.mp4"))
    assert comment_of(ffmpeg, out) == audio.AI_LABEL
    assert "AI-generated" in audio.AI_LABEL


def test_mux_writes_a_label_given_to_it(ffmpeg, tiny_video, tmp_path):
    track = audio.write_wav(str(tmp_path / "t.wav"), tone(1.0), 8000)
    out = audio.mux(str(tiny_video), [track], str(tmp_path / "out.mp4"), label="imagined for Gran")
    assert comment_of(ffmpeg, out) == "imagined for Gran"


def test_mux_copies_the_picture_bit_for_bit(ffmpeg, tiny_video, tmp_path):
    track = audio.write_wav(str(tmp_path / "t.wav"), tone(3.0), 8000)
    before_file = tiny_video.read_bytes()
    out = audio.mux(str(tiny_video), [(track, 0.8, 0.0)], str(tmp_path / "out.mp4"))
    before = video_packets(ffmpeg, tiny_video, tmp_path, "before")
    after = video_packets(ffmpeg, out, tmp_path, "after")
    assert len(before) > 1000 and after == before
    assert tiny_video.read_bytes() == before_file  # the input is only read


def test_mux_keeps_every_frame_of_a_clip_whose_length_is_not_a_round_number(ffmpeg, tmp_path):
    """A real take is 121 frames at 24 fps: 5.0417 s, which ffmpeg reports as 5.04."""
    clip = tmp_path / "odd.mp4"
    run_ffmpeg(ffmpeg, "-f", "lavfi", "-i", "testsrc=size=64x48:rate=24", "-frames:v", "49",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip))
    track = audio.write_wav(str(tmp_path / "t.wav"), tone(4.0), 8000)
    out = audio.mux(str(clip), [track], str(tmp_path / "out.mp4"))
    assert video_packets(ffmpeg, out, tmp_path, "after") == video_packets(ffmpeg, clip, tmp_path, "before")
    assert audio.media_seconds(out) == pytest.approx(49 / 24, abs=0.05)


def test_mux_delays_a_track(ffmpeg, tiny_video, tmp_path):
    track = audio.write_wav(str(tmp_path / "t.wav"), tone(0.8), 8000)
    out = audio.mux(str(tiny_video), [(track, 1.0, 1.0)], str(tmp_path / "out.mp4"))
    samples = decoded(out, tmp_path)
    assert rms(samples[:6400]) < 0.01            # silent for the first 0.8 s
    assert rms(samples[8800:13600]) > 0.2        # the tone, from 1.1 s to 1.7 s
    assert rms(samples[15200:]) < 0.02           # and over by 1.9 s


def test_mux_applies_the_volume(ffmpeg, tiny_video, tmp_path):
    track = audio.write_wav(str(tmp_path / "t.wav"), tone(2.0, amp=0.5), 8000)
    full = audio.mux(str(tiny_video), [(track, 1.0, 0.0)], str(tmp_path / "full.mp4"))
    low = audio.mux(str(tiny_video), [(track, 0.25, 0.0)], str(tmp_path / "low.mp4"))
    loud = rms(decoded(full, tmp_path, "full")[2000:14000])
    quiet = rms(decoded(low, tmp_path, "low")[2000:14000])
    assert loud == pytest.approx(0.5 / np.sqrt(2), rel=0.2)
    assert loud / quiet == pytest.approx(4.0, rel=0.2)


def test_mux_mixes_several_tracks_each_with_its_own_start(ffmpeg, tiny_video, tmp_path):
    room = audio.write_wav(str(tmp_path / "room.wav"), tone(2.0, freq=220, amp=0.1), 8000)
    line = audio.write_wav(str(tmp_path / "line.wav"), tone(0.5, freq=880, amp=0.6), 8000)
    out = audio.mux(str(tiny_video), [(room, 1.0, 0.0), (line, 1.0, 1.0)], str(tmp_path / "out.mp4"))
    assert sorted(streams(ffmpeg, out)) == ["Audio", "Video"]
    samples = decoded(out, tmp_path)
    before, during = rms(samples[1600:7200]), rms(samples[8800:11200])
    assert before == pytest.approx(0.1 / np.sqrt(2), rel=0.3)  # only the room; mixing isn't normalised
    assert during > 3 * before                                  # the line on top of it


def test_mux_accepts_bare_paths_and_short_tuples(ffmpeg, tiny_video, tmp_path):
    track = audio.write_wav(str(tmp_path / "t.wav"), tone(1.0), 8000)
    for i, tracks in enumerate([[track], [Path(track)], [(track,)], [(track, 0.5)],
                                [(track, 0.5, 0.25)], [[track, 0.5, 0.25]],
                                [track, (Path(track), 0.3), (track, 0.2, 0.5)]]):
        out = audio.mux(str(tiny_video), tracks, str(tmp_path / f"out{i}.mp4"))
        assert sorted(streams(ffmpeg, out)) == ["Audio", "Video"], tracks


def test_mux_treats_a_negative_delay_as_none(ffmpeg, tiny_video, tmp_path):
    track = audio.write_wav(str(tmp_path / "t.wav"), tone(1.0), 8000)
    out = audio.mux(str(tiny_video), [(track, 1.0, -2.0)], str(tmp_path / "out.mp4"))
    assert rms(decoded(out, tmp_path)[800:7200]) > 0.2


def test_mux_takes_the_sound_of_a_video_as_a_track(ffmpeg, tiny_video, tmp_path):
    """The fal backend returns the clip again with a sound track: only its sound is used."""
    track = audio.write_wav(str(tmp_path / "t.wav"), tone(2.0), 8000)
    cloud = audio.mux(str(tiny_video), [track], str(tmp_path / "cloud.mp4"))
    out = audio.mux(str(tiny_video), [(cloud, 0.8, 0.0)], str(tmp_path / "out.mp4"))
    assert sorted(streams(ffmpeg, out)) == ["Audio", "Video"]
    assert rms(decoded(out, tmp_path)[2000:14000]) > 0.15


def test_mux_with_no_tracks_raises_and_writes_nothing(ffmpeg, tiny_video, tmp_path):
    with pytest.raises(ValueError, match="no audio tracks"):
        audio.mux(str(tiny_video), [], str(tmp_path / "out.mp4"))
    assert not (tmp_path / "out.mp4").exists()


def test_mux_without_ffmpeg_raises_a_plain_error(monkeypatch, tmp_path):
    monkeypatch.setattr(style, "_ffmpeg_exe", lambda: None)
    with pytest.raises(RuntimeError, match="ffmpeg is not available"):
        audio.mux(str(tmp_path / "v.mp4"), [str(tmp_path / "a.wav")], str(tmp_path / "out.mp4"))
    assert not (tmp_path / "out.mp4").exists()


def test_mux_with_a_track_that_is_not_sound_raises(ffmpeg, tiny_video, tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_text("not sound")
    with pytest.raises(subprocess.CalledProcessError):
        audio.mux(str(tiny_video), [str(bad)], str(tmp_path / "out.mp4"))


# ------------------------------------------------- generate_ambience: dispatch

def test_generate_ambience_none_returns_none_and_writes_nothing(tmp_path):
    assert audio.generate_ambience("clip.mp4", "rain", str(tmp_path), "none") is None
    assert audio.generate_ambience("clip.mp4", "rain", str(tmp_path)) is None  # the default
    assert list(tmp_path.iterdir()) == []


def test_generate_ambience_unknown_backend_raises(tmp_path):
    with pytest.raises(ValueError, match="unknown ambience backend: bogus"):
        audio.generate_ambience("clip.mp4", "rain", str(tmp_path), "bogus")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("backend,private", [("stable-audio", "_ambience_stable_audio"),
                                             ("mmaudio", "_ambience_mmaudio"), ("fal", "_ambience_fal")])
def test_generate_ambience_uses_the_environment_when_no_backend_is_given(monkeypatch, tmp_path,
                                                                        backend, private):
    calls = []
    monkeypatch.setattr(audio, private, lambda *a: calls.append(a) or "made.wav")
    monkeypatch.setenv("AMBIENCE_BACKEND", backend)
    assert audio.generate_ambience("clip.mp4", "rain", str(tmp_path), seconds=3, seed=7) == "made.wav"
    expected = ("rain", str(tmp_path), 3, 7) if backend == "stable-audio" else \
        ("clip.mp4", "rain", str(tmp_path), 3, 7)
    assert calls == [expected]
    # an explicit backend wins over the environment
    assert audio.generate_ambience("clip.mp4", "rain", str(tmp_path), "none") is None


# ------------------------------------------- generate_ambience: stable-audio

class FakeTensor:
    def __init__(self, array):
        self.array = array

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class FakeTorch:
    """Stands in for torch and diffusers: records what the backend asked of them."""

    def __init__(self, monkeypatch, cuda=True):
        self.events = []
        self.cuda_available = cuda
        self.fail_with = None
        self.free_fails = False
        self.sample_rate = 22050
        self.audio = np.stack([tone(0.25, 22050, amp=0.4), tone(0.25, 22050, freq=660, amp=0.2)])
        outer = self

        class Generator:
            def manual_seed(self, seed):
                outer.events.append(("seed", seed))
                self.seed = seed
                return self

        class Pipe:
            vae = types.SimpleNamespace(sampling_rate=None)

            @classmethod
            def from_pretrained(cls, model, **kwargs):
                outer.events.append(("from_pretrained", model, kwargs))
                pipe = cls()
                pipe.vae = types.SimpleNamespace(sampling_rate=outer.sample_rate)
                return pipe

            def enable_model_cpu_offload(self):
                outer.events.append(("offload",))

            def maybe_free_model_hooks(self):
                outer.events.append(("free",))
                if outer.free_fails:
                    raise RuntimeError("hooks already gone")

            def __call__(self, prompt, **kwargs):
                outer.events.append(("call", prompt, kwargs))
                if outer.fail_with is not None:
                    raise outer.fail_with
                return types.SimpleNamespace(audios=[FakeTensor(outer.audio)])

        torch = types.ModuleType("torch")
        torch.float16 = "float16-marker"
        torch.Generator = Generator
        torch.cuda = types.SimpleNamespace(
            is_available=lambda: outer.cuda_available,
            empty_cache=lambda: outer.events.append(("empty_cache",)))
        diffusers = types.ModuleType("diffusers")
        diffusers.StableAudioPipeline = Pipe
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setitem(sys.modules, "diffusers", diffusers)

    def names(self):
        return [e[0] for e in self.events]

    def event(self, name):
        return next(e for e in self.events if e[0] == name)


def test_stable_audio_passes_the_recipe_and_writes_a_wav(monkeypatch, tmp_path):
    fake = FakeTorch(monkeypatch)
    out = audio.generate_ambience("clip.mp4", "surf and gulls", str(tmp_path), "stable-audio",
                                  seconds=3, seed=1234)
    assert out == str(tmp_path / "ambience.wav")
    assert fake.event("from_pretrained") == ("from_pretrained", "stabilityai/stable-audio-open-1.0",
                                             {"torch_dtype": "float16-marker"})
    _, prompt, kwargs = fake.event("call")
    assert prompt == "surf and gulls"
    generator = kwargs.pop("generator")
    assert kwargs == {"negative_prompt": audio.NEGATIVE, "audio_end_in_s": 3.0,
                      "num_inference_steps": 60}
    assert isinstance(kwargs["audio_end_in_s"], float)
    assert generator.seed == 1234 and fake.event("seed") == ("seed", 1234)
    # offloaded before generating, so it fits beside the video model
    assert fake.names().index("offload") < fake.names().index("call")

    channels, rate, data = read_wav(out)
    assert (channels, rate) == (2, 22050) and data.shape == (fake.audio.shape[1], 2)
    assert np.allclose(data.T, fake.audio, atol=1 / 32767)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ambience.wav"]


def test_stable_audio_honours_model_and_step_overrides(monkeypatch, tmp_path):
    fake = FakeTorch(monkeypatch)
    fake.sample_rate = 44100
    monkeypatch.setenv("STABLE_AUDIO_MODEL", "someone/small-audio")
    monkeypatch.setenv("STABLE_AUDIO_STEPS", "12")
    out = audio.generate_ambience("clip.mp4", "rain", str(tmp_path), "stable-audio", seconds=5.0, seed=3)
    assert fake.event("from_pretrained")[1] == "someone/small-audio"
    assert fake.event("call")[2]["num_inference_steps"] == 12
    assert read_wav(out)[1] == 44100


def test_stable_audio_without_a_seed_uses_zero(monkeypatch, tmp_path):
    fake = FakeTorch(monkeypatch)
    audio.generate_ambience("clip.mp4", "rain", str(tmp_path), "stable-audio")
    assert fake.event("seed") == ("seed", 0)
    assert fake.event("call")[2]["audio_end_in_s"] == 5.0  # the default clip length


def test_stable_audio_releases_the_pipeline_afterwards(monkeypatch, tmp_path):
    fake = FakeTorch(monkeypatch, cuda=True)
    audio.generate_ambience("clip.mp4", "rain", str(tmp_path), "stable-audio", seconds=3, seed=1)
    names = fake.names()
    assert names.index("call") < names.index("free") < names.index("empty_cache")


def test_stable_audio_releases_the_pipeline_when_generation_raises(monkeypatch, tmp_path):
    fake = FakeTorch(monkeypatch, cuda=True)
    fake.fail_with = RuntimeError("CUDA out of memory")
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        audio.generate_ambience("clip.mp4", "rain", str(tmp_path), "stable-audio", seconds=3, seed=1)
    names = fake.names()
    assert names.index("call") < names.index("free") < names.index("empty_cache")
    assert list(tmp_path.iterdir()) == []


def test_stable_audio_release_survives_a_failing_hook_and_no_gpu(monkeypatch, tmp_path):
    fake = FakeTorch(monkeypatch, cuda=False)
    fake.free_fails = True
    out = audio.generate_ambience("clip.mp4", "rain", str(tmp_path), "stable-audio", seconds=3, seed=1)
    assert Path(out).is_file()
    assert "free" in fake.names() and "empty_cache" not in fake.names()


def test_stable_audio_keeps_the_generation_error_when_the_hook_also_fails(monkeypatch, tmp_path):
    fake = FakeTorch(monkeypatch)
    fake.fail_with, fake.free_fails = ValueError("bad prompt"), True
    with pytest.raises(ValueError, match="bad prompt"):
        audio.generate_ambience("clip.mp4", "rain", str(tmp_path), "stable-audio")


# ------------------------------------------------ generate_ambience: mmaudio

DEMO = '''\
import json, os, sys
args = sys.argv[1:]
out = args[args.index("--output") + 1]
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "seen.json"), "w") as f:
    json.dump({"argv": args, "cwd": os.getcwd(), "stdin": sys.stdin.read()}, f)
mode = os.environ.get("FAKE_DEMO_MODE", "flac")
if mode == "fail":
    sys.exit("model weights missing")
if mode in ("flac", "both"):
    open(os.path.join(out, "clip.flac"), "wb").write(b"fake flac")
if mode in ("wav", "both"):
    open(os.path.join(out, "clip.wav"), "wb").write(b"fake wav")
'''


@pytest.fixture()
def mmaudio_checkout(monkeypatch, tmp_path):
    clone = tmp_path / "MMAudio"
    clone.mkdir()
    (clone / "demo.py").write_text(DEMO)
    monkeypatch.setenv("MMAUDIO_DIR", str(clone))
    monkeypatch.setenv("MMAUDIO_PYTHON", sys.executable)
    monkeypatch.delenv("FAKE_DEMO_MODE", raising=False)
    return clone


def seen_by_demo(clone):
    return json.loads((clone / "seen.json").read_text())


def test_mmaudio_without_a_checkout_says_what_to_set(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="Set MMAUDIO_DIR to an MMAudio checkout"):
        audio.generate_ambience("clip.mp4", "rain", str(tmp_path), "mmaudio")
    monkeypatch.setenv("MMAUDIO_DIR", "")
    with pytest.raises(RuntimeError, match="MMAUDIO_DIR"):
        audio.generate_ambience("clip.mp4", "rain", str(tmp_path), "mmaudio")


def test_mmaudio_with_a_folder_that_is_not_a_checkout(monkeypatch, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    for path in (empty, tmp_path / "nowhere"):
        monkeypatch.setenv("MMAUDIO_DIR", str(path))
        with pytest.raises(RuntimeError, match="MMAUDIO_DIR"):
            audio.generate_ambience("clip.mp4", "rain", str(out), "mmaudio")
    assert list(out.iterdir()) == []


def test_mmaudio_runs_the_checkout_with_the_clip_and_prompt(mmaudio_checkout, monkeypatch, tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    prompt = 'surf; gulls $(touch pwned) `id` "quoted"'
    made = audio.generate_ambience("clips/take.part.mp4", prompt, "out", "mmaudio",
                                   seconds=4.6, seed=4242)
    assert made == os.path.join("out", "clip.flac") and Path(made).read_bytes() == b"fake flac"
    seen = seen_by_demo(mmaudio_checkout)
    assert seen["cwd"] == str(mmaudio_checkout)  # run from the checkout, with absolute paths
    assert seen["stdin"] == ""
    assert seen["argv"] == ["--video", str(tmp_path / "clips" / "take.part.mp4"), "--prompt", prompt,
                            "--negative_prompt", audio.NEGATIVE, "--duration", "5",
                            "--output", str(out_dir), "--skip_video_composite", "--seed", "4242"]
    assert not (tmp_path / "pwned").exists() and not (mmaudio_checkout / "pwned").exists()


def test_mmaudio_without_a_seed_and_with_a_variant(mmaudio_checkout, monkeypatch, tmp_path):
    monkeypatch.setenv("MMAUDIO_VARIANT", "small_16k")
    audio.generate_ambience(str(tmp_path / "take.mp4"), "rain", str(tmp_path), "mmaudio", seconds=3)
    argv = seen_by_demo(mmaudio_checkout)["argv"]
    assert "--seed" not in argv
    assert argv[argv.index("--duration") + 1] == "3"
    assert argv[-2:] == ["--variant", "small_16k"]


def test_mmaudio_seed_zero_is_still_passed(mmaudio_checkout, tmp_path):
    audio.generate_ambience(str(tmp_path / "take.mp4"), "rain", str(tmp_path), "mmaudio", seed=0)
    argv = seen_by_demo(mmaudio_checkout)["argv"]
    assert argv[argv.index("--seed") + 1] == "0"


def test_mmaudio_returns_a_wav_and_prefers_flac(mmaudio_checkout, monkeypatch, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    monkeypatch.setenv("FAKE_DEMO_MODE", "wav")
    assert audio.generate_ambience("take.mp4", "rain", str(a), "mmaudio") == str(a / "clip.wav")
    monkeypatch.setenv("FAKE_DEMO_MODE", "both")
    assert audio.generate_ambience("take.mp4", "rain", str(b), "mmaudio") == str(b / "clip.flac")


def test_mmaudio_that_writes_nothing_raises(mmaudio_checkout, monkeypatch, tmp_path):
    monkeypatch.setenv("FAKE_DEMO_MODE", "nothing")
    with pytest.raises(RuntimeError, match="without writing a sound file"):
        audio.generate_ambience("take.mp4", "rain", str(tmp_path / "MMAudio"), "mmaudio")


def test_mmaudio_that_fails_raises(mmaudio_checkout, monkeypatch, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setenv("FAKE_DEMO_MODE", "fail")
    with pytest.raises(subprocess.CalledProcessError) as caught:
        audio.generate_ambience("take.mp4", "rain", str(out), "mmaudio")
    assert b"model weights missing" in caught.value.stderr
    assert list(out.iterdir()) == []


def test_mmaudio_python_defaults_to_python_on_the_path(mmaudio_checkout, monkeypatch, tmp_path):
    monkeypatch.delenv("MMAUDIO_PYTHON")
    ran = []

    def fake_run(cmd, **kwargs):
        ran.append((cmd, kwargs))
        (tmp_path / "made.wav").write_bytes(b"x")

    monkeypatch.setattr(audio.subprocess, "run", fake_run)
    assert audio.generate_ambience("take.mp4", "rain", str(tmp_path), "mmaudio") == str(tmp_path / "made.wav")
    cmd, kwargs = ran[0]
    assert cmd[:2] == ["python", "demo.py"]
    assert kwargs["cwd"] == str(mmaudio_checkout) and kwargs["check"] is True
    assert kwargs["timeout"] == RUN_TIMEOUT and kwargs["stdin"] == subprocess.DEVNULL
    assert "shell" not in kwargs


# ---------------------------------------------------- generate_ambience: fal

class FakeFal:
    def __init__(self, monkeypatch):
        self.uploads, self.subscriptions, self.downloads = [], [], []
        self.result = {"video": {"url": "https://fal.media/files/abc/with-sound.mp4"}}
        module = types.ModuleType("fal_client")
        module.upload_file = self.upload_file
        module.subscribe = self.subscribe
        monkeypatch.setitem(sys.modules, "fal_client", module)
        monkeypatch.setattr(video, "_download", self.download)

    def upload_file(self, path):
        self.uploads.append(path)
        return "https://fal.media/uploads/take.mp4"

    def subscribe(self, model, arguments=None, **kwargs):
        self.subscriptions.append((model, arguments, kwargs))
        return self.result

    def download(self, url, out_path, *args, **kwargs):
        self.downloads.append((url, out_path))
        Path(out_path).write_bytes(b"clip with sound")


def test_fal_without_a_key_uploads_nothing(monkeypatch, tmp_path):
    fake = FakeFal(monkeypatch)
    with pytest.raises(RuntimeError, match="Set FAL_KEY"):
        audio.generate_ambience("take.mp4", "rain", str(tmp_path), "fal")
    monkeypatch.setenv("FAL_KEY", "")
    with pytest.raises(RuntimeError, match="Set FAL_KEY"):
        audio.generate_ambience("take.mp4", "rain", str(tmp_path), "fal")
    assert fake.uploads == [] and fake.subscriptions == [] and fake.downloads == []
    assert list(tmp_path.iterdir()) == []


def test_fal_uploads_the_clip_and_downloads_the_result(monkeypatch, tmp_path):
    fake = FakeFal(monkeypatch)
    monkeypatch.setenv("FAL_KEY", "test-key")
    out = audio.generate_ambience("/clips/take.part.mp4", "surf and gulls", str(tmp_path), "fal",
                                  seconds=4.6, seed=99)
    assert out == str(tmp_path / "ambience.mp4") and Path(out).read_bytes() == b"clip with sound"
    assert fake.uploads == ["/clips/take.part.mp4"]  # the generated clip, nothing else
    assert fake.subscriptions == [("fal-ai/mmaudio-v2", {
        "video_url": "https://fal.media/uploads/take.mp4", "prompt": "surf and gulls",
        "negative_prompt": audio.NEGATIVE, "duration": 5, "seed": 99}, {})]
    assert isinstance(fake.subscriptions[0][1]["duration"], int)
    assert fake.downloads == [("https://fal.media/files/abc/with-sound.mp4", out)]


def test_fal_without_a_seed_and_with_another_model(monkeypatch, tmp_path):
    fake = FakeFal(monkeypatch)
    monkeypatch.setenv("FAL_KEY", "test-key")
    monkeypatch.setenv("FAL_AMBIENCE_MODEL", "fal-ai/other-audio")
    audio.generate_ambience("take.mp4", "rain", str(tmp_path), "fal", seconds=3)
    model, arguments, _ = fake.subscriptions[0]
    assert model == "fal-ai/other-audio"
    assert "seed" not in arguments and arguments["duration"] == 3


@pytest.mark.parametrize("result", [
    {"video": {"url": "http://fal.media/files/plain.mp4"}},
    {"video": {"url": "file:///etc/passwd"}},
    {"video": {"url": "ftp://fal.media/x.mp4"}},
    {"video": {"url": ""}},
    {"video": {"url": None}},
    {"video": {"url": 7}},
    {"video": {}},
    {"video": None},
    {"video": "https://fal.media/files/x.mp4"},
    {"audio": {"url": "https://fal.media/files/x.wav"}},
    {},
    None,
    "https://fal.media/files/x.mp4",
    ["https://fal.media/files/x.mp4"],
])
def test_fal_refuses_a_result_without_a_safe_url(monkeypatch, tmp_path, result):
    fake = FakeFal(monkeypatch)
    fake.result = result
    monkeypatch.setenv("FAL_KEY", "test-key")
    with pytest.raises(RuntimeError, match="fal.ai returned no sound"):
        audio.generate_ambience("take.mp4", "rain", str(tmp_path), "fal")
    assert fake.downloads == [] and list(tmp_path.iterdir()) == []


def test_fal_download_failure_propagates(monkeypatch, tmp_path):
    fake = FakeFal(monkeypatch)
    monkeypatch.setenv("FAL_KEY", "test-key")

    def refuse(url, out_path):
        raise RuntimeError("the video from fal.ai is larger than expected")

    monkeypatch.setattr(video, "_download", refuse)
    with pytest.raises(RuntimeError, match="larger than expected"):
        audio.generate_ambience("take.mp4", "rain", str(tmp_path), "fal")
    assert len(fake.uploads) == 1


# -------------------------------------------------------------- voice.speak

@pytest.fixture()
def sample(tmp_path) -> str:
    return audio.write_wav(str(tmp_path / "gran sample.wav"), tone(0.3), 8000)


@pytest.fixture()
def spoken(monkeypatch):
    """Capture what the command and f5 backends are handed, without running them."""
    calls = []

    def fake(kind):
        def run(text, sample_path, out_wav):
            calls.append((kind, text, sample_path, out_wav))
            return out_wav
        return run

    monkeypatch.setattr(voice, "_speak_command", fake("command"))
    monkeypatch.setattr(voice, "_speak_f5", fake("f5"))
    return calls


def test_speak_with_the_none_backend_returns_none(sample, spoken, tmp_path):
    out = str(tmp_path / "line.wav")
    assert voice.speak("hello", sample, out, "none") is None
    assert voice.speak("hello", sample, out) is None  # nothing configured
    assert voice.speak("hello", str(tmp_path / "missing.wav"), out, "none") is None
    assert spoken == [] and not os.path.exists(out)


@pytest.mark.parametrize("text", ["", "   ", "\n\t ", None])
@pytest.mark.parametrize("backend", ["command", "f5", "none"])
def test_speak_with_nothing_to_say_returns_none(sample, spoken, tmp_path, text, backend):
    assert voice.speak(text, sample, str(tmp_path / "line.wav"), backend) is None
    # not even a missing sample matters when there is nothing to say
    assert voice.speak(text, str(tmp_path / "missing.wav"), str(tmp_path / "line.wav"), backend) is None
    assert spoken == []


def test_speak_takes_the_backend_from_the_environment(sample, spoken, monkeypatch, tmp_path):
    out = str(tmp_path / "line.wav")
    monkeypatch.setenv("VOICE_BACKEND", "command")
    assert voice.speak("hello", sample, out) == out
    monkeypatch.setenv("VOICE_BACKEND", "f5")
    assert voice.speak("hello", sample, out) == out
    monkeypatch.setenv("VOICE_BACKEND", "bogus")  # falls back to none
    assert voice.speak("hello", sample, out) is None
    assert [c[0] for c in spoken] == ["command", "f5"]
    # an explicit backend wins over the environment
    assert voice.speak("hello", sample, out, "command") == out
    assert spoken[-1] == ("command", "hello", sample, out)


def test_speak_normalises_whitespace(sample, spoken, tmp_path):
    voice.speak("  Happy \n\n birthday,\t\tDanny!  \r\n", sample, str(tmp_path / "l.wav"), "command")
    assert spoken[0][1] == "Happy birthday, Danny!"


def test_speak_caps_the_line(sample, spoken, tmp_path):
    assert voice.MAX_LINE_CHARS == 200
    voice.speak("word " * 100, sample, str(tmp_path / "l.wav"), "command")
    voice.speak("x" * 200, sample, str(tmp_path / "l.wav"), "f5")
    voice.speak("x" * 201, sample, str(tmp_path / "l.wav"), "f5")
    assert spoken[0][1] == ("word " * 100)[:200] and len(spoken[0][1]) == 200
    assert spoken[1][1] == "x" * 200 and spoken[2][1] == "x" * 200


@pytest.mark.parametrize("backend", ["command", "f5"])
def test_speak_with_a_missing_sample_raises(spoken, tmp_path, backend):
    with pytest.raises(FileNotFoundError, match="voice sample missing: gone.wav") as caught:
        voice.speak("hello", str(tmp_path / "private" / "gone.wav"), str(tmp_path / "l.wav"), backend)
    assert "private" not in str(caught.value)  # the name only, not where voices are kept
    with pytest.raises(FileNotFoundError):
        voice.speak("hello", str(tmp_path), str(tmp_path / "l.wav"), backend)  # a folder is no sample
    assert spoken == []


def test_speak_with_an_unknown_backend_raises(sample, spoken, tmp_path):
    with pytest.raises(ValueError, match="unknown voice backend: chatterbox"):
        voice.speak("hello", sample, str(tmp_path / "l.wav"), "chatterbox")
    assert spoken == []


# ----------------------------------------------------- voice: command backend

SAY = '''\
import json, os, shutil, sys
here = os.path.dirname(os.path.abspath(__file__))
text_file, sample, out = sys.argv[1:4]
with open(text_file, encoding="utf-8") as f:
    text = f.read()
with open(os.path.join(here, "said.json"), "w", encoding="utf-8") as f:
    json.dump({"argv": sys.argv[1:], "text": text, "text_file": text_file,
               "stdin": sys.stdin.read()}, f)
mode = os.environ.get("FAKE_SAY_MODE", "copy")
if mode == "fail":
    sys.exit(3)
if mode == "copy":
    shutil.copyfile(sample, out)
if mode == "empty":
    open(out, "wb").close()
'''


@pytest.fixture()
def say(monkeypatch, tmp_path):
    """VOICE_COMMAND pointing at a script that copies the sample to the output and
    records what it was given."""
    folder = tmp_path / "engine"
    folder.mkdir()
    script = folder / "say.py"
    script.write_text(SAY)
    monkeypatch.setenv("VOICE_COMMAND", f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}"
                                        " {text_file} {sample} {out}")
    monkeypatch.delenv("FAKE_SAY_MODE", raising=False)
    return lambda: json.loads((folder / "said.json").read_text(encoding="utf-8"))


def test_command_backend_writes_the_line_in_the_sampled_voice(say, sample, tmp_path):
    out = str(tmp_path / "line.wav")
    assert voice.speak("Happy birthday, Danny!", sample, out, "command") == out
    assert Path(out).read_bytes() == Path(sample).read_bytes()
    said = say()
    assert said["text"] == "Happy birthday, Danny!" and said["stdin"] == ""
    # a sample path with a space in it is still one argument
    assert said["argv"] == [said["text_file"], sample, out]
    assert said["text_file"].endswith(".txt")
    assert not os.path.exists(said["text_file"])  # the line does not linger in the temp folder


def test_command_backend_never_lets_a_shell_read_the_line(say, sample, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    canary = tmp_path / "pwned"
    # the command runs in tmp_path, so any of these would leave ./pwned behind
    line = ("She said \"hi\" and 'bye' $(touch pwned) `touch pwned` ; touch pwned "
            "&& touch pwned | tee pwned > pwned {out} {sample} %s \\n é—ü $HOME ~ *")
    assert len(line) <= voice.MAX_LINE_CHARS and line == " ".join(line.split())
    out = str(tmp_path / "line.wav")
    assert voice.speak(line, sample, out, "command") == out
    said = say()
    assert said["text"] == line  # byte for byte, through the text file
    assert len(said["argv"]) == 3 and line not in " ".join(said["argv"])
    assert not canary.exists() and not (tmp_path / "pwned").exists()
    assert not os.path.exists(said["text_file"])


def test_command_backend_removes_the_text_file_when_the_command_fails(say, sample, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_SAY_MODE", "fail")
    out = str(tmp_path / "line.wav")
    with pytest.raises(subprocess.CalledProcessError) as caught:
        voice.speak("hello", sample, out, "command")
    assert caught.value.returncode == 3
    said = say()
    assert said["text"] == "hello" and not os.path.exists(said["text_file"])
    assert not os.path.exists(out)


@pytest.mark.parametrize("mode", ["nothing", "empty"])
def test_command_backend_that_writes_no_sound_raises(say, sample, tmp_path, monkeypatch, mode):
    monkeypatch.setenv("FAKE_SAY_MODE", mode)
    with pytest.raises(RuntimeError, match="finished without writing a sound file"):
        voice.speak("hello", sample, str(tmp_path / "line.wav"), "command")
    assert not os.path.exists(say()["text_file"])


def test_command_backend_without_a_command_says_what_to_set(sample, tmp_path, monkeypatch):
    made = []
    real = voice.tempfile.NamedTemporaryFile
    monkeypatch.setattr(voice.tempfile, "NamedTemporaryFile",
                        lambda *a, **k: made.append(1) or real(*a, **k))
    for value in (None, ""):
        if value is not None:
            monkeypatch.setenv("VOICE_COMMAND", value)
        with pytest.raises(RuntimeError, match="Set VOICE_COMMAND"):
            voice.speak("hello", sample, str(tmp_path / "line.wav"), "command")
    assert made == []  # the line was never written anywhere


def test_command_backend_with_a_program_that_does_not_exist(sample, tmp_path, monkeypatch):
    made = []
    real = voice.tempfile.NamedTemporaryFile

    def recording(*args, **kwargs):
        f = real(*args, **kwargs)
        made.append(f.name)
        return f

    monkeypatch.setattr(voice.tempfile, "NamedTemporaryFile", recording)
    monkeypatch.setenv("VOICE_COMMAND", f"{tmp_path}/no-such-engine {{text_file}} {{sample}} {{out}}")
    with pytest.raises(OSError):
        voice.speak("hello", sample, str(tmp_path / "line.wav"), "command")
    assert len(made) == 1 and not os.path.exists(made[0])


def test_command_backend_fills_placeholders_inside_arguments(sample, tmp_path, monkeypatch):
    """VOICE_COMMAND is split first and filled in after, so a value is never re-split."""
    ran = []

    def fake_run(cmd, **kwargs):
        ran.append((cmd, kwargs))
        Path(tmp_path / "line out.wav").write_bytes(b"sound")

    monkeypatch.setattr(voice.subprocess, "run", fake_run)
    monkeypatch.setenv("VOICE_COMMAND", "engine --text={text_file} --ref '{sample}' -o {out} 'two words'")
    out = str(tmp_path / "line out.wav")
    assert voice.speak("hello", sample, out, "command") == out
    cmd, kwargs = ran[0]
    assert cmd[0] == "engine" and cmd[1].startswith("--text=") and cmd[1].endswith(".txt")
    assert cmd[2:] == ["--ref", sample, "-o", out, "two words"]
    assert kwargs["check"] is True and kwargs["timeout"] == RUN_TIMEOUT
    assert kwargs["stdin"] == subprocess.DEVNULL and "shell" not in kwargs


# ---------------------------------------------------------- voice: f5 backend

class FakeF5:
    def __init__(self, monkeypatch, cuda=False):
        self.events = []
        self.fail_with = None
        outer = self

        class F5TTS:
            def __init__(self, **kwargs):
                outer.events.append(("init", kwargs))

            def infer(self, **kwargs):
                outer.events.append(("infer", kwargs))
                if outer.fail_with is not None:
                    raise outer.fail_with
                Path(kwargs["file_wave"]).write_bytes(b"spoken")

        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: cuda,
                                           empty_cache=lambda: outer.events.append(("empty_cache",)))
        package, api = types.ModuleType("f5_tts"), types.ModuleType("f5_tts.api")
        api.F5TTS = F5TTS
        package.api = api
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setitem(sys.modules, "f5_tts", package)
        monkeypatch.setitem(sys.modules, "f5_tts.api", api)


def test_f5_backend_speaks_from_the_sample(monkeypatch, sample, tmp_path):
    fake = FakeF5(monkeypatch, cuda=False)
    out = str(tmp_path / "line.wav")
    assert voice.speak("  Happy   birthday! ", sample, out, "f5") == out
    assert Path(out).read_bytes() == b"spoken"
    assert fake.events == [
        ("init", {"model": "F5TTS_v1_Base", "device": "cpu"}),
        ("infer", {"ref_file": sample, "ref_text": "", "gen_text": "Happy birthday!", "file_wave": out}),
    ]


def test_f5_backend_uses_the_gpu_and_gives_the_memory_back(monkeypatch, sample, tmp_path):
    fake = FakeF5(monkeypatch, cuda=True)
    monkeypatch.setenv("F5_MODEL", "E2TTS_Base")
    monkeypatch.setenv("F5_REF_TEXT", "what the sample says")
    voice.speak("hello", sample, str(tmp_path / "line.wav"), "f5")
    assert fake.events[0] == ("init", {"model": "E2TTS_Base", "device": "cuda"})
    assert fake.events[1][1]["ref_text"] == "what the sample says"
    assert fake.events[-1] == ("empty_cache",)


def test_f5_backend_gives_the_memory_back_when_it_fails(monkeypatch, sample, tmp_path):
    fake = FakeF5(monkeypatch, cuda=True)
    fake.fail_with = RuntimeError("CUDA out of memory")
    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        voice.speak("hello", sample, str(tmp_path / "line.wav"), "f5")
    assert [e[0] for e in fake.events] == ["init", "infer", "empty_cache"]


# ------------------------------------------------------------ sound.voice_key

@pytest.mark.parametrize("name,key", [
    ("Danny, 7", "danny"), ("Danny", "danny"), ("  DANNY  ", "danny"), ("Mom", "mom"),
    ("mom, 1967", "mom"), ("Mom , 1967, Ohio", "mom"), ("Aunt Jo, 40", "aunt jo"),
    ("", ""), (None, ""), (",", ""), (" , 7", ""), ("Élise, 9", "élise"),
])
def test_voice_key(name, key):
    assert sound.voice_key(name) == key


# -------------------------------------------------------------- sound.planned

DIRECTIONS = [
    {"name": "Gran, 80", "action": "waves", "line": "Hello, my loves"},
    {"name": "Danny", "action": "", "line": "  Cheese!  "},
    {"name": "Pop", "action": "nods", "line": "No voice stored for me"},
    {"name": "Mom", "action": "laughs", "line": ""},
    {"name": "", "action": "", "line": "nobody in particular"},
]
VOICES = {"gran": "/voices/gran.wav", "danny": "/voices/danny.wav", "mom": "/voices/mom.wav"}


def test_planned_with_nothing_configured_is_nothing():
    for backend in ("local", "fal"):
        assert sound.planned(DIRECTIONS, VOICES, backend) == {"ambience": "none", "lines": [], "skipped": []}
    assert sound.planned(None, {}, "local") == {"ambience": "none", "lines": [], "skipped": []}


@pytest.mark.parametrize("ambience", ["stable-audio", "mmaudio"])
@pytest.mark.parametrize("video_backend", ["local", "fal"])
def test_planned_local_ambience_is_used_for_any_take(monkeypatch, ambience, video_backend):
    monkeypatch.setenv("AMBIENCE_BACKEND", ambience)
    assert sound.planned([], {}, video_backend) == {"ambience": ambience, "lines": [], "skipped": []}


def test_planned_cloud_ambience_is_skipped_for_a_local_take(monkeypatch):
    """A Sketch take stays on this computer: cloud sound would upload it."""
    monkeypatch.setenv("AMBIENCE_BACKEND", "fal")
    assert sound.planned([], {}, "local") == {"ambience": "none", "lines": [], "skipped": ["ambience"]}
    assert sound.planned(None, {}, "") == {"ambience": "none", "lines": [], "skipped": ["ambience"]}
    assert sound.planned([], {}, "fal") == {"ambience": "fal", "lines": [], "skipped": []}


def test_planned_lines_need_a_line_and_a_stored_voice(monkeypatch):
    monkeypatch.setenv("VOICE_BACKEND", "command")
    plan = sound.planned(DIRECTIONS, VOICES, "local")
    assert plan == {"ambience": "none", "skipped": [], "lines": [
        {"name": "Gran, 80", "line": "Hello, my loves", "sample": "/voices/gran.wav"},
        {"name": "Danny", "line": "Cheese!", "sample": "/voices/danny.wav"},
    ]}
    assert sound.planned(DIRECTIONS, {}, "local")["lines"] == []
    assert sound.planned([], VOICES, "local")["lines"] == []
    assert sound.planned(None, VOICES, "local")["lines"] == []


def test_planned_no_lines_when_the_voice_backend_is_none(monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    for value in ("none", "bogus", ""):
        monkeypatch.setenv("VOICE_BACKEND", value)
        assert sound.planned(DIRECTIONS, VOICES, "local") == {"ambience": "stable-audio", "lines": [],
                                                              "skipped": []}


def test_planned_tolerates_sparse_directions(monkeypatch):
    monkeypatch.setenv("VOICE_BACKEND", "f5")
    plan = sound.planned([{}, {"line": "hi"}, {"name": None, "line": "hi"}, {"name": "Gran", "line": None},
                          {"name": "GRAN", "line": "hi"}], {"gran": "g.wav"}, "local")
    assert plan["lines"] == [{"name": "GRAN", "line": "hi", "sample": "g.wav"}]


def test_a_direction_without_a_name_gets_no_voice(monkeypatch):
    monkeypatch.setenv("VOICE_BACKEND", "f5")
    plan = sound.planned([{"name": "", "line": "hi"}], VOICES, "local")
    assert plan["lines"] == []


def test_planned_does_not_change_its_arguments(monkeypatch):
    monkeypatch.setenv("VOICE_BACKEND", "command")
    directions, voices = json.loads(json.dumps(DIRECTIONS)), dict(VOICES)
    sound.planned(directions, voices, "local")
    assert directions == DIRECTIONS and voices == VOICES


# ------------------------------------------------------------ sound.add_sound

class Studio:
    """Fakes for everything add_sound calls: ambience, speech, decoding, the mux."""

    def __init__(self, monkeypatch):
        self.ambience_calls, self.speak_calls, self.mux_calls, self.events = [], [], [], []
        self.ambience_error = None
        self.ambience_returns_nothing = False
        self.speak_errors = {}      # line text -> exception
        self.silent_lines = set()   # line text -> speak returns None
        self.lengths = {}           # line text -> seconds
        self.mux_error = None
        self.tmp_dirs = set()
        self._line_of = {}
        monkeypatch.setattr(audio, "generate_ambience", self.generate_ambience)
        monkeypatch.setattr(voice, "speak", self.speak)
        monkeypatch.setattr(audio, "to_wav", self.to_wav)
        monkeypatch.setattr(audio, "wav_seconds", self.wav_seconds)
        monkeypatch.setattr(audio, "mux", self.mux)

    def generate_ambience(self, video_path, prompt, out_dir, backend=None, *, seconds=5.0, seed=None):
        self.events.append("ambience")
        self.ambience_calls.append(dict(video_path=video_path, prompt=prompt, out_dir=out_dir,
                                        backend=backend, seconds=seconds, seed=seed))
        self.tmp_dirs.add(out_dir)
        assert os.path.isdir(out_dir)
        if self.ambience_error is not None:
            raise self.ambience_error
        if self.ambience_returns_nothing:
            return None
        out = os.path.join(out_dir, "ambience.wav")
        Path(out).write_bytes(b"room")
        return out

    def speak(self, text, sample, out_wav, backend=None):
        self.events.append(f"speak:{text}")
        self.speak_calls.append(dict(text=text, sample=sample, out_wav=out_wav, backend=backend))
        self.tmp_dirs.add(os.path.dirname(out_wav))
        if text in self.speak_errors:
            raise self.speak_errors[text]
        if text in self.silent_lines:
            return None
        Path(out_wav).write_bytes(text.encode())
        return out_wav

    def to_wav(self, src, out_wav, sample_rate=24000):
        assert sample_rate == 44100
        self._line_of[out_wav] = Path(src).read_bytes().decode()
        shutil.copyfile(src, out_wav)
        return out_wav

    def wav_seconds(self, path):
        return self.lengths.get(self._line_of[path], 1.0)

    def mux(self, video_path, tracks, out_path, label=audio.AI_LABEL):
        self.events.append("mux")
        assert all(os.path.isfile(t[0]) for t in tracks)  # the tracks still exist when mixed
        self.mux_calls.append(dict(video_path=video_path, tracks=list(tracks), out_path=out_path,
                                   label=label))
        if self.mux_error is not None:
            Path(out_path).write_bytes(b"half a mix")
            raise self.mux_error
        Path(out_path).write_bytes(Path(video_path).read_bytes() + b" +sound")
        return out_path

    @property
    def tracks(self):
        return self.mux_calls[-1]["tracks"]


@pytest.fixture()
def studio(monkeypatch):
    return Studio(monkeypatch)


@pytest.fixture()
def clip(tmp_path) -> Path:
    p = tmp_path / "take.part.mp4"
    p.write_bytes(b"silent picture")
    return p


def stages():
    seen = []
    return seen, lambda stage, progress=None: seen.append((stage, progress))


def test_add_sound_with_nothing_configured_does_nothing(studio, clip):
    seen, on_stage = stages()
    assert sound.add_sound(str(clip), occasion="Birthday", scene="the cake arrives",
                           directions=DIRECTIONS, voices=VOICES, on_stage=on_stage) is None
    assert sound.add_sound(str(clip), occasion=None) is None
    assert seen == [] and studio.events == []
    assert clip.read_bytes() == b"silent picture"
    assert sorted(p.name for p in clip.parent.iterdir()) == ["take.part.mp4"]


def test_add_sound_with_a_voice_backend_but_no_line_to_speak_does_nothing(studio, clip, monkeypatch):
    monkeypatch.setenv("VOICE_BACKEND", "command")
    seen, on_stage = stages()
    assert sound.add_sound(str(clip), occasion=None, directions=DIRECTIONS, voices={},
                           on_stage=on_stage) is None
    assert sound.add_sound(str(clip), occasion=None, directions=[{"name": "Mom", "line": ""}],
                           voices=VOICES, on_stage=on_stage) is None
    assert seen == [] and studio.events == []


def test_add_sound_skips_cloud_ambience_for_a_local_take(studio, clip, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "fal")
    seen, on_stage = stages()
    note = sound.add_sound(str(clip), occasion="Birthday", video_backend="local", on_stage=on_stage)
    assert note == {"ambience": None, "voices": [], "failed": [], "skipped": ["ambience"]}
    assert seen == [] and studio.events == []  # nothing left this computer, nothing was made
    assert clip.read_bytes() == b"silent picture"
    assert sorted(p.name for p in clip.parent.iterdir()) == ["take.part.mp4"]


def test_add_sound_uses_cloud_ambience_for_a_cloud_take(studio, clip, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "fal")
    note = sound.add_sound(str(clip), occasion="Birthday", video_backend="fal")
    assert note["ambience"] == "fal" and note["skipped"] == []
    assert studio.ambience_calls[0]["backend"] == "fal"
    assert studio.ambience_calls[0]["video_path"] == str(clip)


def test_add_sound_ambience_only(studio, clip, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    seen, on_stage = stages()
    note = sound.add_sound(str(clip), occasion="Beach vacation", scene="Danny zooms past the zebra",
                           directions=DIRECTIONS, voices=VOICES, video_backend="local",
                           seconds=3, seed=777, on_stage=on_stage)
    prompt = audio.ambience_prompt("Beach vacation", "Danny zooms past the zebra")
    assert note == {"ambience": "stable-audio", "ambience_prompt": prompt, "voices": [], "failed": [],
                    "skipped": []}
    assert seen == [("adding_sound", None)]
    call = studio.ambience_calls[0]
    assert call["video_path"] == str(clip) and call["backend"] == "stable-audio"
    assert (call["seconds"], call["seed"]) == (3, 777)
    assert call["prompt"] == prompt and "zebra" in prompt and "Hello, my loves" not in prompt
    assert studio.speak_calls == []  # no voice backend, so nobody speaks

    # one track, the room at its stand-alone level, mixed beside the clip and swapped in
    assert studio.mux_calls[0]["video_path"] == str(clip)
    assert studio.mux_calls[0]["out_path"] == str(clip) + ".sound.mp4"
    assert studio.tracks == [(os.path.join(call["out_dir"], "ambience.wav"), sound.AMBIENCE_ALONE, 0.0)]
    assert clip.read_bytes() == b"silent picture +sound"
    assert sorted(p.name for p in clip.parent.iterdir()) == ["take.part.mp4"]
    assert not any(os.path.exists(d) for d in studio.tmp_dirs)  # working files are gone
    json.dumps(note)  # the note is stored in the take's settings


def test_add_sound_reports_the_stage_before_any_work(studio, clip, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    order = []
    studio.events = order
    sound.add_sound(str(clip), occasion=None, on_stage=lambda s, p=None: order.append((s, p)))
    assert order == [("adding_sound", None), "ambience", "mux"]


def test_add_sound_works_without_an_on_stage_callback(studio, clip, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    monkeypatch.setenv("VOICE_BACKEND", "command")
    note = sound.add_sound(str(clip), occasion=None, directions=DIRECTIONS, voices=VOICES)
    assert note["ambience"] == "stable-audio" and note["voices"] == ["Gran, 80", "Danny"]


def test_add_sound_ambience_failure_is_recorded_not_raised(studio, clip, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    studio.ambience_error = RuntimeError("CUDA out of memory " + "x" * 500)
    note = sound.add_sound(str(clip), occasion="Birthday")
    assert note["ambience"] is None and note["ambience_prompt"] is None
    assert note["voices"] == [] and note["skipped"] == []
    assert len(note["failed"]) == 1 and note["failed"][0]["part"] == "ambience"
    detail = note["failed"][0]["detail"]
    assert detail.startswith("RuntimeError: CUDA out of memory") and len(detail) == 300
    assert studio.mux_calls == [] and clip.read_bytes() == b"silent picture"
    assert sorted(p.name for p in clip.parent.iterdir()) == ["take.part.mp4"]


def test_add_sound_ambience_that_makes_nothing_is_not_claimed(studio, clip, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    studio.ambience_returns_nothing = True
    note = sound.add_sound(str(clip), occasion="Birthday")
    assert note == {"ambience": None, "ambience_prompt": None, "voices": [], "failed": [], "skipped": []}
    assert studio.mux_calls == [] and clip.read_bytes() == b"silent picture"


def test_add_sound_speaks_each_line_in_its_own_voice(studio, clip, monkeypatch):
    monkeypatch.setenv("VOICE_BACKEND", "command")
    seen, on_stage = stages()
    note = sound.add_sound(str(clip), occasion="Birthday", directions=DIRECTIONS, voices=VOICES,
                           on_stage=on_stage)
    assert note == {"ambience": None, "ambience_prompt": None, "voices": ["Gran, 80", "Danny"],
                    "failed": [], "skipped": [],
                    # when each line began, as a share of the 5-second clip (for its subtitle)
                    "spoken": [{"line": "Hello, my loves", "start": 0.12}, {"line": "Cheese!", "start": 0.38}]}
    assert [(c["text"], c["sample"]) for c in studio.speak_calls] == [
        ("Hello, my loves", "/voices/gran.wav"), ("Cheese!", "/voices/danny.wav")]
    assert studio.ambience_calls == []
    # once for the stage, then once before each line so a stop request lands between lines
    assert seen == [("adding_sound", None)] * 3
    assert [t[1] for t in studio.tracks] == [1.0, 1.0]
    assert clip.read_bytes() == b"silent picture +sound"


def test_add_sound_line_starts_accumulate(studio, clip, monkeypatch):
    monkeypatch.setenv("VOICE_BACKEND", "command")
    studio.lengths = {"one": 1.0, "two": 0.5, "three": 2.0}
    directions = [{"name": "Gran", "line": "one"}, {"name": "Danny", "line": "two"},
                  {"name": "Mom", "line": "three"}]
    sound.add_sound(str(clip), occasion=None, directions=directions, voices=VOICES)
    starts = [t[2] for t in studio.tracks]
    assert (sound.LINE_START, sound.LINE_GAP) == (0.6, 0.3)
    assert starts == pytest.approx([0.6, 0.6 + 1.0 + 0.3, 0.6 + 1.0 + 0.3 + 0.5 + 0.3])
    assert starts == pytest.approx([
        sound.LINE_START,
        sound.LINE_START + 1.0 + sound.LINE_GAP,
        sound.LINE_START + 1.0 + sound.LINE_GAP + 0.5 + sound.LINE_GAP])
    # each line is its own decoded file, in the order the directions were given
    assert [Path(t[0]).name for t in studio.tracks] == ["line0.wav", "line1.wav", "line2.wav"]
    assert all(isinstance(t, tuple) for t in studio.tracks)


def test_add_sound_a_failed_voice_is_recorded_and_the_others_still_land(studio, clip, monkeypatch):
    monkeypatch.setenv("VOICE_BACKEND", "command")
    studio.lengths = {"one": 1.0, "three": 2.0}
    studio.speak_errors = {"two": FileNotFoundError("voice sample missing: danny.wav")}
    directions = [{"name": "Gran", "line": "one"}, {"name": "Danny, 7", "line": "two"},
                  {"name": "Mom", "line": "three"}]
    note = sound.add_sound(str(clip), occasion=None, directions=directions, voices=VOICES)
    assert note["voices"] == ["Gran", "Mom"]
    assert note["failed"] == [{"part": "voice:Danny, 7",
                               "detail": "FileNotFoundError: voice sample missing: danny.wav"}]
    # the line that failed takes up no time: the next one follows the last that landed
    assert [t[2] for t in studio.tracks] == pytest.approx([0.6, 0.6 + 1.0 + 0.3])
    assert clip.read_bytes() == b"silent picture +sound"


def test_add_sound_when_every_voice_fails_the_clip_is_untouched(studio, clip, monkeypatch):
    monkeypatch.setenv("VOICE_BACKEND", "command")
    studio.speak_errors = {"Hello, my loves": RuntimeError("no engine"), "Cheese!": ValueError("bad")}
    note = sound.add_sound(str(clip), occasion=None, directions=DIRECTIONS, voices=VOICES)
    assert note["voices"] == [] and [f["part"] for f in note["failed"]] == ["voice:Gran, 80", "voice:Danny"]
    assert studio.mux_calls == [] and clip.read_bytes() == b"silent picture"


def test_add_sound_a_line_the_engine_declines_is_neither_spoken_nor_failed(studio, clip, monkeypatch):
    monkeypatch.setenv("VOICE_BACKEND", "command")
    studio.silent_lines = {"Hello, my loves"}
    note = sound.add_sound(str(clip), occasion=None, directions=DIRECTIONS, voices=VOICES)
    assert note["voices"] == ["Danny"] and note["failed"] == []
    assert [t[2] for t in studio.tracks] == pytest.approx([sound.LINE_START])


def test_add_sound_ducks_the_ambience_under_speech(studio, clip, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "mmaudio")
    monkeypatch.setenv("VOICE_BACKEND", "f5")
    note = sound.add_sound(str(clip), occasion="Birthday", directions=DIRECTIONS, voices=VOICES)
    assert note["ambience"] == "mmaudio" and note["voices"] == ["Gran, 80", "Danny"]
    assert studio.events == ["ambience", "speak:Hello, my loves", "speak:Cheese!", "mux"]
    room, first, second = studio.tracks
    assert Path(room[0]).name == "ambience.wav"
    assert (room[1], room[2]) == (sound.AMBIENCE_UNDER_SPEECH, 0.0)
    assert sound.AMBIENCE_UNDER_SPEECH < sound.AMBIENCE_ALONE < 1.0
    assert first[1] == second[1] == 1.0  # the people are louder than the room


def test_add_sound_does_not_duck_when_no_line_landed(studio, clip, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "mmaudio")
    monkeypatch.setenv("VOICE_BACKEND", "f5")
    studio.speak_errors = {"Hello, my loves": RuntimeError("x"), "Cheese!": RuntimeError("y")}
    note = sound.add_sound(str(clip), occasion="Birthday", directions=DIRECTIONS, voices=VOICES)
    assert note["ambience"] == "mmaudio" and note["voices"] == [] and len(note["failed"]) == 2
    assert [(t[1], t[2]) for t in studio.tracks] == [(sound.AMBIENCE_ALONE, 0.0)]


def test_add_sound_does_not_turn_a_voice_down_when_the_ambience_failed(studio, clip, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "mmaudio")
    monkeypatch.setenv("VOICE_BACKEND", "f5")
    studio.ambience_error = RuntimeError("no checkout")
    note = sound.add_sound(str(clip), occasion="Birthday", directions=DIRECTIONS, voices=VOICES)
    assert note["ambience"] is None and note["voices"] == ["Gran, 80", "Danny"]
    assert [f["part"] for f in note["failed"]] == ["ambience"]
    assert [t[1] for t in studio.tracks] == [1.0, 1.0]


def test_add_sound_mux_failure_leaves_the_clip_untouched(studio, clip, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    monkeypatch.setenv("VOICE_BACKEND", "command")
    studio.mux_error = subprocess.CalledProcessError(1, ["ffmpeg"])
    before = clip.stat().st_mtime_ns
    note = sound.add_sound(str(clip), occasion="Birthday", directions=DIRECTIONS, voices=VOICES)
    assert len(studio.mux_calls) == 1
    assert clip.read_bytes() == b"silent picture" and clip.stat().st_mtime_ns == before
    assert not os.path.exists(str(clip) + ".sound.mp4")
    assert sorted(p.name for p in clip.parent.iterdir()) == ["take.part.mp4"]
    # the note claims no sound, since the take has none
    assert note["ambience"] is None and note["ambience_prompt"] is None and note["voices"] == []
    assert [f["part"] for f in note["failed"]] == ["mix"]
    assert note["failed"][0]["detail"].startswith("CalledProcessError: ")
    assert not any(os.path.exists(d) for d in studio.tmp_dirs)


def test_add_sound_mux_failure_that_wrote_nothing(studio, clip, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")

    def no_ffmpeg(video_path, tracks, out_path, label=None):
        raise RuntimeError("ffmpeg is not available, so sound can't be added")

    monkeypatch.setattr(audio, "mux", no_ffmpeg)
    note = sound.add_sound(str(clip), occasion="Birthday")
    assert note["failed"] == [{"part": "mix",
                               "detail": "RuntimeError: ffmpeg is not available, so sound can't be added"}]
    assert note["ambience"] is None and clip.read_bytes() == b"silent picture"


def test_add_sound_keeps_earlier_failures_when_the_mix_also_fails(studio, clip, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    monkeypatch.setenv("VOICE_BACKEND", "command")
    studio.speak_errors = {"Cheese!": RuntimeError("no engine")}
    studio.mux_error = RuntimeError("disk full")
    note = sound.add_sound(str(clip), occasion="Birthday", directions=DIRECTIONS, voices=VOICES)
    assert [f["part"] for f in note["failed"]] == ["voice:Danny", "mix"]
    assert note["voices"] == [] and note["ambience"] is None


def test_add_sound_lets_a_stop_request_through_at_the_start(studio, clip, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")

    def on_stage(stage, progress=None):
        raise video.Cancelled()

    with pytest.raises(video.Cancelled):
        sound.add_sound(str(clip), occasion="Birthday", on_stage=on_stage)
    assert studio.events == [] and clip.read_bytes() == b"silent picture"
    assert sorted(p.name for p in clip.parent.iterdir()) == ["take.part.mp4"]


def test_add_sound_lets_a_stop_request_through_between_lines(studio, clip, monkeypatch):
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    monkeypatch.setenv("VOICE_BACKEND", "command")
    calls = []

    def on_stage(stage, progress=None):
        calls.append(stage)
        if len(calls) == 3:  # the stage itself, the first line, then stop before the second
            raise video.Cancelled()

    with pytest.raises(video.Cancelled):
        sound.add_sound(str(clip), occasion="Birthday", directions=DIRECTIONS, voices=VOICES,
                        on_stage=on_stage)
    assert studio.events == ["ambience", "speak:Hello, my loves"]
    assert studio.mux_calls == [] and clip.read_bytes() == b"silent picture"
    assert sorted(p.name for p in clip.parent.iterdir()) == ["take.part.mp4"]
    assert not any(os.path.exists(d) for d in studio.tmp_dirs)  # nothing left in the temp folder


def test_add_sound_does_not_swallow_a_stop_request_raised_by_a_backend(studio, clip, monkeypatch):
    """Only on_stage may stop the job; anything a backend raises is a sound failure."""
    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    studio.ambience_error = KeyError("weights")
    note = sound.add_sound(str(clip), occasion="Birthday")
    assert note["failed"] == [{"part": "ambience", "detail": "KeyError: 'weights'"}]


# ------------------------------------------------ add_sound end to end (ffmpeg)

def test_add_sound_end_to_end_gives_the_clip_a_sound_track(ffmpeg, tiny_video, tmp_path, monkeypatch):
    clip = tmp_path / "take.part.mp4"
    shutil.copyfile(tiny_video, clip)
    assert streams(ffmpeg, clip) == ["Video"]
    picture = video_packets(ffmpeg, clip, tmp_path, "before")
    made = []

    def fake_ambience(video_path, prompt, out_dir, backend=None, *, seconds=5.0, seed=None):
        made.append((video_path, prompt, backend, seconds, seed))
        return audio.write_wav(os.path.join(out_dir, "ambience.wav"), tone(seconds, 22050, amp=0.5), 22050)

    monkeypatch.setenv("AMBIENCE_BACKEND", "stable-audio")
    monkeypatch.setattr(audio, "generate_ambience", fake_ambience)
    seen, on_stage = stages()
    note = sound.add_sound(str(clip), occasion="Beach vacation", scene="the tide comes in",
                           video_backend="local", seconds=2, seed=5, on_stage=on_stage)

    prompt = audio.ambience_prompt("Beach vacation", "the tide comes in")
    assert note == {"ambience": "stable-audio", "ambience_prompt": prompt, "voices": [], "failed": [],
                    "skipped": []}
    assert made == [(str(clip), prompt, "stable-audio", 2, 5)] and seen == [("adding_sound", None)]
    assert sorted(streams(ffmpeg, clip)) == ["Audio", "Video"]
    assert video_packets(ffmpeg, clip, tmp_path, "after") == picture
    assert comment_of(ffmpeg, clip) == audio.AI_LABEL
    assert audio.media_seconds(str(clip)) == pytest.approx(2.0, abs=0.05)
    level = rms(decoded(clip, tmp_path)[2000:14000])
    assert level == pytest.approx(0.5 / np.sqrt(2) * sound.AMBIENCE_ALONE, rel=0.25)
    assert sorted(p.name for p in tmp_path.iterdir() if p.suffix == ".mp4") == ["take.part.mp4"]


def test_add_sound_end_to_end_with_a_spoken_line(ffmpeg, tiny_video, tmp_path, monkeypatch, say):
    """Ambience plus one line from the command backend: the line starts after LINE_START
    and the room is turned down under it."""
    clip = tmp_path / "take.part.mp4"
    shutil.copyfile(tiny_video, clip)
    sample = audio.write_wav(str(tmp_path / "gran.wav"), tone(0.6, 8000, freq=880, amp=0.8), 8000)

    def fake_ambience(video_path, prompt, out_dir, backend=None, *, seconds=5.0, seed=None):
        return audio.write_wav(os.path.join(out_dir, "ambience.wav"), tone(seconds, 8000, 220, 0.1), 8000)

    monkeypatch.setenv("AMBIENCE_BACKEND", "mmaudio")
    monkeypatch.setenv("VOICE_BACKEND", "command")
    monkeypatch.setattr(audio, "generate_ambience", fake_ambience)
    note = sound.add_sound(str(clip), occasion="Birthday", video_backend="local", seconds=2,
                           directions=[{"name": "Gran, 80", "action": "waves", "line": "Hello, my loves"},
                                       {"name": "Pop", "line": "nobody recorded me"}],
                           voices={"gran": sample})
    assert note["ambience"] == "mmaudio" and note["voices"] == ["Gran, 80"] and note["failed"] == []
    assert say()["text"] == "Hello, my loves"
    assert sorted(streams(ffmpeg, clip)) == ["Audio", "Video"]
    samples = decoded(clip, tmp_path)
    room = rms(samples[800:4000])       # 0.1 s to 0.5 s: only the ducked room
    line = rms(samples[5200:9200])      # 0.65 s to 1.15 s: the line (it stands in for the voice)
    assert room == pytest.approx(0.1 / np.sqrt(2) * sound.AMBIENCE_UNDER_SPEECH, rel=0.35)
    assert line > 5 * room
    assert rms(samples[10400:15200]) < 2.5 * room  # and the room again once the line is over
