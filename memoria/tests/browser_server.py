"""Launcher for the browser tests: the real app with generation faked.

tests/test_browser.py starts this as a subprocess:

    MEMORIA_DATA=<tmp>/data MEMORIA_TEST_CONTROL=<tmp>/control python tests/browser_server.py

It imports backend.app unchanged (worker thread running), swaps out everything that
would need a GPU or the network, binds a free port on 127.0.0.1, writes the port to
<control>/port and serves until killed. Nothing here is imported by the app itself.

What is faked:
- video.generate: walks the real job stages through on_stage, fills report, writes a
  small valid MP4. video.pipeline_loaded follows it: false until the first local take. Every call is appended to <control>/calls.jsonl so tests can see
  exactly what "the model" received.
- style.apply_era: logged to <control>/eras.jsonl, no ffmpeg re-encode. While <control>/noffmpeg
  exists, ffmpeg is missing: style._ffmpeg_exe() finds none and every era fails.
- describe.suggest_scene: a fixed sentence, no Ollama.
- preflight.gpu_memory_gb: 7.5 GB free of 8.0 unless <control>/gpu holds "free,total" or "none".
- insightface: made unimportable, so face detection never loads or downloads a model.
  Tests that need face boxes insert rows into the faces table (the endpoint's cache).

Marker words in the prompt steer the fake model (the prompt is whatever the page sent,
so a test writes them into the scene box or the tweaked prompt):
- failtakeN      the Nth take made with this exact prompt (N = 1..9) fails as a full disk would
- glitchall      every take fails with an exception errors.friendly() has no case for
- oomall         every attempt runs out of graphics memory, at any settings
- oomlong        runs out of graphics memory unless the clip is 3 seconds or shorter
- holdtake       the take waits at "generating 50%" until <control>/release exists,
                 reporting progress as it waits (so a stop request reaches it)
- holdload       the take that has to load the model (the first local one) waits in
                 "loading the model" until <control>/release exists
- stalltake      the same wait, but silent: no progress reports, and the app's stall
                 threshold is shortened for that take so the page sees it as stuck
"""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUGGESTION = "Dad lowers the camera strap and everyone leans in a little closer."
STEP_SECONDS = 0.01   # pause between fake stages: long enough for a poll to see them
HOLD_TIMEOUT = 20.0   # a held take gives up (and fails) rather than block the queue forever


def ffmpeg_exe() -> str | None:
    """Same lookup as backend/generation/style.py: PATH first, then imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def make_sample_mp4(path: str | os.PathLike) -> Path:
    """A one-second 64x48 H.264 clip, the stand-in for every generated take."""
    exe = ffmpeg_exe()
    if not exe:
        raise RuntimeError("no ffmpeg binary found (PATH or imageio-ffmpeg)")
    path = Path(path)
    subprocess.run(
        [exe, "-y", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=12:duration=1",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(path)],
        check=True, capture_output=True,
    )
    return path


def _append(path: Path, record: dict):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def install_fakes(control: Path, sample_mp4: Path, app_module=None):
    from backend.generation import describe, preflight, style, video

    lock = threading.Lock()
    takes_seen: dict[str, list[str]] = {}   # prompt -> the takes (output files) made with it, in order
    attempts: dict[str, int] = {}           # output file -> how many times the model was run for it
    loaded = {"model": False}               # the first take pays the model-load stage, like the real one

    def _oom():
        try:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB "
                               "(GPU 0; 8.00 GiB total capacity; 6.71 GiB already allocated)")
        except RuntimeError as inner:
            raise video.OutOfVRAM("out of memory while generating") from inner

    def _wait_for_release(tick):
        deadline = time.time() + HOLD_TIMEOUT
        while not (control / "release").exists():
            if time.time() > deadline:
                raise TimeoutError("held take was never released by the test")
            tick()
            time.sleep(0.04)

    def fake_generate(image_path, prompt, out_path, backend="local", *, negative_prompt=None,
                      seed=None, exact=False, settings=None, on_stage=None, report=None):
        # same preamble as the real generate(), so stored recipes mean the same thing
        on_stage = on_stage or (lambda stage, progress=None: None)
        report = report if report is not None else {}
        prompt = prompt if exact else video.build_prompt(prompt)
        negative_prompt = video.DEFAULT_NEGATIVE_PROMPT if negative_prompt is None else negative_prompt
        seed = video.new_seed() if seed is None else int(seed)
        report["seed"] = seed
        with lock:
            made = takes_seen.setdefault(prompt, [])
            if out_path not in made:
                made.append(out_path)
            nth = made.index(out_path) + 1
            attempts[out_path] = attempt = attempts.get(out_path, 0) + 1
        _append(control / "calls.jsonl", {
            "image_path": image_path, "prompt": prompt, "out_path": out_path, "backend": backend,
            "negative_prompt": negative_prompt, "seed": seed, "exact": exact, "settings": settings,
            "nth": nth, "attempt": attempt,
        })
        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"photo file missing: {os.path.basename(image_path)}")

        if backend == "fal":
            if not os.getenv("FAL_KEY"):
                raise RuntimeError("Set FAL_KEY to use the cloud backend.")
        elif not loaded["model"]:
            on_stage("loading_model", None)
            if "holdload" in prompt.lower():
                _wait_for_release(lambda: on_stage("loading_model", None))
            time.sleep(STEP_SECONDS)
            loaded["model"] = True

        on_stage("generating", 0.0)
        time.sleep(STEP_SECONDS)
        low = prompt.lower()
        frames = (settings or {}).get("num_frames", 121)
        if "oomall" in low or ("oomlong" in low and frames > video.FRAMES_FOR_SECONDS[3]):
            report["peak_vram_gb"] = 7.9
            _oom()
        fail_nth = re.search(r"failtake(\d)", low)
        if fail_nth and int(fail_nth.group(1)) == nth:
            raise OSError(28, "No space left on device")
        if "glitchall" in low:
            raise ValueError("shape mismatch in attention: expected torch.Size([1, 77, 768])")
        on_stage("generating", 0.5)
        if "holdtake" in low:
            _wait_for_release(lambda: on_stage("generating", 0.5))
        elif "stalltake" in low:
            stall = getattr(app_module, "STALL_SECONDS", None)
            usual = stall.get("generating") if isinstance(stall, dict) else None
            if usual is not None:
                stall["generating"] = 0.25
            try:
                _wait_for_release(lambda: None)
            finally:
                if usual is not None:
                    stall["generating"] = usual
        time.sleep(STEP_SECONDS)
        on_stage("generating", 1.0)
        on_stage("encoding", None)
        time.sleep(STEP_SECONDS)
        shutil.copyfile(sample_mp4, out_path)
        report["peak_vram_gb"] = 5.2
        return out_path

    def fake_apply_era(clip_path, era):
        _append(control / "eras.jsonl", {"clip_path": clip_path, "era": era})
        return era in style.ERA_FILTERS and not (control / "noffmpeg").exists()

    real_ffmpeg_exe = style._ffmpeg_exe
    style._ffmpeg_exe = lambda: None if (control / "noffmpeg").exists() else real_ffmpeg_exe()

    def fake_suggest_scene(image_path, occasion=None, era=None):
        _append(control / "suggest.jsonl", {"image_path": image_path, "occasion": occasion, "era": era})
        if occasion == "Ballgame":  # the test's way to ask for an unreachable Ollama
            import urllib.error
            raise urllib.error.URLError("[Errno 111] Connection refused")
        return SUGGESTION

    def fake_gpu_memory_gb():
        gpu_file = control / "gpu"   # written by the test before it opens the page
        spec = gpu_file.read_text().strip() if gpu_file.exists() else "7.5,8.0"
        if spec == "none":
            return None
        free, total = (float(x) for x in spec.split(","))
        return free, total

    video.generate = fake_generate
    video.pipeline_loaded = lambda: loaded["model"]  # so the first take, and only it, is told it loads the model
    style.apply_era = fake_apply_era
    describe.suggest_scene = fake_suggest_scene
    preflight.gpu_memory_gb = fake_gpu_memory_gb


def _exit_with_parent():
    """If the test process dies without cleaning up, don't linger."""
    parent = os.getppid()

    def watch():
        while os.getppid() == parent:
            time.sleep(0.5)
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


def main():
    if not os.getenv("MEMORIA_DATA") or not os.getenv("MEMORIA_TEST_CONTROL"):
        sys.exit("browser_server.py needs MEMORIA_DATA and MEMORIA_TEST_CONTROL (a temp dir each); "
                 "it refuses to run against the real data folder.")
    if os.getenv("MEMORIA_NO_WORKER"):
        sys.exit("browser_server.py needs the worker thread: unset MEMORIA_NO_WORKER.")
    control = Path(os.environ["MEMORIA_TEST_CONTROL"])
    control.mkdir(parents=True, exist_ok=True)
    _exit_with_parent()

    sys.path.insert(0, str(ROOT))
    sys.modules["insightface"] = None  # ImportError inside /faces -> the documented empty list
    sample = os.getenv("MEMORIA_FAKE_MP4")
    sample = Path(sample) if sample else make_sample_mp4(control / "sample.mp4")

    from backend import app as app_module
    install_fakes(control, sample, app_module)

    import uvicorn
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    tmp = control / "port.tmp"
    tmp.write_text(str(sock.getsockname()[1]))
    os.replace(tmp, control / "port")
    server = uvicorn.Server(uvicorn.Config(app_module.app, log_level="warning", access_log=False))
    server.run(sockets=[sock])


if __name__ == "__main__":
    main()
