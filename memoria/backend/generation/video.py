"""Image-to-video backends.

generate(image_path, prompt, out_path, backend) is the only public entry point.

Backends:
  local — LTX-Video distilled via diffusers, tuned for 8 GB VRAM.
  fal   — hosted frontier/open models via fal.ai (needs FAL_KEY env var).

The heavy pipeline is loaded lazily and cached so the first job pays the
load cost and later jobs reuse it.

Progress is reported through an optional on_stage(stage, progress) callback,
where stage is one of STAGES and progress is 0..1 within that stage (or None).
"""
import gc
import os
import threading
import time
import re
from functools import lru_cache

# Wording and order chosen from real takes (2026-12-04, four photographs x three seeds,
# LTX-Video). Against the earlier "the scene continues naturally... hair and clothing shift in
# the breeze" ending, this kept the last frame closer to the photo (mean drift 6.4 vs 10.2),
# kept more detail, and stopped the model inventing breeze, camera moves and new scenery:
# telling it what stays put matters more than describing motion to add. Order matters too.
# With the era's look placed before the stay-put sentences and lower-case fragments, the
# gain disappeared (9.1), so the look goes last and every part is a capitalised sentence.
STAY_PUT = ("Everything else in the photograph stays as it is. Small, natural movements. "
            "The camera is fixed on a tripod.")
CLOSING = "Home movie footage."
DEFAULT_MOTION_PROMPT = f"{STAY_PUT} {CLOSING}"
# With no direction at all there is no "else", so say what happens instead.
BARE_MOTION_PROMPT = ("The moment in the photograph continues. Small, natural movements. "
                      f"The camera is fixed on a tripod. {CLOSING}")

# The model card's own negative prompt. In the same test it beat the earlier list
# ("distorted faces, extra limbs, warping, jump cuts, text, watermark"): mean last-frame
# drift 4.6 vs 7.0 over eight takes with the wording above, worst case 8.7 vs 13.5.
DEFAULT_NEGATIVE_PROMPT = "worst quality, inconsistent motion, blurry, jittery, distorted"

DEFAULT_FAL_MODEL = "fal-ai/wan/v2.2-a14b/image-to-video"

STAGES = ("loading_model", "generating", "encoding")

FPS = 24
# Landscape (width, height); portrait swaps them. Keep total pixels modest for 8 GB.
SIZES = {"standard": (704, 480), "small": (512, 352)}
# LTX-Video wants 8k+1 frames: 121 ≈ 5 s, 73 ≈ 3 s at 24 fps.
FRAMES_FOR_SECONDS = {5: 121, 3: 73}


class OutOfVRAM(RuntimeError):
    """The GPU ran out of memory. Memory has already been freed when this is raised."""


class CloudTooSlow(TimeoutError):
    """fal.ai didn't answer, or didn't finish the take, inside FAL_TIMEOUT_SECONDS."""


class Cancelled(Exception):
    """The take was stopped on request. Raised from an on_stage callback, so it
    surfaces at the next stage change or diffusion step."""


def _env_int(name: str, default: int | None) -> int | None:
    """An integer env var; a missing or unreadable value falls back to the default."""
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


def _sentences(text: str) -> str:
    """Capitalise the first letter of each sentence and end with a full stop."""
    text = (text or "").strip()
    if not text:
        return ""
    # Quoted speech is somebody's words: leave it exactly as written.
    text = re.sub(r'("[^"]*")|(^|(?<=[.!?\u2026])\s+)([a-z])',
                  lambda m: m.group(1) or m.group(2) + m.group(3).upper(), text)
    return text if text[-1] in ".!?\u2026" else text + "."


def build_prompt(user_prompt: str, look: str = "") -> str:
    """What the model is given: the direction, what stays put, then the era's look."""
    body, look = _sentences(user_prompt), _sentences(look)
    if not body:
        return f"{BARE_MOTION_PROMPT[:-len(CLOSING)]}{look + ' ' if look else ''}{CLOSING}"
    return f"{body} {STAY_PUT} {look + ' ' if look else ''}{CLOSING}"


def resolve_settings(image_size: tuple[int, int] | None, backend: str,
                     size: str = "standard", seconds: int = 5) -> dict:
    """The concrete generation settings for one take.

    image_size is the photo's (width, height), used only for orientation.
    NUM_FRAMES / NUM_STEPS env vars still override the defaults.
    """
    w, h = SIZES.get(size, SIZES["standard"])
    if image_size and image_size[1] >= image_size[0]:
        w, h = h, w
    num_frames = FRAMES_FOR_SECONDS.get(seconds, FRAMES_FOR_SECONDS[5])
    if seconds == 5:
        num_frames = _env_int("NUM_FRAMES", num_frames)
    if backend == "fal":
        # Cloud clips are always 5 s at the model's own resolution.
        return {"backend": "fal", "model": os.getenv("FAL_MODEL", DEFAULT_FAL_MODEL), "seconds": 5}
    return {
        "backend": "local",
        "model": os.getenv("LTX_MODEL", "Lightricks/LTX-Video"),
        "size": size,
        "seconds": seconds,
        "width": w,
        "height": h,
        "num_frames": num_frames,
        "num_inference_steps": _env_int("NUM_STEPS", 30),
        "fps": FPS,
    }


def step_down(settings: dict) -> dict | None:
    """The next lighter local settings after an out-of-memory failure, or None when
    there is nothing lighter: first a 3-second clip, then the small size."""
    if not settings or settings.get("backend") != "local":
        return None
    s = dict(settings)
    if s.get("num_frames", 0) > FRAMES_FOR_SECONDS[3]:
        s["seconds"], s["num_frames"] = 3, FRAMES_FOR_SECONDS[3]
        return s
    small_w, small_h = SIZES["small"]
    if s.get("width", 0) * s.get("height", 0) > small_w * small_h:
        portrait = s.get("height", 0) > s.get("width", 0)
        s["size"] = "small"
        s["width"], s["height"] = (small_h, small_w) if portrait else (small_w, small_h)
        return s
    return None


def upright_size(image_path: str) -> tuple[int, int] | None:
    """(width, height) as the photo is meant to be seen: EXIF rotation applied."""
    from PIL import Image
    try:
        with Image.open(image_path) as im:
            w, h = im.size
            if im.getexif().get(0x0112) in (5, 6, 7, 8):  # rotated a quarter turn
                w, h = h, w
            return w, h
    except Exception:
        return None


def fit_image(image, width: int, height: int):
    """Centre-crop then resize to exactly width x height, so the model never gets a
    stretched photo. The image must already be upright (EXIF applied)."""
    from PIL import Image, ImageOps
    return ImageOps.fit(image, (width, height), method=Image.LANCZOS, centering=(0.5, 0.5))


def new_seed() -> int:
    return int.from_bytes(os.urandom(4), "big") & 0x7FFFFFFF


def generate(image_path: str, prompt: str, out_path: str, backend: str = "local", *,
             negative_prompt: str | None = None, seed: int | None = None, exact: bool = False,
             settings: dict | None = None, on_stage=None, report: dict | None = None) -> str:
    """exact=True sends prompt as-is (a stored recipe); otherwise the motion suffix is added.
    The seed actually used is written to report["seed"]."""
    on_stage = on_stage or (lambda stage, progress=None: None)
    report = report if report is not None else {}
    prompt = prompt if exact else build_prompt(prompt)
    negative_prompt = DEFAULT_NEGATIVE_PROMPT if negative_prompt is None else negative_prompt
    seed = new_seed() if seed is None else int(seed)
    report["seed"] = seed
    if backend == "fal":
        return _generate_fal(image_path, prompt, out_path, settings or {}, on_stage,
                             negative_prompt, seed, report)
    return _generate_local(image_path, prompt, out_path, settings, on_stage, report,
                           negative_prompt, seed)


def _is_oom(exc: BaseException) -> bool:
    try:
        import torch
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except ImportError:
        pass
    return "out of memory" in str(exc).lower()


def _free_vram():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


# ----------------------------------------------------------------- local

def pipeline_loaded() -> bool:
    return _load_local_pipeline.cache_info().currsize > 0


@lru_cache(maxsize=1)
def _load_local_pipeline(model: str):
    import torch
    from diffusers import LTXImageToVideoPipeline

    pipe = LTXImageToVideoPipeline.from_pretrained(model, torch_dtype=torch.bfloat16)
    # 8 GB survival kit: offload idle components to CPU, tile the VAE.
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    return pipe


_EMBEDS: dict = {}   # (model, prompt, negative) -> text embeddings on the CPU, newest last
_EMBEDS_KEPT = 4


def _prompt_embeds(pipe, model: str, prompt: str, negative_prompt: str) -> dict:
    """Text embeddings for this prompt pair, remembered between takes.

    The T5 text encoder is larger than an 8 GB card, so running it costs 15-35 s per take
    on this class of machine (measured 2026-12-04) -- as long as the denoising itself. Every
    take of a batch shares one prompt, so only the first take pays; the rest reuse the result.
    The embeddings are the same tensors the pipeline would compute, so output is unchanged.
    """
    import torch

    key = (model, prompt, negative_prompt)
    hit = _EMBEDS.pop(key, None)
    if hit is None:
        with torch.no_grad():
            hit = tuple(t.detach().to("cpu") for t in pipe.encode_prompt(
                prompt=prompt, negative_prompt=negative_prompt,
                do_classifier_free_guidance=True, device=pipe._execution_device))
    _EMBEDS[key] = hit
    while len(_EMBEDS) > _EMBEDS_KEPT:
        _EMBEDS.pop(next(iter(_EMBEDS)))
    dev = pipe._execution_device
    names = ("prompt_embeds", "prompt_attention_mask",
             "negative_prompt_embeds", "negative_prompt_attention_mask")
    return {n: t.to(dev) for n, t in zip(names, hit)}


def _generate_local(image_path: str, prompt: str, out_path: str, settings: dict | None,
                    on_stage, report: dict, negative_prompt: str, seed: int) -> str:
    import torch
    from diffusers.utils import export_to_video, load_image

    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device available")

    image = load_image(image_path)  # applies EXIF rotation
    s = settings or resolve_settings((image.width, image.height), "local")
    image = fit_image(image, s["width"], s["height"])

    # On OOM, leave the except block before freeing: the live exception's traceback
    # holds references to the tensors, so memory can't be released inside it.
    if not pipeline_loaded():
        on_stage("loading_model", None)
    oom = False
    try:
        pipe = _load_local_pipeline(s["model"])
    except Exception as exc:
        if not _is_oom(exc):
            raise
        oom = True
    if oom:
        _load_local_pipeline.cache_clear()
        _free_vram()
        raise OutOfVRAM("out of memory while loading the model")

    steps = s["num_inference_steps"]
    on_stage("generating", 0.0)

    def _step(_pipe, i, _t, kwargs):
        on_stage("generating", (i + 1) / steps)
        return kwargs

    torch.cuda.reset_peak_memory_stats()
    result, oom = None, False
    try:
        result = pipe(
            image=image,
            **_prompt_embeds(pipe, s["model"], prompt, negative_prompt),
            width=s["width"],
            height=s["height"],
            num_frames=s["num_frames"],
            num_inference_steps=steps,
            generator=torch.Generator().manual_seed(seed),
            callback_on_step_end=_step,
        )
        frames = result.frames[0]
    except Exception as exc:
        if not _is_oom(exc):
            raise
        oom = True
    finally:
        report["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    if oom:
        result = None
        _free_vram()
        raise OutOfVRAM("out of memory while generating")
    on_stage("encoding", None)
    export_to_video(frames, out_path, fps=s["fps"])
    del result, frames
    _free_vram()
    return out_path


# ------------------------------------------------------------------ fal

def _fal_aspect(width: int, height: int) -> str:
    """The nearest shape Wan on fal.ai will make. 'auto' is refused for shapes it can't
    serve (a 3:4 phone photo resolved to 816x1104 and failed, 2026-12-05), so always say."""
    r = width / height if width and height else 1.5
    return "1:1" if 0.85 <= r <= 1.18 else ("16:9" if r > 1 else "9:16")


def _fal_arguments(model: str, image_url: str, prompt: str, negative_prompt: str, seed: int,
                   size: tuple[int, int] | None = None) -> dict:
    """Inputs for the endpoint, read from fal.ai's published schemas on 2026-12-05.

    Wan takes a seed and a resolution and makes about 5 seconds by default (it has no
    duration field). Kling wants duration as the string "5" and has no seed. Anything else
    gets the fields every image-to-video endpoint shares; check its schema before relying on it.
    """
    args = {"image_url": image_url, "prompt": prompt}
    if negative_prompt:
        args["negative_prompt"] = negative_prompt
    if "kling" in model:
        args["duration"] = "5"
    else:
        args["seed"] = seed
        if "/wan/" in model:
            args["resolution"] = os.getenv("FAL_RESOLUTION", "720p")
            if size:
                args["aspect_ratio"] = _fal_aspect(*size)
    return args


CLOUD_CHECK_SECONDS = 1.0  # how often a call to fal.ai is looked in on


def _beside(call, deadline: float, tick, late=None):
    """Run a blocking call to fal.ai beside the worker and return its answer. The worker looks
    in every CLOUD_CHECK_SECONDS: tick() raises when the take was stopped, and past the
    deadline CloudTooSlow is raised. The call itself can't be killed, so when it is given up
    on and ends anyway, late(answer, or None if it failed) tidies up after it."""
    box, ended, lock = {}, threading.Event(), threading.Lock()

    def work():
        try:
            box["answer"] = call()
        except BaseException as exc:
            box["error"] = exc
        with lock:
            ended.set()
            given_up = box.get("given_up")
        if given_up and late:
            try:
                late(box.get("answer"))
            except Exception:
                pass

    threading.Thread(target=work, daemon=True, name="reverie-cloud").start()
    try:
        while not ended.wait(CLOUD_CHECK_SECONDS):
            tick()
            if time.monotonic() > deadline:
                raise CloudTooSlow("fal.ai did not answer in time")
    except BaseException:
        with lock:
            done_anyway = ended.is_set()
            box["given_up"] = True
        if done_anyway and late:
            late(box.get("answer"))
        raise
    if "error" in box:
        raise box["error"]
    return box["answer"]


def _cancel_quietly(handle):
    try:
        handle.cancel()
    except Exception:
        pass


def _unlink_quietly(path: str):
    try:
        os.unlink(path)
    except OSError:
        pass


def _generate_fal(image_path: str, prompt: str, out_path: str, settings: dict, on_stage,
                  negative_prompt: str, seed: int, report: dict | None = None) -> str:
    """Hosted generation via fal.ai. Set FAL_KEY, optionally FAL_MODEL.

    fal.ai renames and retires endpoints (the old default, fal-ai/wan-i2v, was gone by
    2026-12-05), so DEFAULT_FAL_MODEL will need the same care again. Check fal.ai for
    current ids and prices; _fal_arguments() knows the Wan and Kling input shapes.
    """
    import fal_client
    import tempfile
    from fal_client.client import Completed

    if not os.getenv("FAL_KEY"):
        raise RuntimeError("Set FAL_KEY to use the cloud backend.")

    on_stage("generating", None)
    # One limit for the whole take: a stalled cloud must not hold the only worker forever.
    deadline = time.monotonic() + (_env_int("FAL_TIMEOUT_SECONDS", 900) or 900)
    def waiting():  # also where a stop request lands
        on_stage("generating", None)
    # Send a re-encoded copy, never the original file: no EXIF (location, device), and
    # no larger than the cloud models use anyway.
    with tempfile.TemporaryDirectory(prefix="reverie-fal-") as tmp:
        upload = os.path.join(tmp, "photo.jpg")
        cloud_copy(image_path, upload)
        from PIL import Image
        with Image.open(upload) as im:
            size = im.size
        image_url = _beside(lambda: fal_client.upload_file(upload), deadline, waiting)
    model = settings.get("model") or os.getenv("FAL_MODEL", DEFAULT_FAL_MODEL)
    # A submit that answers after it was given up on is a take fal.ai is making for nobody.
    handle = _beside(lambda: fal_client.submit(
        model, arguments=_fal_arguments(model, image_url, prompt, negative_prompt, seed, size)),
        deadline, waiting, late=lambda h: h and _cancel_quietly(h))
    if report is not None:
        report["cloud_model"] = model  # it has been sent, so it counts (app.cloud_takes)
    try:
        while not isinstance(_beside(handle.status, deadline, waiting), Completed):
            if time.monotonic() > deadline:
                raise CloudTooSlow("fal.ai did not finish the take in time")
            waiting()
            time.sleep(2)
        result = _beside(handle.get, deadline, waiting)
    except BaseException:
        # beside as well, and not waited for long: a hung cancel must not hold the worker either
        cancel = threading.Thread(target=_cancel_quietly, args=(handle,), daemon=True)
        cancel.start()
        cancel.join(5)
        raise
    on_stage("encoding", None)
    video = result.get("video") if isinstance(result, dict) else None
    video_url = video.get("url") if isinstance(video, dict) else None
    if not isinstance(video_url, str) or not video_url.startswith("https://"):
        raise RuntimeError("fal.ai returned no video for this model")
    _beside(lambda: _download(video_url, out_path), deadline, lambda: on_stage("encoding", None),
            late=lambda _: _unlink_quietly(out_path))
    return out_path


CLOUD_MAX_SIDE = 2048
MAX_VIDEO_BYTES = 500 * 2**20


def cloud_copy(image_path: str, out_path: str) -> str:
    """Write the upright photo as a plain JPEG with no metadata, for sending to the cloud."""
    from PIL import Image, ImageOps
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((CLOUD_MAX_SIDE, CLOUD_MAX_SIDE))
        clean = Image.new("RGB", im.size)  # pixels only: no EXIF, comment or profile comes along
        clean.paste(im)
        clean.save(out_path, format="JPEG", quality=95)
    return out_path


def _download(url: str, out_path: str, timeout: float = 60.0) -> None:
    import urllib.request
    done = 0
    with urllib.request.urlopen(url, timeout=timeout) as r, open(out_path, "wb") as f:
        while chunk := r.read(1 << 20):
            done += len(chunk)
            if done > MAX_VIDEO_BYTES:
                raise RuntimeError("the video from fal.ai is larger than expected")
            f.write(chunk)
