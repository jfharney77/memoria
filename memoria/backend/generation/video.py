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
from functools import lru_cache

DEFAULT_MOTION_PROMPT = (
    "The scene continues naturally from this exact moment. Subtle, realistic "
    "motion: people move as they were about to, hair and clothing shift in the "
    "breeze, background elements continue their action. Camera stays still. "
    "Photorealistic, home-video feel."
)

DEFAULT_NEGATIVE_PROMPT = (
    "worst quality, distorted faces, extra limbs, warping, "
    "jump cuts, text, watermark"
)

STAGES = ("loading_model", "generating", "encoding")

FPS = 24
# Landscape (width, height); portrait swaps them. Keep total pixels modest for 8 GB.
SIZES = {"standard": (704, 480), "small": (512, 352)}
# LTX-Video wants 8k+1 frames: 121 ≈ 5 s, 73 ≈ 3 s at 24 fps.
FRAMES_FOR_SECONDS = {5: 121, 3: 73}


class OutOfVRAM(RuntimeError):
    """The GPU ran out of memory. Memory has already been freed when this is raised."""


def build_prompt(user_prompt: str) -> str:
    user_prompt = (user_prompt or "").strip()
    return f"{user_prompt}. {DEFAULT_MOTION_PROMPT}" if user_prompt else DEFAULT_MOTION_PROMPT


def resolve_settings(image_size: tuple[int, int] | None, backend: str,
                     size: str = "standard", seconds: int = 5) -> dict:
    """The concrete generation settings for one take.

    image_size is the photo's (width, height) as seen (upright.size), used only to
    choose landscape or portrait.
    NUM_FRAMES / NUM_STEPS env vars still override the defaults.
    """
    w, h = SIZES.get(size, SIZES["standard"])
    if image_size and image_size[1] >= image_size[0]:
        w, h = h, w
    num_frames = FRAMES_FOR_SECONDS.get(seconds, FRAMES_FOR_SECONDS[5])
    if os.getenv("NUM_FRAMES") and seconds == 5:
        num_frames = int(os.getenv("NUM_FRAMES"))
    if backend == "fal":
        # Cloud clips are always 5 s at the model's own resolution.
        return {"backend": "fal", "model": os.getenv("FAL_MODEL", "fal-ai/wan-i2v"), "seconds": 5}
    return {
        "backend": "local",
        "model": os.getenv("LTX_MODEL", "Lightricks/LTX-Video"),
        "size": size,
        "seconds": seconds,
        "width": w,
        "height": h,
        "num_frames": num_frames,
        "num_inference_steps": int(os.getenv("NUM_STEPS", "30")),
        "fps": FPS,
    }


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
                             negative_prompt, seed)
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


def _generate_local(image_path: str, prompt: str, out_path: str, settings: dict | None,
                    on_stage, report: dict, negative_prompt: str, seed: int) -> str:
    import torch
    from diffusers.utils import export_to_video, load_image

    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device available")

    image = load_image(image_path)
    s = settings or resolve_settings((image.width, image.height), "local")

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
            prompt=prompt,
            negative_prompt=negative_prompt,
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

def _generate_fal(image_path: str, prompt: str, out_path: str, settings: dict, on_stage,
                  negative_prompt: str, seed: int) -> str:
    """Hosted generation via fal.ai. Set FAL_KEY, optionally FAL_MODEL.

    Good FAL_MODEL choices (check fal.ai for current ids/pricing):
      fal-ai/wan-i2v            — open-weights quality, cheap
      fal-ai/kling-video/v2/master/image-to-video — great human motion
      fal-ai/veo3/image-to-video — frontier, can include audio
    """
    import tempfile
    import urllib.request

    import fal_client

    from backend.generation import upright

    if not os.getenv("FAL_KEY"):
        raise RuntimeError("Set FAL_KEY to use the cloud backend.")

    on_stage("generating", None)
    if upright.needs_turning(image_path):
        # hosted models may ignore the phone's orientation note, so send it already turned
        with tempfile.TemporaryDirectory(prefix="memoria-upright-") as tmp:
            image_url = fal_client.upload_file(
                str(upright.turned_copy(image_path, os.path.join(tmp, "photo.jpg"))))
    else:
        image_url = fal_client.upload_file(image_path)
    handle = fal_client.submit(
        settings.get("model") or os.getenv("FAL_MODEL", "fal-ai/wan-i2v"),
        # seed/negative_prompt are honoured by wan-i2v; endpoints without them ignore or
        # reject extra fields, so check the endpoint's schema when changing FAL_MODEL.
        arguments={"image_url": image_url, "prompt": prompt, "duration": 5,
                   "negative_prompt": negative_prompt, "seed": seed},
    )
    result = handle.get()
    on_stage("encoding", None)
    video_url = result["video"]["url"]
    urllib.request.urlretrieve(video_url, out_path)
    return out_path
