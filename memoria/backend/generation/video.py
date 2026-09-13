"""Image-to-video backends.

generate(image_path, prompt, out_path, backend) is the only public entry point.

Backends:
  local — LTX-Video distilled via diffusers, tuned for 8 GB VRAM.
  fal   — hosted frontier/open models via fal.ai (needs FAL_KEY env var).

The heavy pipeline is loaded lazily and cached so the first job pays the
load cost and later jobs reuse it.
"""
import os
from functools import lru_cache

DEFAULT_MOTION_PROMPT = (
    "The scene continues naturally from this exact moment. Subtle, realistic "
    "motion: people move as they were about to, hair and clothing shift in the "
    "breeze, background elements continue their action. Camera stays still. "
    "Photorealistic, home-video feel."
)


def build_prompt(user_prompt: str) -> str:
    user_prompt = (user_prompt or "").strip()
    return f"{user_prompt}. {DEFAULT_MOTION_PROMPT}" if user_prompt else DEFAULT_MOTION_PROMPT


def generate(image_path: str, prompt: str, out_path: str, backend: str = "local") -> str:
    prompt = build_prompt(prompt)
    if backend == "fal":
        return _generate_fal(image_path, prompt, out_path)
    return _generate_local(image_path, prompt, out_path)


# ----------------------------------------------------------------- local

@lru_cache(maxsize=1)
def _load_local_pipeline():
    import torch
    from diffusers import LTXImageToVideoPipeline

    pipe = LTXImageToVideoPipeline.from_pretrained(
        os.getenv("LTX_MODEL", "Lightricks/LTX-Video"),
        torch_dtype=torch.bfloat16,
    )
    # 8 GB survival kit: offload idle components to CPU, tile the VAE.
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    return pipe


def _generate_local(image_path: str, prompt: str, out_path: str) -> str:
    import torch
    from diffusers.utils import export_to_video, load_image

    pipe = _load_local_pipeline()
    image = load_image(image_path)

    # Portrait vs landscape framing; keep total pixels modest for 8 GB.
    if image.height >= image.width:
        width, height = 480, 704
    else:
        width, height = 704, 480

    result = pipe(
        image=image,
        prompt=prompt,
        negative_prompt=(
            "worst quality, distorted faces, extra limbs, warping, "
            "jump cuts, text, watermark"
        ),
        width=width,
        height=height,
        num_frames=int(os.getenv("NUM_FRAMES", "121")),  # ~5 s at 24 fps
        num_inference_steps=int(os.getenv("NUM_STEPS", "30")),
        generator=torch.Generator().manual_seed(int.from_bytes(os.urandom(2), "big")),
    )
    export_to_video(result.frames[0], out_path, fps=24)
    return out_path


# ------------------------------------------------------------------ fal

def _generate_fal(image_path: str, prompt: str, out_path: str) -> str:
    """Hosted generation via fal.ai. Set FAL_KEY, optionally FAL_MODEL.

    Good FAL_MODEL choices (check fal.ai for current ids/pricing):
      fal-ai/wan-i2v            — open-weights quality, cheap
      fal-ai/kling-video/v2/master/image-to-video — great human motion
      fal-ai/veo3/image-to-video — frontier, can include audio
    """
    import fal_client
    import urllib.request

    if not os.getenv("FAL_KEY"):
        raise RuntimeError("Set FAL_KEY to use the cloud backend.")

    image_url = fal_client.upload_file(image_path)
    handle = fal_client.submit(
        os.getenv("FAL_MODEL", "fal-ai/wan-i2v"),
        arguments={"image_url": image_url, "prompt": prompt, "duration": 5},
    )
    result = handle.get()
    video_url = result["video"]["url"]
    urllib.request.urlretrieve(video_url, out_path)
    return out_path
