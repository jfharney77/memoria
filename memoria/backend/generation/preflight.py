"""Pre-flight check before a batch: will these takes fit on this GPU?

Takes run one at a time (one GPU, one job), so the memory a batch needs is the
memory of a single take; more takes multiply the time, not the memory.

The estimate is a heuristic for LTX-Video with CPU offload + VAE tiling:
a fixed base for the largest component on the GPU plus a term that grows with
the number of latent tokens. Once a take with the same settings has run, the
observed peak (clips.peak_vram_gb) replaces the heuristic.
"""
import os

# Uncalibrated starting points; tune with these env vars or let observed peaks take over.
BASE_GB = float(os.getenv("VRAM_BASE_GB", "4.5"))
GB_PER_TOKEN = float(os.getenv("VRAM_GB_PER_TOKEN", "0.0004"))
CUDA_CONTEXT_GB = 0.5  # max_memory_allocated() doesn't count the CUDA context


def latent_tokens(settings: dict) -> int:
    frames = (settings["num_frames"] - 1) // 8 + 1
    return frames * (settings["height"] // 32) * (settings["width"] // 32)


def estimate_gb(settings: dict, observed_peak_gb: float | None = None) -> float:
    if observed_peak_gb:
        return round(observed_peak_gb + CUDA_CONTEXT_GB, 1)
    return round(BASE_GB + latent_tokens(settings) * GB_PER_TOKEN, 1)


def gpu_memory_gb() -> tuple[float, float] | None:
    """(available_gb, total_gb) for this process, or None when there's no CUDA GPU.

    Available counts memory this process already holds (a loaded model) as usable.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        free, total = torch.cuda.mem_get_info()
        free += torch.cuda.memory_reserved()
        return round(free / 2**30, 1), round(total / 2**30, 1)
    except Exception:
        return None


def _minutes(seconds: float) -> str:
    m = max(1, round(seconds / 60))
    return "about a minute" if m == 1 else f"about {m} minutes"


def _takes(n: int) -> str:
    return "1 take" if n == 1 else f"{n} takes"


def _expect(total_time: str, basis: str | None, load_seconds: float) -> str:
    """The sentence about time, saying how far it can be trusted."""
    text = f"Expect {total_time} in all"
    if load_seconds:
        text += ", including loading the model, which happens only once"
    if basis == "scaled":
        text += (". That is worked out from" if load_seconds else ", going by") + " takes made at other settings"
    text += "."
    if basis == "guess":
        text += " That is a guess until the first take is done."
    return text


def check(settings: dict, takes: int, per_take_seconds: float,
          observed_peak_gb: float | None = None, gpu: tuple[float, float] | None = ...,
          *, total_seconds: float | None = None, basis: str | None = None,
          load_seconds: float = 0.0) -> dict:
    """Plain-language verdict for a batch. gpu=... means probe the real GPU.

    total_seconds is the whole batch when the caller has worked it out (it may include the
    model load, load_seconds); basis says what the time is drawn from: "observed", "scaled"
    or "guess" (see app._take_estimate). Left out, the time is stated plainly."""
    total_time = _minutes(per_take_seconds * takes if total_seconds is None else total_seconds)
    expect = _expect(total_time, basis, load_seconds)
    if settings["backend"] == "fal":
        if not os.getenv("FAL_KEY"):
            return {"ok": False, "need_gb": None, "have_gb": None,
                    "message": "Restore needs a fal.ai account key and none is set up. "
                               "Add FAL_KEY to backend/.env and restart Reverie, or choose Sketch."}
        return {"ok": True, "need_gb": None, "have_gb": None,
                "message": f"{_takes(takes)} in the cloud, {total_time} in all"
                           + (" (a guess until the first one is done). " if basis == "guess" else ". ")
                           + "No graphics memory is needed on this computer."}

    need = estimate_gb(settings, observed_peak_gb)
    if gpu is ...:
        gpu = gpu_memory_gb()
    if gpu is None:
        return {"ok": False, "need_gb": need, "have_gb": None,
                "message": "Sketch needs an NVIDIA graphics card and none was found. "
                           "Choose Restore to make it in the cloud instead."}
    have, total = gpu
    if takes == 1:
        head = f"1 take at these settings needs about {need} GB of graphics memory"
    else:
        head = (f"{takes} takes at these settings need about {need} GB of graphics memory "
                "each (they're made one at a time)")
    head += f"; you have {have} GB free of {total} GB."
    if need > total and observed_peak_gb:
        # A finished take at these settings peaked above the card's own memory: the driver
        # lent it system memory (Windows and WSL do this). It worked, so don't call it impossible.
        return {"ok": True, "need_gb": need, "have_gb": have,
                "message": head + " That is more than the card has, but it has worked on this "
                                  "computer before by borrowing system memory, which is slower. "
                                  + expect}
    if need > total:
        return {"ok": False, "need_gb": need, "have_gb": have,
                "message": head + " That's more than this card has. Pick a 3-second clip "
                                  "or the small size, or choose Restore."}
    if need > have:
        return {"ok": False, "need_gb": need, "have_gb": have,
                "message": head + " It will probably run out. Close other apps that use the "
                                  "graphics card, or pick a 3-second clip or the small size."}
    return {"ok": True, "need_gb": need, "have_gb": have,
            "message": head + " " + expect}
