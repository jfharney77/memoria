"""Auto-prompting: a local vision model looks at the photo and proposes the
scene direction ("what happens next"). Uses Ollama (SPEC §2.6 optional LLM hook).

OLLAMA_BASE_URL points at the Ollama server (on WSL this is the Windows host IP,
see backend/.env). OLLAMA_VISION_MODEL picks the model (default qwen2.5vl:3b).
The request sets keep_alive=0 so the model leaves the GPU as soon as it answers —
it shares the card with video generation.
"""
import base64
import io
import json
import os
import urllib.request

SYSTEM = (
    "You write directions for a 5-second video that continues the exact moment in a "
    "family photo, like a living photo. Describe plausible, mundane, gentle motion the "
    "people and surroundings would make in the next few seconds — not a new event. "
    "Camera stays still. One sentence, present tense, under 30 words. "
    "Reply with the sentence only: no preamble, no quotes."
)


def _image_b64(image_path: str, max_side: int = 1024) -> str:
    from PIL import Image
    from PIL import ImageOps
    img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()


def suggest_scene(image_path: str, occasion: str | None = None, era: str | None = None) -> str:
    base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    model = os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:3b")
    hints = []
    if occasion:
        hints.append(f"The occasion is: {occasion}.")
    if era:
        hints.append(f"The photo is from the era of: {era}.")
    prompt = " ".join(hints + ["What happens in the next five seconds?"])
    body = json.dumps({
        "model": model,
        "system": SYSTEM,
        "prompt": prompt,
        "images": [_image_b64(image_path)],
        "stream": False,
        "keep_alive": 0,
        "options": {"temperature": 0.7, "num_predict": 80},
    }).encode()
    req = urllib.request.Request(f"{base}/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        text = json.load(r).get("response", "")
    lines = [l.strip() for l in (text or "").strip().strip('"').splitlines() if l.strip()]
    return lines[0] if lines else ""
