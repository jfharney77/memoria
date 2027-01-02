"""Turn generation failures into sentences a non-technical person can act on.

friendly(exc, settings) returns one or two plain sentences: what happened and
what to try. The raw exception text is kept separately (clips.error_detail) for
whoever is debugging; it never reaches the UI as the main message.
"""
import errno
import socket
import urllib.error

from backend.generation.video import CloudTooSlow, OutOfVRAM

INTERRUPTED = ("The computer stopped Reverie while this take was being made. "
               "Choose Imagine again to make it from the start.")

GENERIC = ("Something went wrong making this take. Try Imagine again; if it keeps "
           "failing, restart Reverie.")


# httpx / fal-client network failures, matched by class name so neither is imported here
_NETWORK_ERRORS = {"transporterror", "timeoutexception", "falclienttimeouterror"}


def _chain(exc: BaseException):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def _oom_remedy(settings: dict) -> str:
    tips = []
    if settings.get("seconds", 5) > 3:
        tips.append("a 3-second clip")
    if settings.get("size", "standard") != "small":
        tips.append("the small size")
    tips.append("closing other apps that use the graphics card")
    if len(tips) == 1:
        return f"Try {tips[0]}, or choose Restore to make it in the cloud."
    return "Try " + ", ".join(tips[:-1]) + f", or {tips[-1]}. Restore makes it in the cloud instead."


def friendly(exc: BaseException, settings: dict | None = None) -> str:
    settings = settings or {}
    backend = settings.get("backend", "local")
    for e in _chain(exc):
        text = str(e).lower()
        names = {c.__name__.lower() for c in type(e).__mro__}
        if isinstance(e, OutOfVRAM) or "out of memory" in text:
            return ("Your graphics card ran out of memory making this take. "
                    + _oom_remedy(settings))
        if isinstance(e, CloudTooSlow):
            return ("fal.ai took too long over this take, so Reverie stopped waiting and went on to "
                    "the next one. fal.ai may still charge for it. Try again later, or choose Sketch.")
        if isinstance(e, OSError) and e.errno == errno.ENOSPC:
            return ("The disk is full, so the take couldn't be saved. "
                    "Free up some space, then try again.")
        if "content checker" in text or "content_policy" in text or "flagged" in text:
            return ("fal.ai's content checker turned this one down, so nothing was made. "
                    "It looks at the wording and the photo. Describe the moment differently, "
                    "or choose Sketch to make it on this computer.")
        if backend == "fal" and "'loc': ['body'" in str(e):
            return ("fal.ai didn't accept the request Reverie sent for this photo, so nothing was made. "
                    "That is a fault in Reverie's settings for this cloud model, not in your photo. "
                    "Choose Sketch for now.")
        if "application" in text and "not found" in text:
            return ("The cloud model Restore is set to use is no longer offered by fal.ai. "
                    "Set FAL_MODEL in backend/.env to a current image-to-video model from fal.ai "
                    "and restart Reverie, or choose Sketch.")
        if "fal_key" in text:
            return ("Restore needs a fal.ai account key and none is set up. "
                    "Add FAL_KEY to backend/.env and restart Reverie, or choose Sketch.")
        if isinstance(e, urllib.error.HTTPError) or "status code" in text or "http" in type(e).__name__.lower():
            code = getattr(e, "code", None) or getattr(getattr(e, "response", None), "status_code", None)
            if code in (401, 403):
                return ("fal.ai turned down the account key. Check FAL_KEY in backend/.env, "
                        "or choose Sketch to make it on this computer.")
            if code == 402 or "balance" in text or "credit" in text:
                return ("The fal.ai account is out of credit. Top it up at fal.ai, "
                        "or choose Sketch to make it on this computer.")
        if "unidentifiedimageerror" in names or "decompressionbomb" in "".join(names) \
                or "cannot identify image" in text:
            return ("Reverie couldn't read this photo file. Remove the print and add the "
                    "photo again, saved as a JPG or PNG.")
        if isinstance(e, (urllib.error.URLError, ConnectionError, TimeoutError, socket.gaierror)) \
                or names & _NETWORK_ERRORS:
            where = "fal.ai" if backend == "fal" else "the model download server"
            return (f"Reverie couldn't reach {where}. Check the internet connection, "
                    "then try again.")
        if "no cuda" in text or "cuda is not available" in text or "no nvidia" in text:
            return ("Sketch needs an NVIDIA graphics card and none is available right now. "
                    "Restart the computer if it has one, or choose Restore to make it in the cloud.")
        if ("huggingface" in text or "hf_hub" in text) and ("error parsing" in text or "corrupt" in text):
            return ("The video model's downloaded files look damaged. Remove the LTX-Video folder "
                    "from the Hugging Face cache so it downloads fresh, then try again.")
        if isinstance(e, (ModuleNotFoundError, ImportError)) or "no module named" in text \
                or ("is required" in text and "install" in text):
            if backend == "fal":
                return ("Restore isn't installed on this computer. Install fal-client "
                        "(pip install fal-client), or choose Sketch.")
            return ("The video model isn't installed on this computer. Install the packages in "
                    "backend/requirements.txt, or choose Restore to make it in the cloud.")
        if isinstance(e, FileNotFoundError) and "photo" in text:
            return ("The photo file for this print is missing, so there's nothing to animate. "
                    "Add the photo to the shoebox again.")
        if "repository not found" in text or "huggingface" in text or "hf_hub" in text:
            return ("The video model couldn't be downloaded. Check the internet connection and "
                    "that there's about 10 GB of free disk space, then try again.")
    return GENERIC
