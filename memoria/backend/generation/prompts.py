"""Prompt compiler for the Direct-this-Memory flow.

Merges per-person directions, the scene direction, the occasion pack's motion
template, and the era's look into one video prompt. The generic motion suffix
is appended by video.build_prompt(); recipe() returns every piece together so a
take stores (and shows) exactly what the model received.

Golden snapshots of every era x occasion pack live in tests/snapshots/prompts.json.
Changing any wording here fails tests/test_prompts.py until the snapshot is
regenerated (UPDATE_SNAPSHOTS=1), which makes the change a reviewable diff.
"""

# Occasion packs: motion template (goes into the video prompt) and ambience
# notes (Phase 3 — reserved for MMAudio prompting).
OCCASIONS = {
    "Christmas morning": {
        "motion": "gentle unwrapping motion, twinkling tree lights",
        "ambience": "fire crackle, paper rustle, distant carols",
    },
    "Birthday": {
        "motion": "candles flicker and are blown out",
        "ambience": "singing murmur, party chatter, camera clicks",
    },
    "Ballgame": {
        "motion": "the crowd rises and cheers",
        "ambience": "crowd wash, vendor calls, distant PA",
    },
    "Beach vacation": {
        "motion": "waves lap the shore, umbrellas flutter",
        "ambience": "surf, gulls, wind, a faint radio",
    },
    "Holiday dinner": {
        "motion": "steam rises off dishes, plates are passed",
        "ambience": "cutlery, kitchen sounds, conversation",
    },
    "First day of school": {
        "motion": "a wave from the sidewalk, the bus idling behind",
        "ambience": "birds, idling bus, chatter",
    },
}

# Era looks: a phrase for the video prompt; the ffmpeg chain lives in style.py.
ERAS = {
    "Kodachrome 60s–70s": "warm Kodachrome slide film look, deep grain",
    "Faded 80s print": "faded 1980s print, washed color, soft focus",
    "90s camcorder": "1990s camcorder footage, tape softness",
    "Disposable 2000s": "2000s disposable camera, hard flash, cool cast",
}


def compile(scene: str = "", directions: list | None = None,
            occasion: str | None = None, era: str | None = None) -> str:
    parts = []
    for d in directions or []:
        name, action, line = d.get("name", ""), d.get("action", ""), d.get("line", "")
        if action:
            parts.append(f"{name} {action}" if name else action)
        if line:
            parts.append(f'{name or "someone"} says "{line}"')
    if scene:
        parts.append(scene)
    if occasion in OCCASIONS:
        parts.append(OCCASIONS[occasion]["motion"])
    if era in ERAS:
        parts.append(ERAS[era])
    return ". ".join(p.strip().rstrip(".") for p in parts if p.strip())


def recipe(scene: str = "", directions: list | None = None,
           occasion: str | None = None, era: str | None = None, fallback: str = "") -> dict:
    """The full text side of a take: compiled prompt, what the model gets, negative prompt."""
    from backend.generation.video import DEFAULT_NEGATIVE_PROMPT, build_prompt

    compiled = compile(scene, directions, occasion, era) or fallback
    # The model gets the era's look last, after the stay-put sentences (see video.STAY_PUT).
    body = compile(scene, directions, occasion) or fallback
    return {
        "compiled_prompt": compiled,
        "prompt": build_prompt(body, ERAS.get(era, "")),
        "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
    }
