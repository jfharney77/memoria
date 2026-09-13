# Improvement Spec — memoria
**Date:** 2026-09-11

Memoria: a locally-hosted "living photo album" — upload photos, generate ~5 s AI video
continuations (Live Photos style) on an 8 GB GPU. UI is "Reverie", implemented from a design
handoff whose `Reverie Prototype.dc.html` is canonical. Features: eras (ffmpeg chains),
occasion packs, a prompt compiler, multi-take batches with keep semantics. The real project
is in `memoria/`; the root also holds stale copies.

## 1. Delete the stale root copies

**Problem.** `CLAUDE.md` opens by telling every reader that `memoria.zip` and `SPEC (1).md`
at the root are stale duplicates to be ignored. Documentation that exists to route people
around junk is a sign the junk should go — and a filename with a space and a `(1)` in it is
a download artifact, not a project file.

**Do.**
- Delete `memoria.zip` and `SPEC (1).md` (they're recoverable from git history once committed).
- Either move the project up so `memoria/` contents sit at the repo root, or keep the nesting
  and say in one line why.
- Remove the corresponding paragraph from `CLAUDE.md`.

**Done when.** No file in the repo needs a "ignore this" note.

## 2. Make generation failures and VRAM limits first-class in the UI

**Problem.** Video generation tuned to an 8 GB GPU is the app's core operation and its most
fragile one: a model that won't fit, a CUDA OOM, or a ten-minute cold load all look the same
to someone who just clicked a button on a photo of their grandmother. Multi-take batches
multiply every one of those failure modes.

**Do.**
- Model each take as a job with explicit states (`queued`, `loading model`, `generating`,
  `encoding`, `done`, `failed`) and stream progress with an ETA based on observed per-take
  time.
- On OOM, catch it, free, and report a specific message with the remedy (fewer takes, shorter
  clip, smaller resolution) rather than a stack trace or a hang.
- Show a pre-flight VRAM check before a batch: "8 takes at these settings needs ~X GB, you
  have Y."

**Done when.** Every failure mode produces a sentence a non-technical user can act on.

## 3. Protect the source photos

**Problem.** The input is irreplaceable family photographs and the pipeline runs ffmpeg
chains over them for era effects. Any code path that writes in place, or any "clear data"
that doesn't distinguish originals from derivatives, loses something that cannot be
regenerated.

**Do.**
- Treat uploads as immutable: store originals in a content-addressed directory, never open
  them for writing, and derive every era/take into a separate outputs tree.
- Add a test asserting that after a full generation run the original file's hash is unchanged.
- Make deletion two-step: deleting a memory removes derivatives immediately and originals
  only after an explicit confirmation that says how many photos will be lost.

**Done when.** No code path can modify or silently delete an uploaded original.

## 4. Make the prompt compiler inspectable and testable

**Problem.** `backend/generation/prompts.py` compiles era, occasion pack, and user intent
into a generation prompt. That compiler decides output quality, and right now its output is
invisible — when a take comes back wrong, there's no way to tell whether the model or the
prompt was at fault.

**Do.**
- Show the compiled prompt (and negative prompt, seed, and settings) in the take's detail
  view, and store it with the take so a good result is reproducible.
- Add golden tests: for each era × occasion pack combination, the compiled prompt matches a
  checked-in snapshot, so changing a pack's wording shows up as a reviewable diff.
- Add a "regenerate with this exact prompt" and a "tweak prompt" affordance.

**Done when.** Any take can be reproduced from the information shown next to it.

## 5. Pin the Reverie design handoff as a verified reference

**Problem.** `CLAUDE.md` says to recreate the prototype's choices rather than improvise, and
the canonical file is a `.dc.html` inside a nested `design_handoff_reverie/design_handoff_reverie/`
directory next to an unopened `New app UX design.zip`. There is no check that the app still
matches, so drift is guaranteed and invisible.

**Do.**
- Flatten the doubled directory, unpack and delete the zip, and mark the handoff read-only in
  its README.
- Extract the design tokens (colors, type scale, spacing, radii) from the prototype into one
  CSS custom-property file the app consumes, so "matching the prototype" is mechanical for
  anything token-shaped.
- Add screenshot comparisons for the three or four main screens against the prototype, run
  manually at minimum, with the results dated.

**Done when.** Tokens have one source and the last visual comparison against Reverie has a date.
