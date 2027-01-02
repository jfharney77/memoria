# Change a clip's era look without making it again

Approved idea `memoria-1223-1` (2026-12-23).

## Critique

The era's look is an ffmpeg filter laid over a finished take, but it is baked into the only
file there is. Trying Faded 80s in place of Kodachrome means a new take: minutes of the graphics
card or a paid cloud call, and a different result.

## Current state (main at f03521b)

- `run_job()` calls `style.apply_era()` on the finished file in place. The plain picture is lost.

## Spec

1. When a look is added, the take also keeps its plain picture as `data/clips/<id>.plain.mp4`.
   It belongs to the take: removed with it, backed up with it, known to `album_check`. A failure
   to store it (a full disk) never fails the take.
2. `POST /api/clips/{id}/era {era}` lays another look over the plain picture, or none with
   `null`. Sound already on the clip is carried over untouched. The new file replaces the old one
   only once it is complete, and its address changes so the browser shows it.
3. A take made without a look (or whose look could not be added) is its own plain picture, so it
   can be given one. A take made with a look before this change has no plain picture: the request
   is refused with a sentence that says why.
4. The recipe shows the look the clip has now, and the one it was made with when they differ.
   The stored prompt is not rewritten. Regenerating uses the look the clip has now.
5. A take can't have its look changed while sound is being added to it, or the reverse.
6. The Direct screen offers `CHANGE THE LOOK` for a kept clip: the four eras and "No look".

Cost: about twice the disk space per take with a look. `GET /api/takes/unkept` counts it.

## Acceptance

- Look A then look B equals look B on the plain picture, not B on top of A.
- "No look" gives back the plain picture. Sound survives every change.
- A failed encode leaves the clip as it was.
