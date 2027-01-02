# See the space unkept takes use, and clear them

Approved idea `memoria-1225-2` (2026-12-25).

## Critique

Every batch can leave up to three takes, and only one is kept. The rest stay on disk for good
with nothing on the page that says so. The only way to remove them is one DISCARD at a time,
print by print.

## Current state (main at f03521b)

- `DELETE /api/clips/{id}` removes one take. `album_check` reports total clip bytes, not unkept.

## Spec

1. `GET /api/takes/unkept` lists finished takes that are not kept, in two groups with `count`,
   `bytes` and `clip_ids`: `left_over` (their print has a kept clip) and `undecided` (no clip
   has been chosen for that print yet). Bytes count everything the take left on disk. Takes of
   a batch that is still being made, and takes being changed right now, are not listed.
2. `POST /api/takes/clear {clip_ids, confirm_count}` deletes those takes. It is all or nothing:
   a wrong count, an unknown id, or a take that has been kept or is being worked on since is
   refused, and nothing is deleted. Rows go first, files after the commit.
3. A quiet line under the album says `6 takes you didn't keep · 31 MB`, only when there are any.
4. It opens a quiet modal: clear the left-over ones, or all of them, with the number and size on
   each button, and a plain line about prints that have no choice made yet. The safe button is
   the amber one.
5. Kept clips, photos and originals are never touched by this route.

## Acceptance

- Clearing left-overs removes only takes whose print has a kept clip; the kept file is unchanged.
- A take kept between listing and clearing stops the whole request.
- Sizes match the files on disk.
