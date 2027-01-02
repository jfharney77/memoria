# Bring back a removed photo from the page

Approved idea `memoria-1224-1` (2026-12-24). Follows the proposal in
`design_proposals/2026-12-04/set-aside.html`, which was drawn but never built.

## Critique

A removed photo is "kept safe on this computer", but the page has no way to see it or bring
it back. Only someone who can call the API can.

## Current state (main at f03521b)

- `GET /api/originals/pending` returns `id` and `caption` only.
- `POST /api/photos/{id}/restore` and `POST /api/originals/purge` work. No screen uses the first.

## Spec

1. Each entry of `GET /api/originals/pending` also has `thumb`, `date`, `tender`, `removed_at`
   and `live` (a kept clip is waiting with it).
2. The door (the proposal's option A): one quiet line under the last row of prints, shown only
   when something is set aside: `3 photos set aside · their originals are kept safe`.
3. It opens a Set aside screen. Photos lie square on the paler paper, each with the day it was
   set aside, `Bring back`, and `Delete for good…`.
4. Bring back asks nothing, because nothing is lost. The toast says whether the print came back
   live or as a still.
5. Delete for good is a quiet modal with the safe button in amber. For one photo the button
   names it. With two or more photos there is also `Delete all N for good…`, which wakes only
   when the number is typed (the proposal's option B). The ids sent are the ones on the screen.
6. If files could not be removed from the disk, the toast says so.
7. When the last one leaves, the screen says nothing is set aside.

Difference from the proposal: removing a print still asks about its original straight away.
The proposal suggested dropping that question, which would change a built flow.

## Acceptance

- Remove, open Set aside, bring back: the print is in the album again, in its old album tab.
- Delete for good removes that photo only. Delete all needs the exact number typed.
- The door is absent when nothing is set aside.
- Everything works from the keyboard, and every control has a name.
