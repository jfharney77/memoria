# Get back to the other takes after keeping one

Approved idea `memoria-1227-1` (2026-12-27).

## Critique

Keep take 2 and takes 1 and 3 vanish from the page, though their files stay. Changing your mind
means making new ones. Takes from earlier batches can't be reached at all.

## Current state (main at f03521b)

- `openPrint()` reopens the takes drawer only when nothing is kept, and only for the last batch.
- `POST /api/clips/{id}/keep` already swaps which take is kept.

## Spec

1. `GET /api/photos/{id}/takes` returns every finished take of a photo, the kept one first, then
   newest first. `GET /api/photos` gains `takes`, how many there are.
2. The Direct screen's small links gain `SEE THE OTHER TAKES` (something is kept and there are
   others) or `SEE EVERY TAKE` (nothing is kept). It opens the takes drawer with all of them.
3. In the drawer the kept take says `the one on the print` and can't be discarded there; that
   stays with DISCARD THE LIVE IMAGINING. Choosing another and pressing Keep swaps them.
4. More than three takes wrap into rows of three inside a scrolling area.

## Acceptance

- Keep one of three, reopen the print, open the others, keep another: the print plays the new one.
- Takes of earlier batches are there. Unfinished and failed takes are not.
