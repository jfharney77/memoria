# Put many photos in an album at once

Approved idea `memoria-1231-1` (2026-12-31).

## Critique

Sorting a scanned box means opening every print and choosing its album.

## Current state (main at f03521b)

- `PUT /api/photos/{id}/album` moves one photo, from its Direct screen.

## Spec

1. CHOOSE SEVERAL in the album's header row turns on choosing: a tap marks a print instead of opening it,
   and the marks are announced as pressed buttons.
2. A bar at the bottom says how many are chosen and offers ALL SHOWN, PUT IN AN ALBUM and DONE.
   PUT IN AN ALBUM opens the same dialog as on one print (an album, a new one, or loose).
3. `PUT /api/photos/album {photo_ids, album_id}` moves them all or none. A photo that is gone
   stops it, with a sentence.
4. What is chosen survives switching tabs and searching. Escape leaves choosing.
5. Only albums: nothing here removes or deletes photos.

## Acceptance

- Three photos from two albums go to a new one in one step; the tab counts agree after a reload.
- One bad id in the list: nobody moves.
- The whole thing works from the keyboard.
