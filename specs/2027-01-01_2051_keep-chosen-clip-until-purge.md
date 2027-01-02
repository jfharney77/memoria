# Keep a removed photo's chosen clip until the photo is deleted for good

Approved idea `memoria-1228-1` (2026-12-28).

## Critique

Removing a print is meant to be reversible: the original waits until a confirmed purge. But
the kept clip is deleted at the first step, so a photo brought back is a still again. A take
can cost minutes of the graphics card or a paid cloud call, and it can't be remade exactly
in the cloud.

## Current state (main at f03521b)

- `DELETE /api/photos/{id}` deletes every clip row and file, then sets the photo aside.
- `POST /api/originals/purge` deletes photo rows, then files. It never looks at clips.
- `album_check` reports a kept clip on a set-aside photo as a problem.

## Spec

1. Removing a photo deletes its takes except a finished, kept one. That clip's row and file
   stay; the day-old download copies made from it do not. The response gains `clip_kept` (true or false); `derivatives_removed` counts only
   what was removed.
2. Restoring the photo brings the print back live, with the same clip.
3. A purge deletes the clip rows of the photos it deletes in the same transaction, and their
   files after the commit, like the originals. A clip file that can't be deleted is counted
   in `files_left_behind`. A refused purge touches no clip.
4. `album_check` lists such a clip as a note (`set_aside_clip`), not a problem. An unkept take
   on a set-aside photo, and any clip whose photo row is gone, are still problems.
5. The remove dialog says the kept imagining stays with the photo until it is deleted for
   good, and the delete dialog says it goes too. With nothing kept, the wording is as before.

## Acceptance

- Remove then restore: same clip id, file bytes unchanged, print is live, other takes gone.
- Remove then purge: clip row, clip file and its saved copies are gone; nothing else is.
- Purging one photo leaves another set-aside photo's clip alone.
- An album with a set-aside photo and its kept clip passes `album_check`.
