# Check there is room before a backup starts

Approved idea `memoria-1229-2` (2026-12-29).

## Critique

A backup that runs out of room fails after minutes of copying. The page then says "your browser
saves the backup when it's ready", and the browser shows a failed download.

## Current state (main at f03521b)

- `album_check.py backup` copies until the disk is full, then reports each file that failed.
- `backup_download.stage()` makes the same copy in the temporary folder, and says "check there is
  free disk space" only afterwards.

## Spec

1. Before a byte is written, add up the files that still have to be copied (an update to an
   earlier backup counts only what changed) and the database, plus a margin of 5% and at least
   50 MB. Compare that with the free space where the backup goes.
2. Too little: nothing is written, and the message says how much is needed and how much is free.
   `--force` doesn't skip this: it is for damaged originals.
3. The page asks first (`GET /api/backup/space`) and says it in a toast instead of starting a
   download that fails. `GET /api/backup` checks again for itself.
4. Free space that can't be read never stops a backup.

## Acceptance

- Little room: the destination is left exactly as it was, and both messages name both sizes.
- An earlier backup with nothing new to copy still runs on a nearly full disk.
- Enough room: nothing changes.
