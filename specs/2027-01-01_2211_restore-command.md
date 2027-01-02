# Restore a backup with one command

Approved idea `memoria-1228-2` (2026-12-28).

## Critique

Backups are one command, restoring is a page of steps by hand, done on the worst day.

## Current state (main at f03521b)

- `RESTORE.txt` and the README say: unzip, check, chmod, copy the folder back as `data/`.

## Spec

`python scripts/album_check.py restore <backup folder or .zip> [--data DIR] [--replace] [--force]`

1. The backup is checked first, every original hashed. An unfinished or damaged one is refused;
   `--force` restores what is there and says what is wrong with it.
2. It goes to the album's data folder (`--data`, `MEMORIA_DATA`, else `data/`). If there is an
   album or anything else there already, it refuses, unless `--replace` is given: then that folder
   is renamed to `<name>.before-restore-<date>` beside it. Nothing is ever deleted or overwritten.
3. The copy is made in a new folder beside the target, file by file with the same verification
   as a backup, checked as a whole, and only then renamed into place. Stopped halfway, the album
   that was there is still there.
4. Originals come back read-only, which some unzip tools lose. `BACKUP.json` and `RESTORE.txt`
   aren't copied. Files the backup was only keeping from before (not in the album any more) are
   left out.
5. A zip is unpacked by the command itself. An entry with an absolute path, `..`, or a link is
   refused. Room is checked first (`2027-01-01_2210_backup-space-check.md`).
6. The result says how many photos and takes came back, and that voice recordings weren't in the
   backup when they weren't.
7. Stop Reverie first: the command says so, and refuses when it can see the database in use.

## Acceptance

- Back up, lose the data folder, restore from the folder and from the page's zip: same rows, same
  bytes, originals read-only, check is clean.
- A flipped byte in the backup is refused before anything is written.
- `--replace` keeps the old album whole beside the new one. A failure midway leaves it in place.
