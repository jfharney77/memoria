# One-click backup of photos, clips and database

Approved idea `memoria-1213-3` (2026-12-13).

## Critique

SPEC.md says "backup = copy the `data/` folder", and that is the only backup there is.
Copying the folder by hand while the server runs can catch `memoria.db` mid-write, and
nothing tells you whether the copy is complete. The originals are the one thing in this
app that can't be made again, so the backup should be one click and should check itself.

## Current state

- `data/originals/` (immutable uploads), `data/clips/` (every take), `data/photos/`
  (legacy uploads) and `data/memoria.db` live under `MEMORIA_DATA`.
- No endpoint, script or UI makes a copy.

## Spec

1. `backend/backup.py` has one function, `write_backup(data_dir, db_path, dest, skip=())`,
   that writes a zip archive and returns its manifest. It does not import FastAPI, so a
   script or a test can call it directly.
   - The database goes in as a consistent snapshot made with SQLite's backup API, never a
     raw copy of the live file (or of its `-wal`/`-journal` sidecars).
   - `originals/`, `clips/` and `photos/` go in with their paths unchanged, so unzipping
     the archive into an empty folder gives a working `MEMORIA_DATA`.
   - Media is already compressed, so files are stored, not deflated.
   - `skip` names clip files to leave out (takes still being made, which are partial).
   - The archive's own working folder (`backups/`) is never included.
   - `MANIFEST.json` records when the backup was made, how many photos, clips and files it
     holds, their total size, and the relative path and size of every file.
     `RESTORE.txt` says how to restore it in three lines.
   - Before returning, the archive is reopened and every entry's CRC is checked. A failed
     check deletes the archive and raises, so a bad backup is never handed out as good.
2. `GET /api/backup` builds the archive in `data/backups/`, sends it as a download named
   `memoria-backup-YYYYMMDD-HHMMSS.zip`, and deletes the server's copy once it is sent.
   Takes that are still being made are left out and counted in an `X-Memoria-Skipped`
   header.
3. `scripts/backup.py --out DIR` writes the same archive into `DIR` and prints its path
   and counts, for anyone who wants a scheduled backup (cron, Task Scheduler).
4. The album's tab row gets a `BACK UP THE SHOEBOX` tab next to `+ ADD A PHOTO`, styled
   as that tab. Clicking it starts the download and shows a toast.
   The handoff does not design a backup screen, so this adds no new screen, only a link
   in the existing row, in the existing style.
5. README and CLAUDE.md say how to back up and restore.

## Acceptance

- An archive made from a data dir with a photo, a kept clip and a database opens as a zip;
  its `memoria.db` opens in SQLite and holds the same rows; every original's bytes match.
- A clip passed in `skip` is not in the archive.
- A corrupted archive fails the self-check and is not left on disk.
- `GET /api/backup` returns a zip attachment and leaves nothing in `data/backups/`.
- `tests/test_tokens.py` still passes (the new tab uses tokens only).
- The full suite passes.
