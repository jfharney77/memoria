# One-click backup of photos, clips and database

Approved idea `memoria-1213-3` (2026-12-13). Rebuilt on today's main; it replaces PR #1,
which was built on an older main and now conflicts with it.

## Critique

Main now has a careful backup, `scripts/album_check.py backup <dir>`: a SQLite backup-API
snapshot, every file copied to a temp name, verified and renamed, then the copy checked.
But it is a command-line tool. Someone using Reverie in the browser has no way to make a
backup, and the originals are the one thing in this app that can't be made again.

## Current state

- `album_check.backup(data, dest, voices=...)` makes a verified copy into a folder outside
  the data dir and refuses when originals are missing or damaged.
- `GET /api/health/album` already loads album_check on request.
- Voice samples are never served over HTTP (CLAUDE.md, the voices routes).
- The album tab row: occasion tabs, `+ ADD A PHOTO`, a rule, `SORT BY DATE TAKEN`.

## Spec

1. `backend/backup_download.py` (no FastAPI) has one backup path: it runs
   `album_check.backup` into a new staging folder in the system temp dir (refused if that
   is inside the data dir), with `voices=False`, then streams that folder out as a zip.
   There is no second implementation of copying or verifying.
   - Missing or damaged originals: 409 with a plain sentence, nothing handed out.
   - Any file that failed to copy: 500 with a plain sentence, nothing handed out.
   - Entries are stored, not deflated (media is already compressed), with their file modes,
     so originals stay read-only after `unzip`. `BACKUP.json` and a `RESTORE.txt` come first.
   - The zip is streamed, never written to disk, so the extra disk needed is one copy.
   - The staging folder is deleted when the stream ends; any left by a download that never
     finished is deleted by the next backup once it is a day old.
2. `GET /api/backup` returns the stream as `memoria-backup-YYYYMMDD-HHMMSS.zip`, with
   `X-Memoria-Photos` and `X-Memoria-Problems` (album_check's count for the album).
   Voice recordings and their rows are left out, because voices never leave over HTTP;
   the tool's own `backup` still includes them.
   It is a GET, so the same-origin check for writes doesn't cover it: a request whose
   `Sec-Fetch-Site` is `cross-site` or `same-site` gets 403, so another site's page can't
   make Reverie do the work.
3. `GET /api/health/album` loads album_check through the same helper.
4. The tab row gets `BACK UP THE SHOEBOX` as its last button, styled as the tabs. Clicking
   it runs the quick album check; if originals are missing it says so in a toast, otherwise
   it starts the download with a plain link (so the browser streams it to disk) and a toast.
   The handoff designs no backup screen, so this adds no screen, only a button in the
   existing row in the existing style.
5. README and CLAUDE.md say how to back up from the page and how to restore.

## Acceptance

- On a hand-built album: the zip's CRCs check; every original and clip matches byte for
  byte; `memoria.db` opens with the photos and no voices; no `voices/` entries; originals
  are stored read-only; once unzipped with modes, album_check calls it clean; the staging
  folder is gone afterwards.
- A damaged original gives the 409 sentence and leaves no staging folder.
- `GET /api/backup` with `Sec-Fetch-Site: cross-site` is 403; `same-origin` and `none` work.
- The browser tests' tab-row text and keyboard order include the new button.
- The full suite passes on GitHub.
