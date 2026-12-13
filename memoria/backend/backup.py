"""One-click backup: the whole shoebox as one zip that unzips into a working data dir.

Kept free of FastAPI so a script or a test can call write_backup() directly.
The database is copied with SQLite's backup API, because copying the live file can catch
it mid-write; everything else is copied as is, because originals and clips never change
once written.
"""
import json
import sqlite3
import tempfile
import time
import zipfile
from pathlib import Path

MEDIA_DIRS = ("originals", "clips", "photos")
DB_NAME = "memoria.db"

RESTORE_TXT = """\
To restore this backup:
1. Stop the Memoria server.
2. Unzip this archive into an empty folder (or the old data folder, emptied first).
3. Start the server with MEMORIA_DATA pointing at that folder.
"""


class BackupError(RuntimeError):
    pass


def _snapshot_db(db_path: Path, out: Path) -> dict:
    src = sqlite3.connect(db_path)
    dst = sqlite3.connect(out)
    try:
        src.backup(dst)
        counts = {}
        for table in ("photos", "clips"):
            try:
                counts[table] = dst.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            except sqlite3.Error:
                counts[table] = 0
        return counts
    finally:
        dst.close()
        src.close()


def write_backup(data_dir: Path, db_path: Path, dest: Path, skip=()) -> dict:
    """Write a zip of the database snapshot and every media file to `dest`.

    `skip` holds clip file names to leave out (takes still being made). Returns the
    manifest that is also stored in the archive as MANIFEST.json. The archive is checked
    before this returns; if the check fails it is deleted and BackupError is raised.
    """
    data_dir, db_path, dest = Path(data_dir), Path(db_path), Path(dest)
    skip = set(skip)
    dest.parent.mkdir(parents=True, exist_ok=True)
    files, skipped = [], []
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        snap = Path(tmp) / DB_NAME
        counts = _snapshot_db(db_path, snap) if db_path.exists() else {"photos": 0, "clips": 0}
        try:
            with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
                if snap.exists():
                    zf.write(snap, DB_NAME)
                    files.append({"path": DB_NAME, "bytes": snap.stat().st_size})
                for sub in MEDIA_DIRS:
                    root = data_dir / sub
                    if not root.is_dir():
                        continue
                    for f in sorted(p for p in root.rglob("*") if p.is_file()):
                        rel = f.relative_to(data_dir).as_posix()
                        if sub == "clips" and f.name in skip:
                            skipped.append(rel)
                            continue
                        zf.write(f, rel)
                        files.append({"path": rel, "bytes": f.stat().st_size})
                manifest = {
                    "made_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "photos": counts.get("photos", 0),
                    "clips": counts.get("clips", 0),
                    "files": len(files),
                    "total_bytes": sum(f["bytes"] for f in files),
                    "skipped": skipped,
                    "contents": files,
                }
                zf.writestr("MANIFEST.json", json.dumps(manifest, indent=2))
                zf.writestr("RESTORE.txt", RESTORE_TXT)
            verify_backup(dest)
        except Exception:
            dest.unlink(missing_ok=True)
            raise
    return manifest


def verify_backup(path: Path) -> None:
    """Reread every entry and check its CRC; a backup nobody checked isn't one."""
    try:
        with zipfile.ZipFile(path) as zf:
            bad = zf.testzip()
            names = set(zf.namelist())
    except zipfile.BadZipFile as exc:
        raise BackupError(f"the backup archive is unreadable: {exc}") from exc
    if bad is not None:
        raise BackupError(f"the backup archive is damaged at {bad}")
    if "MANIFEST.json" not in names:
        raise BackupError("the backup archive has no manifest")


def backup_name(now: float | None = None) -> str:
    return time.strftime("memoria-backup-%Y%m%d-%H%M%S.zip", time.localtime(now))
