"""The one-click backup: the album as one zip the browser saves.

It is `scripts/album_check.py backup` (the verified copy) made into a fresh staging folder,
then streamed out as a zip and the staging folder deleted. So there is one backup
implementation, and the zip holds exactly what that tool would have copied and checked.

Kept free of FastAPI so it can be tested on a hand-built album. Voice recordings are left
out on purpose: the app never serves a voice sample over HTTP, and a download is HTTP.
"""
import importlib.util
import os
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOL_PATH = ROOT / "scripts" / "album_check.py"
STAGING_PREFIX = "memoria-backup-"
STALE_SECONDS = 24 * 3600
CHUNK = 1 << 20

RESTORE = """To restore this backup of Reverie:
1. Stop Reverie.
2. In Reverie's folder, run `python scripts/album_check.py restore <this zip file>`. No need to
   unzip it. It checks the backup first. If there is already an album, add --replace: the old
   one is renamed and kept, never deleted.
3. Start Reverie.
Voice recordings are not in this download; use scripts/album_check.py backup for those.
"""


class BackupError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def load_tool():
    """scripts/album_check.py as a module, loaded on request (nothing added to startup)."""
    spec = importlib.util.spec_from_file_location("album_check", TOOL_PATH)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def staging_root() -> Path:
    return Path(tempfile.gettempdir())


def clear_stale(parent: Path, now: float | None = None) -> int:
    """Remove staging folders a download that never finished left behind (older than a day)."""
    now = now or time.time()
    removed = 0
    for d in parent.glob(STAGING_PREFIX + "*"):
        try:
            if d.is_dir() and now - d.stat().st_mtime > STALE_SECONDS:
                remove(d)
                removed += 1
        except OSError:
            pass
    return removed


def remove(stage: Path) -> None:
    """Delete a staging folder. Originals are copied read-only, so make them writable first."""
    def _writable(func, path, _exc):
        os.chmod(path, 0o700)
        func(path)
    if sys.version_info >= (3, 12):
        shutil.rmtree(stage, onexc=_writable)
    else:
        shutil.rmtree(stage, onerror=_writable)


def no_room(room: dict, tool) -> str:
    return (f"There isn't room to pack a backup: it needs about {tool.human(room['needed'])}, and "
            f"{tool.human(room['free'])} is free on this computer. Free some space, then try again.")


def space(data: Path, parent: Path | None = None, tool=None) -> dict:
    """Would a backup fit? {ok, needed, free, message}, looked up without copying anything."""
    tool = tool or load_tool()
    room = tool.backup_room(Path(data).resolve(), Path(parent or staging_root()) / STAGING_PREFIX, voices=False)
    return {**room, "message": "" if room["ok"] else no_room(room, tool)}


def stage(data: Path, parent: Path | None = None, tool=None) -> tuple[Path, dict]:
    """Make the verified copy in a new staging folder. Returns (folder, summary).
    Raises BackupError with a plain sentence when there is nothing good to hand out."""
    tool = tool or load_tool()
    parent = Path(parent or staging_root())
    data = Path(data).resolve()
    if parent.resolve().is_relative_to(data):
        raise BackupError(500, "The backup couldn't be made: the temporary folder is inside the "
                               "album. Set TMPDIR to a folder outside it.")
    clear_stale(parent)
    try:
        room = tool.backup_room(data, parent / STAGING_PREFIX, voices=False)
    except OSError:
        room = {"ok": True}  # the copy itself says what can't be read
    if not room["ok"]:
        raise BackupError(507, no_room(room, tool))
    folder = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=parent))
    try:
        _code, summary = tool.backup(data, folder, voices=False)
    except tool.NoRoom as exc:  # filled up since it was looked at
        remove(folder)
        raise BackupError(507, no_room({"needed": exc.needed, "free": exc.free}, tool)) from exc
    except tool.Unreadable as exc:
        remove(folder)
        raise BackupError(503, "The album couldn't be read, so nothing was saved. "
                               "Restart Reverie and try again.") from exc
    except OSError as exc:
        remove(folder)
        raise BackupError(500, "The backup couldn't be made, so nothing was saved. "
                               "Check there is free disk space, then try again.") from exc
    if summary.get("refused"):
        remove(folder)
        raise BackupError(409, "Some original photos are missing or damaged, so no backup was made "
                               "(it could hide the damage). Run scripts/album_check.py check to see "
                               "which, and restore them from an earlier backup.")
    if not summary.get("complete"):
        remove(folder)
        raise BackupError(500, f"{len(summary.get('failed') or [])} files couldn't be copied, so no "
                               "backup was handed out. Check there is free disk space, then try again.")
    (folder / "RESTORE.txt").write_text(RESTORE)
    return folder, summary


class _Pipe:
    """A write-only file the zip writes into; the generator drains it between writes."""

    def __init__(self):
        self.chunks: list[bytes] = []

    def write(self, b) -> int:
        self.chunks.append(bytes(b))
        return len(b)

    def flush(self):
        pass

    def drain(self):
        out, self.chunks = self.chunks, []
        return out


def entries(folder: Path) -> list[tuple[Path, str]]:
    """Every file in the staging folder with its name in the zip, manifest first."""
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    first = [p for p in files if p.name in ("RESTORE.txt", "BACKUP.json") and p.parent == folder]
    return [(p, p.relative_to(folder).as_posix()) for p in first + [p for p in files if p not in first]]


def stream_zip(folder: Path, cleanup: bool = True):
    """Yield the zip's bytes, one file at a time. Media is already compressed, so entries
    are stored. The zip is never written to disk; the staging folder goes when done."""
    pipe = _Pipe()
    try:
        with zipfile.ZipFile(pipe, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            for path, name in entries(folder):
                info = zipfile.ZipInfo.from_file(path, name)  # keeps read-only modes
                info.compress_type = zipfile.ZIP_STORED
                with open(path, "rb") as src, zf.open(info, "w", force_zip64=True) as dst:
                    for chunk in iter(lambda: src.read(CHUNK), b""):
                        dst.write(chunk)
                        yield from pipe.drain()
                yield from pipe.drain()
        yield from pipe.drain()
    finally:
        if cleanup:
            remove(folder)


def download_name(now: float | None = None) -> str:
    return time.strftime("memoria-backup-%Y%m%d-%H%M%S.zip", time.localtime(now or time.time()))
