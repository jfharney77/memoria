#!/usr/bin/env python3
"""Check a Memoria album for damage, make verified backups of it, and restore one.

    python scripts/album_check.py check [--json] [--quick]
    python scripts/album_check.py backup <destination> [--prune] [--force] [--no-voices] [--json]
    python scripts/album_check.py restore <backup folder or .zip> [--replace] [--force] [--json]

The data dir comes from --data, else MEMORIA_DATA, else data/ next to the app.

`check` only reads. It opens the database read-only and never writes, creates or chmods
anything under the data dir. Exit code 0 means clean, 1 means something needs attention,
2 means bad usage or a data dir that can't be read.

`backup` copies the data dir to another folder: a consistent snapshot of the database
(sqlite3 backup API), then every file, each copied to a temp name, verified and renamed.
It writes only inside the destination.

`restore` checks a backup (a folder, or the zip the page saves), copies it into a new folder
beside the data dir, checks that, and only then puts it in place. An album that is already
there is refused, or with --replace renamed and kept. It never deletes or overwrites one.

Standard library only. Pillow is used when present to see whether a photo that has no
hash yet (a legacy upload) still opens.
"""
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import stat
import sys
import tempfile
import time
import zipfile
import zlib
from pathlib import Path, PurePosixPath

TOOL = "album_check"
TOOL_VERSION = "1.0"

DB_NAME = "memoria.db"
MANIFEST = "BACKUP.json"
TREES = ("originals", "clips", "thumbs", "photos", "voices")
ACTIVE = ("running", "loading_model", "generating", "encoding", "adding_sound")
READ_ONLY = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH
WRITE_BITS = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
TMP_SUFFIX = ".backup-tmp"
MIN_MP4_BYTES = 32
ROOM_MARGIN = 50 * 2 ** 20  # left free on top of what has to be copied (or 5%, if that is more)
HEX = set("0123456789abcdef")

# code: (severity, what it is, what to do). A "problem" makes the exit code 1; a "note" doesn't.
FINDINGS = {
    "missing_original": ("problem", "Photos whose original file is missing",
                         "Restore the file from a backup. Nothing else holds that photo."),
    "corrupt_original": ("problem", "Originals whose bytes no longer match their name (bit rot or tampering)",
                         "Restore the file from a backup made before the damage."),
    "writable_original": ("problem", "Originals that are not read-only",
                          "Run chmod a-w on them. The app never needs to write an original."),
    "orphan_original": ("problem", "Original files no photo points at",
                        "Left by an interrupted purge or copied in by hand. Set-aside photos are "
                        "not counted here: they keep their originals until purged."),
    "unreadable_photo": ("problem", "Legacy photos that no longer open as images",
                         "Restore the file from a backup."),
    "bad_reference": ("problem", "Rows that point outside their folder",
                      "The database names a file outside the album. Look at the row by hand."),
    "clip_missing": ("problem", "Finished takes whose video file is missing",
                     "Restore the file from a backup, or discard the take and make it again."),
    "clip_empty": ("problem", "Finished takes whose video file is empty",
                   "Restore the file from a backup, or discard the take and make it again."),
    "clip_not_video": ("problem", "Finished takes whose file does not look like a playable mp4",
                       "Restore the file from a backup, or discard the take and make it again."),
    "orphan_clip": ("problem", "Clip files no take accounts for",
                    "Safe to delete once you have looked at them."),
    "stray_partial": ("problem", "Unfinished part files, sound temp files and other temp files",
                      "Starting the app clears these from the clips and thumbs folders."),
    "kept_clip_photo_gone": ("problem", "Kept clips whose photo is gone",
                             "The photo was removed without its clips. Restore the photo, or discard the clip."),
    "clip_photo_gone": ("problem", "Other takes whose photo is gone",
                        "The photo was removed without its takes. Restore the photo, or discard the takes."),
    "orphan_thumb": ("problem", "Thumbnails with no photo",
                     "Safe to delete. Thumbnails are remade when needed."),
    "orphan_legacy": ("problem", "Files in data/photos no photo points at",
                      "Still served at /media/photos. Delete them if the photo was meant to be gone."),
    "voice_missing_file": ("problem", "Voices whose recording is missing",
                           "Restore the recording from a backup, or remove the voice."),
    "voice_orphan_file": ("problem", "Voice recordings with no voice row",
                          "A withdrawn voice should leave no recording. Delete the file."),
    "db_integrity": ("problem", "Database integrity check failed",
                     "Stop the app and restore memoria.db from a backup."),
    "db_foreign_keys": ("problem", "Rows that refer to a row that does not exist",
                        "Usually a take or face whose photo was deleted."),
    "db_bad_json": ("problem", "Rows whose JSON columns do not parse",
                    "The app shows these takes without their recipe."),
    "backup_incomplete": ("problem", "This folder is a backup that did not finish",
                          "Run the backup again to the same destination."),
    "set_aside": ("note", "Set-aside photos still holding their originals (expected until purged)", ""),
    "set_aside_clip": ("note", "Chosen clips waiting with their set-aside photos (expected until purged)", ""),
    "legacy_adopted": ("note", "Legacy copies in data/photos already adopted into the originals store", ""),
    "legacy_not_adopted": ("note", "Legacy photos in data/photos not adopted yet (the app adopts them when it starts)", ""),
    "backup_retained": ("note", "Files this backup keeps that the album no longer has (backup --prune removes them)", ""),
    "unexpected_entry": ("note", "Entries the app does not use", ""),
}


class Unreadable(Exception):
    """The data dir or its database can't be read at all."""


class NoRoom(Exception):
    """The disk can't hold the copy. Raised before anything is written."""

    def __init__(self, needed: int, free: int):
        super().__init__(f"there isn't room for it: it needs about {human(needed)}, and {human(free)} is free. "
                         "Nothing was written. Free some space, or choose another disk.")
        self.needed, self.free = needed, free


# ------------------------------------------------------------------ helpers

def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_sha(text) -> bool:
    return isinstance(text, str) and len(text) == 64 and not set(text) - HEX


def original_sha(rel: str) -> str | None:
    """The hash an original's name promises: originals/<sha[:2]>/<sha><ext>."""
    parts = rel.split("/")
    stem = parts[-1].split(".")[0]
    if len(parts) == 2 and is_sha(stem) and parts[0] == stem[:2]:
        return stem
    return None


def is_partial(name: str) -> bool:
    """Unfinished work: never a finding of its own kind, never backed up."""
    return (name.endswith((".part.mp4", ".sound.mp4", ".part", ".tmp", TMP_SUFFIX))
            or (name.startswith("tmp") and name.endswith(".mp4")))


def looks_like_mp4(path) -> bool:
    with open(path, "rb") as f:
        head = f.read(12)
    return len(head) == 12 and head[4:8] == b"ftyp"


def walk(root: Path) -> list[tuple[str, Path, os.stat_result]]:
    """Every regular file under root as (posix path relative to root, path, lstat)."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            p = Path(dirpath) / name
            st = os.lstat(p)
            if stat.S_ISREG(st.st_mode):
                out.append((p.relative_to(root).as_posix(), p, st))
    return out


def album_files(data: Path, tree: str) -> list[tuple[str, Path, os.stat_result]]:
    """The files of one of the album's folders. clips/exports/ holds copies made for saving
    (generation/export.py), remade on request, so they are neither checked nor backed up."""
    root = data / tree
    return [f for f in (walk(root) if root.is_dir() else [])
            if not (tree == "clips" and f[0].startswith("exports/"))]


def free_bytes(where: Path) -> int | None:
    """Free space on the disk a path is on, or will be on. None when it can't be told."""
    where = Path(where)
    while not where.exists() and where != where.parent:
        where = where.parent
    try:
        return shutil.disk_usage(where).free
    except OSError:
        return None


def check_room(copying: int, database: int, where: Path) -> dict:
    """{needed, free, ok} for a copy of that many bytes. An update with no file to copy only
    rewrites the database, so it asks for no margin."""
    needed = database + (copying + max(copying // 20, ROOM_MARGIN) if copying else 0)
    free = free_bytes(where)
    return {"needed": needed, "free": free, "ok": free is None or free >= needed}


def human(n: int) -> str:
    size = float(n)
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{int(size)} {unit}" if unit == "bytes" else f"{size:.1f} {unit}"
        size /= 1024


def open_db_readonly(db_path: Path) -> sqlite3.Connection:
    """Open the album database so that nothing on disk changes.

    mode=ro never writes the database or a journal. A database left in WAL mode with no
    -wal file beside it is opened immutable, because a plain read-only open would create
    a -shm file. (The app does not use WAL; a live WAL database is read through its
    existing -shm, which SQLite may touch.)"""
    if not db_path.is_file():
        raise Unreadable(f"no database at {db_path}: this is not a Memoria data dir")
    try:
        with open(db_path, "rb") as f:
            header = f.read(20)
    except OSError as exc:
        raise Unreadable(f"can't read {db_path}: {exc}") from exc
    wal = Path(str(db_path) + "-wal")
    quiet_wal = len(header) >= 20 and header[18] == 2 and not (wal.exists() and wal.stat().st_size)
    uri = db_path.resolve().as_uri() + ("?immutable=1" if quiet_wal else "?mode=ro")
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
    except sqlite3.Error as exc:
        raise Unreadable(f"can't read the database {db_path}: {exc}") from exc
    return conn


def read_schema(conn) -> dict:
    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    return {t: [r[1] for r in conn.execute(f'PRAGMA table_info("{t}")')] for t in tables}


def read_manifest(data: Path) -> dict | None:
    try:
        value = json.loads((data / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


# -------------------------------------------------------------------- check

def check_album(data, deep: bool = True) -> dict:
    """Look at everything in a data dir and return a report. Reads only.

    deep=False skips hashing the originals (everything else is the same)."""
    data = Path(data)
    if not data.is_dir():
        raise Unreadable(f"{data} is not a folder")
    try:
        os.listdir(data)
    except OSError as exc:
        raise Unreadable(f"can't read {data}: {exc}") from exc

    conn = open_db_readonly(data / DB_NAME)
    try:
        return _check(data, conn, deep)
    except sqlite3.DatabaseError as exc:
        raise Unreadable(f"can't read the database {data / DB_NAME}: {exc}") from exc
    finally:
        conn.close()


def _check(data: Path, conn, deep: bool) -> dict:
    found: dict[str, list] = {}

    def add(code: str, **item):
        found.setdefault(code, []).append(item)

    schema = read_schema(conn)
    if "photos" not in schema or "clips" not in schema:
        raise Unreadable(f"{data / DB_NAME} has no photos and clips tables: not a Memoria database")
    manifest = read_manifest(data)
    retained = set(manifest.get("retained") or []) if manifest else set()
    if manifest and manifest.get("status") != "complete":
        add("backup_incomplete", path=MANIFEST, detail=f"started {manifest.get('started_at')}")

    def rows(table):
        return [dict(r) for r in conn.execute(f'SELECT * FROM "{table}"')] if table in schema else []

    def orphan(code: str, rel: str, size: int):
        if rel in retained:
            add("backup_retained", path=rel, bytes=size)
        else:
            add(code, path=rel, bytes=size)

    files = {t: album_files(data, t) for t in TREES}
    on_disk = {t: {rel: (p, st) for rel, p, st in files[t]} for t in TREES}

    # ---- the database itself
    # A damaged page can make the check itself fail; that is a finding, and the rest of
    # the album is still looked at as long as the tables can be read.
    try:
        for r in conn.execute("PRAGMA integrity_check"):
            if r[0] != "ok":
                add("db_integrity", detail=r[0])
    except sqlite3.DatabaseError as exc:
        add("db_integrity", detail=f"the integrity check could not finish: {exc}")
    try:
        for r in conn.execute("PRAGMA foreign_key_check"):
            add("db_foreign_keys", table=r[0], rowid=r[1], refers_to=r[2])
    except sqlite3.DatabaseError as exc:
        add("db_integrity", detail=f"the foreign key check could not finish: {exc}")

    photos, clips, voices = rows("photos"), rows("clips"), rows("voices")
    for c in clips:
        for col in ("settings", "directions"):
            raw = c.get(col)
            if raw in (None, ""):
                continue
            try:
                json.loads(raw)
            except (TypeError, ValueError) as exc:
                add("db_bad_json", table="clips", id=c["id"], column=col, detail=str(exc))

    # ---- photos and their originals
    orig_root = os.path.normpath(data / "originals")
    referenced: dict[str, list] = {}      # originals rel -> photo rows
    by_legacy_name: dict[str, list] = {}  # data/photos name -> photo rows
    for p in photos:
        if p.get("filename"):
            by_legacy_name.setdefault(os.path.basename(p["filename"]), []).append(p)
        rel = p.get("original")
        if rel:
            full = os.path.normpath(os.path.join(orig_root, rel))
            if not full.startswith(orig_root + os.sep):
                add("bad_reference", table="photos", id=p["id"], detail=f"original = {rel!r}")
                continue
            referenced.setdefault(Path(full).relative_to(orig_root).as_posix(), []).append(p)
        else:
            name = os.path.basename(p.get("filename") or "")
            if name not in on_disk["photos"]:
                add("missing_original", photo_id=p["id"], caption=p.get("caption") or "",
                    path=f"photos/{name}", detail="legacy photo, never adopted into the originals store")
            elif not _opens_as_image(on_disk["photos"][name][0]):
                add("unreadable_photo", photo_id=p["id"], path=f"photos/{name}")

    for rel, owners in sorted(referenced.items()):
        ids = [p["id"] for p in owners]
        if rel not in on_disk["originals"]:
            legacy = [os.path.basename(p["filename"]) for p in owners
                      if os.path.basename(p.get("filename") or "") in on_disk["photos"]]
            for p in owners:
                add("missing_original", photo_id=p["id"], caption=p.get("caption") or "",
                    path=f"originals/{rel}",
                    detail=(f"a legacy copy survives at photos/{legacy[0]}" if legacy else
                            "set aside" if p.get("removed_at") is not None else ""))
            continue
        path, st = on_disk["originals"][rel]
        if st.st_mode & WRITE_BITS:
            add("writable_original", path=f"originals/{rel}", photo_ids=ids,
                mode=oct(stat.S_IMODE(st.st_mode)))
        named = original_sha(rel)
        row_shas = {p.get("sha256") for p in owners} - {None}
        if named is None or row_shas - {named}:
            add("corrupt_original", path=f"originals/{rel}", photo_ids=ids,
                detail="the file's name and the photo row's sha256 disagree")
        elif deep:
            try:
                actual = sha256_file(path)
            except OSError as exc:
                actual = f"unreadable: {exc}"
            if actual != named:
                add("corrupt_original", path=f"originals/{rel}", photo_ids=ids,
                    detail=f"contents hash to {actual}")
        for p in owners:
            if p.get("removed_at") is not None:
                add("set_aside", photo_id=p["id"], caption=p.get("caption") or "", path=f"originals/{rel}")

    originals_count = originals_bytes = 0
    for rel, (path, st) in on_disk["originals"].items():
        if is_partial(path.name):
            orphan("stray_partial", f"originals/{rel}", st.st_size)
            continue
        originals_count += 1
        originals_bytes += st.st_size
        if rel not in referenced:
            orphan("orphan_original", f"originals/{rel}", st.st_size)

    # ---- clips
    photo_by_id = {p["id"]: p for p in photos}
    accounted = set()
    any_active = False
    for c in clips:
        cid, status = c["id"], c.get("status")
        name = c.get("filename") or f"{cid}.mp4"
        if os.path.basename(name) != name:
            add("bad_reference", table="clips", id=cid, detail=f"filename = {name!r}")
            name = f"{cid}.mp4"
        accounted |= {name, f"{cid}.mp4"}
        if status in ACTIVE:
            any_active = True
            accounted |= {f"{cid}.part.mp4", f"{cid}.part.mp4.sound.mp4"}
        if status in ACTIVE or status == "done":
            accounted.add(f"{cid}.plain.mp4")  # the picture without its era's look
        if status == "done":
            where = dict(clip_id=cid, photo_id=c.get("photo_id"), path=f"clips/{name}",
                         kept=bool(c.get("kept")))
            if name not in on_disk["clips"]:
                add("clip_missing", **where)
            elif on_disk["clips"][name][1].st_size == 0:
                add("clip_empty", **where)
            elif on_disk["clips"][name][1].st_size < MIN_MP4_BYTES or not looks_like_mp4(on_disk["clips"][name][0]):
                add("clip_not_video", **where, bytes=on_disk["clips"][name][1].st_size)
        owner = photo_by_id.get(c.get("photo_id"))
        if owner is not None and owner.get("removed_at") is not None and c.get("kept") and status == "done":
            add("set_aside_clip", clip_id=cid, photo_id=owner["id"], path=f"clips/{name}")
        elif owner is None or owner.get("removed_at") is not None:
            add("kept_clip_photo_gone" if c.get("kept") else "clip_photo_gone",
                clip_id=cid, photo_id=c.get("photo_id"),
                detail="the photo row is gone" if owner is None else "the photo is set aside")
    clip_files = clip_bytes = 0
    for rel, (path, st) in on_disk["clips"].items():
        if rel in accounted:
            clip_files += 1
            clip_bytes += st.st_size
        elif is_partial(path.name):
            if not (any_active and path.name.startswith("tmp")):  # an era re-encode in flight
                orphan("stray_partial", f"clips/{rel}", st.st_size)
        else:
            clip_files += 1
            clip_bytes += st.st_size
            orphan("orphan_clip", f"clips/{rel}", st.st_size)

    # ---- thumbnails
    shas = {p.get("sha256") for p in photos}
    for rel, (path, st) in on_disk["thumbs"].items():
        if is_partial(path.name):
            orphan("stray_partial", f"thumbs/{rel}", st.st_size)
        elif path.stem.removesuffix("-view") not in shas:  # a HEIC's view copy goes with it
            orphan("orphan_thumb", f"thumbs/{rel}", st.st_size)

    # ---- legacy copies in data/photos
    for rel, (path, st) in on_disk["photos"].items():
        owners = by_legacy_name.get(rel)
        if not owners:
            orphan("orphan_legacy", f"photos/{rel}", st.st_size)
            continue
        for p in owners:
            if p.get("original"):
                add("legacy_adopted", path=f"photos/{rel}", photo_id=p["id"], original=f"originals/{p['original']}")
            else:
                add("legacy_not_adopted", path=f"photos/{rel}", photo_id=p["id"])

    # ---- voices
    voice_names = set()
    for v in voices:
        name = os.path.basename(v.get("filename") or "")
        voice_names.add(name)
        if name not in on_disk["voices"]:
            add("voice_missing_file", voice_id=v["id"], path=f"voices/{name}")
    for rel, (path, st) in on_disk["voices"].items():
        if rel not in voice_names:
            orphan("voice_orphan_file", f"voices/{rel}", st.st_size)

    # ---- anything else lying in the data dir
    known = set(TREES) | {DB_NAME, DB_NAME + "-journal", DB_NAME + "-wal", DB_NAME + "-shm", MANIFEST}
    for name in sorted(os.listdir(data)):
        if name not in known:
            add("unexpected_entry", path=name)
    for tree in TREES:
        if os.path.islink(data / tree):
            add("unexpected_entry", path=tree, detail="a symlink; the app expects a folder")

    removed = sum(1 for p in photos if p.get("removed_at") is not None)
    totals = {
        "photos_in_album": len(photos) - removed,
        "photos_set_aside": removed,
        "originals": originals_count,
        "originals_bytes": originals_bytes,
        "legacy_files": len(on_disk["photos"]),
        "legacy_bytes": sum(st.st_size for _, st in on_disk["photos"].values()),
        "clips": len(clips),
        "clips_done": sum(1 for c in clips if c.get("status") == "done"),
        "clips_kept": sum(1 for c in clips if c.get("kept")),
        "clip_files": clip_files,
        "clip_bytes": clip_bytes,
        "thumbnails": len(on_disk["thumbs"]),
        "thumbnail_bytes": sum(st.st_size for _, st in on_disk["thumbs"].values()),
        "voices": len(voices),
        "voice_files": len(on_disk["voices"]),
        "voice_bytes": sum(st.st_size for _, st in on_disk["voices"].values()),
    }
    findings = [{"code": code, "severity": FINDINGS[code][0], "title": FINDINGS[code][1],
                 "advice": FINDINGS[code][2], "count": len(found[code]), "items": found[code]}
                for code in FINDINGS if code in found]
    problems = [f for f in findings if f["severity"] == "problem"]
    return {
        "tool": TOOL, "version": TOOL_VERSION,
        "data_dir": str(data),
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "originals_hashed": deep,
        "ok": not problems,
        "problem_count": sum(f["count"] for f in problems),
        "totals": totals,
        "findings": findings,
        "schema": schema,
        "backup": ({k: manifest.get(k) for k in ("status", "finished_at", "source", "tool_version")}
                   if manifest else None),
    }


def _opens_as_image(path) -> bool:
    """False only when Pillow is here and says the file is not an image it can read."""
    if Path(path).suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
        return True
    try:
        from PIL import Image
    except ImportError:
        return True
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def count_of(report: dict, code: str) -> int:
    return next((f["count"] for f in report["findings"] if f["code"] == code), 0)


def _item_line(item: dict) -> str:
    lead = []
    for key, label in (("photo_id", "photo"), ("clip_id", "take"), ("voice_id", "voice")):
        if item.get(key):
            lead.append(f"{label} {item[key]}")
    if item.get("table"):
        lead.append(f"{item['table']} row {item.get('id', item.get('rowid'))}")
    if item.get("caption"):
        lead.append(f'"{item["caption"]}"')
    if item.get("kept"):
        lead.append("(kept)")
    if item.get("path"):
        lead.append(item["path"])
    if item.get("photo_ids"):
        lead.append("photo " + ", ".join(item["photo_ids"]))
    for key in ("column", "refers_to", "mode", "original"):
        if item.get(key):
            lead.append(f"{key.replace('_', ' ')}: {item[key]}")
    if item.get("bytes") is not None:
        lead.append(f"({human(item['bytes'])})")
    if item.get("detail"):
        lead.append(f"- {item['detail']}")
    return " ".join(lead)


def render(report: dict, max_items: int = 20) -> str:
    t = report["totals"]
    lines = [
        f"Album check of {report['data_dir']}",
        ("Every original was hashed." if report["originals_hashed"]
         else "Quick check: originals were not hashed."),
    ]
    if report.get("backup"):
        lines.append(f"This folder is a backup (finished {report['backup'].get('finished_at') or 'never'}).")
    lines += [
        "",
        "Totals",
        f"  Photos:     {t['photos_in_album']} in the album, {t['photos_set_aside']} set aside",
        f"  Originals:  {t['originals']} files, {human(t['originals_bytes'])}"
        + (f" (plus {t['legacy_files']} legacy files in data/photos, {human(t['legacy_bytes'])})"
           if t["legacy_files"] else ""),
        f"  Clips:      {t['clips']} takes ({t['clips_done']} finished, {t['clips_kept']} kept),"
        f" {t['clip_files']} files, {human(t['clip_bytes'])}",
        f"  Thumbnails: {t['thumbnails']} files, {human(t['thumbnail_bytes'])}",
        f"  Voices:     {t['voices']} voices, {t['voice_files']} recordings, {human(t['voice_bytes'])}",
        "",
    ]
    for severity, heading in (("problem", "Needs attention"), ("note", "Notes (nothing to do)")):
        group = [f for f in report["findings"] if f["severity"] == severity]
        if not group:
            continue
        lines.append(heading)
        for f in group:
            lines.append(f"  {f['count']:>4}  {f['title']}")
        lines.append("")
        for f in group:
            lines.append(f"{f['title']}: {f['count']}")
            for item in f["items"][:max_items]:
                lines.append(f"    {_item_line(item)}")
            if f["count"] > max_items:
                lines.append(f"    ... and {f['count'] - max_items} more (--json lists them all)")
            if f["advice"]:
                lines.append(f"  What to do: {f['advice']}")
            lines.append("")
    if report["ok"]:
        lines.append("Result: clean. Nothing needs attention.")
    else:
        kinds = sum(1 for f in report["findings"] if f["severity"] == "problem")
        lines.append(f"Result: {report['problem_count']} thing{'s' if report['problem_count'] != 1 else ''} "
                     f"in {kinds} group{'s' if kinds != 1 else ''} need attention.")
    return "\n".join(lines)


# ------------------------------------------------------------------- backup

class CopyError(Exception):
    pass


def _tmp_for(dst: Path) -> Path:
    return dst.with_name(dst.name + TMP_SUFFIX)


def _copy_to_temp(src: Path, dst: Path, mode: int) -> tuple[Path, str, int]:
    """Copy src to a temp name beside dst and verify the copy by reading it back.
    Returns (temp path, sha256 of the source bytes, size). The caller renames it."""
    tmp = _tmp_for(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp.unlink(missing_ok=True)
    before = os.stat(src)
    h, size = hashlib.sha256(), 0
    try:
        with open(src, "rb") as fi, open(tmp, "wb") as fo:
            for chunk in iter(lambda: fi.read(1 << 20), b""):
                h.update(chunk)
                fo.write(chunk)
                size += len(chunk)
            fo.flush()
            os.fsync(fo.fileno())
        after = os.stat(src)
        if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
            raise CopyError("the file changed while it was being copied")
        if os.stat(tmp).st_size != size or size != after.st_size:
            raise CopyError("the copy is a different size from the source")
        if sha256_file(tmp) != h.hexdigest():
            raise CopyError("the copy does not hash the same as the source")
        os.utime(tmp, ns=(after.st_atime_ns, after.st_mtime_ns))
        os.chmod(tmp, mode)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return tmp, h.hexdigest(), size


def _same_stat(a: os.stat_result, b: os.stat_result) -> bool:
    return a.st_size == b.st_size and abs(a.st_mtime - b.st_mtime) < 2  # coarse filesystems round mtimes


def _snapshot_db(data: Path, dest: Path, voices: bool) -> dict:
    """A consistent copy of the database through sqlite3's backup API. A writer with an
    open transaction is not copied half-done: the snapshot holds what was committed."""
    final = dest / DB_NAME
    tmp = _tmp_for(final)
    for leftover in (tmp, *(Path(str(tmp) + s) for s in ("-journal", "-wal", "-shm"))):
        leftover.unlink(missing_ok=True)
    src = open_db_readonly(data / DB_NAME)
    try:
        dst = sqlite3.connect(tmp)
        try:
            src.backup(dst)
            dst.execute("PRAGMA journal_mode=DELETE")
            if not voices and dst.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='voices'").fetchone():
                dst.execute("DELETE FROM voices")
                dst.commit()
                dst.execute("VACUUM")  # so the names and consent notes are not left in free pages
            dst.commit()
            verdict = [r[0] for r in dst.execute("PRAGMA integrity_check")]
            schema = read_schema(dst)
        finally:
            dst.close()
    except sqlite3.Error as exc:
        tmp.unlink(missing_ok=True)
        raise CopyError(f"could not snapshot the database: {exc}") from exc
    finally:
        src.close()
    if verdict != ["ok"]:
        tmp.unlink(missing_ok=True)
        raise CopyError("the database snapshot failed its integrity check: " + "; ".join(verdict[:3]))
    os.replace(tmp, final)
    for suffix in ("-journal", "-wal", "-shm"):
        Path(str(final) + suffix).unlink(missing_ok=True)
        Path(str(tmp) + suffix).unlink(missing_ok=True)
    return schema


def _write_manifest(dest: Path, manifest: dict):
    tmp = _tmp_for(dest / MANIFEST)
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, dest / MANIFEST)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def backup_room(data: Path, dest: Path, voices: bool = True) -> dict:
    """Is there room at dest for what a backup would still have to copy?"""
    copying = 0
    for tree in TREES if voices else [t for t in TREES if t != "voices"]:
        for rel, src, st in album_files(data, tree):
            if is_partial(src.name):
                continue
            dst = dest / tree / rel
            if os.path.lexists(dst):  # the same question _backup_file() asks
                there = os.lstat(dst)
                if (tree == "photos" or (tree == "originals" and there.st_size == st.st_size)
                        or _same_stat(st, there)):
                    continue
            copying += st.st_size
    db = data / DB_NAME
    return check_room(copying, db.stat().st_size if db.is_file() else 0, dest)


def backup(data, dest, prune: bool = False, force: bool = False, voices: bool = True) -> tuple[int, dict]:
    """Copy the album at `data` into `dest`. Returns (exit code, summary).
    Raises Unreadable for anything that should stop before a byte is written."""
    data, dest = Path(data).resolve(), Path(dest).resolve()
    if not data.is_dir():
        raise Unreadable(f"{data} is not a folder")
    if dest == data or dest.is_relative_to(data):
        raise Unreadable(f"the destination {dest} is inside the data dir {data}. Choose a folder outside it.")
    if data.is_relative_to(dest):
        raise Unreadable(f"the data dir {data} is inside the destination {dest}. Choose a folder that does not contain the album.")
    if dest.exists():
        if not dest.is_dir():
            raise Unreadable(f"the destination {dest} is a file, not a folder")
        if os.listdir(dest) and read_manifest(dest) is None:
            raise Unreadable(f"the destination {dest} has files in it but no {MANIFEST}, so it is not an "
                             "earlier backup. Choose an empty folder or an earlier backup.")

    room = backup_room(data, dest, voices)
    if not room["ok"]:
        raise NoRoom(room["needed"], room["free"])

    source = check_album(data, deep=True)
    summary = {
        "tool": TOOL, "version": TOOL_VERSION, "source": str(data), "destination": str(dest),
        "source_check": {"ok": source["ok"], "problem_count": source["problem_count"]},
        "voices_included": voices, "forced": force, "pruned": prune, "refused": None,
        "copied": 0, "replaced": 0, "unchanged": 0, "bytes_copied": 0, "partial_skipped": 0,
        "kept_good_copy": [], "copied_damaged": [], "failed": [],
        "not_in_source": 0, "removed": 0, "destination_check": None, "complete": False,
    }
    bad = count_of(source, "missing_original") + count_of(source, "corrupt_original")
    if bad and not force:
        summary["refused"] = (f"{count_of(source, 'missing_original')} missing and "
                              f"{count_of(source, 'corrupt_original')} damaged originals in the album. "
                              "Nothing was copied. Run check, restore those files from an earlier backup, "
                              "or pass --force to back up what is left (good copies already in the "
                              "backup are never overwritten by damaged ones).")
        return 1, summary

    dest.mkdir(parents=True, exist_ok=True)
    for _, stale, _ in walk(dest):
        if stale.name.endswith(TMP_SUFFIX):
            stale.unlink()
    previous = read_manifest(dest) or {}
    started = _now()
    _write_manifest(dest, {"tool": TOOL, "tool_version": TOOL_VERSION, "status": "in progress",
                           "started_at": started, "source": str(data),
                           "retained": previous.get("retained") or []})

    schema = _snapshot_db(data, dest, voices)  # first, so every row it holds has its file copied after

    trees = [t for t in TREES if voices or t != "voices"]
    in_source = set()
    for tree in trees:
        for rel, src, st in album_files(data, tree):
            if is_partial(src.name):
                summary["partial_skipped"] += 1
                continue
            rel = f"{tree}/{rel}"
            in_source.add(rel)
            dst = dest / rel
            try:
                outcome = _backup_file(tree, rel, src, st, dst)
            except (OSError, CopyError) as exc:
                summary["failed"].append({"path": rel, "detail": str(exc)})
                continue
            if outcome in ("copied", "replaced"):
                summary[outcome] += 1
                summary["bytes_copied"] += st.st_size
            elif outcome == "unchanged":
                summary["unchanged"] += 1
            elif outcome == "copied_damaged":
                summary["copied"] += 1
                summary["bytes_copied"] += st.st_size
                summary["copied_damaged"].append(rel)
            elif outcome == "kept_good_copy":
                summary["kept_good_copy"].append(rel)
            else:
                summary["failed"].append({"path": rel, "detail": outcome})

    # Files the backup holds that the album no longer does. Kept unless --prune.
    retained = []
    for tree in TREES:
        for rel, path, _ in (walk(dest / tree) if (dest / tree).is_dir() else []):
            rel = f"{tree}/{rel}"
            if rel in in_source:
                continue
            summary["not_in_source"] += 1
            if prune:
                path.unlink()
                summary["removed"] += 1
                try:
                    path.parent.rmdir()  # only when that left it empty
                except OSError:
                    pass
            else:
                retained.append(rel)

    st_total = source["totals"]
    summary["complete"] = not summary["failed"]
    _write_manifest(dest, {
        "tool": TOOL, "tool_version": TOOL_VERSION,
        "status": "complete" if summary["complete"] else "in progress",
        "started_at": started, "finished_at": _now(), "source": str(data),
        "voices_included": voices, "forced": force,
        "counts": {k: v for k, v in st_total.items() if not k.endswith("bytes")},
        "bytes": {k: v for k, v in st_total.items() if k.endswith("bytes")},
        "this_run": {k: summary[k] for k in ("copied", "replaced", "unchanged", "bytes_copied",
                                             "partial_skipped", "not_in_source", "removed")},
        "kept_good_copy": summary["kept_good_copy"], "copied_damaged": summary["copied_damaged"],
        "failed": summary["failed"],
        "retained": retained,
        "schema": schema,
    })

    after = check_album(dest, deep=True)
    summary["destination_check"] = after
    clean = summary["complete"] and after["ok"] and not summary["kept_good_copy"] and not summary["copied_damaged"]
    return (0 if clean else 1), summary


def _backup_file(tree: str, rel: str, src: Path, st: os.stat_result, dst: Path) -> str:
    """Bring one file in the backup up to date. Returns what happened."""
    there = os.lstat(dst) if os.path.lexists(dst) else None
    if there is not None and not stat.S_ISREG(there.st_mode):
        return "something that is not a file is in the way in the backup"

    if tree == "originals":
        expected = original_sha(rel.split("/", 1)[1])
        if there is not None:
            if there.st_size == st.st_size:
                return "unchanged"  # same name is same content; the size says the copy is whole
            if expected is None:
                return "differs from the copy in the backup, and its name carries no hash to judge by; the backup copy was left alone"
            if sha256_file(src) != expected:
                # The album's file is damaged. Never let it replace a good copy.
                if sha256_file(dst) == expected:
                    return "kept_good_copy"
                return "damaged in the album and in the backup; the backup copy was left alone"
            # the album's file is good and the backup's is a different size: repair the backup
        tmp, digest, _ = _copy_to_temp(src, dst, READ_ONLY)
        os.replace(tmp, dst)
        if expected is not None and digest != expected:
            return "copied_damaged"  # no good copy existed; a damaged photo beats none
        return "replaced" if there is not None else "copied"

    if tree == "photos" and there is not None:
        # Legacy uploads are originals without a hash in their name: they never change,
        # so a difference means one side is damaged and the tool can't tell which.
        if _same_stat(st, there) or (st.st_size == there.st_size and sha256_file(src) == sha256_file(dst)):
            return "unchanged"
        return "differs from the copy already in the backup; the backup copy was left alone. Compare the two by hand"

    if there is not None and _same_stat(st, there):
        return "unchanged"
    tmp, _, _ = _copy_to_temp(src, dst, stat.S_IMODE(st.st_mode))
    os.replace(tmp, dst)
    return "replaced" if there is not None else "copied"


def render_backup(s: dict) -> str:
    lines = [f"Backup of {s['source']}", f"       to {s['destination']}", ""]
    if s["refused"]:
        return "\n".join(lines + ["Refused: " + s["refused"]])
    lines += [
        "Database: a consistent snapshot was taken and passed its integrity check.",
        f"Files:    {s['copied']} copied, {s['replaced']} replaced, {s['unchanged']} unchanged"
        f" ({human(s['bytes_copied'])} written). Every copy was verified.",
    ]
    if s["partial_skipped"]:
        lines.append(f"Skipped:  {s['partial_skipped']} unfinished part or temp files.")
    lines.append("Voices:   recordings are personal. They were "
                 + ("included (leave them out with --no-voices)." if s["voices_included"]
                    else "left out, along with their rows in the copied database (--no-voices)."))
    if s["removed"]:
        lines.append(f"Pruned:   {s['removed']} files that are no longer in the album were removed from the backup.")
    elif s["not_in_source"]:
        lines.append(f"Kept:     {s['not_in_source']} files in the backup are no longer in the album. "
                     "They were kept; --prune would remove them.")
    else:
        lines.append("Nothing in the backup is missing from the album, so --prune would remove 0 files.")
    for rel in s["kept_good_copy"]:
        lines.append(f"Protected: {rel} is damaged in the album. The good copy in the backup was kept.")
    for rel in s["copied_damaged"]:
        lines.append(f"Damaged:  {rel} does not match its hash and no good copy exists; it was copied as it is.")
    for f in s["failed"]:
        lines.append(f"Failed:   {f['path']}: {f['detail']}")
    after = s["destination_check"]
    lines.append("")
    if after["ok"]:
        lines.append("Check of the backup: clean.")
    else:
        same = s["source_check"]["problem_count"]
        lines.append(f"Check of the backup: {after['problem_count']} things need attention"
                     + (f" (the album itself has {same}; run check to see them)." if same else "."))
        for f in after["findings"]:
            if f["severity"] == "problem":
                lines.append(f"  {f['count']:>4}  {f['title']}")
    lines.append("")
    if not s["complete"]:
        lines.append("Result: the backup is INCOMPLETE. Fix the failures above and run it again.")
    elif after["ok"] and not s["kept_good_copy"] and not s["copied_damaged"]:
        lines.append("Result: backup complete and verified.")
    else:
        lines.append("Result: backup complete and every copy verified, but the points above need attention.")
    return "\n".join(lines)


# ------------------------------------------------------------------ restore

# What makes a backup unfit to restore without --force: photos would be lost or the database
# is in doubt. Anything else the check finds is passed on, not a reason to refuse.
UNFIT = ("backup_incomplete", "missing_original", "corrupt_original", "unreadable_photo", "db_integrity",
         "bad_reference")
MENDED = ("writable_original",)  # put right by the restore itself


def _unfit(report: dict) -> list[dict]:
    return [f for f in report["findings"] if f["code"] in UNFIT]


def _remove_tree(folder: Path):
    """Delete a folder this run made (its originals may already be read-only)."""
    for dirpath, _, names in os.walk(folder):
        for name in names:
            try:
                os.chmod(os.path.join(dirpath, name), 0o600)
            except OSError:
                pass
    shutil.rmtree(folder, ignore_errors=True)


def _in_use(db_path: Path) -> bool:
    """Is something writing to this database right now? (An app that is idle can't be seen.)"""
    if not db_path.is_file():
        return False
    try:
        conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=rw", uri=True, timeout=0.2, isolation_level=None)
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("ROLLBACK")
        finally:
            conn.close()
    except sqlite3.OperationalError as exc:
        return "locked" in str(exc) or "busy" in str(exc)
    except sqlite3.Error:
        pass  # damaged, which may be why a backup is being restored
    return False


def _zip_members(zf: zipfile.ZipFile) -> list[tuple[zipfile.ZipInfo, str]]:
    """The album's files in a zip as (entry, path). Raises Unreadable for any entry that could
    land outside the folder it is unpacked into."""
    members = []
    for info in zf.infolist():
        name = info.filename
        path = PurePosixPath(name)
        kind = stat.S_IFMT(info.external_attr >> 16)
        if (path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name or "\0" in name
                or kind not in (0, stat.S_IFREG, stat.S_IFDIR)):
            raise Unreadable(f"the zip holds {name!r}, which a backup never does. Nothing was unpacked.")
        if info.is_dir():
            continue
        parts = path.parts
        if name in (DB_NAME, MANIFEST) or (len(parts) > 1 and parts[0] in TREES and parts[:2] != ("clips", "exports")):
            members.append((info, path.as_posix()))
    return members


def _unpack(source: Path, work: Path):
    """The album's files from a zip into work, each checked against the zip's own checksum."""
    try:
        with zipfile.ZipFile(source) as zf:
            members = _zip_members(zf)
            if DB_NAME not in {rel for _, rel in members}:
                raise Unreadable(f"{source} has no {DB_NAME} in it: it is not a backup of an album")
            room = check_room(sum(i.file_size for i, _ in members), 0, work)
            if not room["ok"]:
                raise NoRoom(room["needed"], room["free"])
            for info, rel in members:
                dst = work / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(dst, "xb") as out:  # x: an entry never replaces another
                    shutil.copyfileobj(src, out, 1 << 20)
                    out.flush()
                    os.fsync(out.fileno())
                try:
                    when = time.mktime((*info.date_time, 0, 0, -1))
                    os.utime(dst, (when, when))
                except (ValueError, OverflowError):
                    pass  # a date no clock has: the file keeps today's
    except FileExistsError as exc:
        raise Unreadable(f"{source} holds the same file twice. Nothing was restored.") from exc
    except (zipfile.BadZipFile, RuntimeError, EOFError, NotImplementedError, zlib.error) as exc:
        raise Unreadable(f"{source} is damaged or isn't a zip that can be read ({exc}). Nothing was restored.") from exc


def _copy_backup(source: Path, work: Path):
    """The album's files from a backup folder into work, each verified as a backup's copies are."""
    retained = set((read_manifest(source) or {}).get("retained") or [])
    files = [(f"{tree}/{rel}", p, st) for tree in TREES for rel, p, st in album_files(source, tree)
             if not is_partial(p.name) and f"{tree}/{rel}" not in retained]
    room = check_room(sum(st.st_size for *_, st in files), (source / DB_NAME).stat().st_size, work)
    if not room["ok"]:
        raise NoRoom(room["needed"], room["free"])
    _snapshot_db(source, work, True)
    for rel, src, st in files:
        dst = work / rel
        tmp, _, _ = _copy_to_temp(src, dst, stat.S_IMODE(st.st_mode) | stat.S_IRUSR | stat.S_IWUSR)
        os.replace(tmp, dst)


def _settle(work: Path):
    """What a restored album should look like: the manifest and the files the backup was only
    keeping from before are gone, and originals are read-only again."""
    for rel in (read_manifest(work) or {}).get("retained") or []:
        path = work / rel
        if PurePosixPath(rel).parts[:1] and PurePosixPath(rel).parts[0] in TREES and ".." not in rel and path.is_file():
            path.unlink()
    (work / MANIFEST).unlink(missing_ok=True)
    for _, path, _ in album_files(work, "originals"):
        os.chmod(path, READ_ONLY)


def restore(source, data, replace: bool = False, force: bool = False) -> tuple[int, dict]:
    """Put a backup back as the album at `data`. Returns (exit code, summary). Until the last
    step, a rename, everything happens in a new folder beside it; on any failure that folder
    goes and `data` is as it was."""
    source, data = Path(source).resolve(), Path(data).resolve()
    zipped = source.is_file()
    if not zipped and not source.is_dir():
        raise Unreadable(f"there is no backup at {source}")
    if source == data or source.is_relative_to(data) or (not zipped and data.is_relative_to(source)):
        raise Unreadable(f"the backup {source} and the album {data} are one inside the other. Move the backup out first.")
    if data.exists() and not data.is_dir():
        raise Unreadable(f"{data} is a file, not a folder")
    occupied = data.is_dir() and bool(os.listdir(data))
    if occupied and not replace:
        raise Unreadable(f"there is already something in {data}. With --replace it is renamed and kept beside the "
                         "restored album; nothing in it is deleted.")
    if occupied and _in_use(data / DB_NAME):
        raise Unreadable("Reverie is using the album right now. Stop it, then run this again.")

    summary = {"tool": TOOL, "version": TOOL_VERSION, "source": str(source), "destination": str(data),
               "forced": force, "refused": None, "set_aside": None, "made_at": None, "voices_included": True,
               "backup_findings": [], "destination_check": None, "restored": False}

    def fit(report: dict) -> bool:
        summary["backup_findings"] = [{k: f[k] for k in ("code", "title", "count", "severity")}
                                      for f in report["findings"]
                                      if f["severity"] == "problem" and f["code"] not in MENDED]
        manifest = report.get("backup") or {}
        summary["made_at"] = manifest.get("finished_at")
        bad = _unfit(report)
        if bad and not force:
            summary["refused"] = ("The backup itself has problems: "
                                  + "; ".join(f"{f['title'].lower()} ({f['count']})" for f in bad)
                                  + ". Nothing was restored. Use an earlier backup, or pass --force to restore "
                                    "what is there.")
        return summary["refused"] is None

    if not zipped and not fit(check_album(source, deep=True)):
        return 1, summary

    data.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"{data.name}.restoring-", dir=data.parent))
    try:
        if zipped:
            _unpack(source, work)
            if not fit(check_album(work, deep=True)):
                _remove_tree(work)
                return 1, summary
        else:
            _copy_backup(source, work)
        manifest = read_manifest(work if zipped else source) or {}
        summary["voices_included"] = manifest.get("voices_included", True)
        _settle(work)
        after = check_album(work, deep=True)
        if _unfit(after) and not force:
            raise CopyError("the restored copy did not pass its check")
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(work, stat.S_IMODE(data.stat().st_mode) if data.is_dir() else 0o777 & ~umask)
        aside = None
        if occupied:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            aside = data.with_name(f"{data.name}.before-restore-{stamp}")
            while aside.exists():
                aside = aside.with_name(aside.name + "x")
            os.rename(data, aside)
        elif data.is_dir():
            data.rmdir()
        try:
            os.rename(work, data)
        except OSError:
            if aside:
                os.rename(aside, data)
            raise
    except OSError as exc:
        _remove_tree(work)
        raise CopyError(f"{exc}. {data} was not changed.") from exc
    except BaseException:
        _remove_tree(work)
        raise
    after["data_dir"] = str(data)
    summary.update(set_aside=str(aside) if aside else None, destination_check=after, restored=True)
    return (0 if after["ok"] else 1), summary


def render_restore(s: dict) -> str:
    lines = [f"Restore of {s['source']}", f"        to {s['destination']}", ""]
    if s["refused"]:
        return "\n".join(lines + ["Refused: " + s["refused"]])
    t = s["destination_check"]["totals"]
    photos = f"{t['photos_in_album']} photo{'s' if t['photos_in_album'] != 1 else ''}"
    lines.append(f"Restored: {photos}" + (f", {t['photos_set_aside']} set aside" if t["photos_set_aside"] else "")
                 + f", and {t['clips_done']} finished take{'s' if t['clips_done'] != 1 else ''} ({t['clips_kept']} kept)"
                 + (f", from the backup of {s['made_at']}." if s["made_at"] else "."))
    if s["set_aside"]:
        lines.append(f"The album that was there is kept in {s['set_aside']}. Delete it once you're sure.")
    if not s["voices_included"]:
        lines.append("Voices:   recordings were not in this backup. Record them again if you use them.")
    for f in s["backup_findings"]:
        lines.append(f"Worth a look: {f['title']} ({f['count']}). Run check to see them.")
    lines += ["", "Result: restored and verified. Start Reverie to see it." if s["destination_check"]["ok"]
              else "Result: restored, but the points above need attention. Start Reverie to see it."]
    return "\n".join(lines)


# ---------------------------------------------------------------------- cli

def default_data_dir() -> Path:
    return Path(os.getenv("MEMORIA_DATA") or Path(__file__).resolve().parent.parent / "data")


def main(argv=None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", default=argparse.SUPPRESS,
                        help="the album's data dir (default: $MEMORIA_DATA, else data/ next to the app)")
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="print the result as JSON")
    parser = argparse.ArgumentParser(description="Check a Memoria album and make or restore verified backups of it.",
                                     parents=[common])
    sub = parser.add_subparsers(dest="command", required=True)
    p_check = sub.add_parser("check", parents=[common], help="report anything missing, damaged or stray (read-only)")
    p_check.add_argument("--quick", action="store_true", help="skip hashing the originals")
    p_backup = sub.add_parser("backup", parents=[common], help="make or update a verified copy of the data dir")
    p_backup.add_argument("destination")
    p_backup.add_argument("--prune", action="store_true",
                          help="remove files from the backup that are no longer in the album")
    p_backup.add_argument("--force", action="store_true",
                          help="back up even when originals are missing or damaged")
    p_backup.add_argument("--no-voices", action="store_true", help="leave voice recordings out")
    p_restore = sub.add_parser("restore", parents=[common],
                               help="put a backup back as the album (stop Reverie first)")
    p_restore.add_argument("backup", help="a backup folder, or the zip the page saves")
    p_restore.add_argument("--replace", action="store_true",
                           help="when there is already an album, rename it and keep it beside the restored one")
    p_restore.add_argument("--force", action="store_true",
                           help="restore what is there even when the backup is unfinished or damaged")
    args = parser.parse_args(argv)
    data = Path(getattr(args, "data", None) or default_data_dir())
    as_json = getattr(args, "json", False)

    try:
        if args.command == "check":
            report = check_album(data, deep=not args.quick)
            print(json.dumps(report, indent=2) if as_json else render(report))
            return 0 if report["ok"] else 1
        if args.command == "restore":
            code, summary = restore(args.backup, data, replace=args.replace, force=args.force)
            print(json.dumps(summary, indent=2) if as_json else render_restore(summary))
            return code
        code, summary = backup(data, args.destination, prune=args.prune, force=args.force,
                               voices=not args.no_voices)
        print(json.dumps(summary, indent=2) if as_json else render_backup(summary))
        return code
    except Unreadable as exc:
        print(f"album_check: {exc}", file=sys.stderr)
        return 2
    except NoRoom as exc:
        print(f"album_check: {exc}", file=sys.stderr)
        return 1
    except CopyError as exc:
        print(f"album_check: {args.command} stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
