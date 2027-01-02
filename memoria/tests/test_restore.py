"""album_check.py restore (spec 2027-01-01_2211): a backup, or the page's zip, put back as the
album, with whatever was there before kept whole. Every album here is made up."""
import io
import json
import os
import sqlite3
import stat
import zipfile

import pytest

from backend import backup_download
from tests.test_album_check import album, cli, flip, run_backup, snapshot, tool  # noqa: F401


@pytest.fixture()
def backup(album, tmp_path):
    dest = tmp_path / "usb"
    assert run_backup(album, dest)[0] == 0
    return dest


@pytest.fixture()
def zipped(album, tmp_path):
    """The file the page saves."""
    staging = tmp_path / "staging"
    staging.mkdir()
    folder, _ = backup_download.stage(album.root, staging, tool=tool)
    path = tmp_path / "memoria-backup.zip"
    path.write_bytes(b"".join(backup_download.stream_zip(folder)))
    return path


def contents(root) -> dict:
    """Every album file's bytes, and every row."""
    conn = sqlite3.connect(root / "memoria.db")
    try:
        rows = {t: sorted(map(repr, conn.execute(f"SELECT * FROM {t}"))) for t in ("photos", "clips", "faces", "voices")}
    finally:
        conn.close()
    files = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*")
             if p.is_file() and p.name != "memoria.db"}
    return {**files, **rows}


def leftovers(tmp_path) -> list:
    return [p.name for p in tmp_path.iterdir() if ".restoring-" in p.name]


def test_a_lost_album_comes_back_from_a_folder(album, backup, tmp_path):
    want = contents(album.root)
    album.root.rename(tmp_path / "gone")
    code, s = tool.restore(backup, album.root)
    assert code == 0 and s["restored"] and s["set_aside"] is None and s["voices_included"]
    assert contents(album.root) == want
    assert tool.check_album(album.root)["ok"]
    for p in (album.root / "originals").rglob("*.jpg"):
        assert not p.stat().st_mode & 0o222
    assert os.access(next((album.root / "clips").glob("*.mp4")), os.W_OK)
    assert not (album.root / "BACKUP.json").exists() and leftovers(tmp_path) == []


def test_a_lost_album_comes_back_from_the_pages_zip(album, zipped, tmp_path):
    want = contents(album.root)
    album.root.rename(tmp_path / "gone")
    code, s = tool.restore(zipped, album.root)
    assert code == 0 and s["voices_included"] is False
    got = contents(album.root)
    assert got.pop("voices") == [] and want.pop("voices") != []
    assert got == {k: v for k, v in want.items() if not k.startswith("voices/")}
    assert not (album.root / "RESTORE.txt").exists() and not (album.root / "BACKUP.json").exists()
    for p in (album.root / "originals").rglob("*.jpg"):
        assert not p.stat().st_mode & 0o222
    assert "recordings were not in this backup" in tool.render_restore(s)


def test_an_album_that_is_there_is_never_touched_without_replace(album, backup):
    before = snapshot(album.root)
    with pytest.raises(tool.Unreadable, match="--replace"):
        tool.restore(backup, album.root)
    assert snapshot(album.root) == before


def test_replace_keeps_the_old_album_whole_beside_the_new_one(album, backup, tmp_path):
    old = contents(album.root)
    album.photo()                       # added after the backup: only in the album being replaced
    newer = contents(album.root)
    code, s = tool.restore(backup, album.root, replace=True)
    assert code == 0
    aside = tmp_path / os.path.basename(s["set_aside"])
    assert aside.name.startswith("data.before-restore-")
    assert contents(aside) == newer and contents(album.root) == old
    code, again = tool.restore(backup, album.root, replace=True)   # twice in the same second is fine
    assert code == 0 and again["set_aside"] != s["set_aside"]
    assert contents(aside) == newer


def test_an_empty_folder_is_not_in_the_way(album, backup, tmp_path):
    (tmp_path / "new").mkdir()
    assert tool.restore(backup, tmp_path / "new")[0] == 0
    assert tool.restore(backup, tmp_path / "deeper" / "still")[0] == 0


@pytest.mark.parametrize("kind", ["folder", "zip"])
def test_a_flipped_byte_is_refused_before_anything_is_put_in_place(album, backup, zipped, tmp_path, kind):
    before = snapshot(album.root)
    if kind == "folder":
        flip(next((backup / "originals").rglob("*.jpg")))
        source = backup
    else:
        source = repack(zipped, tmp_path / "bad.zip",
                        lambda n, b: b[:-1] + bytes([b[-1] ^ 1]) if n.startswith("originals/") else b)
    code, s = tool.restore(source, album.root, replace=True)
    assert code == 1 and "bytes no longer match" in s["refused"] and not s["restored"]
    assert snapshot(album.root) == before and leftovers(tmp_path) == []
    assert "Refused" in tool.render_restore(s)
    # --force takes what is there and says what is wrong with it
    code, s = tool.restore(source, album.root, replace=True, force=True)
    assert code == 1 and s["restored"] and s["backup_findings"][0]["code"] == "corrupt_original"
    assert "Worth a look" in tool.render_restore(s)


def test_an_unfinished_backup_is_refused(backup, tmp_path):
    m = json.loads((backup / "BACKUP.json").read_text())
    (backup / "BACKUP.json").write_text(json.dumps({**m, "status": "in progress"}))
    code, s = tool.restore(backup, tmp_path / "new")
    assert code == 1 and "did not finish" in s["refused"]
    assert not (tmp_path / "new").exists() and leftovers(tmp_path) == []


@pytest.mark.parametrize("step", ["copy", "check", "rename"])
def test_a_failure_halfway_leaves_the_album_as_it_was(album, backup, tmp_path, monkeypatch, step):
    before = snapshot(album.root)
    if step == "copy":
        real, n = tool._copy_to_temp, []
        def broken(*a):
            n.append(1)
            if len(n) == 3:
                raise OSError(28, "No space left on device")
            return real(*a)
        monkeypatch.setattr(tool, "_copy_to_temp", broken)
    elif step == "check":
        real = tool._settle
        monkeypatch.setattr(tool, "_settle", lambda work: (real(work), flip(next((work / "originals").rglob("*.jpg")))))
    else:
        real = os.rename
        def rename(a, b):
            if ".restoring-" in str(a):
                raise OSError(16, "Device or resource busy")
            real(a, b)
        monkeypatch.setattr(os, "rename", rename)
    with pytest.raises(tool.CopyError):
        tool.restore(backup, album.root, replace=True)
    assert snapshot(album.root) == before and leftovers(tmp_path) == []


def test_no_room_writes_nothing(album, backup, zipped, tmp_path, monkeypatch):
    monkeypatch.setattr(tool, "free_bytes", lambda where: 1000)
    for source in (backup, zipped):
        with pytest.raises(tool.NoRoom):
            tool.restore(source, tmp_path / "new")
    assert not (tmp_path / "new").exists() and leftovers(tmp_path) == []


def test_files_the_backup_was_only_keeping_stay_out(album, tmp_path):
    usb = tmp_path / "usb"
    run_backup(album, usb)
    album.sql("DELETE FROM clips WHERE id=?", (album.c2,))
    album.f2.unlink()
    run_backup(album, usb)              # the discarded take stays in the backup
    assert (usb / "clips" / album.f2.name).exists()
    assert tool.restore(usb, tmp_path / "new")[0] == 0
    assert not (tmp_path / "new" / "clips" / album.f2.name).exists()
    # the same from a zip of that folder
    path = tmp_path / "usb.zip"
    with zipfile.ZipFile(path, "w") as zf:
        for p in usb.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(usb).as_posix())
    assert tool.restore(path, tmp_path / "newer")[0] == 0
    assert contents(tmp_path / "newer") == contents(tmp_path / "new")


def test_an_album_in_use_is_not_replaced(album, backup):
    conn = sqlite3.connect(album.root / "memoria.db", isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        with pytest.raises(tool.Unreadable, match="Stop it"):
            tool.restore(backup, album.root, replace=True)
    finally:
        conn.close()


def test_places_that_make_no_sense_are_refused(album, backup, tmp_path):
    for source, data in ((backup, backup), (backup, backup / "data"), (album.root / "clips", album.root),
                         (tmp_path / "nothing", tmp_path / "new"), (backup, backup / "memoria.db")):
        with pytest.raises(tool.Unreadable):
            tool.restore(source, data, replace=True)
    junk = tmp_path / "holiday.zip"
    junk.write_bytes(b"this is no zip")
    with pytest.raises(tool.Unreadable, match="isn't a zip"):
        tool.restore(junk, tmp_path / "new")
    with zipfile.ZipFile(junk, "w") as zf:
        zf.writestr("beach.jpg", b"x")
    with pytest.raises(tool.Unreadable, match="not a backup"):
        tool.restore(junk, tmp_path / "new")
    assert leftovers(tmp_path) == []


def repack(source, out, change=lambda name, data: data, extra=()):
    with zipfile.ZipFile(source) as src, zipfile.ZipFile(out, "w") as dst:
        for info in src.infolist():
            dst.writestr(info, change(info.filename, src.read(info)))
        for info, data in extra:
            dst.writestr(info, data)
    return out


def link(name):
    info = zipfile.ZipInfo(name)
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    return info


@pytest.mark.parametrize("entry", ["../outside.txt", "/etc/outside.txt", "clips/../../outside.txt",
                                   "clips\\..\\outside.txt", "C:/outside.txt", link("clips/away.mp4")],
                         ids=lambda e: e if isinstance(e, str) else "a link")
def test_a_zip_that_reaches_outside_is_refused(zipped, tmp_path, entry):
    bad = repack(zipped, tmp_path / "bad.zip", extra=[(entry, b"/etc/passwd")])
    before = sorted(p.name for p in tmp_path.iterdir())
    with pytest.raises(tool.Unreadable, match="never does"):
        tool.restore(bad, tmp_path / "new")
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_a_zip_with_the_same_file_twice_is_refused(zipped, tmp_path):
    with pytest.warns(UserWarning):
        bad = repack(zipped, tmp_path / "bad.zip", extra=[("memoria.db", b"another")])
    with pytest.raises(tool.Unreadable, match="twice"):
        tool.restore(bad, tmp_path / "new")


def test_a_damaged_zip_is_refused(zipped, tmp_path):
    data = bytearray(zipped.read_bytes())
    with zipfile.ZipFile(zipped) as zf:
        info = next(i for i in zf.infolist() if i.filename.startswith("clips/"))
        at = data.index(zf.read(info), info.header_offset)
    data[at + 20] ^= 1
    bad = tmp_path / "bad.zip"
    bad.write_bytes(data)
    with pytest.raises(tool.Unreadable, match="damaged"):
        tool.restore(bad, tmp_path / "new")
    assert leftovers(tmp_path) == []


def test_from_the_command_line(album, zipped, tmp_path):
    new = tmp_path / "new"
    done = cli("restore", zipped, "--data", new)
    assert done.returncode == 0, done.stderr
    assert "Restored: 2 photos, and 2 finished takes (1 kept), from the backup of 20" in done.stdout
    assert "Start Reverie" in done.stdout
    again = cli("restore", zipped, env={"MEMORIA_DATA": str(new)})
    assert again.returncode == 2 and "--replace" in again.stderr
    done = cli("restore", zipped, "--data", new, "--replace", "--json")
    assert done.returncode == 0 and json.loads(done.stdout)["set_aside"].startswith(str(new) + ".before-restore-")
