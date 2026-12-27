"""The one-click backup (backend/backup_download.py) on a hand-built album: album_check's
verified copy, streamed out as a zip, with voice recordings left out."""
import io
import os
import sqlite3
import stat
import time
import zipfile

import pytest

from backend import backup_download
from tests.test_album_check import Album, flip, tool  # noqa: F401 (the same hand-built album)


@pytest.fixture()
def album(tmp_path):
    a = Album(tmp_path / "data")
    a.p1, a.o1 = a.photo()
    a.p2, a.o2 = a.photo()
    a.c1, a.f1 = a.clip(a.p1, kept=1)
    a.v1, a.w1 = a.voice()
    return a


@pytest.fixture()
def staging(tmp_path):
    d = tmp_path / "staging"
    d.mkdir()
    return d


def _zip(folder) -> zipfile.ZipFile:
    data = b"".join(backup_download.stream_zip(folder))
    return zipfile.ZipFile(io.BytesIO(data))


def test_zip_holds_the_verified_copy_without_voices(album, staging, tmp_path):
    folder, summary = backup_download.stage(album.root, staging, tool=tool)
    assert summary["complete"] and summary["voices_included"] is False
    zf = _zip(folder)
    assert zf.testzip() is None  # every CRC matches
    names = zf.namelist()
    assert names[:2] == ["BACKUP.json", "RESTORE.txt"] or names[:2] == ["RESTORE.txt", "BACKUP.json"]
    assert "memoria.db" in names
    for orig in (album.o1, album.o2):
        rel = orig.relative_to(album.root).as_posix()
        assert zf.read(rel) == orig.read_bytes()
    assert zf.read(album.f1.relative_to(album.root).as_posix()) == album.f1.read_bytes()
    assert not any(n.startswith("voices/") for n in names)
    assert all(i.compress_type == zipfile.ZIP_STORED for i in zf.infolist())
    # originals keep their read-only mode inside the archive
    o1 = zf.getinfo(album.o1.relative_to(album.root).as_posix())
    assert not (o1.external_attr >> 16) & stat.S_IWUSR

    # the database snapshot opens and holds the photos but not the voices
    out = tmp_path / "restored"
    zf.extractall(out)
    for info in zf.infolist():  # what unzip does with the stored modes (extractall doesn't)
        os.chmod(out / info.filename, (info.external_attr >> 16) & 0o777)
    conn = sqlite3.connect(out / "memoria.db")
    try:
        assert conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM voices").fetchone()[0] == 0
    finally:
        conn.close()
    # the unzipped folder is a clean album (album_check's own verdict)
    assert tool.check_album(out)["ok"]
    # and the staging folder is gone once the stream ends
    assert not folder.exists()


def test_damaged_original_refuses_and_leaves_nothing(album, staging):
    flip(album.o2)
    with pytest.raises(backup_download.BackupError) as e:
        backup_download.stage(album.root, staging, tool=tool)
    assert e.value.status == 409 and "missing or damaged" in e.value.message
    assert list(staging.iterdir()) == []


def test_staging_inside_the_album_is_refused(album):
    with pytest.raises(backup_download.BackupError) as e:
        backup_download.stage(album.root, album.root / "clips", tool=tool)
    assert e.value.status == 500


def test_stale_staging_folders_are_cleared(staging):
    old = staging / (backup_download.STAGING_PREFIX + "old")
    (old / "originals").mkdir(parents=True)
    f = old / "originals" / "x.jpg"
    f.write_bytes(b"x")
    os.chmod(f, 0o444)
    fresh = staging / (backup_download.STAGING_PREFIX + "fresh")
    fresh.mkdir()
    day_ago = time.time() - 2 * backup_download.STALE_SECONDS
    os.utime(old, (day_ago, day_ago))
    assert backup_download.clear_stale(staging) == 1
    assert not old.exists() and fresh.exists()


def test_download_name():
    assert backup_download.download_name(0).startswith("memoria-backup-")
    assert backup_download.download_name(0).endswith(".zip")
