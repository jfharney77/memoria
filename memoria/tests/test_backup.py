"""One-click backup: the archive unzips into a working data dir and checks itself."""
import io
import json
import os
import sqlite3
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from backend import backup

ROOT = Path(__file__).resolve().parent.parent


def _data_dir(tmp_path: Path) -> Path:
    """A small data dir shaped like the app's: database, an original, a kept clip, a take in progress."""
    data = tmp_path / "data"
    (data / "originals" / "ab").mkdir(parents=True)
    (data / "clips").mkdir()
    (data / "photos").mkdir()
    (data / "backups").mkdir()
    (data / "originals" / "ab" / "abcd.jpg").write_bytes(b"original-bytes")
    (data / "clips" / "kept.mp4").write_bytes(b"kept-clip")
    (data / "clips" / "busy.mp4").write_bytes(b"half-written")
    (data / "photos" / "legacy.jpg").write_bytes(b"legacy")
    (data / "backups" / "old.zip").write_bytes(b"not me")
    conn = sqlite3.connect(data / "memoria.db")
    conn.executescript(
        "CREATE TABLE photos (id TEXT PRIMARY KEY, caption TEXT);"
        "CREATE TABLE clips (id TEXT PRIMARY KEY, photo_id TEXT, filename TEXT);"
        "INSERT INTO photos VALUES ('p1', 'beach');"
        "INSERT INTO clips VALUES ('c1', 'p1', 'kept.mp4');"
    )
    conn.commit()
    conn.close()
    return data


def test_archive_restores_database_and_media(tmp_path):
    data = _data_dir(tmp_path)
    dest = tmp_path / "out" / "b.zip"
    m = backup.write_backup(data, data / "memoria.db", dest, skip=["busy.mp4"])

    assert (m["photos"], m["clips"]) == (1, 1)
    assert m["skipped"] == ["clips/busy.mp4"]
    restored = tmp_path / "restored"
    with zipfile.ZipFile(dest) as zf:
        names = set(zf.namelist())
        assert all(i.compress_type == zipfile.ZIP_STORED for i in zf.infolist())
        zf.extractall(restored)
    assert {"memoria.db", "originals/ab/abcd.jpg", "clips/kept.mp4", "photos/legacy.jpg",
            "MANIFEST.json", "RESTORE.txt"} <= names
    assert "clips/busy.mp4" not in names
    assert not any(n.startswith("backups/") for n in names)
    assert (restored / "originals/ab/abcd.jpg").read_bytes() == b"original-bytes"
    conn = sqlite3.connect(restored / "memoria.db")
    assert conn.execute("SELECT caption FROM photos").fetchall() == [("beach",)]
    conn.close()
    manifest = json.loads((restored / "MANIFEST.json").read_text())
    assert manifest["files"] == len(manifest["contents"]) == 4


def test_snapshot_is_consistent_while_a_writer_holds_the_database(tmp_path):
    """The live database can be mid-transaction; the snapshot has only committed rows."""
    data = _data_dir(tmp_path)
    writer = sqlite3.connect(data / "memoria.db")
    writer.execute("INSERT INTO photos VALUES ('p2', 'uncommitted')")  # open transaction
    try:
        m = backup.write_backup(data, data / "memoria.db", tmp_path / "b.zip")
    finally:
        writer.rollback()
        writer.close()
    assert m["photos"] == 1


def test_damaged_archive_fails_the_check(tmp_path):
    data = _data_dir(tmp_path)
    dest = tmp_path / "b.zip"
    backup.write_backup(data, data / "memoria.db", dest)
    raw = bytearray(dest.read_bytes())
    i = raw.index(b"original-bytes")
    raw[i] ^= 0xFF  # flip a byte inside a stored file; its CRC no longer matches
    dest.write_bytes(bytes(raw))
    with pytest.raises(backup.BackupError):
        backup.verify_backup(dest)


def test_failed_check_leaves_no_archive(tmp_path, monkeypatch):
    data = _data_dir(tmp_path)
    dest = tmp_path / "b.zip"

    def broken(path):
        raise backup.BackupError("damaged")

    monkeypatch.setattr(backup, "verify_backup", broken)
    with pytest.raises(backup.BackupError):
        backup.write_backup(data, data / "memoria.db", dest)
    assert not dest.exists()
    assert list(tmp_path.glob("tmp*")) == []


def test_script_writes_an_archive(tmp_path):
    data = _data_dir(tmp_path)
    out = tmp_path / "usb"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "backup.py"), "--out", str(out)],
                       env={**os.environ, "MEMORIA_DATA": str(data)}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    [zip_path] = out.glob("memoria-backup-*.zip")
    assert "1 photos, 1 clips" in r.stdout
    backup.verify_backup(zip_path)


def test_endpoint_sends_a_zip_and_keeps_no_copy(app_module, client, upload):
    photo = upload(color=(20, 40, 60))
    r = client.get("/api/backup")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/zip"
    assert "attachment" in r.headers["content-disposition"]
    assert "memoria-backup-" in r.headers["content-disposition"]
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        names = zf.namelist()
        assert "memoria.db" in names
        assert any(n.startswith("originals/") and n.endswith(".jpg") for n in names)
        assert zf.testzip() is None
    assert int(r.headers["x-memoria-photos"]) >= 1
    assert list(app_module.BACKUPS_DIR.glob("*.zip")) == []
    assert photo["id"]


def test_endpoint_leaves_out_takes_still_being_made(app_module, client, upload):
    photo = upload(color=(60, 40, 20))
    with app_module.db() as conn:
        conn.execute("INSERT INTO clips (id, photo_id, status, created_at) VALUES ('busy1', ?, 'generating', 0)",
                     (photo["id"],))
    (app_module.CLIPS_DIR / "busy1.mp4").write_bytes(b"partial")
    try:
        r = client.get("/api/backup")
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            assert "clips/busy1.mp4" not in zf.namelist()
        assert r.headers["x-memoria-skipped"] == "1"
    finally:
        with app_module.db() as conn:
            conn.execute("DELETE FROM clips WHERE id='busy1'")
        (app_module.CLIPS_DIR / "busy1.mp4").unlink()
