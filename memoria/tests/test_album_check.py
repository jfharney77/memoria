"""scripts/album_check.py: the read-only album check and the verified backup.

Albums are built by hand in tmp_path from the app's schema (backend.app is imported once
per session against its own data dir, so it is not re-imported here). Originals go in
through the app's own OriginalsStore.
"""
import hashlib
import importlib.util
import json
import os
import sqlite3
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from backend.originals import OriginalsStore, sha256_file
from tests.conftest import make_jpeg

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "album_check.py"
_spec = importlib.util.spec_from_file_location("album_check", SCRIPT)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

MP4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x00" * 64
SCHEMA = """
CREATE TABLE photos (id TEXT PRIMARY KEY, filename TEXT NOT NULL, caption TEXT DEFAULT '',
    created_at REAL NOT NULL, tender INTEGER DEFAULT 0, sha256 TEXT, original TEXT, removed_at REAL,
    taken_at REAL, width INTEGER, height INTEGER, meta_checked INTEGER DEFAULT 0);
CREATE TABLE clips (id TEXT PRIMARY KEY, photo_id TEXT NOT NULL REFERENCES photos(id), filename TEXT,
    prompt TEXT, backend TEXT, status TEXT NOT NULL DEFAULT 'queued', error TEXT, created_at REAL NOT NULL,
    era TEXT, occasion TEXT, scene TEXT, directions TEXT, batch_id TEXT, kept INTEGER DEFAULT 0,
    progress REAL, started_at REAL, finished_at REAL, error_detail TEXT, peak_vram_gb REAL,
    settings TEXT, last_progress_at REAL, final_prompt TEXT, negative_prompt TEXT, seed INTEGER,
    source_clip_id TEXT);
CREATE TABLE faces (photo_id TEXT NOT NULL REFERENCES photos(id), idx INTEGER NOT NULL, name TEXT,
    l REAL, t REAL, w REAL, h REAL, PRIMARY KEY (photo_id, idx));
CREATE TABLE voices (id TEXT PRIMARY KEY, name TEXT NOT NULL, filename TEXT NOT NULL,
    consent TEXT NOT NULL, seconds REAL, created_at REAL NOT NULL);
"""


class Album:
    """A small data dir with the app's layout."""

    def __init__(self, root: Path):
        self.root = root
        for d in tool.TREES:
            (root / d).mkdir(parents=True)
        self.store = OriginalsStore(root / "originals")
        self.sql(SCHEMA, script=True)
        self.n = 0

    def sql(self, statement, params=(), script=False):
        conn = sqlite3.connect(self.root / "memoria.db")
        try:
            with conn:
                if script:
                    conn.executescript(statement)
                else:
                    return conn.execute(statement, params).fetchall()
        finally:
            conn.close()

    def photo(self, removed=False, thumb=True, color=None):
        self.n += 1
        pid = f"photo{self.n:03d}"
        sha, rel = self.store.put(make_jpeg(color or (self.n * 20 % 255, 90, 120)), ".jpg")
        self.sql("INSERT INTO photos (id, filename, caption, created_at, sha256, original, removed_at)"
                 " VALUES (?,?,?,?,?,?,?)", (pid, Path(rel).name, f"caption {self.n}", 1.0, sha, rel,
                                             2.0 if removed else None))
        if thumb:
            t = self.root / "thumbs" / sha[:2] / f"{sha}.jpg"
            t.parent.mkdir(exist_ok=True)
            t.write_bytes(make_jpeg(size=(8, 8)))
        return pid, self.root / "originals" / rel

    def legacy_photo(self, adopted=False):
        self.n += 1
        pid, name, data = f"photo{self.n:03d}", f"legacy{self.n:03d}.jpg", make_jpeg((self.n, 7, 7))
        (self.root / "photos" / name).write_bytes(data)
        sha, rel = self.store.put(data, ".jpg") if adopted else (None, None)
        self.sql("INSERT INTO photos (id, filename, created_at, sha256, original) VALUES (?,?,?,?,?)",
                 (pid, name, 1.0, sha, rel))
        return pid, self.root / "photos" / name

    def clip(self, photo_id, status="done", kept=0, file=MP4, settings='{"steps": 30}'):
        self.n += 1
        cid = f"clip{self.n:03d}"
        self.sql("INSERT INTO clips (id, photo_id, filename, status, created_at, kept, settings, directions)"
                 " VALUES (?,?,?,?,?,?,?,?)", (cid, photo_id, f"{cid}.mp4", status, 1.0, kept, settings, "[]"))
        path = self.root / "clips" / f"{cid}.mp4"
        if file is not None:
            path.write_bytes(file)
        return cid, path

    def voice(self):
        self.n += 1
        vid = f"voice{self.n:03d}"
        self.sql("INSERT INTO voices VALUES (?,?,?,?,?,?)", (vid, "Mom", f"{vid}.wav", "Mom said yes", 9.0, 1.0))
        path = self.root / "voices" / f"{vid}.wav"
        path.write_bytes(b"RIFF" + bytes(40))
        return vid, path


@pytest.fixture()
def album(tmp_path):
    """A clean album: two photos, a kept take, a voice."""
    a = Album(tmp_path / "data")
    a.p1, a.o1 = a.photo()
    a.p2, a.o2 = a.photo()
    a.c1, a.f1 = a.clip(a.p1, kept=1)
    a.c2, a.f2 = a.clip(a.p1)
    a.v1, a.w1 = a.voice()
    return a


def problems(root) -> set:
    return {f["code"] for f in tool.check_album(root)["findings"] if f["severity"] == "problem"}


def notes(root) -> set:
    return {f["code"] for f in tool.check_album(root)["findings"] if f["severity"] == "note"}


def cli(*args, env=None):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True,
                          cwd=ROOT, env={**os.environ, **(env or {})})


def snapshot(root: Path) -> dict:
    out = {}
    for p in [root, *root.rglob("*")]:
        st = os.lstat(p)
        out[str(p.relative_to(root))] = (st.st_size if stat.S_ISREG(st.st_mode) else None,
                                         st.st_mtime_ns, st.st_mode)
    return out


def rewrite(path: Path, data: bytes):
    """Damage a read-only original the way bit rot would: same name, same mode, other bytes."""
    mode, times = path.stat().st_mode, path.stat().st_mtime_ns
    os.chmod(path, 0o644)
    path.write_bytes(data)
    os.chmod(path, stat.S_IMODE(mode))
    os.utime(path, ns=(times, times))


def flip(path: Path):
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    rewrite(path, bytes(data))


# ------------------------------------------------------------------- check

def test_a_heic_view_copy_is_not_an_orphan_but_one_with_no_photo_is(album):
    sha = album.o1.stem
    (album.root / "thumbs" / sha[:2] / f"{sha}-view.jpg").write_bytes(make_jpeg(size=(8, 8)))
    assert "orphan_thumb" not in problems(album.root)
    (album.root / "thumbs" / "ab").mkdir()
    (album.root / "thumbs" / "ab" / ("ab" * 32 + "-view.jpg")).write_bytes(b"x")
    assert "orphan_thumb" in problems(album.root)


def test_clean_album(album):
    report = tool.check_album(album.root)
    assert report["ok"] and report["problem_count"] == 0 and report["findings"] == []
    t = report["totals"]
    assert (t["photos_in_album"], t["photos_set_aside"], t["originals"]) == (2, 0, 2)
    assert t["originals_bytes"] == album.o1.stat().st_size + album.o2.stat().st_size
    assert (t["clips"], t["clips_done"], t["clips_kept"], t["clip_files"]) == (2, 2, 1, 2)
    assert t["clip_bytes"] == 2 * len(MP4) and (t["voices"], t["voice_files"]) == (1, 1)
    assert "sha256" in report["schema"]["photos"] and "kept" in report["schema"]["clips"]


def _missing_original(a): os.chmod(a.o2, 0o644); a.o2.unlink()
def _corrupt_original(a): flip(a.o2)
def _writable_original(a): os.chmod(a.o2, 0o644)
def _orphan_original(a): a.store.put(make_jpeg((1, 1, 1)), ".jpg")
def _clip_missing(a): a.f2.unlink()
def _clip_empty(a): a.f2.write_bytes(b"")
def _clip_not_video(a): a.f2.write_bytes(b"<html>this is not a video at all, whatever it is called</html>")
def _clip_too_short(a): a.f2.write_bytes(b"\x00\x00\x00\x18ftyp")
def _orphan_clip(a): (a.root / "clips" / "nobody.mp4").write_bytes(MP4)
def _part_file(a): (a.root / "clips" / f"{a.c2}.part.mp4").write_bytes(MP4)
def _sound_temp(a): (a.root / "clips" / "gone.part.mp4.sound.mp4").write_bytes(MP4)
def _era_temp(a): (a.root / "clips" / "tmpab12cd.mp4").write_bytes(MP4)
def _thumb_temp(a): (a.root / "thumbs" / "tmpx.part").write_bytes(b"x")
def _take_photo_set_aside(a): a.sql("UPDATE clips SET photo_id=? WHERE id=?", (a.photo(removed=True)[0], a.c2))
def _orphan_thumb(a): (a.root / "thumbs" / "ab").mkdir(); (a.root / "thumbs" / "ab" / ("ab" * 32 + ".jpg")).write_bytes(b"x")
def _orphan_legacy(a): (a.root / "photos" / "purged.jpg").write_bytes(make_jpeg())
def _legacy_missing(a): a.legacy_photo()[1].unlink()
def _legacy_unreadable(a): a.legacy_photo()[1].write_bytes(b"not a jpeg")
def _voice_no_wav(a): a.w1.unlink()
def _wav_no_voice(a): (a.root / "voices" / "withdrawn.wav").write_bytes(b"RIFF")
def _bad_settings(a): a.sql("UPDATE clips SET settings='{not json' WHERE id=?", (a.c2,))
def _bad_directions(a): a.sql("UPDATE clips SET directions='[1,' WHERE id=?", (a.c1,))
def _path_escape(a): a.sql("UPDATE photos SET original='../../etc/passwd' WHERE id=?", (a.p2,)); os.chmod(a.o2, 0o644); a.o2.unlink(); a.sql("UPDATE photos SET sha256=NULL WHERE id=?", (a.p2,)); [t.unlink() for t in (a.root / "thumbs").rglob(a.o2.stem + ".jpg")]
def _unfinished_backup(a): (a.root / "BACKUP.json").write_text('{"status": "in progress", "started_at": "x"}')


@pytest.mark.parametrize("fault, expected", [
    (_missing_original, "missing_original"), (_corrupt_original, "corrupt_original"),
    (_writable_original, "writable_original"), (_orphan_original, "orphan_original"),
    (_clip_missing, "clip_missing"), (_clip_empty, "clip_empty"),
    (_clip_not_video, "clip_not_video"), (_clip_too_short, "clip_not_video"),
    (_orphan_clip, "orphan_clip"), (_part_file, "stray_partial"), (_sound_temp, "stray_partial"),
    (_era_temp, "stray_partial"), (_thumb_temp, "stray_partial"),
    (_take_photo_set_aside, "clip_photo_gone"),
    (_orphan_thumb, "orphan_thumb"), (_orphan_legacy, "orphan_legacy"),
    (_legacy_missing, "missing_original"), (_legacy_unreadable, "unreadable_photo"),
    (_voice_no_wav, "voice_missing_file"), (_wav_no_voice, "voice_orphan_file"),
    (_bad_settings, "db_bad_json"), (_bad_directions, "db_bad_json"),
    (_path_escape, "bad_reference"), (_unfinished_backup, "backup_incomplete"),
], ids=lambda v: v.__name__.lstrip("_") if callable(v) else None)
def test_each_fault_is_the_only_finding(album, fault, expected):
    fault(album)
    report = tool.check_album(album.root)
    assert {f["code"] for f in report["findings"] if f["severity"] == "problem"} == {expected}
    assert not report["ok"] and report["problem_count"] == 1
    assert expected in {f["code"] for f in report["findings"]} and FINDING_TITLE(expected) in tool.render(report)
    assert cli("--data", album.root, "check").returncode == 1


def FINDING_TITLE(code):
    return tool.FINDINGS[code][1]


def test_findings_name_the_photo_and_file(album):
    _missing_original(album)
    _corrupt_original_of(album, album.o1)
    report = tool.check_album(album.root)
    by = {f["code"]: f["items"] for f in report["findings"]}
    assert by["missing_original"][0]["photo_id"] == album.p2
    assert by["corrupt_original"][0]["path"] == "originals/" + album.o1.relative_to(album.root / "originals").as_posix()
    assert "contents hash to" in by["corrupt_original"][0]["detail"]
    text = tool.render(report)
    assert album.p2 in text and "Needs attention" in text and "What to do" in text


def _corrupt_original_of(album, path):
    flip(path)


def test_quick_check_skips_hashing_only(album):
    flip(album.o1)
    os.chmod(album.o2, 0o644)
    report = tool.check_album(album.root, deep=False)
    assert {f["code"] for f in report["findings"]} == {"writable_original"}
    assert report["originals_hashed"] is False


def test_row_and_name_disagreeing_about_the_hash_is_reported(album):
    album.sql("UPDATE photos SET sha256=? WHERE id=?", ("0" * 64, album.p1))
    assert "corrupt_original" in problems(album.root)


def test_kept_clip_whose_photo_row_is_gone(album):
    album.sql("DELETE FROM photos WHERE id=?", (album.p1,))
    album.sql("DELETE FROM clips WHERE id=?", (album.c2,))
    album.f2.unlink()
    found = problems(album.root)
    assert {"kept_clip_photo_gone", "db_foreign_keys"} <= found
    assert "clip_photo_gone" not in found


def test_a_kept_clip_whose_photo_row_is_gone_is_a_problem(album):
    album.sql("UPDATE clips SET photo_id='nobody' WHERE id=?", (album.c1,))
    assert "kept_clip_photo_gone" in problems(album.root)


def test_a_kept_clip_waiting_with_its_set_aside_photo_is_a_note(album):
    album.sql("DELETE FROM clips WHERE id=?", (album.c2,))
    album.f2.unlink()
    album.sql("UPDATE photos SET removed_at=5 WHERE id=?", (album.p1,))
    assert problems(album.root) == set() and "set_aside_clip" in notes(album.root)
    album.f1.unlink()  # it is still checked like any other finished take
    assert problems(album.root) == {"clip_missing"}


def test_set_aside_photo_keeps_its_original_without_complaint(album):
    pid, original = album.photo(removed=True)
    report = tool.check_album(album.root)
    assert report["ok"]
    assert report["totals"]["photos_set_aside"] == 1 and report["totals"]["photos_in_album"] == 2
    note = next(f for f in report["findings"] if f["code"] == "set_aside")
    assert note["severity"] == "note" and note["items"][0]["photo_id"] == pid
    assert "expected until purged" in tool.render(report)


def test_legacy_copies_say_whether_they_were_adopted(album):
    adopted, _ = album.legacy_photo(adopted=True)
    waiting, _ = album.legacy_photo(adopted=False)
    report = tool.check_album(album.root)
    by = {f["code"]: f["items"] for f in report["findings"]}
    assert report["ok"] and set(by) == {"legacy_adopted", "legacy_not_adopted"}
    assert by["legacy_adopted"][0]["photo_id"] == adopted
    assert by["legacy_not_adopted"][0]["photo_id"] == waiting
    assert report["totals"]["legacy_files"] == 2


def test_take_in_progress_accounts_for_its_part_files(album):
    cid, _ = album.clip(album.p2, status="generating", file=None)
    (album.root / "clips" / f"{cid}.part.mp4").write_bytes(b"half")
    (album.root / "clips" / f"{cid}.part.mp4.sound.mp4").write_bytes(b"half")
    (album.root / "clips" / "tmpera1.mp4").write_bytes(b"half")
    assert tool.check_album(album.root)["ok"]


def test_failed_take_without_a_file_is_fine(album):
    album.clip(album.p2, status="failed", file=None)
    album.clip(album.p2, status="queued", file=None)
    assert tool.check_album(album.root)["ok"]


def test_database_integrity_failure_is_reported(album):
    db = album.root / "memoria.db"
    conn = sqlite3.connect(db)
    page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    root = conn.execute("SELECT rootpage FROM sqlite_master WHERE name='sqlite_autoindex_clips_1'").fetchone()[0]
    conn.close()
    raw = bytearray(db.read_bytes())
    raw[(root - 1) * page_size:root * page_size] = b"\xff" * page_size  # wreck the index, not the table
    db.write_bytes(bytes(raw))
    assert "db_integrity" in problems(album.root)
    assert cli("--data", album.root, "check").returncode == 1


def test_an_album_from_before_the_migrations_can_be_checked(tmp_path):
    root = tmp_path / "old"
    (root / "photos").mkdir(parents=True)
    (root / "clips").mkdir()
    conn = sqlite3.connect(root / "memoria.db")
    conn.executescript("""
        CREATE TABLE photos (id TEXT PRIMARY KEY, filename TEXT NOT NULL, caption TEXT DEFAULT '', created_at REAL NOT NULL);
        CREATE TABLE clips (id TEXT PRIMARY KEY, photo_id TEXT NOT NULL REFERENCES photos(id), filename TEXT,
            prompt TEXT, backend TEXT, status TEXT NOT NULL DEFAULT 'queued', error TEXT, created_at REAL NOT NULL);
        INSERT INTO photos VALUES ('p1', 'p1.jpg', '', 1);
        INSERT INTO clips VALUES ('c1', 'p1', 'c1.mp4', 'x', 'local', 'done', NULL, 1);
        INSERT INTO clips VALUES ('c2', 'p1', NULL, 'x', 'local', 'error', 'boom', 1);
    """)
    conn.close()
    (root / "photos" / "p1.jpg").write_bytes(make_jpeg())
    (root / "clips" / "c1.mp4").write_bytes(MP4)
    before = snapshot(root)
    report = tool.check_album(root)
    assert report["ok"] and {f["code"] for f in report["findings"]} == {"legacy_not_adopted"}
    assert snapshot(root) == before  # the missing folders were not created


def test_exit_codes_and_json(album, tmp_path):
    ok = cli("--data", album.root, "check")
    assert ok.returncode == 0 and "Result: clean" in ok.stdout and "Totals" in ok.stdout
    as_json = cli("check", "--json", env={"MEMORIA_DATA": str(album.root)})  # data dir from the environment
    report = json.loads(as_json.stdout)
    assert as_json.returncode == 0 and report["ok"] and report["data_dir"] == str(album.root)

    album.f2.unlink()
    bad = cli("check", "--data", album.root, "--json")
    report = json.loads(bad.stdout)
    assert bad.returncode == 1 and not report["ok"]
    assert [f["code"] for f in report["findings"]] == ["clip_missing"]
    assert report["findings"][0]["items"][0]["clip_id"] == album.c2

    assert cli("--data", tmp_path / "nowhere", "check").returncode == 2
    (tmp_path / "empty").mkdir()
    no_db = cli("--data", tmp_path / "empty", "check")
    assert no_db.returncode == 2 and "not a Memoria data dir" in no_db.stderr
    (tmp_path / "junk").mkdir()
    (tmp_path / "junk" / "memoria.db").write_bytes(b"this is not sqlite" * 100)
    assert cli("--data", tmp_path / "junk", "check").returncode == 2
    assert cli("--data", album.root).returncode == 2            # no command
    assert cli("--data", album.root, "explode").returncode == 2  # unknown command
    assert not (tmp_path / "nowhere").exists()


def _every_fault(a):
    for fault in (_corrupt_original, _orphan_original, _clip_empty, _orphan_clip, _part_file, _sound_temp,
                  _orphan_thumb, _orphan_legacy, _voice_no_wav, _wav_no_voice, _bad_directions):
        fault(a)
    os.chmod(a.o1, 0o644)
    a.photo(removed=True)
    a.legacy_photo(adopted=True)
    a.legacy_photo()


def test_check_never_writes_to_the_data_dir(album):
    _every_fault(album)
    before = snapshot(album.root)
    assert len(before) > 25
    for args in (["check"], ["check", "--json"], ["check", "--quick"]):
        assert cli("--data", album.root, *args).returncode == 1
        assert snapshot(album.root) == before
    tool.check_album(album.root)
    assert snapshot(album.root) == before
    assert album.o1.stat().st_mode & 0o222, "a writable original is reported, not fixed"


def test_check_does_not_write_when_the_database_is_in_wal_mode(album):
    conn = sqlite3.connect(album.root / "memoria.db")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("UPDATE photos SET caption='wal' WHERE id=?", (album.p1,))
    conn.commit()
    conn.close()  # checkpoints and removes -wal and -shm; the header still says WAL
    before = snapshot(album.root)
    assert not any(name.endswith(("-wal", "-shm")) for name in before)
    assert cli("--data", album.root, "check").returncode == 0
    assert snapshot(album.root) == before


def test_check_refuses_to_write_even_through_its_own_connection(album):
    conn = tool.open_db_readonly(album.root / "memoria.db")
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM photos")
    conn.close()


# ------------------------------------------------------------------ backup

def run_backup(album, dest, **kw):
    return tool.backup(album.root, dest, **kw)


def test_backup_happy_path(album, tmp_path):
    # Unfinished files are never backed up. They make the album's own check complain,
    # which is not a reason to refuse: only missing or damaged originals are.
    (album.root / "clips" / "tmpzz.mp4").write_bytes(b"half")
    (album.root / "thumbs" / "x.part").write_bytes(b"half")
    os.utime(album.f1, ns=(10**18, 10**18))
    dest = tmp_path / "backup"
    source_before = snapshot(album.root)

    code, s = run_backup(album, dest)
    assert snapshot(album.root) == source_before, "backup writes only to the destination"
    assert s["complete"] and s["refused"] is None and s["partial_skipped"] == 2
    assert s["copied"] == 2 + 2 + 2 + 1 and s["replaced"] == 0 and s["unchanged"] == 0  # originals, thumbs, clips, voice
    assert s["destination_check"]["ok"] and code == 0

    for src in (album.o1, album.o2, album.f1, album.f2, album.w1):
        copy = dest / src.relative_to(album.root)
        assert copy.read_bytes() == src.read_bytes()
        assert copy.stat().st_mtime_ns == src.stat().st_mtime_ns
    for original in (album.o1, album.o2):
        copy = dest / original.relative_to(album.root)
        assert stat.S_IMODE(copy.stat().st_mode) == 0o444
        assert sha256_file(copy) == copy.stem
    names = [p.name for p in dest.rglob("*")]
    assert not [n for n in names if n.endswith((".backup-tmp", "-wal", "-shm", "-journal", ".part", ".part.mp4"))]
    assert "tmpzz.mp4" not in names

    copy_db = sqlite3.connect(dest / "memoria.db")
    assert copy_db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert copy_db.execute("SELECT count(*) FROM photos").fetchone()[0] == 2
    assert copy_db.execute("SELECT count(*) FROM voices").fetchone()[0] == 1
    copy_db.close()

    manifest = json.loads((dest / "BACKUP.json").read_text())
    assert manifest["status"] == "complete" and manifest["tool_version"] == tool.TOOL_VERSION
    assert manifest["finished_at"].endswith("Z") and manifest["voices_included"] is True
    assert manifest["counts"]["photos_in_album"] == 2 and manifest["counts"]["originals"] == 2
    assert manifest["bytes"]["clip_bytes"] == 2 * len(MP4)
    assert "sha256" in manifest["schema"]["photos"] and "kept" in manifest["schema"]["clips"]
    assert manifest["this_run"]["copied"] == 7

    text = tool.render_backup(s)
    assert "backup complete and verified" in text and "--no-voices" in text and "included" in text
    assert "--prune would remove 0 files" in text


def test_backup_passes_check_from_the_command_line(album, tmp_path):
    dest = tmp_path / "backup"
    done = cli("--data", album.root, "backup", dest)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Result: backup complete and verified." in done.stdout
    assert "Check of the backup: clean." in done.stdout
    checked = cli("--data", dest, "check", "--json")
    assert checked.returncode == 0
    report = json.loads(checked.stdout)
    assert report["ok"] and report["backup"]["status"] == "complete"
    assert report["totals"]["originals"] == 2 and report["totals"]["clip_files"] == 2


def test_backup_json_output(album, tmp_path):
    done = cli("backup", tmp_path / "b", "--json", "--data", album.root)
    summary = json.loads(done.stdout)
    assert done.returncode == 0 and summary["complete"] and summary["copied"] == 7


def test_incremental_backup_skips_what_has_not_changed(album, tmp_path):
    dest = tmp_path / "backup"
    assert run_backup(album, dest)[0] == 0
    first = snapshot(dest)

    code, s = run_backup(album, dest)
    assert code == 0 and (s["copied"], s["replaced"], s["unchanged"]) == (0, 0, 7)
    again = snapshot(dest)
    unchanged = [k for k in first if k not in ("memoria.db", "BACKUP.json", ".")]
    assert all(first[k] == again[k] for k in unchanged), "skipped files were not rewritten"

    album.f1.write_bytes(MP4 + b"an era re-encode made this take longer")   # a changed derivative
    pid, new_original = album.photo()                                       # a new photo
    code, s = run_backup(album, dest)
    assert code == 0 and (s["copied"], s["replaced"], s["unchanged"]) == (2, 1, 6)
    assert (dest / "clips" / album.f1.name).read_bytes() == album.f1.read_bytes()
    assert (dest / new_original.relative_to(album.root)).read_bytes() == new_original.read_bytes()
    db = sqlite3.connect(dest / "memoria.db")
    assert db.execute("SELECT count(*) FROM photos WHERE id=?", (pid,)).fetchone()[0] == 1
    db.close()


def test_incremental_backup_repairs_a_truncated_copy_of_an_original(album, tmp_path):
    dest = tmp_path / "backup"
    run_backup(album, dest)
    copy = dest / album.o1.relative_to(album.root)
    rewrite(copy, copy.read_bytes()[:10])
    code, s = run_backup(album, dest)
    assert code == 0 and s["replaced"] == 1
    assert sha256_file(copy) == copy.stem and stat.S_IMODE(copy.stat().st_mode) == 0o444


def test_files_gone_from_the_album_stay_in_the_backup_until_prune(album, tmp_path):
    dest = tmp_path / "backup"
    run_backup(album, dest)
    album.sql("DELETE FROM clips WHERE id=?", (album.c2,))  # the user discards a take
    album.f2.unlink()
    gone = dest / "clips" / album.f2.name

    code, s = run_backup(album, dest)
    assert gone.exists() and (s["not_in_source"], s["removed"]) == (1, 0)
    assert "--prune would remove them" in tool.render_backup(s) and "1 files in the backup" in tool.render_backup(s)
    # the kept file is known to the backup, so checking the backup does not call it a stray
    assert code == 0 and s["destination_check"]["ok"]
    assert json.loads((dest / "BACKUP.json").read_text())["retained"] == [f"clips/{album.f2.name}"]
    assert "backup_retained" in notes(dest)

    code, s = run_backup(album, dest, prune=True)
    assert not gone.exists() and (s["not_in_source"], s["removed"]) == (1, 1) and code == 0
    assert "1 files that are no longer in the album were removed" in tool.render_backup(s)
    assert json.loads((dest / "BACKUP.json").read_text())["retained"] == []
    assert tool.check_album(dest)["findings"] == []
    assert (dest / "clips" / album.f1.name).exists()


def test_prune_removes_a_purged_original_from_the_backup(album, tmp_path):
    dest = tmp_path / "backup"
    run_backup(album, dest)
    album.sql("DELETE FROM photos WHERE id=?", (album.p2,))
    album.store.delete_original(album.o2.relative_to(album.root / "originals").as_posix())
    for thumb in (album.root / "thumbs").rglob(album.o2.stem + ".jpg"):
        thumb.unlink()
    copy = dest / album.o2.relative_to(album.root)
    assert run_backup(album, dest)[1]["not_in_source"] == 2 and copy.exists()
    assert run_backup(album, dest, prune=True)[1]["removed"] == 2 and not copy.exists()
    assert not copy.parent.exists(), "the emptied hash folder goes too"


@pytest.mark.parametrize("damage", [_missing_original, _corrupt_original])
def test_backup_refuses_when_originals_are_missing_or_corrupt(album, tmp_path, damage):
    damage(album)
    dest = tmp_path / "backup"
    done = cli("--data", album.root, "backup", dest)
    assert done.returncode == 1 and "Refused" in done.stdout and "--force" in done.stdout
    assert not dest.exists(), "nothing is written when the backup is refused"


def test_refusal_leaves_an_earlier_backup_untouched(album, tmp_path):
    dest = tmp_path / "backup"
    run_backup(album, dest)
    before = snapshot(dest)
    flip(album.o1)
    code, s = run_backup(album, dest)
    assert code == 1 and s["refused"] and snapshot(dest) == before


@pytest.mark.parametrize("damage", [
    flip,                                                      # bit rot: same size
    lambda p: rewrite(p, p.read_bytes() + b"appended"),        # tampering: another size
    lambda p: rewrite(p, b""),
], ids=["same-size", "longer", "emptied"])
def test_force_never_replaces_a_good_backup_copy_with_a_bad_original(album, tmp_path, damage):
    dest = tmp_path / "backup"
    run_backup(album, dest)
    copy = dest / album.o1.relative_to(album.root)
    good = copy.read_bytes()
    damage(album.o1)
    assert sha256_file(album.o1) != album.o1.stem

    code, s = run_backup(album, dest, force=True)
    assert copy.read_bytes() == good and sha256_file(copy) == copy.stem
    assert s["complete"] and s["destination_check"]["ok"], "the backup still holds the good photo"
    if album.o1.stat().st_size != len(good):
        assert s["kept_good_copy"] == ["originals/" + album.o1.relative_to(album.root / "originals").as_posix()]
        assert code == 1 and "good copy in the backup was kept" in tool.render_backup(s)
    # and with --prune as well
    run_backup(album, dest, force=True, prune=True)
    assert copy.read_bytes() == good


def test_force_copies_a_damaged_original_when_there_is_no_good_copy_and_says_so(album, tmp_path):
    flip(album.o1)
    dest = tmp_path / "backup"
    code, s = run_backup(album, dest, force=True)
    rel = "originals/" + album.o1.relative_to(album.root / "originals").as_posix()
    assert code == 1 and s["copied_damaged"] == [rel] and s["complete"]
    assert (dest / rel).read_bytes() == album.o1.read_bytes()
    assert "corrupt_original" in problems(dest)
    assert "does not match its hash" in tool.render_backup(s)


def test_force_with_a_missing_original_backs_up_the_rest_and_keeps_the_old_copy(album, tmp_path):
    dest = tmp_path / "backup"
    run_backup(album, dest)
    copy = dest / album.o2.relative_to(album.root)
    _missing_original(album)
    code, s = run_backup(album, dest, force=True)
    assert copy.exists() and sha256_file(copy) == copy.stem
    assert s["complete"] and s["destination_check"]["ok"]


def test_a_changed_legacy_photo_does_not_replace_the_backup_copy(album, tmp_path):
    _, legacy = album.legacy_photo()
    dest = tmp_path / "backup"
    assert run_backup(album, dest)[0] == 0
    good = legacy.read_bytes()
    legacy.write_bytes(good[:-20])
    code, s = run_backup(album, dest)
    assert (dest / "photos" / legacy.name).read_bytes() == good
    assert code == 1 and not s["complete"] and s["failed"][0]["path"] == f"photos/{legacy.name}"
    assert "INCOMPLETE" in tool.render_backup(s)


def test_backup_refuses_nested_and_unsafe_destinations(album, tmp_path):
    before = snapshot(album.root)
    inside = cli("--data", album.root, "backup", album.root / "backups" / "today")
    assert inside.returncode == 2 and "inside the data dir" in inside.stderr
    same = cli("--data", album.root, "backup", album.root)
    assert same.returncode == 2
    around = cli("--data", album.root, "backup", tmp_path)
    assert around.returncode == 2 and "inside the destination" in around.stderr
    assert snapshot(album.root) == before

    sneaky = tmp_path / "link"
    sneaky.symlink_to(album.root, target_is_directory=True)
    assert cli("--data", album.root, "backup", sneaky / "clips" / "b").returncode == 2

    other = tmp_path / "holiday-photos"
    (other / "photos").mkdir(parents=True)
    (other / "photos" / "beach.jpg").write_bytes(b"someone's own folder")
    not_a_backup = cli("--data", album.root, "backup", other, "--prune")
    assert not_a_backup.returncode == 2 and "not an" in not_a_backup.stderr
    assert (other / "photos" / "beach.jpg").read_bytes() == b"someone's own folder"

    assert cli("--data", album.root, "backup").returncode == 2  # no destination


def test_backup_of_a_database_that_is_being_written(album, tmp_path):
    writer = sqlite3.connect(album.root / "memoria.db", isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    writer.execute("INSERT INTO photos (id, filename, created_at) VALUES ('halfway', 'x.jpg', 1)")
    writer.execute("UPDATE photos SET caption='not committed' WHERE id=?", (album.p1,))
    assert (album.root / "memoria.db-journal").exists()
    dest = tmp_path / "backup"
    try:
        done = cli("--data", album.root, "backup", dest)
    finally:
        writer.execute("ROLLBACK")
        writer.close()
    assert done.returncode == 0, done.stdout + done.stderr
    copy = sqlite3.connect(dest / "memoria.db")
    assert copy.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert copy.execute("SELECT count(*) FROM photos WHERE id='halfway'").fetchone()[0] == 0
    assert copy.execute("SELECT caption FROM photos WHERE id=?", (album.p1,)).fetchone()[0] == "caption 1"
    assert copy.execute("SELECT count(*) FROM photos").fetchone()[0] == 2
    copy.close()
    assert sorted(p.name for p in dest.iterdir() if p.is_file()) == ["BACKUP.json", "memoria.db"]


def test_backup_of_a_wal_database_leaves_no_wal_files(album, tmp_path):
    live = sqlite3.connect(album.root / "memoria.db")
    live.execute("PRAGMA journal_mode=WAL")
    live.execute("UPDATE photos SET caption='in the wal' WHERE id=?", (album.p1,))
    live.commit()  # still open: the change lives in memoria.db-wal
    dest = tmp_path / "backup"
    try:
        code, s = run_backup(album, dest)
    finally:
        live.close()
    assert code == 0
    assert sorted(p.name for p in dest.iterdir() if p.is_file()) == ["BACKUP.json", "memoria.db"]
    copy = sqlite3.connect(dest / "memoria.db")
    assert copy.execute("SELECT caption FROM photos WHERE id=?", (album.p1,)).fetchone()[0] == "in the wal"
    copy.close()


def test_no_voices_leaves_recordings_and_their_rows_out(album, tmp_path):
    dest = tmp_path / "backup"
    done = cli("--data", album.root, "backup", dest, "--no-voices")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "left out" in done.stdout and "--no-voices" in done.stdout
    assert not (dest / "voices").exists()
    assert b"Mom said yes" not in (dest / "memoria.db").read_bytes()
    copy = sqlite3.connect(dest / "memoria.db")
    assert copy.execute("SELECT count(*) FROM voices").fetchone()[0] == 0
    copy.close()
    assert json.loads((dest / "BACKUP.json").read_text())["voices_included"] is False
    assert album.w1.exists() and album.sql("SELECT count(*) FROM voices")[0][0] == 1  # the album keeps its voices
    assert tool.check_album(dest)["ok"]


def test_an_interrupted_backup_is_resumed_and_its_temp_files_cleared(album, tmp_path):
    dest = tmp_path / "backup"
    run_backup(album, dest)
    manifest = json.loads((dest / "BACKUP.json").read_text())
    (dest / "BACKUP.json").write_text(json.dumps({**manifest, "status": "in progress"}))
    (dest / "clips" / "half.mp4.backup-tmp").write_bytes(b"half a copy")
    (dest / "clips" / album.f2.name).unlink()
    assert "backup_incomplete" in problems(dest)
    code, s = run_backup(album, dest)
    assert code == 0 and s["copied"] == 1 and not list(dest.rglob("*.backup-tmp"))
    assert tool.check_album(dest)["findings"] == []


# ------------------------------------------------------------ health route

def test_health_route_returns_the_same_report(client, app_module, upload):
    upload(color=(31, 41, 59))
    before = snapshot(app_module.DATA)
    r = client.get("/api/health/album")
    assert r.status_code == 200
    quick = r.json()
    assert quick["originals_hashed"] is False and quick["totals"]["originals"] >= 1
    assert quick["data_dir"] == str(app_module.DATA) and "findings" in quick
    full = client.get("/api/health/album?full=1").json()
    assert full["originals_hashed"] is True and full["totals"] == quick["totals"]
    assert "corrupt_original" not in {f["code"] for f in full["findings"]}
    assert snapshot(app_module.DATA) == before
