"""Room for a backup is checked before a byte is written (spec 2027-01-01_2210)."""
import types

import pytest

from backend import backup_download
from tests.test_album_check import album, cli, run_backup, snapshot, tool  # noqa: F401
from tests.test_api_photos import new_photo

MB = 2 ** 20


@pytest.fixture()
def free(monkeypatch):
    """free(bytes): what every disk says it has left. An exception is raised instead."""
    def _set(n):
        def usage(path):
            if isinstance(n, Exception):
                raise n
            return types.SimpleNamespace(total=10 ** 12, used=0, free=n)
        monkeypatch.setattr("shutil.disk_usage", usage)
    return _set


def test_too_little_room_writes_nothing_and_names_both_sizes(album, tmp_path, free):
    free(3 * MB)
    dest = tmp_path / "usb" / "album"
    for force in (False, True):
        with pytest.raises(tool.NoRoom) as e:
            run_backup(album, dest, force=force)
    assert "3.0 MB is free" in str(e.value) and "needs about 50." in str(e.value)
    assert not dest.exists() and not dest.parent.exists()


def test_an_earlier_backup_is_left_exactly_as_it_was(album, tmp_path, free):
    dest = tmp_path / "backup"
    assert run_backup(album, dest)[0] == 0
    before = snapshot(dest)
    album.photo()
    free(3 * MB)
    with pytest.raises(tool.NoRoom):
        run_backup(album, dest)
    assert snapshot(dest) == before


def test_an_update_with_nothing_new_runs_on_a_nearly_full_disk(album, tmp_path, free):
    dest = tmp_path / "backup"
    assert run_backup(album, dest)[0] == 0
    free(1 * MB)
    assert run_backup(album, dest)[0] == 0


def test_space_that_cannot_be_read_never_stops_a_backup(album, tmp_path, free):
    free(OSError("no such thing here"))
    assert run_backup(album, tmp_path / "backup")[0] == 0


def test_the_margin_grows_with_the_album(free):
    free(10 ** 12)
    assert tool.check_room(0, 7, "/")["needed"] == 7
    assert tool.check_room(100, 7, "/")["needed"] == 107 + 50 * MB
    assert tool.check_room(4000 * MB, 0, "/")["needed"] == 4200 * MB


def test_saved_copies_are_neither_checked_nor_backed_up(album, tmp_path):
    exports = album.root / "clips" / "exports"
    exports.mkdir()
    (exports / f"{album.c1}-marked.mp4").write_bytes(b"x")
    assert tool.check_album(album.root)["ok"]
    assert run_backup(album, tmp_path / "backup")[0] == 0
    assert not (tmp_path / "backup" / "clips" / "exports").exists()


def test_the_download_says_how_much_is_missing(album, tmp_path, free):
    staging = tmp_path / "staging"
    staging.mkdir()
    free(2 * MB)
    space = backup_download.space(album.root, staging, tool=tool)
    assert space["ok"] is False and space["free"] == 2 * MB
    with pytest.raises(backup_download.BackupError) as e:
        backup_download.stage(album.root, staging, tool=tool)
    assert e.value.status == 507 and e.value.message == space["message"]
    assert e.value.message.startswith("There isn't room to pack a backup: it needs about ")
    assert "2.0 MB is free on this computer" in e.value.message
    assert list(staging.iterdir()) == []


def test_the_page_can_ask_first(client, free):
    new_photo(client)
    assert client.get("/api/backup/space").json()["ok"] is True
    free(1 * MB)
    r = client.get("/api/backup/space").json()
    assert r["ok"] is False and "1.0 MB is free" in r["message"]
    r = client.get("/api/backup")
    assert r.status_code == 507 and "There isn't room" in r.json()["detail"]
